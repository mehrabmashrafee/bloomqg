"""Fine-tune DistilBERT (or RoBERTa) as a Bloom-level classifier.

Input : a CSV or JSONL with columns `question` and `bloom` (+ optional `bloom_source`).
Output: checkpoint in --output_dir, plus metrics.json and confusion_matrix.png in reports/.

Usage (Colab/Kaggle):
  python -m src.bloom.train_classifier --data data/annotations/bloom_labeled.csv \
         --output_dir models/bloom_distilbert --epochs 6

Data honesty: the script prints label counts and the bloom_source mix. If most labels are
'weak', the reported test numbers measure agreement with a heuristic, NOT with human judgement.
Evaluate on human-labelled data only (use --test_human_only).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

from src.schema import BLOOM_LEVELS
from src.utils.seed import set_seed
from src.utils.hf_compat import make_training_args
from src.utils.logging_utils import get_logger

log = get_logger("bloom.train")


def load_labeled(path: str) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_json(p, lines=True) if p.suffix == ".jsonl" else pd.read_csv(p)
    missing = {"question", "bloom"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}. Found: {list(df.columns)}")
    if "bloom_source" not in df.columns:
        df["bloom_source"] = "human"
    df = df.dropna(subset=["question", "bloom"]).copy()
    df["bloom"] = df["bloom"].str.strip().str.lower()
    bad = ~df["bloom"].isin(BLOOM_LEVELS)
    if bad.any():
        log.warning("Dropping %d rows with labels outside %s: %s", bad.sum(), BLOOM_LEVELS, df.loc[bad, "bloom"].unique()[:5])
        df = df[~bad]
    df = df.drop_duplicates(subset=["question"]).reset_index(drop=True)
    return df


def compute_metrics_dict(y_true, y_pred, labels) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=range(len(labels)), average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(labels))).tolist(),
        "report": classification_report(y_true, y_pred, labels=range(len(labels)), target_names=labels, zero_division=0, output_dict=True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--output_dir", default="models/bloom_distilbert")
    ap.add_argument("--reports_dir", default="reports")
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size", type=float, default=0.15)
    ap.add_argument("--test_human_only", action="store_true",
                    help="restrict the TEST split to bloom_source=='human' rows")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", help="BERT-style models are fine in fp16 on T4/P100")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments,
                              EarlyStoppingCallback, DataCollatorWithPadding)

    set_seed(args.seed)
    df = load_labeled(args.data)
    labels = list(BLOOM_LEVELS)
    label2id = {l: i for i, l in enumerate(labels)}
    df["label"] = df["bloom"].map(label2id)
    log.info("Rows: %d | label counts:\n%s", len(df), df["bloom"].value_counts().to_string())
    log.info("bloom_source mix:\n%s", df["bloom_source"].value_counts().to_string())
    if df["label"].value_counts().min() < 10:
        log.warning("Some class has <10 examples; metrics will be very noisy. Collect more labels.")

    # stratified split (this is the Bloom *question* dataset: questions are independent, no passage leakage here)
    train_df, test_df = train_test_split(df, test_size=args.test_size, stratify=df["label"], random_state=args.seed)
    train_df, val_df = train_test_split(train_df, test_size=args.val_size / (1 - args.test_size),
                                        stratify=train_df["label"], random_state=args.seed)
    if args.test_human_only:
        test_df = test_df[test_df["bloom_source"] == "human"]
        log.info("Test restricted to human-labelled rows: %d", len(test_df))
    log.info("Split sizes -> train %d | val %d | test %d", len(train_df), len(val_df), len(test_df))

    tok = AutoTokenizer.from_pretrained(args.model_name)

    def enc(batch):
        return tok(batch["question"], truncation=True, max_length=args.max_len)

    def to_ds(d):
        return Dataset.from_pandas(d[["question", "label"]].reset_index(drop=True)).map(enc, batched=True)

    ds_train, ds_val, ds_test = to_ds(train_df), to_ds(val_df), to_ds(test_df)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=label2id)

    def hf_metrics(pred):
        y_pred = np.argmax(pred.predictions, axis=-1)
        m = compute_metrics_dict(pred.label_ids, y_pred, labels)
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    targs = make_training_args(TrainingArguments,
        output_dir=args.output_dir + "_ckpt", num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, save_total_limit=2, fp16=args.fp16 and torch.cuda.is_available(),
        weight_decay=0.01, warmup_ratio=0.1, logging_steps=10, report_to="none", seed=args.seed,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds_train, eval_dataset=ds_val,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=hf_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()

    pred = trainer.predict(ds_test)
    y_pred = np.argmax(pred.predictions, axis=-1)
    metrics = compute_metrics_dict(pred.label_ids, y_pred, labels)
    metrics["n_test"] = int(len(ds_test))
    metrics["label_counts_train"] = train_df["bloom"].value_counts().to_dict()
    metrics["bloom_source_mix_all"] = df["bloom_source"].value_counts().to_dict()
    metrics["test_human_only"] = bool(args.test_human_only)
    log.info("TEST accuracy %.3f | macro-F1 %.3f", metrics["accuracy"], metrics["macro_f1"])

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    Path(args.reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.reports_dir) / "bloom_metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(metrics["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=30)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center")
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Bloom classifier - test confusion matrix")
        fig.tight_layout(); fig.savefig(Path(args.reports_dir) / "bloom_confusion_matrix.png", dpi=150)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not draw confusion matrix: %s", e)
    log.info("Saved model to %s and metrics to %s", args.output_dir, args.reports_dir)


if __name__ == "__main__":
    main()
