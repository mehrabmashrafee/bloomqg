"""Fine-tune FLAN-T5 for question generation (task=qg) or distractor generation (task=dg).

Colab/Kaggle examples:
  # 1) debug the whole pipeline quickly
  python -m src.generation.train_seq2seq --task qg --model_name google/flan-t5-small --max_train 2000 --epochs 1
  # 2) real run
  python -m src.generation.train_seq2seq --task qg --model_name google/flan-t5-base --epochs 3 \
         --batch_size 4 --grad_accum 8 --output_dir models/qg_flan_t5
  python -m src.generation.train_seq2seq --task dg --model_name google/flan-t5-base --epochs 3 \
         --batch_size 4 --grad_accum 8 --output_dir models/dg_flan_t5

PRECISION WARNING: T5/FLAN-T5 can produce NaN under fp16. Default is fp32 (safe on T4/P100).
Use --bf16 only on GPUs that support it (A100/L4/H100). Use --grad_accum and
--gradient_checkpointing to fit memory.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from src.generation import prompts
from src.evaluation.metrics_qg import all_qg_metrics
from src.utils.seed import set_seed
from src.utils.hf_compat import make_training_args
from src.utils.logging_utils import get_logger

log = get_logger("train.seq2seq")


def read_split(data_dir: str, split: str) -> list[dict]:
    p = Path(data_dir) / f"{split}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found. Run `python -m src.data.unify` first.")
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_pairs(rows: list[dict], task: str, require_answer_in_context: bool = True) -> list[dict]:
    pairs = []
    for r in rows:
        if task == "qg":
            if require_answer_in_context and r["answer"].lower() not in r["context"].lower():
                continue   # e.g. most RACE answers: not answerable as a span -> poor supervision for span-QG
            src = prompts.qg_input(r["context"], r["answer"], r.get("bloom"), r["qtype"], r.get("evidence", ""))
            tgt = r["question"]
        else:
            if r["qtype"] != "mcq" or len(r.get("distractors", [])) < 3:
                continue
            src = prompts.dg_input(r["context"], r["question"], r["answer"], r.get("evidence", ""))
            tgt = prompts.dg_target(r["distractors"][:3])
        pairs.append({"source": src, "target": tgt, "ref_question": r["question"], "src_name": r["source"]})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["qg", "dg"], required=True)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_name", default="google/flan-t5-base")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--reports_dir", default="reports")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_input_len", type=int, default=512)
    ap.add_argument("--max_target_len", type=int, default=64)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_eval", type=int, default=2000, help="cap validation/test rows for speed")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--keep_unanswerable", action="store_true", help="do not filter QG rows whose answer is not verbatim in context")
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.output_dir = args.output_dir or f"models/{args.task}_flan_t5"
    args.max_target_len = 96 if args.task == "dg" and args.max_target_len == 64 else args.max_target_len

    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              DataCollatorForSeq2Seq, EarlyStoppingCallback)

    set_seed(args.seed)
    splits = {s: build_pairs(read_split(args.data_dir, s), args.task, not args.keep_unanswerable) for s in ("train", "val", "test")}
    if args.max_train:
        splits["train"] = splits["train"][:args.max_train]
    splits["val"], splits["test"] = splits["val"][:args.max_eval], splits["test"][:args.max_eval]
    log.info("Pairs -> train %d | val %d | test %d", *(len(splits[s]) for s in ("train", "val", "test")))
    if not splits["train"] or not splits["val"]:
        raise SystemExit("Empty train/val after filtering - check the unified data.")
    log.info("Example input : %s", splits["train"][0]["source"][:300])
    log.info("Example target: %s", splits["train"][0]["target"])

    tok = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    def tokenize(batch):
        enc = tok(batch["source"], max_length=args.max_input_len, truncation=True)
        enc["labels"] = tok(text_target=batch["target"], max_length=args.max_target_len, truncation=True)["input_ids"]
        return enc

    ds = {s: Dataset.from_list(splits[s]).map(tokenize, batched=True, remove_columns=list(splits[s][0].keys()))
          for s in ("train", "val")}

    targs = make_training_args(Seq2SeqTrainingArguments,
        output_dir=args.output_dir + "_ckpt", num_train_epochs=args.epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.grad_accum, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False, save_total_limit=2,
        bf16=args.bf16 and torch.cuda.is_available(), fp16=False,        # fp16 deliberately never enabled for T5
        warmup_ratio=0.05, weight_decay=0.01, logging_steps=25, report_to="none", seed=args.seed,
        predict_with_generate=False, label_smoothing_factor=0.0,
    )
    trainer = Seq2SeqTrainer(model=model, args=targs, train_dataset=ds["train"], eval_dataset=ds["val"],
                             data_collator=DataCollatorForSeq2Seq(tok, model=model),
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.train()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    (Path(args.output_dir) / "training_info.json").write_text(json.dumps({
        "task": args.task, "base_model": args.model_name, "epochs": args.epochs,
        "n_train": len(splits["train"]), "log_history": trainer.state.log_history}, indent=2, default=str))

    # ---- test-set generation + metrics (the numbers you report) ----
    model.eval()
    model.config.use_cache = True
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(splits["test"]), 16):
        batch = [x["source"] for x in splits["test"][i:i + 16]]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input_len).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_target_len, num_beams=args.num_beams)
        preds += tok.batch_decode(out, skip_special_tokens=True)
    refs = [x["target"] for x in splits["test"]]
    metrics = all_qg_metrics(preds, refs, with_bertscore=args.bertscore)
    metrics.update({"task": args.task, "n_test": len(refs), "model": args.model_name, "num_beams": args.num_beams})
    Path(args.reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.reports_dir) / f"{args.task}_test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (Path(args.reports_dir) / f"{args.task}_test_predictions.jsonl").write_text(
        "\n".join(json.dumps({"input": x["source"], "ref": r, "pred": p}, ensure_ascii=False)
                  for x, r, p in zip(splits["test"], refs, preds)))
    log.info("TEST metrics: %s", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
