"""END-TO-END *CODE-PATH* SMOKE TEST of the three training scripts, fully offline.

Builds tiny randomly-initialised models + a tiny tokenizer + SYNTHETIC data, then runs
train_classifier / train_seq2seq (qg, dg) for a few steps and reloads the outputs.
The resulting metrics are MEANINGLESS by design - this only proves the scripts run
(tokenisation, Trainer, saving, generation, metrics, loading). Real numbers need Colab/Kaggle.

  python scripts/smoke_test_training.py
"""
from __future__ import annotations
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SMOKE = ROOT / "data" / "interim" / "smoke"

THINGS = ["mitochondria", "chloroplast", "nucleus", "ribosome", "enzyme", "membrane", "vacuole", "lysosome"]
ROLES = ["produces energy", "captures light", "stores genetic material", "builds proteins", "speeds reactions",
         "controls transport", "stores water", "digests waste"]


def make_tokenizers():
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
    from transformers import PreTrainedTokenizerFast
    corpus = [f"{t} {r} question answer context bloom type remember understand apply generate distractors what is the of ?"
              for t in THINGS for r in ROLES] * 3 + ["|||", "|", ":"]

    def build(specials, post):
        tk = Tokenizer(models.BPE(unk_token=specials[2]))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
        tk.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=500, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tk.train_from_iterator(corpus, tr)
        tk.post_processor = post(tk)
        return tk

    t5 = build(["<pad>", "</s>", "<unk>"], lambda tk: processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", tk.token_to_id("</s>"))]))
    bert = build(["[PAD]", "[CLS]", "[UNK]", "[SEP]", "[MASK]"], lambda tk: processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", tk.token_to_id("[CLS]")), ("[SEP]", tk.token_to_id("[SEP]"))]))
    t5_tok = PreTrainedTokenizerFast(tokenizer_object=t5, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    bert_tok = PreTrainedTokenizerFast(tokenizer_object=bert, pad_token="[PAD]", cls_token="[CLS]", unk_token="[UNK]",
                                       sep_token="[SEP]", mask_token="[MASK]")
    return t5_tok, bert_tok


def make_tiny_models(out: Path):
    from transformers import T5Config, T5ForConditionalGeneration, DistilBertConfig, DistilBertModel
    t5_tok, bert_tok = make_tokenizers()
    t5_dir, bert_dir = out / "tiny_t5", out / "tiny_distilbert"
    cfg = T5Config(vocab_size=len(t5_tok), d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4,
                   pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
    T5ForConditionalGeneration(cfg).save_pretrained(t5_dir); t5_tok.save_pretrained(t5_dir)
    bc = DistilBertConfig(vocab_size=len(bert_tok), dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                          pad_token_id=bert_tok.pad_token_id)
    DistilBertModel(bc).save_pretrained(bert_dir); bert_tok.save_pretrained(bert_dir)
    return t5_dir, bert_dir


def make_synthetic_data(out: Path):
    from src.data import loaders
    from src.data.unify import build, write_outputs
    rnd = random.Random(0)
    rows_squad, rows_sciq = [], []
    for i in range(160):
        t, r = THINGS[i % len(THINGS)], ROLES[(i * 3) % len(ROLES)]
        ctx = f"The {t} {r}. Sample {i} is a synthetic passage about cells. It exists only for smoke testing the pipeline."
        rows_squad.append({"id": f"s{i}", "title": f"T{i}", "context": ctx, "question": f"What {r} in sample {i}?",
                           "answers": {"text": [t], "answer_start": [ctx.find(t)]}})
        others = rnd.sample([x for x in THINGS if x != t], 3)
        rows_sciq.append({"question": f"Which organelle {r} in sample {i}?", "correct_answer": t, "distractor1": others[0],
                          "distractor2": others[1], "distractor3": others[2], "support": ctx + " Extra support sentence."})
    recs = list(loaders.from_squad(rows_squad)) + list(loaders.from_sciq(rows_sciq))
    splits, stats = build(recs)
    write_outputs(splits, stats, str(out / "processed"))
    # bloom CSV: templated questions with clear cue words per level
    import csv
    lv = {"remember": "Define {t}.", "understand": "Explain why {t} is important.", "apply": "Suppose {t} is damaged; what would happen?"}
    with open(out / "bloom.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["question", "bloom", "bloom_source"])
        for t in THINGS * 6:
            for lvl, tpl in lv.items():
                w.writerow([tpl.format(t=t) + f" ({rnd.randint(0, 999)})", lvl, "human"])
    return stats


def run(cmd):
    print("\n$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = (res.stdout + res.stderr)[-1800:]
    if res.returncode != 0:
        print(tail)
        raise SystemExit(f"FAILED: {' '.join(cmd)}")
    print(tail[-600:])


def main():
    SMOKE.mkdir(parents=True, exist_ok=True)
    t5_dir, bert_dir = make_tiny_models(SMOKE)
    stats = make_synthetic_data(SMOKE)
    print("synthetic data:", stats["per_split"])
    py = sys.executable
    out = SMOKE / "out"
    run([py, "-m", "src.bloom.train_classifier", "--data", str(SMOKE / "bloom.csv"), "--model_name", str(bert_dir),
         "--output_dir", str(out / "bloom"), "--reports_dir", str(out / "reports"), "--epochs", "2", "--batch_size", "8"])
    for task in ("qg", "dg"):
        run([py, "-m", "src.generation.train_seq2seq", "--task", task, "--data_dir", str(SMOKE / "processed"),
             "--model_name", str(t5_dir), "--output_dir", str(out / task), "--reports_dir", str(out / "reports"),
             "--epochs", "1", "--batch_size", "8", "--grad_accum", "1", "--max_eval", "16", "--num_beams", "2"])
    # reload checks
    from src.bloom.predict import BloomPredictor
    bp = BloomPredictor(checkpoint=str(out / "bloom"))
    print("\nBloomPredictor status:", bp.status.label(), "|", bp.predict("Define the nucleus.")[:2])
    assert bp.status.kind == "fine-tuned"
    for f in ["bloom_metrics.json", "qg_test_metrics.json", "dg_test_metrics.json"]:
        assert (out / "reports" / f).exists(), f
    print("\nSMOKE TEST PASSED (code paths only; metrics are meaningless).")


if __name__ == "__main__":
    main()
