"""Text-generation metrics that work offline (no Hub download): ROUGE-L, BLEU; BERTScore optional."""
from __future__ import annotations


def rouge_scores(preds: list[str], refs: list[str]) -> dict[str, float]:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for p, r in zip(preds, refs):
        s = sc.score(r, p)
        for k in agg:
            agg[k] += s[k].fmeasure
    n = max(len(preds), 1)
    return {k: 100 * v / n for k, v in agg.items()}


def bleu_score(preds: list[str], refs: list[str]) -> float:
    import sacrebleu
    return float(sacrebleu.corpus_bleu(preds, [refs]).score)


def bertscore_f1(preds: list[str], refs: list[str], model_type: str = "distilbert-base-uncased") -> float:
    """Optional (downloads a model). Returns mean F1 x100."""
    from bert_score import score
    _, _, f1 = score(preds, refs, model_type=model_type, lang="en", verbose=False)
    return float(f1.mean() * 100)


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Diversity: unique n-grams / total n-grams (useful to detect repetitive generations)."""
    grams, total = set(), 0
    for t in texts:
        toks = t.lower().split()
        for i in range(len(toks) - n + 1):
            grams.add(tuple(toks[i:i + n]))
            total += 1
    return len(grams) / total if total else 0.0


def all_qg_metrics(preds: list[str], refs: list[str], with_bertscore: bool = False) -> dict[str, float]:
    out = {**rouge_scores(preds, refs), "bleu": bleu_score(preds, refs), "distinct2": distinct_n(preds, 2),
           "avg_len_words": sum(len(p.split()) for p in preds) / max(len(preds), 1)}
    if with_bertscore:
        out["bertscore_f1"] = bertscore_f1(preds, refs)
    return out
