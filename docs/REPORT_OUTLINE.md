# Project report outline (fill the numbers from YOUR runs only)

1. **Introduction** - motivation; problem; objectives; contributions (assessment system, not just QG).
2. **Related work** - neural QG (SQuAD-style, T5), distractor generation, Bloom-based QG/classification, NLI/QA-based validation, short-answer grading.
3. **Datasets** - SQuAD, SciQ, RACE, EduQG (+ Bloom data); fields, licences, filtering, passage-level split, statistics (from `dataset_stats.json`); the Bloom-label scarcity problem and the weak/human label design.
4. **System design** - architecture figure; modules M1-M5; data flow; design choices (hybrid fine-tuned + pretrained support; rule-based fallbacks).
5. **Methods** - (a) QG input format & fine-tuning (fp32, grad accumulation, early stopping); (b) distractor over-generation + multi-check filter; (c) Bloom classifier + quality gate (retries, confidence); (d) answerability round trip; (e) rubric scorer (concept coverage + NLI penalty; similarity as gate); (f) feedback.
6. **Experimental setup** - hardware, hyper-parameters, seeds, baselines (zero-shot FLAN-T5, keyword Bloom heuristic, similarity-only scoring), metrics.
7. **Results** (each table = a file in `reports/`)
   - Bloom classifier: accuracy, macro-P/R/F1, confusion matrix, kappa between annotators.
   - QG: ROUGE/BLEU/BERTScore (+ distinct-2), baseline vs fine-tuned; answerability rate.
   - Distractors: duplicate rate, flagged-ambiguity rate, human validity/relevance.
   - Scorer: Pearson/Spearman/MAE/RMSE vs human; ablation (coverage-only, similarity-only).
   - Human evaluation of questions (relevance/correctness/grammar) with kappa.
8. **Error analysis & discussion** - failure cases per module; Apply-level honesty; circularity of Bloom verification; effect of the quality gate.
9. **Limitations & ethics** - data licences, proxy nature of Bloom labels, grading fairness (human review recommended), no OCR.
10. **Conclusion & future work** - Analyze/Evaluate levels, larger human-labelled Bloom data, FastAPI service, learned scorer, multilingual (e.g. Bangla) support.
Appendix: hyper-parameters, prompts, annotation guide, example outputs, test summary.
