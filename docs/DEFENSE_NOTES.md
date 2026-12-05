# Defense preparation notes

## 60-second pitch
"We built an end-to-end assessment system, not just a question generator: it extracts evidence-linked answer spans from a PDF/text,
generates MCQ or subjective questions with a fine-tuned FLAN-T5, validates them (answerability, Bloom check, distractor NLI/semantic/ambiguity checks),
and evaluates student answers with a concept-coverage rubric plus NLI consistency checks - with feedback and the supporting sentence."

## Likely questions and honest answers
1. **Why not call an LLM API?** Requirement and learning goal: the core generator is fine-tuned by us; pretrained models only support validation/scoring.
2. **Does the Bloom conditioning actually work?** It is a hypothesis we test: compare fine-tuned vs zero-shot on classifier-predicted match rate *and* on a human-labelled sample; report confidence; never claim a guarantee. Training labels are weak (keyword) except a hand-labelled set.
3. **Isn't verifying Bloom with a classifier circular?** Yes if the classifier labels the training data and checks the output. Mitigation: human-labelled held-out test set, report as proxy; the app flags the circular case explicitly.
4. **Where did the Bloom data come from?** Public sets are small/skewed; we hand-labelled with a written guide and measured inter-annotator kappa. (State your real n and kappa.)
5. **Why is Apply weak?** No public Apply-labelled data; treated as preliminary; baseline = scenario templates; discuss as future work.
6. **Why fp32 for FLAN-T5?** fp16 can produce NaNs; T4/P100 lack bf16. We use gradient accumulation instead.
7. **Why split by passage?** Questions from one passage share facts; random splits leak and inflate scores.
8. **Why NLI on the evidence sentence only?** DeBERTa NLI degrades with long premises; "not entailed" is a filter, not proof of wrongness - so it is one of several checks.
9. **How do you grade subjective answers?** Marks = concept coverage - penalty for NLI-detected incorrect claims; similarity is only an off-topic gate. Validated against human marks (Pearson/Spearman/MAE) vs a similarity-only baseline; say honestly where it fails (paraphrase, partial negation).
10. **What does answerability measure?** A pretrained QA model must recover the target answer from the question+context (token-F1); it filters hallucinated questions and doubles as an automatic metric (biased towards extractive questions).
11. **What is NOT done / limitations?** See README sections 1 and 6. Be upfront: rule-based fallbacks are low quality; scanned PDFs unsupported; scorer validity depends on your human-scored data.
12. **What would you do with more time?** Analyze/Evaluate levels, bigger human-labelled data, learned scorer, FastAPI backend, Bangla support.

## Live demo checklist
- Start the app *before* the session; keep `data/samples/sample_passage.pdf` ready; show the sidebar status (fine-tuned vs baseline) first.
- Demo: Remember-MCQ -> evidence expander -> a deliberately wrong answer; Understand-subjective with a full, partial and off-topic answer.
- Have `reports/*.json` and the confusion matrix open as backup if the live model is slow.
