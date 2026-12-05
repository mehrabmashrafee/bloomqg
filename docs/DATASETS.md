# Dataset analysis (verify every row of this table after downloading)

The build sandbox could not reach the Hugging Face hub, so field layouts below come from the public dataset
cards as remembered by the author and are **unverified here**. `python -m src.data.inspect_datasets` prints the
real fields; the loaders in `src/data/loaders.py` fail loudly on a mismatch.

| Dataset | Hub id used | Expected fields | Used for | Suitability / caveats | Licence (confirm on the card) |
|---|---|---|---|---|---|
| SQuAD 1.1 | `rajpurkar/squad` | id, title, context, question, answers{text[], answer_start[]} | subjective QG | span answers, mostly factual -> effectively Remember/Understand; no Bloom labels | CC BY-SA 4.0 |
| SciQ | `allenai/sciq` | question, correct_answer, distractor1-3, support | MCQ QG + distractor model | science only; rows with empty `support` are dropped (no passage to ground/evidence); no Bloom labels | CC BY-NC 3.0 (non-commercial) |
| RACE | `ehovy/race` (config `all`) | article, question, options[4], answer (A-D), example_id | distractor model; QG only when the answer occurs verbatim | many questions are inference-style, not span-answerable -> filtered for QG by default (`--keep_unanswerable` to disable) | research-use terms; no redistribution/commercial use |
| EduQG | local file | **not assumed** | MCQ + distractors, optional Bloom | read with explicit field mapping (`--eduqg_map`); do not assume Bloom labels exist - verify on its documentation | check the copy you obtain |
| Bloom-annotated questions | none assumed | question, bloom | classifier | public sets are small and skewed; plan to hand-label (see `annotation_guide.md`) | depends on source |
| Short-answer grading (SemEval-2013 T7, Mohler, ASAP-SAS) | external | student answer, reference, human score | *validating the subjective scorer* | not in the original list but necessary: without human scores the scorer cannot be validated | check each |

## Unified record (JSONL)
`id, source, context, question, answer, evidence, qtype, options, correct_idx, distractors, bloom, bloom_source, group, split`
- `group` = hash of the passage; splitting is by group, then asserted leak-free (`assert_no_group_leakage`).
- `bloom_source`: `human` | `weak` | `none`. Weak labels come from keyword cues and are only assigned when a cue matched.
- Filters (counted in `dataset_stats.json`): invalid fields, question length 3-60 words, answer > 15 words, context > 1500 words, duplicate options, duplicate questions per passage.
