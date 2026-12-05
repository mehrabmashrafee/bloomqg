# Bloom annotation guide (3 levels)

Label the *cognitive demand of the question given the passage*, not the question's surface wording.

| Level | The student must... | Typical signals | Example |
|---|---|---|---|
| remember | recall a fact stated in the text | define, name, list, who/when/where, fill-in-the-blank | "What organelle produces most of the cell's ATP?" |
| understand | explain/paraphrase/interpret ideas in the text | explain, describe, why, how, compare, summarise | "Explain why water has a high surface tension." |
| apply | use the idea in a NEW situation not described in the text | suppose, what would happen if, calculate, predict, given a scenario | "A lake warms slowly in spring. Using what you know about water, why?" |

Rules: (1) if two levels fit, choose the **higher** only if answering truly requires it; (2) a question that merely rewords a stated fact is *remember* even if it says "explain"; (3) ignore the `weak_label_hint` column to avoid anchoring; (4) mark unsure items in a `notes` column and discuss them.
Process: write these rules down, label 50 together to calibrate, then label independently; a second annotator labels >=20 % and you report Cohen's kappa (`src/evaluation/agreement.py`).
