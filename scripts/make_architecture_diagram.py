"""Draw the architecture diagram to docs/architecture.png (matplotlib; no external tools)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

COL = {"ft": "#c8e6c9", "pre": "#bbdefb", "rule": "#ffe0b2", "io": "#eeeeee"}
fig, ax = plt.subplots(figsize=(15, 8.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")


def box(x, y, w, h, text, kind="rule"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3", fc=COL[kind], ec="#555", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#333", lw=1.3))


ax.text(50, 58, "Bloom-Guided Question Generation & Answer Evaluation - Architecture", ha="center", fontsize=13, weight="bold")
box(1, 44, 14, 8, "PDF / pasted text\n(Streamlit upload)", "io")
box(19, 44, 17, 8, "M1  Processing\nPyMuPDF/pdfplumber, clean,\nsentences (offsets kept)", "rule")
box(40, 44, 17, 8, "Candidate answers\nspaCy / rules (+KeyBERT)\n-> evidence sentence", "pre")
box(61, 44, 18, 8, "M2  Question generator\nFLAN-T5 FINE-TUNED\n(fallback: templates)", "ft")
box(83, 44, 16, 8, "M4  Bloom classifier\nDistilBERT FINE-TUNED\n(fallback: keyword rules)", "ft")
box(61, 30, 18, 8, "Quality gate\nanswerability (QA, pretrained)\n+ Bloom match, max 3 retries", "pre")
box(83, 30, 16, 8, "Reject / flag\n(report reasons +\nclassifier confidence)", "io")
box(40, 30, 17, 8, "M3  Distractor model\nFLAN-T5 FINE-TUNED\n(fallback: concept pool)", "ft")
box(19, 30, 17, 8, "Distractor validation\nSBERT + DeBERTa NLI\n+ ambiguity / duplicates", "pre")
box(1, 30, 14, 8, "Quiz items\nMCQ / subjective\n+ evidence + explanation", "io")
box(1, 14, 14, 8, "Streamlit quiz UI\nstudent answers", "io")
box(19, 14, 17, 8, "M5a  MCQ evaluation\nindex match + explanation\n+ evidence sentence", "rule")
box(40, 14, 28, 8, "M5b  Subjective evaluation (rubric)\nkey-concept coverage (SBERT + lexical)\nNLI contradiction penalty - similarity never adds marks", "pre")
box(72, 14, 14, 8, "Feedback\nscore, covered/missing\nconcepts, evidence", "rule")
for a in [(15, 48, 19, 48), (36, 48, 40, 48), (57, 48, 61, 48), (79, 48, 83, 48), (88, 44, 72, 38), (79, 34, 83, 34),
          (61, 34, 57, 34), (40, 34, 36, 34), (19, 34, 15, 34), (8, 30, 8, 22), (15, 18, 19, 18), (36, 18, 40, 18), (68, 18, 72, 18)]:
    arrow(*a)
for i, (k, t) in enumerate([("ft", "fine-tuned by us (Colab/Kaggle)"), ("pre", "pretrained, not fine-tuned"),
                            ("rule", "rule-based / deterministic"), ("io", "data / UI")]):
    ax.add_patch(FancyBboxPatch((8 + i * 22, 3), 3, 2.4, boxstyle="round,pad=0.2", fc=COL[k], ec="#555"))
    ax.text(12 + i * 22, 4.2, t, va="center", fontsize=8.5)
ax.text(50, 8.5, "Green modules need GPU training before they are 'fine-tuned'; until then the pipeline runs on the labelled fallbacks.",
        ha="center", fontsize=8.5, style="italic")
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/architecture.png", dpi=140, bbox_inches="tight")
print("saved docs/architecture.png")
