"""Text cleaning, sentence splitting and chunking.

Sentence splitting uses spaCy's rule-based sentencizer when available and a
regex fallback otherwise. Every sentence keeps its character offsets into the
cleaned text so that evidence can always be traced back to the source.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

_ABBREV = {"e.g", "i.e", "etc", "fig", "eq", "dr", "mr", "mrs", "ms", "prof", "vs", "no", "al", "approx", "st"}
_nlp = None
_nlp_tried = False


def _get_sentencizer():
    global _nlp, _nlp_tried
    if _nlp_tried:
        return _nlp
    _nlp_tried = True
    try:
        import spacy
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        _nlp = nlp
    except Exception:
        _nlp = None
    return _nlp


def clean_text(text: str) -> str:
    """Normalise whitespace, fix hyphenated line breaks, drop page-number-only lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)                 # re-join hyphenated words
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not re.fullmatch(r"(page\s*)?\d{1,4}", ln, flags=re.I)]
    # single newlines inside a paragraph -> space; blank lines stay as paragraph breaks
    out, buf = [], []
    for ln in lines:
        if ln:
            buf.append(ln)
        elif buf:
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    text = "\n\n".join(out)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


@dataclass
class Sentence:
    text: str
    start: int
    end: int
    index: int


def _regex_split(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r"[.!?]+[\"')\]]*\s+(?=[A-Z0-9\"'(\[])|\n\n", text):
        prev = text[start:m.start()].split()
        last = prev[-1].lower().rstrip(".") if prev else ""
        if last in _ABBREV or (len(last) == 1 and last.isalpha()):
            continue
        spans.append((start, m.end()))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def split_sentences(text: str) -> list[Sentence]:
    nlp = _get_sentencizer()
    if nlp is not None:
        doc = nlp(text)
        raw = [(s.start_char, s.end_char) for s in doc.sents]
    else:
        raw = _regex_split(text)
    sents = []
    for s, e in raw:
        seg = text[s:e]
        stripped = seg.strip()
        if not stripped:
            continue
        s2 = s + (len(seg) - len(seg.lstrip()))
        sents.append(Sentence(text=stripped, start=s2, end=s2 + len(stripped), index=len(sents)))
    return sents


@dataclass
class Chunk:
    text: str
    sentences: list[Sentence]
    index: int


def chunk_sentences(sentences: list[Sentence], max_words: int = 180, overlap: int = 1) -> list[Chunk]:
    """Group consecutive sentences into chunks of at most ``max_words`` words.

    ``overlap`` sentences are repeated between chunks so that a fact near a
    boundary is never cut away from its neighbours.
    """
    chunks: list[Chunk] = []
    cur: list[Sentence] = []
    words = 0
    for s in sentences:
        w = len(s.text.split())
        if cur and words + w > max_words:
            chunks.append(Chunk(" ".join(x.text for x in cur), cur, len(chunks)))
            cur = cur[-overlap:] if overlap else []
            words = sum(len(x.text.split()) for x in cur)
        cur.append(s)
        words += w
    if cur:
        chunks.append(Chunk(" ".join(x.text for x in cur), cur, len(chunks)))
    return chunks
