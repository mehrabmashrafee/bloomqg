"""Candidate answer spans and key concepts.

Backends (best available is used, and the choice is reported):
  * spaCy (en_core_web_sm) - entities + noun chunks
  * rule-based             - definition patterns, numbers/dates, capitalised terms, frequent terms
KeyBERT re-ranking is optional and only used if installed.

Every Candidate points back to the sentence it came from, so the evidence
sentence for a generated question is known by construction.
"""
from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass

from src.processing.text_utils import Sentence

STOPWORDS = set("""a an the and or but if then than that this these those of in on at to for from by with as is are was were be been being
it its they them their he she his her we our you your i not no nor so such can could may might will would shall should do does did
has have had which who whom whose what when where why how also more most other some any each both either neither into over under
between within without about above below up down out off again further once here there all very just only own same too s t""".split())

_NUM = re.compile(r"\b\d{1,4}(?:[.,]\d+)*(?:\s?(?:%|percent|years?|km|m|kg|g|cm|mm|°C|°F|million|billion|thousand))?\b")
_PROPER = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]+(?:\s+(?:of|the|de|and)?\s*[A-Z][a-z]+)+)\b")
_DEFINITION = re.compile(
    r"^(?P<term>[A-Z]?[\w\-]+(?:\s+[\w\-]+){0,3}?)\s+(?:is|are|refers to|is defined as|are defined as|means|is called|are called)\s+(?P<rest>.+)$"
)

_spacy_nlp = None
_spacy_tried = False


def _get_spacy():
    global _spacy_nlp, _spacy_tried
    if _spacy_tried:
        return _spacy_nlp
    _spacy_tried = True
    try:
        import spacy
        _spacy_nlp = spacy.load("en_core_web_sm")
    except Exception:
        _spacy_nlp = None
    return _spacy_nlp


def backend_name() -> str:
    return "spaCy en_core_web_sm" if _get_spacy() is not None else "rule-based extractor"


@dataclass
class Candidate:
    text: str
    sentence_index: int
    start: int            # char offset inside the sentence
    kind: str             # term | number | proper | entity | noun_phrase
    score: float = 0.0

    def key(self) -> str:
        return self.text.lower().strip()


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z][A-Za-z\-]+", text.lower()) if w not in STOPWORDS and len(w) > 2]


def _term_freq(sentences: list[Sentence]) -> Counter:
    c: Counter = Counter()
    for s in sentences:
        c.update(set(_tokens(s.text)))
    return c


def _clean_span(text: str) -> str:
    text = text.strip(" ,;:.()[]\"'")
    text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.I)
    return text


def _valid_span(text: str) -> bool:
    words = text.split()
    if not (1 <= len(words) <= 5) or len(text) < 3:
        return False
    if all(w.lower() in STOPWORDS for w in words):
        return False
    return bool(re.search(r"[A-Za-z0-9]", text))


def _rule_candidates(s: Sentence) -> list[Candidate]:
    out: list[Candidate] = []
    text = s.text
    m = _DEFINITION.match(text)
    if m:
        term = _clean_span(m.group("term"))
        if _valid_span(term):
            out.append(Candidate(term, s.index, text.find(m.group("term")), "term", 2.0))
    for m in _PROPER.finditer(text):
        span = _clean_span(m.group(1))
        if _valid_span(span):
            out.append(Candidate(span, s.index, m.start(1), "proper", 1.5))
    # salient single keyword: the longest content word that is not already covered (>=6 chars)
    covered = " ".join(c.text.lower() for c in out)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{5,}", text) if w.lower() not in STOPWORDS and w.lower() not in covered]
    if words:
        w = max(words, key=len)
        out.append(Candidate(w, s.index, text.find(w), "keyword", 0.8))
    for m in _NUM.finditer(text):
        span = m.group(0).strip()
        if len(span) >= 2 and not re.fullmatch(r"\d", span):
            out.append(Candidate(span, s.index, m.start(), "number", 1.0))
    return out


def _spacy_candidates(sentences: list[Sentence]) -> list[Candidate]:
    nlp = _get_spacy()
    out: list[Candidate] = []
    for s in sentences:
        doc = nlp(s.text)
        for ent in doc.ents:
            span = _clean_span(ent.text)
            if _valid_span(span):
                out.append(Candidate(span, s.index, ent.start_char, "entity", 1.5))
        for nc in doc.noun_chunks:
            span = _clean_span(nc.text)
            if _valid_span(span) and nc.root.pos_ in ("NOUN", "PROPN"):
                out.append(Candidate(span, s.index, nc.start_char, "noun_phrase", 1.0))
    return out


def extract_candidates(sentences: list[Sentence], top_k: int = 15, min_sentence_words: int = 6) -> list[Candidate]:
    """Return up to ``top_k`` distinct candidate answers, best first.

    Score = kind weight + document-level frequency of the span's content words.
    Rule-based patterns are always run; spaCy candidates are added when available.
    """
    usable = [s for s in sentences if len(s.text.split()) >= min_sentence_words]
    tf = _term_freq(sentences)
    cands: list[Candidate] = []
    for s in usable:
        cands.extend(_rule_candidates(s))
    if _get_spacy() is not None:
        cands.extend(_spacy_candidates(usable))

    best: dict[str, Candidate] = {}
    for c in cands:
        toks = _tokens(c.text)
        freq = sum(tf.get(t, 0) for t in toks) / max(len(toks), 1)
        # prefer informative but not over-generic spans
        c.score = c.score + min(freq, 5) * 0.2 + (0.3 if c.kind in ("term", "entity", "proper") else 0)
        k = c.key()
        if k not in best or c.score > best[k].score:
            best[k] = c

    ranked = sorted(best.values(), key=lambda c: -c.score)
    # one candidate per sentence first (diversity), then fill with the rest
    seen_sent, first, rest = set(), [], []
    for c in ranked:
        (rest if c.sentence_index in seen_sent else first).append(c)
        seen_sent.add(c.sentence_index)
    return (first + rest)[:top_k]


def extract_key_concepts(text: str, top_k: int = 5) -> list[str]:
    """Key concepts of a (short) text, used as the rubric for subjective answers.

    Uses KeyBERT if available; otherwise ranks candidate spans/content words.
    """
    try:
        from keybert import KeyBERT  # optional
        kw = KeyBERT().extract_keywords(text, keyphrase_ngram_range=(1, 2), stop_words="english", top_n=top_k)
        got = [k for k, _ in kw]
        if got:
            return got
    except Exception:
        pass
    from src.processing.text_utils import split_sentences
    sents = split_sentences(text)
    cands = extract_candidates(sents, top_k=top_k, min_sentence_words=1)
    concepts = [c.text for c in cands]
    if len(concepts) < top_k:
        # fallback fill: longer content words are a cheap proxy for specificity (no POS tagger available)
        counts = Counter(_tokens(text))
        ranked = sorted((w for w in counts if len(w) >= 6 and not w.endswith(("ed", "ing", "ly"))),
                        key=lambda w: (-len(w), -counts[w]))
        for w in ranked:
            if not any(w in c.lower() or c.lower() in w for c in concepts):
                concepts.append(w)
            if len(concepts) >= top_k:
                break
    return concepts[:top_k]


def evidence_for(candidate: Candidate, sentences: list[Sentence]) -> str:
    """The supporting sentence for a candidate (kept verbatim from the source)."""
    return sentences[candidate.sentence_index].text
