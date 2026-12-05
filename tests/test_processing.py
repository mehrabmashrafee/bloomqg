from src.processing.text_utils import clean_text, split_sentences, chunk_sentences
from src.processing.concepts import extract_candidates, extract_key_concepts, evidence_for

TEXT = (
    "Photosynthesis is the process by which green plants convert light energy into chemical energy. "
    "It takes place mainly in the chloroplasts of leaf cells. "
    "Chlorophyll absorbs red and blue light, which drives the reaction. "
    "The process produces glucose and releases oxygen as a by-product. "
    "Dr. Smith measured the oxygen output in 1998 and found it rose by 12 percent."
)


def test_clean_text_rejoins_hyphenation_and_drops_page_numbers():
    raw = "Photo-\nsynthesis is key.\n12\n\nNext paragraph here."
    out = clean_text(raw)
    assert "Photosynthesis" in out and "\n12\n" not in out and "Next paragraph" in out


def test_sentence_split_preserves_offsets_and_abbreviations():
    sents = split_sentences(TEXT)
    assert len(sents) == 5                       # "Dr. Smith" must not split
    for s in sents:
        assert TEXT[s.start:s.end] == s.text      # exact traceability to the source


def test_chunking_respects_limit_and_overlaps():
    sents = split_sentences(TEXT)
    chunks = chunk_sentences(sents, max_words=25, overlap=1)
    assert len(chunks) >= 2
    assert chunks[0].sentences[-1].text == chunks[1].sentences[0].text   # overlap kept


def test_candidates_link_to_their_evidence_sentence():
    sents = split_sentences(TEXT)
    cands = extract_candidates(sents, top_k=10)
    assert cands, "expected at least one candidate"
    for c in cands:
        ev = evidence_for(c, sents)
        assert c.text.lower().split()[0] in ev.lower()    # the answer text occurs in its evidence


def test_definition_pattern_yields_term_candidate():
    sents = split_sentences(TEXT)
    cands = extract_candidates(sents, top_k=10)
    assert any(c.text.lower() == "photosynthesis" for c in cands)


def test_key_concepts_nonempty():
    kc = extract_key_concepts("Hydrogen bonds hold water molecules together and cause high surface tension.", top_k=3)
    assert 1 <= len(kc) <= 3
