"""Pruebas unitarias para la segmentación inteligente de textos en español."""

from backend.text_chunker import (
    PAUSE_CLAUSE_MS,
    PAUSE_PARAGRAPH_MS,
    PAUSE_SENTENCE_MS,
    chunk_text,
)


def test_preserves_spanish_abbreviations_and_decimals():
    text = (
        "El Dr. García y la Sra. López llegaron a las 3.14 horas, etc. "
        "¿Cómo estuvo la reunión? ¡Estuvo excelente!"
    )
    chunks = chunk_text(text, max_chars=95)
    assert len(chunks) >= 2
    assert "Dr. García" in chunks[0].text
    assert "3.14" in chunks[0].text
    assert chunks[-1].pause_after_ms == 0


def test_paragraph_pause_is_longer_than_sentence_pause():
    text = (
        "Primera oración del primer párrafo. Segunda oración algo más extensa para evitar fusión completa.\n\n"
        "Segundo párrafo independiente con tono renovado."
    )
    chunks = chunk_text(text, max_chars=75)
    assert len(chunks) >= 3
    p0_chunks = [c for c in chunks if c.paragraph_index == 0]
    p1_chunks = [c for c in chunks if c.paragraph_index == 1]
    assert p0_chunks[-1].pause_after_ms == PAUSE_PARAGRAPH_MS
    assert p0_chunks[0].pause_after_ms == PAUSE_SENTENCE_MS
    assert p1_chunks[-1].pause_after_ms == 0


def test_long_sentence_splits_at_clauses_within_limit():
    long_sentence = (
        "Cuando diseñamos sistemas de voz locales, debemos cuidar la entonación, "
        "respetar cada coma con precisión, mantener la naturalidad prosódica, "
        "y evitar cortes abruptos que suenen mecánicos para el oyente final."
    )
    chunks = chunk_text(long_sentence, max_chars=90)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 90 for c in chunks)
    assert any(c.pause_after_ms == PAUSE_CLAUSE_MS for c in chunks[:-1])
    assert chunks[-1].pause_after_ms == 0
