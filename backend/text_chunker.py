"""Segmentación inteligente de textos en español respetando pausas y límites de tokens."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.config import MAX_CHUNK_CHARS

# Abreviaturas comunes en español que no deben provocar corte de oración
SPANISH_ABBREVIATIONS = {
    "sr.",
    "sra.",
    "srta.",
    "dr.",
    "dra.",
    "prof.",
    "ing.",
    "lic.",
    "ud.",
    "uds.",
    "vd.",
    "vds.",
    "etc.",
    "ej.",
    "pág.",
    "págs.",
    "núm.",
    "tel.",
    "art.",
    "cap.",
    "aprox.",
    "av.",
    "avda.",
    "cía.",
    "d.",
    "dña.",
    "ee.",
    "uu.",
}

PAUSE_PARAGRAPH_MS = 380
PAUSE_SENTENCE_MS = 160
PAUSE_CLAUSE_MS = 60


@dataclass(frozen=True)
class TextChunk:
    """Fragmento listo para sintetizar con su pausa natural posterior."""

    text: str
    pause_after_ms: int
    paragraph_index: int


def _normalize_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(paragraph: str) -> list[str]:
    """Divide un párrafo en oraciones respetando abreviaturas, decimales y puntuación española."""
    # Unificar saltos de línea simples dentro del mismo párrafo
    cleaned = re.sub(r"\s*\n\s*", " ", paragraph).strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    length = len(cleaned)
    i = 0

    while i < length:
        ch = cleaned[i]
        if ch in ".?!…":
            # Consumir signos de cierre consecutivos (ej. ... !? »”’") )
            end = i + 1
            while end < length and cleaned[end] in ".?!…»”’\")]}":
                end += 1

            # Evitar cortar en decimales tipo 3.14 o 12.500
            if (
                ch == "."
                and i > 0
                and i + 1 < length
                and cleaned[i - 1].isdigit()
                and cleaned[i + 1].isdigit()
            ):
                i = end
                continue

            # Verificar si termina en una abreviatura conocida
            segment = cleaned[start:end].strip()
            last_token = segment.split()[-1].lower() if segment.split() else ""
            if ch == "." and last_token in SPANISH_ABBREVIATIONS:
                i = end
                continue

            # Solo cortar si hay fin de texto o espacio antes del siguiente carácter
            if end == length or cleaned[end].isspace():
                if segment:
                    sentences.append(segment)
                while end < length and cleaned[end].isspace():
                    end += 1
                start = end
                i = end
                continue

            i = end
            continue
        i += 1

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)

    return sentences


def _split_long_sentence(sentence: str, max_chars: int) -> list[tuple[str, int]]:
    """Divide una oración larga en cláusulas naturales o por palabras si excede max_chars."""
    if len(sentence) <= max_chars:
        return [(sentence, PAUSE_SENTENCE_MS)]

    # Intentar primero en separadores prosódicos (punto y coma, dos puntos, raya, coma)
    clause_parts = re.split(r"(?<=[;:—,])\s+", sentence)
    merged_clauses: list[tuple[str, int]] = []
    current = ""

    for part in clause_parts:
        part = part.strip()
        if not part:
            continue
        candidate = f"{current} {part}".strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                merged_clauses.append((current, PAUSE_CLAUSE_MS))
                current = ""
            if len(part) <= max_chars:
                current = part
            else:
                # División por palabras como último recurso
                words = part.split()
                word_buf = ""
                for word in words:
                    if not word_buf:
                        if len(word) <= max_chars:
                            word_buf = word
                        else:
                            # Palabra excepcionalmente larga
                            for idx in range(0, len(word), max_chars):
                                piece = word[idx : idx + max_chars]
                                merged_clauses.append((piece, 0))
                    elif len(word_buf) + 1 + len(word) <= max_chars:
                        word_buf = f"{word_buf} {word}"
                    else:
                        merged_clauses.append((word_buf, 0))
                        word_buf = word
                if word_buf:
                    current = word_buf

    if current:
        merged_clauses.append((current, PAUSE_SENTENCE_MS))
    elif merged_clauses:
        last_text, _ = merged_clauses[-1]
        merged_clauses[-1] = (last_text, PAUSE_SENTENCE_MS)

    return merged_clauses


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[TextChunk]:
    """Divide texto largo en fragmentos óptimos para clonación TTS natural en español."""
    normalized = _normalize_text(text)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    chunks: list[TextChunk] = []

    for p_idx, paragraph in enumerate(paragraphs):
        sentences = _split_sentences(paragraph)
        if not sentences:
            continue

        # Agrupar oraciones cortas del mismo párrafo hasta max_chars para mejor entonación
        grouped_sentences: list[str] = []
        buffer = ""
        for sentence in sentences:
            if not buffer:
                buffer = sentence
            elif len(buffer) + 1 + len(sentence) <= max_chars:
                buffer = f"{buffer} {sentence}"
            else:
                grouped_sentences.append(buffer)
                buffer = sentence
        if buffer:
            grouped_sentences.append(buffer)

        paragraph_chunks: list[TextChunk] = []
        for sent in grouped_sentences:
            for part_text, pause_ms in _split_long_sentence(sent, max_chars):
                paragraph_chunks.append(
                    TextChunk(
                        text=part_text,
                        pause_after_ms=pause_ms,
                        paragraph_index=p_idx,
                    )
                )

        if paragraph_chunks:
            last = paragraph_chunks[-1]
            paragraph_chunks[-1] = TextChunk(
                text=last.text,
                pause_after_ms=PAUSE_PARAGRAPH_MS,
                paragraph_index=last.paragraph_index,
            )
            chunks.extend(paragraph_chunks)

    if chunks:
        last = chunks[-1]
        chunks[-1] = TextChunk(
            text=last.text,
            pause_after_ms=0,
            paragraph_index=last.paragraph_index,
        )

    return chunks
