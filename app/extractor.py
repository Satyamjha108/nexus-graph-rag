"""Entity and relationship triple extractor for technical documents."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9_-]{1,}|[A-Z]{2,}[0-9]*)\b"
)

_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:uses|utilizes|leverages)\b", re.I), "USES"),
    (re.compile(r"\b(?:depends on|requires|relies on)\b", re.I), "DEPENDS_ON"),
    (re.compile(r"\b(?:connects to|routes to|sends to|streams to)\b", re.I), "CONNECTS_TO"),
    (re.compile(r"\b(?:powers|drives|enables|supports)\b", re.I), "POWERS"),
    (re.compile(r"\b(?:improves|accelerates|optimizes|reduces)\b", re.I), "OPTIMIZES"),
    (re.compile(r"\b(?:runs on|deployed on|hosted on)\b", re.I), "RUNS_ON"),
    (re.compile(r"\b(?:exports to|outputs to|stores in|persists to)\b", re.I), "STORES_IN"),
]

_STOP_ENTITIES = {
    "The", "This", "That", "These", "Those", "When", "Where", "What",
    "Which", "While", "With", "From", "Into", "Also", "However", "In",
    "On", "At", "To", "For", "By", "An", "As", "It", "Its",
}


@dataclass(frozen=True)
class ExtractedTriple:
    subject: str
    relation: str
    obj: str
    doc_id: str
    chunk_index: int


@dataclass(frozen=True)
class DocChunk:
    doc_id: str
    chunk_index: int
    source: str
    text: str
    entities: tuple[str, ...]


def extract_entities(text: str) -> list[str]:
    """Extract normalized technical entity names from text."""
    seen: list[str] = []
    for match in _ENTITY_RE.findall(text):
        cleaned = match.strip(".,;:()[]{}")
        if len(cleaned) < 2 or cleaned in _STOP_ENTITIES:
            continue
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


def extract_triples(text: str, doc_id: str, chunk_index: int) -> list[ExtractedTriple]:
    """Extract (subject, relation, object) triples per sentence."""
    triples: list[ExtractedTriple] = []
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for sent in sentences:
        if not sent:
            continue
        entities = extract_entities(sent)
        if len(entities) < 2:
            continue
        rel_label = "RELATED_TO"
        for pattern, label in _RELATION_PATTERNS:
            if pattern.search(sent):
                rel_label = label
                break
        subj = entities[0]
        for obj in entities[1:3]:
            if obj != subj:
                triples.append(
                    ExtractedTriple(
                        subject=subj,
                        relation=rel_label,
                        obj=obj,
                        doc_id=doc_id,
                        chunk_index=chunk_index,
                    )
                )
    return triples


def split_chunks(
    content: str,
    doc_id: str,
    source: str = "technical-doc",
    max_chars: int = 380,
) -> tuple[list[DocChunk], list[ExtractedTriple]]:
    """Split document into sentence-aligned chunks and extract graph triples."""
    cleaned = " ".join(content.split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    chunks: list[DocChunk] = []
    all_triples: list[ExtractedTriple] = []

    buf: list[str] = []
    buf_len = 0
    idx = 0

    def flush() -> None:
        nonlocal buf, buf_len, idx
        if not buf:
            return
        text = " ".join(buf)
        ents = tuple(extract_entities(text))
        chunks.append(
            DocChunk(doc_id=doc_id, chunk_index=idx, source=source, text=text, entities=ents)
        )
        all_triples.extend(extract_triples(text, doc_id=doc_id, chunk_index=idx))
        idx += 1
        buf = []
        buf_len = 0

    for sent in sentences:
        if buf and buf_len + len(sent) + 1 > max_chars:
            flush()
        buf.append(sent)
        buf_len += len(sent) + 1
    flush()

    return chunks, all_triples
