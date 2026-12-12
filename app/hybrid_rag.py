"""Hybrid Graph + Vector + BM25 RAG engine for multi-hop reasoning."""

from __future__ import annotations

import hashlib
import math
import os
import re
import time
from dataclasses import dataclass

import httpx
from rank_bm25 import BM25Plus

from app.extractor import DocChunk, extract_entities, split_chunks
from app.graph_store import KnowledgeGraphStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _embed(text: str, dim: int = 256) -> list[float]:
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


@dataclass(frozen=True)
class RankedChunk:
    chunk: DocChunk
    score: float
    graph_boost: float


class NexusGraphRAG:
    """Combines NetworkX k-hop graph traversal with Dense + BM25 RRF retrieval."""

    def __init__(self, rrf_k: int = 60) -> None:
        self.rrf_k = rrf_k
        self.graph_store = KnowledgeGraphStore()
        self.chunks: list[DocChunk] = []
        self._dense_vecs: list[list[float]] = []
        self._bm25: BM25Plus | None = None
        self._tokenized: list[list[str]] = []
        self.ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    def ingest_document(
        self, doc_id: str, content: str, source: str = "technical-doc"
    ) -> tuple[int, int]:
        new_chunks, triples = split_chunks(content, doc_id=doc_id, source=source)
        for ch in new_chunks:
            self.chunks.append(ch)
            self._dense_vecs.append(_embed(ch.text))
            self._tokenized.append(_tokenize(ch.text))
        if self._tokenized:
            self._bm25 = BM25Plus(self._tokenized)
        triples_added = self.graph_store.add_triples(triples)
        return len(new_chunks), triples_added

    def retrieve(
        self,
        question: str,
        top_k: int = 4,
        hops: int = 2,
        mode: str = "graph_hybrid",
    ) -> tuple[list[RankedChunk], list[str], list[tuple[str, str, str]]]:
        if not self.chunks or not question.strip():
            return [], [], []

        n = len(self.chunks)
        q_vec = _embed(question)
        dense_scores = [_cosine(q_vec, v) for v in self._dense_vecs]
        q_tokens = _tokenize(question)
        bm25_scores = (
            [float(s) for s in self._bm25.get_scores(q_tokens)]
            if self._bm25 and q_tokens
            else [0.0] * n
        )

        dense_order = sorted(range(n), key=lambda i: dense_scores[i], reverse=True)
        bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
        dense_rank = {idx: r + 1 for r, idx in enumerate(dense_order)}
        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}

        seed_entities = extract_entities(question)
        if not seed_entities:
            # Fallback: use capitalized tokens or top words matching graph nodes
            q_lowers = set(q_tokens)
            seed_entities = [
                node for node in self.graph_store.graph.nodes if node.lower() in q_lowers
            ]

        neighborhood: set[str] = set()
        edges: list[tuple[str, str, str]] = []
        if mode == "graph_hybrid" and seed_entities:
            neighborhood, edges = self.graph_store.k_hop_neighborhood(seed_entities, hops=hops)

        neighborhood_lower = {e.lower() for e in neighborhood}
        ranked: list[RankedChunk] = []
        for i, ch in enumerate(self.chunks):
            rrf = (1.0 / (self.rrf_k + dense_rank[i])) + (1.0 / (self.rrf_k + bm25_rank[i]))
            overlap = sum(1 for e in ch.entities if e.lower() in neighborhood_lower)
            graph_boost = 0.015 * overlap if mode == "graph_hybrid" else 0.0
            ranked.append(RankedChunk(chunk=ch, score=rrf + graph_boost, graph_boost=graph_boost))

        ranked.sort(key=lambda r: r.score, reverse=True)
        return ranked[:top_k], sorted(neighborhood), edges

    def query(
        self,
        question: str,
        top_k: int = 4,
        hops: int = 2,
        mode: str = "graph_hybrid",
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        results, entities, edges = self.retrieve(question, top_k=top_k, hops=hops, mode=mode)
        if not results:
            return {
                "answer": "No indexed documents found. Ingest documents via POST /ingest.",
                "backend": "extractive",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
                "matched_entities": [],
                "reasoning_paths": [],
                "citations": [],
            }

        context_str = "\n".join(
            f"[{i + 1}] ({r.chunk.doc_id}#{r.chunk.chunk_index}): {r.chunk.text}"
            for i, r in enumerate(results)
        )
        paths_str = "; ".join(f"{s} -[{rel}]-> {o}" for s, rel, o in edges[:6])
        prompt = (
            "Answer the technical question using only retrieved context and graph paths.\n"
            f"Graph Paths: {paths_str or 'None'}\n"
            f"Context:\n{context_str}\n\nQuestion: {question}\nAnswer:"
        )

        backend = "extractive-graph"
        answer = " ".join(r.chunk.text for r in results[:2])
        if paths_str:
            answer = f"Graph Path ({paths_str}): {answer}"

        if os.getenv("ENABLE_OLLAMA", "false").lower() == "true":
            try:
                resp = httpx.post(
                    f"{self.ollama_url}/api/generate",
                    json={"model": self.ollama_model, "prompt": prompt, "stream": False},
                    timeout=5.0,
                )
                resp.raise_for_status()
                gen = str(resp.json().get("response", "")).strip()
                if gen:
                    answer = gen
                    backend = "ollama"
            except httpx.HTTPError:
                pass

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        return {
            "answer": answer,
            "backend": backend,
            "latency_ms": latency_ms,
            "matched_entities": entities,
            "reasoning_paths": [
                {"subject": s, "relation": rel, "object": o} for s, rel, o in edges
            ],
            "citations": [
                {
                    "doc_id": r.chunk.doc_id,
                    "chunk_index": r.chunk.chunk_index,
                    "source": r.chunk.source,
                    "score": round(r.score, 4),
                    "graph_boost": round(r.graph_boost, 4),
                    "excerpt": r.chunk.text,
                }
                for r in results
            ],
        }
