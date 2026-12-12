"""Pydantic schemas for Nexus GraphRAG API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestDocRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=5)
    source: str = Field(default="technical-doc", max_length=120)


class TripleOut(BaseModel):
    subject: str
    relation: str
    object: str


class IngestDocResponse(BaseModel):
    doc_id: str
    chunks_added: int
    triples_extracted: int
    graph_nodes: int
    graph_edges: int


class GraphQueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=12)
    hops: int = Field(default=2, ge=1, le=3)
    mode: Literal["graph_hybrid", "vector_only"] = "graph_hybrid"


class GraphCitation(BaseModel):
    doc_id: str
    chunk_index: int
    source: str
    score: float
    graph_boost: float
    excerpt: str


class GraphEdgeInfo(BaseModel):
    subject: str
    relation: str
    object: str


class GraphQueryResponse(BaseModel):
    answer: str
    mode: str
    backend: str
    latency_ms: float
    matched_entities: list[str]
    reasoning_paths: list[GraphEdgeInfo]
    citations: list[GraphCitation]


class GraphStatsResponse(BaseModel):
    nodes: int
    edges: int
    documents: int
    chunks: int
