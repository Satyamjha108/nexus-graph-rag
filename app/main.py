"""FastAPI entrypoint for Nexus GraphRAG."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from app.hybrid_rag import NexusGraphRAG
from app.schemas import (
    GraphQueryRequest,
    GraphQueryResponse,
    GraphStatsResponse,
    IngestDocRequest,
    IngestDocResponse,
)

app = FastAPI(
    title="Nexus GraphRAG Engine",
    version="0.1.0",
    description="Entity-aware Knowledge Graph + Hybrid Vector RAG for multi-hop reasoning.",
)

_engine = NexusGraphRAG()


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "nodes": _engine.graph_store.node_count(),
        "edges": _engine.graph_store.edge_count(),
        "chunks": len(_engine.chunks),
    }


@app.get("/graph/stats", response_model=GraphStatsResponse)
def graph_stats() -> GraphStatsResponse:
    docs = len({ch.doc_id for ch in _engine.chunks})
    return GraphStatsResponse(
        nodes=_engine.graph_store.node_count(),
        edges=_engine.graph_store.edge_count(),
        documents=docs,
        chunks=len(_engine.chunks),
    )


@app.get("/graph/export/cypher", response_class=PlainTextResponse)
def export_cypher() -> str:
    return _engine.graph_store.export_cypher()


@app.post("/ingest", response_model=IngestDocResponse)
def ingest(payload: IngestDocRequest) -> IngestDocResponse:
    chunks_added, triples_added = _engine.ingest_document(
        doc_id=payload.doc_id,
        content=payload.content,
        source=payload.source,
    )
    if chunks_added == 0:
        raise HTTPException(status_code=400, detail="Document produced no valid chunks.")
    return IngestDocResponse(
        doc_id=payload.doc_id,
        chunks_added=chunks_added,
        triples_extracted=triples_added,
        graph_nodes=_engine.graph_store.node_count(),
        graph_edges=_engine.graph_store.edge_count(),
    )


@app.post("/query", response_model=GraphQueryResponse)
def query(payload: GraphQueryRequest) -> GraphQueryResponse:
    res = _engine.query(
        question=payload.question,
        top_k=payload.top_k,
        hops=payload.hops,
        mode=payload.mode,
    )
    return GraphQueryResponse(
        answer=str(res["answer"]),
        mode=payload.mode,
        backend=str(res["backend"]),
        latency_ms=float(res["latency_ms"]),  # type: ignore[arg-type]
        matched_entities=list(res["matched_entities"]),  # type: ignore[arg-type]
        reasoning_paths=list(res["reasoning_paths"]),  # type: ignore[arg-type]
        citations=list(res["citations"]),  # type: ignore[arg-type]
    )
