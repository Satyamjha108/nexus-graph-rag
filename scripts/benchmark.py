"""Reproducible benchmark comparing vector-only vs GraphRAG multi-hop retrieval."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hybrid_rag import NexusGraphRAG  # noqa: E402

DOCS = [
    (
        "gw",
        "FastAPIProxy routes traffic to GuardrailsEngine. "
        "GuardrailsEngine uses PresidioScanner for PII redaction.",
    ),
    (
        "worker",
        "PresidioScanner connects to RedisStream. "
        "RedisStream powers MicroBatchWorker for ONNX inference.",
    ),
    (
        "storage",
        "MicroBatchWorker exports metrics to PrometheusServer. "
        "PrometheusServer stores alerts in GrafanaBoard.",
    ),
]

EVAL_QUERIES = [
    ("Which scanner does FastAPIProxy indirectly rely on?", "gw"),
    ("What inference worker is downstream of PresidioScanner?", "worker"),
    ("Where does MicroBatchWorker send telemetry alerts?", "storage"),
]


def main() -> None:
    rag = NexusGraphRAG()
    for doc_id, text in DOCS:
        rag.ingest_document(doc_id=doc_id, content=text)

    tracemalloc.start()
    summary = []
    for mode in ("vector_only", "graph_hybrid"):
        hits = 0
        latencies: list[float] = []
        for q, expected_doc in EVAL_QUERIES:
            t0 = time.perf_counter()
            ranked, _, _ = rag.retrieve(q, top_k=2, hops=2, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000)
            if any(r.chunk.doc_id == expected_doc for r in ranked):
                hits += 1
        summary.append(
            {
                "mode": mode,
                "recall_at_2": round(hits / len(EVAL_QUERIES), 3),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 3),
            }
        )

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    payload = {
        "nodes": rag.graph_store.node_count(),
        "edges": rag.graph_store.edge_count(),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
        "modes": summary,
    }
    out_dir = ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
