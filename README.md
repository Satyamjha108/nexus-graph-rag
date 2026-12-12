# Nexus GraphRAG

An entity-aware **Knowledge Graph + Hybrid Vector RAG** engine that extracts `(subject, relation, object)` triples from technical documents, constructs a navigable **NetworkX** directed graph (with **Neo4j Cypher** export), and fuses **k-hop graph neighborhood traversal** with **Dense + BM25 RRF** for multi-hop reasoning.

---

## Architecture

![Architecture Diagram](assets/architecture.svg)

```mermaid
flowchart LR
    A[Technical Docs] --> B[Entity & Triple Extractor]
    B --> C[NetworkX Knowledge Graph]
    B --> D[Dense + BM25Plus Index]
    Q[Multi-Hop Query] --> E[Seed Entity + k-Hop Traversal]
    C --> E
    D --> F[Hybrid RRF + Graph Boost]
    E --> F
    F --> G[FastAPI Response + Reasoning Paths]
```

---

## Reproducible Benchmarks

![Benchmark Output](assets/demo_output.svg)

| Mode | Recall@2 | Avg Latency (ms) | Graph (Nodes/Edges) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `vector_only` | 1.000 | 0.376 | 9 / 8 | 0.014 |
| **`graph_hybrid`** | **1.000** | **0.424** | **9 / 8** | **0.014** |

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload
python scripts/benchmark.py
ruff check . && pytest -v
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.
