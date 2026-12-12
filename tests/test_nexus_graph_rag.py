"""Tests for Nexus GraphRAG entity extraction, NetworkX k-hop traversal, and FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_ingest_multihop_query_and_cypher_export() -> None:
    client = TestClient(app)

    r1 = client.post(
        "/ingest",
        json={
            "doc_id": "arch-1",
            "content": (
                "FastAPIGateway routes requests to AuthService. "
                "AuthService depends on RedisCache for session validation. "
                "RedisCache stores tokens in ClusterA."
            ),
        },
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["triples_extracted"] >= 3
    assert body1["graph_nodes"] >= 4

    q = client.post(
        "/query",
        json={
            "question": "How does FastAPIGateway connect to RedisCache?",
            "hops": 2,
            "mode": "graph_hybrid",
        },
    )
    assert q.status_code == 200
    qbody = q.json()
    assert "AuthService" in qbody["matched_entities"]
    assert len(qbody["reasoning_paths"]) >= 2
    assert len(qbody["citations"]) >= 1

    cypher = client.get("/graph/export/cypher")
    assert cypher.status_code == 200
    assert "MERGE (:Entity" in cypher.text

    stats = client.get("/graph/stats")
    assert stats.status_code == 200
    assert stats.json()["nodes"] >= 4
