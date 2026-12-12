"""NetworkX-backed Knowledge Graph store with k-hop traversal and Neo4j Cypher export."""

from __future__ import annotations

from collections import deque

import networkx as nx

from app.extractor import ExtractedTriple


class KnowledgeGraphStore:
    """Directed multi-entity knowledge graph supporting k-hop neighborhood expansion."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()

    def add_triples(self, triples: list[ExtractedTriple]) -> int:
        added = 0
        for t in triples:
            if not self.graph.has_node(t.subject):
                self.graph.add_node(t.subject, docs={t.doc_id})
            else:
                self.graph.nodes[t.subject]["docs"].add(t.doc_id)

            if not self.graph.has_node(t.obj):
                self.graph.add_node(t.obj, docs={t.doc_id})
            else:
                self.graph.nodes[t.obj]["docs"].add(t.doc_id)

            self.graph.add_edge(
                t.subject,
                t.obj,
                relation=t.relation,
                doc_id=t.doc_id,
                chunk_index=t.chunk_index,
            )
            added += 1
        return added

    def k_hop_neighborhood(
        self, seed_entities: list[str], hops: int = 2, max_edges: int = 16
    ) -> tuple[set[str], list[tuple[str, str, str]]]:
        """Traverse outgoing & incoming edges up to `hops` from seed entities."""
        visited: set[str] = set()
        edges: list[tuple[str, str, str]] = []
        queue: deque[tuple[str, int]] = deque()

        lower_map = {n.lower(): n for n in self.graph.nodes}
        for ent in seed_entities:
            resolved = ent if self.graph.has_node(ent) else lower_map.get(ent.lower())
            if resolved and resolved not in visited:
                visited.add(resolved)
                queue.append((resolved, 0))

        while queue and len(edges) < max_edges:
            node, depth = queue.popleft()
            if depth >= hops:
                continue

            for nbr in self.graph.successors(node):
                rel = str(self.graph[node][nbr].get("relation", "RELATED_TO"))
                edge = (node, rel, nbr)
                if edge not in edges:
                    edges.append(edge)
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, depth + 1))

            for pred in self.graph.predecessors(node):
                rel = str(self.graph[pred][node].get("relation", "RELATED_TO"))
                edge = (pred, rel, node)
                if edge not in edges:
                    edges.append(edge)
                if pred not in visited:
                    visited.add(pred)
                    queue.append((pred, depth + 1))

        return visited, edges[:max_edges]

    def export_cypher(self) -> str:
        """Export graph nodes and relationships as Neo4j Cypher MERGE statements."""
        lines: list[str] = []
        for node in sorted(self.graph.nodes):
            safe = node.replace("'", "\\'")
            lines.append(f"MERGE (:Entity {{name: '{safe}'}});")
        for u, v, data in self.graph.edges(data=True):
            rel = str(data.get("relation", "RELATED_TO")).upper()
            su = str(u).replace("'", "\\'")
            sv = str(v).replace("'", "\\'")
            lines.append(
                f"MATCH (a:Entity {{name: '{su}'}}), (b:Entity {{name: '{sv}'}}) "
                f"MERGE (a)-[:{rel}]->(b);"
            )
        return "\n".join(lines)

    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    def edge_count(self) -> int:
        return self.graph.number_of_edges()
