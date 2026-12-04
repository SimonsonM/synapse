"""Hybrid retrieval: vector similarity + graph proximity boost.

Strategy:
1. Vector search returns top-K candidates by cosine similarity.
2. For each candidate, compute a graph-proximity boost: candidates that
   are connected to other candidates in the graph score higher (cluster
   reinforcement).
3. Optionally seed-expand: candidates' neighbors join the pool with a
   distance-discounted score.

This is intentionally simple. It outperforms pure vector search on
relational queries ("how does X connect to Y?") without needing an LLM
in the loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from ..embeddings import OllamaEmbedder
from ..vector_store import VectorStore


@dataclass
class Result:
    path: str
    title: str
    note_type: str
    score: float                # final blended score (higher = better)
    vector_score: float         # 1 - cosine_distance
    graph_boost: float          # additive bonus from graph proximity
    snippet: str
    via: str                    # "vector" | "graph_expansion"


def _snippet(document: str, query: str, max_chars: int = 240) -> str:
    """Pull a short snippet around the first query-term hit, else head."""
    if not document:
        return ""
    q_terms = [t.lower() for t in query.split() if len(t) > 3]
    lower = document.lower()
    for term in q_terms:
        idx = lower.find(term)
        if idx >= 0:
            start = max(0, idx - 60)
            end = min(len(document), idx + max_chars - 60)
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(document) else ""
            return f"{prefix}{document[start:end].strip()}{suffix}"
    return document[:max_chars].strip() + ("…" if len(document) > max_chars else "")


def hybrid_search(
    query: str,
    embedder: OllamaEmbedder,
    store: VectorStore,
    graph: nx.MultiDiGraph,
    k: int = 10,
    expansion_depth: int = 1,
    expansion_decay: float = 0.5,
    cluster_bonus: float = 0.1,
) -> list[Result]:
    """Run hybrid vector+graph retrieval.

    expansion_depth: how many hops to expand candidates' neighborhoods.
    expansion_decay: per-hop multiplier on the seed score for expanded nodes.
    cluster_bonus: additive bonus per other candidate within 1 hop in the graph.
    """
    q_emb = embedder.embed(query)
    # Pull a wider pool so cluster-reinforcement and expansion have room
    pool_k = max(k * 3, 20)
    raw = store.query(q_emb, k=pool_k)
    if not raw:
        return []

    # Vector-only baseline scores: 1 - distance, clamped to [0, 1]
    seeds: dict[str, dict] = {}
    for r in raw:
        score = max(0.0, 1.0 - r["distance"])
        seeds[r["path"]] = {
            "vector_score": score,
            "graph_boost": 0.0,
            "via": "vector",
            "metadata": r["metadata"],
            "document": r["document"],
        }

    # Cluster reinforcement: bonus for being near other candidates
    seed_paths = set(seeds.keys())
    for path in list(seed_paths):
        if path not in graph:
            continue
        # Links count in both directions: a note other matches link TO is just as relevant.
        nearby = set(graph.successors(path)) | set(graph.predecessors(path))
        overlap = nearby & seed_paths
        if overlap:
            seeds[path]["graph_boost"] += cluster_bonus * len(overlap)

    # Graph expansion: include neighbors of top seeds with decayed scores
    expanded: dict[str, dict] = {}
    if expansion_depth > 0:
        # Sort seeds by current score and expand from the top half
        ranked = sorted(seeds.items(),
                        key=lambda kv: kv[1]["vector_score"] + kv[1]["graph_boost"],
                        reverse=True)
        for path, data in ranked[: max(1, len(ranked) // 2)]:
            if path not in graph:
                continue
            seed_score = data["vector_score"] + data["graph_boost"]
            for nbr in set(graph.successors(path)) | set(graph.predecessors(path)):
                if nbr in seeds or nbr in expanded:
                    continue
                node_data = graph.nodes.get(nbr, {})
                if node_data.get("note_type") == "dangling":
                    continue
                exp_score = seed_score * expansion_decay
                expanded[nbr] = {
                    "vector_score": 0.0,
                    "graph_boost": exp_score,
                    "via": "graph_expansion",
                    "metadata": {
                        "title": node_data.get("title", ""),
                        "note_type": node_data.get("note_type", ""),
                        "tags": ",".join(node_data.get("tags", []) or []),
                    },
                    "document": "",
                }

    combined = {**seeds, **expanded}

    # Build results
    results: list[Result] = []
    for path, data in combined.items():
        final = data["vector_score"] + data["graph_boost"]
        results.append(Result(
            path=path,
            title=data["metadata"].get("title", path),
            note_type=data["metadata"].get("note_type", ""),
            score=final,
            vector_score=data["vector_score"],
            graph_boost=data["graph_boost"],
            snippet=_snippet(data["document"], query) if data["document"] else "",
            via=data["via"],
        ))

    results.sort(key=lambda r: r.score, reverse=True)
    return results[:k]
