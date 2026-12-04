"""Topical cluster analysis around a query.

Given a set of candidate notes (from hybrid retrieval), induce the
subgraph they form together with their immediate neighbors, then compute:

  - central nodes: highest degree centrality within the subgraph
  - bridge nodes: highest betweenness — connect otherwise-separate groups
  - sub-clusters: connected components after collapsing the directed
    multigraph to undirected and weighting by edge kind

The output is structured (lists of ids + scores), not narrative. The
calling LLM does the synthesis. This keeps Synapse evidence-only and
deterministic.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx

from .graph import EDGE_WEIGHTS, DEFAULT_EDGE_WEIGHT


def _flatten_to_undirected(g: nx.MultiDiGraph, nodes: set[str]) -> nx.Graph:
    """Build an undirected view of g restricted to nodes (and their
    immediate neighbors), keeping only the strongest edge between any pair."""
    induced = g.subgraph(nodes).copy()
    flat = nx.Graph()
    for n, data in induced.nodes(data=True):
        flat.add_node(n, **data)
    best: dict[tuple[str, str], tuple[float, str]] = {}
    for u, v, data in induced.edges(data=True):
        if u == v:
            continue
        key = tuple(sorted((u, v)))
        kind = data.get("kind", "")
        w = EDGE_WEIGHTS.get(kind, DEFAULT_EDGE_WEIGHT)
        cur = best.get(key)
        if cur is None or w < cur[0]:
            best[key] = (w, kind)
    for (u, v), (w, kind) in best.items():
        flat.add_edge(u, v, weight=w, kind=kind)
    return flat


def cluster_report(
    g: nx.MultiDiGraph,
    candidate_paths: list[str],
    expand_neighbors: bool = True,
    max_central: int = 5,
    max_bridges: int = 5,
) -> dict:
    """Produce a structured cluster report around the given candidates.

    candidate_paths comes from upstream retrieval (hybrid_search results,
    typically). If expand_neighbors is true, each candidate's immediate
    graph neighbors are pulled into the analysis pool — this is what
    makes the cluster a 'cluster' rather than just a list.
    """
    pool: set[str] = set()
    for p in candidate_paths:
        if p in g:
            pool.add(p)
            if expand_neighbors:
                for nbr in set(g.successors(p)) | set(g.predecessors(p)):
                    node_data = g.nodes.get(nbr, {})
                    if node_data.get("note_type") != "dangling":
                        pool.add(nbr)

    if not pool:
        return {
            "candidates": candidate_paths,
            "pool_size": 0,
            "central_nodes": [],
            "bridge_nodes": [],
            "sub_clusters": [],
            "edges_by_kind": {},
        }

    flat = _flatten_to_undirected(g, pool)

    # Degree centrality (most internally connected)
    deg = dict(flat.degree())
    central = sorted(
        ((n, deg[n]) for n in flat.nodes()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    central_out = []
    for n, d in central[:max_central]:
        node_data = flat.nodes[n]
        central_out.append({
            "path": n,
            "title": node_data.get("title", n),
            "note_type": node_data.get("note_type", ""),
            "degree": int(d),
        })

    # Betweenness centrality (best bridges)
    if flat.number_of_nodes() >= 3 and flat.number_of_edges() >= 2:
        betw = nx.betweenness_centrality(flat, weight="weight")
        bridges = sorted(betw.items(), key=lambda kv: kv[1], reverse=True)
        bridge_out = []
        for n, score in bridges[:max_bridges]:
            if score <= 0:
                break
            node_data = flat.nodes[n]
            bridge_out.append({
                "path": n,
                "title": node_data.get("title", n),
                "note_type": node_data.get("note_type", ""),
                "betweenness": round(float(score), 4),
            })
    else:
        bridge_out = []

    # Sub-clusters: connected components
    sub_clusters = []
    for component in sorted(nx.connected_components(flat), key=len, reverse=True):
        if len(component) < 2:
            continue
        sub_clusters.append({
            "size": len(component),
            "members": sorted(component),
        })

    # Edge kind breakdown for the cluster
    kinds: dict[str, int] = defaultdict(int)
    for _, _, data in flat.edges(data=True):
        kinds[data.get("kind", "unknown")] += 1

    return {
        "candidates": candidate_paths,
        "pool_size": flat.number_of_nodes(),
        "edges_total": flat.number_of_edges(),
        "edges_by_kind": dict(kinds),
        "central_nodes": central_out,
        "bridge_nodes": bridge_out,
        "sub_clusters": sub_clusters,
    }
