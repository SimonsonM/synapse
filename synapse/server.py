"""Synapse MCP server.

Exposes vault-graph retrieval as MCP tools. Phase 1 ships two tools:
  - search_vault: hybrid retrieval over the indexed vault
  - get_note: fetch full content of a specific note

Phase 2 will add get_neighbors, find_path, cluster_summary, recent_activity.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastmcp import FastMCP

from .embeddings import OllamaEmbedder
from .graph import load_graph, build_graph, save_graph, neighbors as graph_neighbors, weighted_shortest_path
from .indexer import index_vault
from .cluster import cluster_report
from .retrievers.hybrid import hybrid_search
from .vector_store import VectorStore

VAULT_PATH = Path(os.getenv("SYNAPSE_VAULT", "~/vault")).expanduser()
STATE_DIR = Path(os.getenv("SYNAPSE_STATE", "~/.synapse")).expanduser()
GRAPH_PATH = STATE_DIR / "graph.pkl"

mcp = FastMCP("synapse")

# Every tool only reads the vault and the index. Saying so lets careful MCP
# clients call them without asking first.
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "openWorldHint": False}

# Lazy singletons — built on first request. Graph is mtime-checked so
# `synapse index` runs are picked up without restarting the MCP server.
_state: dict = {"embedder": None, "store": None, "graph": None, "graph_mtime": 0.0}


def _ensure_loaded() -> tuple[OllamaEmbedder, VectorStore, object]:
    if _state["embedder"] is None:
        _state["embedder"] = OllamaEmbedder()
    if _state["store"] is None:
        _state["store"] = VectorStore(
            path=os.getenv("SYNAPSE_CHROMA_PATH") or str(STATE_DIR / "chroma"))

    current_mtime = GRAPH_PATH.stat().st_mtime if GRAPH_PATH.exists() else 0.0
    if _state["graph"] is None or current_mtime > _state["graph_mtime"]:
        g = load_graph(GRAPH_PATH)
        if g is None:
            # First run with no saved graph. Pass no cache: writing the embedding
            # cache here would mark every note indexed without embedding it.
            notes, _ = index_vault(VAULT_PATH, cache_path=None, force=True)
            g = build_graph(notes)
            save_graph(g, GRAPH_PATH)
            current_mtime = GRAPH_PATH.stat().st_mtime
        _state["graph"] = g
        _state["graph_mtime"] = current_mtime
    return _state["embedder"], _state["store"], _state["graph"]


@mcp.tool(annotations=READ_ONLY)
def search_vault(query: str, k: int = 10) -> dict:
    """Search the vault using hybrid vector + graph retrieval.

    Returns ranked notes most relevant to the query. Results are graph-aware:
    notes that connect to other strong matches get a cluster-reinforcement
    boost, and the top results' neighbors join the pool with discounted scores.

    Args:
        query: natural-language query
        k: number of results to return (default 10, max 30)
    """
    k = max(1, min(int(k), 30))
    embedder, store, graph = _ensure_loaded()
    results = hybrid_search(query, embedder, store, graph, k=k)
    return {
        "query": query,
        "count": len(results),
        "results": [
            {
                "path": r.path,
                "title": r.title,
                "note_type": r.note_type,
                "score": round(r.score, 4),
                "vector_score": round(r.vector_score, 4),
                "graph_boost": round(r.graph_boost, 4),
                "via": r.via,
                "snippet": r.snippet,
            }
            for r in results
        ],
    }


@mcp.tool(annotations=READ_ONLY)
def get_note(path: str) -> dict:
    """Fetch the full content of a specific note by its vault-relative path.

    Args:
        path: vault-relative path, e.g. '40-Dream-Cycle/ai_research/2026-04-22-changelog.md'
    """
    full = VAULT_PATH / path
    try:
        full = full.resolve()
        # startswith() would let ~/vault-private through for a vault at ~/vault
        if not full.is_relative_to(VAULT_PATH.resolve()):
            return {"error": "path escapes vault"}
        if not full.exists():
            return {"error": "not found", "path": path}
        return {
            "path": path,
            "content": full.read_text(encoding="utf-8", errors="replace"),
            "size": full.stat().st_size,
        }
    except Exception as e:
        return {"error": str(e), "path": path}


@mcp.tool(annotations=READ_ONLY)
def get_neighbors(path: str, depth: int = 1, edge_kinds: str = "") -> dict:
    """Return the graph neighbors of a note, optionally filtered by edge kind.

    Edge kinds: wikilink, shared_tag, shared_room, shared_track. Pass a
    comma-separated string (e.g. "wikilink,shared_room") or empty for all.

    Args:
        path: vault-relative path of the source note
        depth: how many hops to traverse (default 1, max 4)
        edge_kinds: comma-separated edge kinds to include (default: all)
    """
    depth = max(1, min(int(depth), 4))
    _, _, graph = _ensure_loaded()

    kinds_set: set[str] | None = None
    if edge_kinds.strip():
        kinds_set = {k.strip() for k in edge_kinds.split(",") if k.strip()}

    raw = graph_neighbors(graph, path, depth=depth, edge_kinds=kinds_set)
    out = []
    for nbr_path, distance, via in raw:
        node_data = graph.nodes.get(nbr_path, {})
        out.append({
            "path": nbr_path,
            "title": node_data.get("title", nbr_path),
            "note_type": node_data.get("note_type", ""),
            "distance": distance,
            "via_kind": via,
        })
    # Stable order: distance asc, then strongest edge kind, then path
    kind_rank = {"wikilink": 0, "shared_room": 1, "shared_track": 2, "shared_tag": 3}
    out.sort(key=lambda r: (r["distance"], kind_rank.get(r["via_kind"], 99), r["path"]))
    return {
        "source": path,
        "depth": depth,
        "count": len(out),
        "neighbors": out,
    }


@mcp.tool(annotations=READ_ONLY)
def find_path(from_path: str, to_path: str) -> dict:
    """Find the shortest weighted path between two notes through the graph.

    Edge weights encode preference: wikilink (1.0) > shared_room (1.5)
    > shared_track (2.0) > shared_tag (3.0). The returned path prefers
    semantically stronger connections.

    Use this for "how is X related to Y?" — the path itself is the answer.

    Args:
        from_path: vault-relative source path
        to_path: vault-relative destination path
    """
    _, _, graph = _ensure_loaded()
    path = weighted_shortest_path(graph, from_path, to_path)
    if path is None:
        return {
            "from": from_path,
            "to": to_path,
            "found": False,
            "reason": "no path exists or one of the endpoints is missing",
        }
    total = sum(hop["edge_weight"] for hop in path)
    return {
        "from": from_path,
        "to": to_path,
        "found": True,
        "hops": len(path) - 1,
        "total_weight": round(total, 2),
        "path": path,
    }


@mcp.tool(annotations=READ_ONLY)
def recent_activity(days: int = 7, types: str = "", k: int = 30) -> dict:
    """List recently created or updated notes. Pure metadata query — no embeddings.

    Use this for "what have I been working on lately?" — the question
    that vector search handles poorly because there's no content keyword
    to match.

    Args:
        days: how many days back to look (1-365, default 7)
        types: comma-separated note types to include (e.g.
               "paper,lumen-session,dream-cycle"), or empty for all
        k: max results (default 30, max 200)
    """
    days = max(1, min(int(days), 365))
    k = max(1, min(int(k), 200))
    _, _, graph = _ensure_loaded()

    type_filter: set[str] | None = None
    if types.strip():
        type_filter = {t.strip() for t in types.split(",") if t.strip()}

    cutoff = time.time() - (days * 86400)
    out = []
    for node, data in graph.nodes(data=True):
        if data.get("note_type") == "dangling":
            continue
        mtime = data.get("mtime", 0.0)
        if mtime < cutoff:
            continue
        nt = data.get("note_type", "")
        if type_filter and nt not in type_filter:
            continue
        out.append({
            "path": node,
            "title": data.get("title", node),
            "note_type": nt,
            "mtime": mtime,
            "age_days": round((time.time() - mtime) / 86400, 2),
            "tags": data.get("tags", []),
        })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return {
        "days": days,
        "type_filter": sorted(type_filter) if type_filter else [],
        "count": len(out),
        "notes": out[:k],
    }


@mcp.tool(annotations=READ_ONLY)
def cluster_summary(query: str, k: int = 8, expand_neighbors: bool = True) -> dict:
    """Identify the topical cluster around a query.

    Runs hybrid retrieval to find candidates, then induces a subgraph
    (optionally including their immediate neighbors) and analyzes it:

      - central_nodes: highest degree centrality (most internally connected)
      - bridge_nodes: highest betweenness (connect otherwise-separate groups)
      - sub_clusters: connected components in the induced subgraph

    Returns evidence, not narrative — the calling LLM does the synthesis.
    Use this for "what do I know about X?" — the answer is the structure
    of the cluster, not just a list of similar notes.

    Args:
        query: natural-language query to seed the cluster
        k: number of seed candidates to retrieve (default 8, max 20)
        expand_neighbors: include candidates' immediate graph neighbors
                         in the analysis (default true)
    """
    k = max(1, min(int(k), 20))
    embedder, store, graph = _ensure_loaded()
    results = hybrid_search(query, embedder, store, graph, k=k)
    candidates = [r.path for r in results]
    report = cluster_report(graph, candidates, expand_neighbors=expand_neighbors)
    return {
        "query": query,
        **report,
    }


def main() -> None:
    """Entrypoint for `synapse-mcp` if installed as a script."""
    mcp.run()


if __name__ == "__main__":
    main()
