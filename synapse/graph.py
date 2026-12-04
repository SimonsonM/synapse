"""NetworkX graph over vault notes.

Nodes are notes (path -> attributes). Edges are typed:
  - wikilink: A's body contains [[B]]
  - shared_tag: A and B share a frontmatter tag
  - shared_room: A and B share a 'rooms' frontmatter entry (lumen-session notes)
  - shared_track: A and B share a 'track' frontmatter entry (paper notes)

Wikilinks are resolved by matching against note titles or path stems.
Unresolved wikilinks are kept as 'dangling' edges to placeholder nodes,
so a query can still surface mentions of concepts not yet noted.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import networkx as nx

from .indexer import Note


def build_graph(notes: list[Note]) -> nx.MultiDiGraph:
    """Build a fresh graph from a list of notes."""
    g = nx.MultiDiGraph()

    # Build a resolver: wikilink target -> note path
    by_title = {}
    by_stem = {}
    by_relpath = {}
    for n in notes:
        by_title.setdefault(n.title.lower(), n.path)
        stem = Path(n.path).stem
        by_stem.setdefault(stem.lower(), n.path)
        by_relpath[n.path.lower().removesuffix(".md")] = n.path

    def resolve(target: str) -> str | None:
        # Obsidian matches file names first. [[folder/note]] and [[note.md]] are valid too.
        t = target.lower().strip().removesuffix(".md")
        return (by_relpath.get(t) or by_stem.get(t.rsplit("/", 1)[-1])
                or by_title.get(target.lower().strip()))

    # Add nodes
    for n in notes:
        g.add_node(
            n.path,
            title=n.title,
            note_type=n.note_type,
            tags=list(n.tags),
            mtime=n.mtime,
            size=n.size,
        )

    # Wikilink edges
    for n in notes:
        for target in n.wikilinks:
            resolved = resolve(target)
            if resolved and resolved != n.path:
                g.add_edge(n.path, resolved, kind="wikilink", target_raw=target)
            else:
                # Dangling: add a placeholder node so it's still part of the graph
                placeholder = f"__dangling__/{target}"
                if not g.has_node(placeholder):
                    g.add_node(
                        placeholder,
                        title=target,
                        note_type="dangling",
                        tags=[],
                        mtime=0.0,
                        size=0,
                    )
                g.add_edge(n.path, placeholder, kind="wikilink", target_raw=target)

    # Shared-attribute edges (undirected semantically; we add both directions)
    by_tag: dict[str, list[str]] = defaultdict(list)
    by_room: dict[str, list[str]] = defaultdict(list)
    by_track: dict[str, list[str]] = defaultdict(list)

    for n in notes:
        for tag in n.tags:
            by_tag[tag].append(n.path)
        rooms = n.frontmatter.get("rooms") or []
        if isinstance(rooms, list):
            for r in rooms:
                by_room[str(r)].append(n.path)
        track = n.frontmatter.get("track")
        if track:
            by_track[str(track)].append(n.path)

    def _link_group(paths: list[str], kind: str, key: str) -> None:
        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):
                a, b = paths[i], paths[j]
                g.add_edge(a, b, kind=kind, key_value=key)
                g.add_edge(b, a, kind=kind, key_value=key)

    for tag, paths in by_tag.items():
        if 2 <= len(paths) <= 50:  # cap to avoid explosion on broad tags
            _link_group(paths, "shared_tag", tag)
    for room, paths in by_room.items():
        if 2 <= len(paths) <= 50:
            _link_group(paths, "shared_room", room)
    for track, paths in by_track.items():
        if 2 <= len(paths) <= 50:
            _link_group(paths, "shared_track", track)

    return g


def neighbors(
    g: nx.MultiDiGraph,
    path: str,
    depth: int = 1,
    edge_kinds: set[str] | None = None,
) -> list[tuple[str, int, str]]:
    """BFS neighbors of `path` up to `depth`, filtered by edge kinds.

    Returns list of (neighbor_path, distance, via_kind).
    """
    if path not in g:
        return []
    seen = {path}
    frontier = [(path, 0)]
    out: list[tuple[str, int, str]] = []
    while frontier:
        node, dist = frontier.pop(0)
        if dist >= depth:
            continue
        for _, nbr, data in g.out_edges(node, data=True):
            if nbr in seen:
                continue
            kind = data.get("kind", "")
            if edge_kinds and kind not in edge_kinds:
                continue
            seen.add(nbr)
            out.append((nbr, dist + 1, kind))
            frontier.append((nbr, dist + 1))
    return out


def save_graph(g: nx.MultiDiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(g, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(path: Path) -> nx.MultiDiGraph | None:
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


# Edge weights for path-finding. Lower is "stronger" (preferred).
# wikilink: explicit author intent, strongest signal.
# shared_room: same Lumen room (e.g., both "technical"), specific context.
# shared_track: same Dream Cycle track, specific context.
# shared_tag: weakest, generic tags can connect unrelated things.
EDGE_WEIGHTS = {
    "wikilink": 1.0,
    "shared_room": 1.5,
    "shared_track": 2.0,
    "shared_tag": 3.0,
}
DEFAULT_EDGE_WEIGHT = 5.0


def weighted_shortest_path(g: nx.MultiDiGraph, source: str, target: str) -> list[dict] | None:
    """Find the weighted shortest path from source to target.

    Returns a list of {path, title, via_kind, weight} dicts, or None if no
    path exists. The first entry has via_kind=None (it's the starting node).
    """
    if source not in g or target not in g:
        return None

    # NetworkX shortest_path on MultiDiGraph picks one parallel edge.
    # We compute by collapsing to a weighted DiGraph keeping the best edge.
    flat = nx.DiGraph()
    for u, v, data in g.edges(data=True):
        kind = data.get("kind", "")
        w = EDGE_WEIGHTS.get(kind, DEFAULT_EDGE_WEIGHT)
        if flat.has_edge(u, v):
            if w < flat[u][v]["weight"]:
                flat[u][v]["weight"] = w
                flat[u][v]["kind"] = kind
        else:
            flat.add_edge(u, v, weight=w, kind=kind)
    for n, data in g.nodes(data=True):
        if not flat.has_node(n):
            flat.add_node(n, **data)
        else:
            flat.nodes[n].update(data)

    try:
        node_path = nx.shortest_path(flat, source, target, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None

    out = []
    for i, node in enumerate(node_path):
        node_data = g.nodes.get(node, {})
        if i == 0:
            via = None
            weight = 0.0
        else:
            prev = node_path[i - 1]
            via = flat[prev][node]["kind"]
            weight = flat[prev][node]["weight"]
        out.append({
            "path": node,
            "title": node_data.get("title", node),
            "note_type": node_data.get("note_type", ""),
            "via_kind": via,
            "edge_weight": weight,
        })
    return out


def graph_stats(g: nx.MultiDiGraph) -> dict:
    edge_kinds: dict[str, int] = defaultdict(int)
    for _, _, data in g.edges(data=True):
        edge_kinds[data.get("kind", "unknown")] += 1
    real_nodes = sum(1 for _, d in g.nodes(data=True) if d.get("note_type") != "dangling")
    dangling = sum(1 for _, d in g.nodes(data=True) if d.get("note_type") == "dangling")
    return {
        "nodes_total": g.number_of_nodes(),
        "nodes_real": real_nodes,
        "nodes_dangling": dangling,
        "edges_total": g.number_of_edges(),
        "edges_by_kind": dict(edge_kinds),
    }
