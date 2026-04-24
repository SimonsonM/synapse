"""Graph builder tests."""

from synapse.indexer import parse_note
from synapse.graph import build_graph, neighbors, graph_stats


def _vault_with(tmp_path, files):
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    return [parse_note(tmp_path / name, tmp_path) for name in files]


def test_wikilink_edges(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\n---\n# A\n[[b]]\n",
        "b.md": "---\ntype: note\n---\n# B\n",
    })
    g = build_graph(notes)
    edges = [(u, v, d["kind"]) for u, v, d in g.edges(data=True)]
    assert ("a.md", "b.md", "wikilink") in edges


def test_shared_tag_creates_undirected_pair(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\ntags: [shared]\n---\n# A\n",
        "b.md": "---\ntype: note\ntags: [shared]\n---\n# B\n",
    })
    g = build_graph(notes)
    kinds = [d["kind"] for _, _, d in g.edges(data=True)]
    assert kinds.count("shared_tag") == 2  # one each direction


def test_dangling_link_creates_placeholder(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\n---\n# A\n[[NoSuchNote]]\n",
    })
    g = build_graph(notes)
    s = graph_stats(g)
    assert s["nodes_dangling"] == 1


def test_neighbors_filters_by_kind(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\ntags: [t]\n---\n# A\n[[b]]\n",
        "b.md": "---\ntype: note\ntags: [t]\n---\n# B\n",
    })
    g = build_graph(notes)
    wl_nbrs = neighbors(g, "a.md", depth=1, edge_kinds={"wikilink"})
    assert any(n[0] == "b.md" and n[2] == "wikilink" for n in wl_nbrs)


def test_weighted_shortest_path_prefers_wikilink(tmp_path):
    """A→B via wikilink should beat A→C→B via shared_tag pair."""
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\ntags: [common]\n---\n# A\n[[b]]\n",
        "b.md": "---\ntype: note\ntags: [common]\n---\n# B\n",
        "c.md": "---\ntype: note\ntags: [common]\n---\n# C\n",
    })
    from synapse.graph import build_graph, weighted_shortest_path
    g = build_graph(notes)
    p = weighted_shortest_path(g, "a.md", "b.md")
    assert p is not None
    assert len(p) == 2
    assert p[1]["via_kind"] == "wikilink"
    assert p[1]["edge_weight"] == 1.0


def test_weighted_shortest_path_returns_none_for_disconnected(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\n---\n# A\n",
        "b.md": "---\ntype: note\n---\n# B\n",
    })
    from synapse.graph import build_graph, weighted_shortest_path
    g = build_graph(notes)
    assert weighted_shortest_path(g, "a.md", "b.md") is None


def test_weighted_shortest_path_handles_missing_endpoint(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\n---\n# A\n[[b]]\n",
        "b.md": "---\ntype: note\n---\n# B\n",
    })
    from synapse.graph import build_graph, weighted_shortest_path
    g = build_graph(notes)
    assert weighted_shortest_path(g, "a.md", "nonexistent.md") is None
