"""Cluster analysis tests."""

from synapse.indexer import parse_note
from synapse.graph import build_graph
from synapse.cluster import cluster_report


def _vault_with(tmp_path, files):
    for name, body in files.items():
        (tmp_path / name).write_text(body)
    return [parse_note(tmp_path / name, tmp_path) for name in files]


def test_cluster_report_empty_for_unknown_candidate(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\n---\n# A\n",
    })
    g = build_graph(notes)
    r = cluster_report(g, ["does-not-exist.md"], expand_neighbors=False)
    assert r["pool_size"] == 0
    assert r["central_nodes"] == []


def test_cluster_report_identifies_central_node(tmp_path):
    """A note that everyone else links to should be most central."""
    notes = _vault_with(tmp_path, {
        "hub.md": "---\ntype: note\n---\n# Hub\n",
        "a.md":   "---\ntype: note\n---\n# A\n[[hub]]\n",
        "b.md":   "---\ntype: note\n---\n# B\n[[hub]]\n",
        "c.md":   "---\ntype: note\n---\n# C\n[[hub]]\n",
    })
    g = build_graph(notes)
    r = cluster_report(g, ["a.md", "b.md", "c.md"], expand_neighbors=True)
    central_paths = [n["path"] for n in r["central_nodes"]]
    assert "hub.md" in central_paths
    # hub.md should be the most central (highest degree in the induced graph)
    assert r["central_nodes"][0]["path"] == "hub.md"


def test_cluster_report_sub_clusters_disjoint_groups(tmp_path):
    """Two unconnected pairs should produce two sub-clusters."""
    notes = _vault_with(tmp_path, {
        "a1.md": "---\ntype: note\n---\n# A1\n[[a2]]\n",
        "a2.md": "---\ntype: note\n---\n# A2\n",
        "b1.md": "---\ntype: note\n---\n# B1\n[[b2]]\n",
        "b2.md": "---\ntype: note\n---\n# B2\n",
    })
    g = build_graph(notes)
    r = cluster_report(g, ["a1.md", "b1.md"], expand_neighbors=True)
    assert len(r["sub_clusters"]) == 2
    # both clusters should be size 2
    sizes = sorted(c["size"] for c in r["sub_clusters"])
    assert sizes == [2, 2]


def test_cluster_report_edges_by_kind(tmp_path):
    notes = _vault_with(tmp_path, {
        "a.md": "---\ntype: note\ntags: [shared]\n---\n# A\n[[b]]\n",
        "b.md": "---\ntype: note\ntags: [shared]\n---\n# B\n",
    })
    g = build_graph(notes)
    r = cluster_report(g, ["a.md", "b.md"], expand_neighbors=False)
    # The strongest edge between a and b is wikilink (the flattener picks
    # the lowest-weight edge). shared_tag should not also appear.
    assert r["edges_by_kind"].get("wikilink") == 1
    assert "shared_tag" not in r["edges_by_kind"]
