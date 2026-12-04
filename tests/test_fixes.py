"""Regression tests for indexing, link resolution and path safety."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from synapse import cli, server
from synapse.graph import build_graph
from synapse.indexer import parse_note


def _notes(tmp_path, files):
    for name, body in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return [parse_note(tmp_path / name, tmp_path) for name in files]


def test_code_block_is_not_title_or_link(tmp_path):
    (note,) = _notes(tmp_path, {"n.md": "```bash\n# install\n[[fake]]\n```\n# Real Title\n[[real]]\n"})
    assert note.title == "Real Title"
    assert note.wikilinks == ["real"]


def test_attachment_embeds_are_not_links(tmp_path):
    (note,) = _notes(tmp_path, {"n.md": "![[diagram.png]] and [[other note]]\n"})
    assert note.wikilinks == ["other note"]


def test_tag_string_is_split(tmp_path):
    (note,) = _notes(tmp_path, {"n.md": "---\ntags: '#alpha, beta gamma'\n---\nbody\n"})
    assert note.tags == ["alpha", "beta", "gamma"]


def test_folder_and_extension_links_resolve(tmp_path):
    notes = _notes(tmp_path, {
        "a.md": "[[projects/b]] [[c.md]]\n",
        "projects/b.md": "# B\n",
        "c.md": "# C\n",
    })
    g = build_graph(notes)
    targets = {v for _, v, d in g.edges(data=True) if d["kind"] == "wikilink"}
    assert targets == {"projects/b.md", "c.md"}


def test_filename_wins_over_another_notes_title(tmp_path):
    notes = _notes(tmp_path, {
        "a.md": "[[Plan]]\n",
        "plan.md": "# Q3 roadmap\n",
        "other.md": "# Plan\n",
    })
    g = build_graph(notes)
    assert ("a.md", "plan.md") in {(u, v) for u, v in g.edges()}


def test_get_note_blocks_sibling_dir_with_same_prefix(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    secret = tmp_path / "vault-private"
    secret.mkdir()
    (secret / "s.md").write_text("secret")
    monkeypatch.setattr(server, "VAULT_PATH", vault)
    fn = getattr(server.get_note, "fn", server.get_note)
    assert fn("../vault-private/s.md") == {"error": "path escapes vault"}


def test_failed_embedding_keeps_notes_pending(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text("# A\n")
    state = tmp_path / "state"

    class BrokenEmbedder:
        model = "test"
        def health(self):
            return True
        def embed_batch(self, texts):
            raise RuntimeError("ollama fell over")

    monkeypatch.setattr(cli, "OllamaEmbedder", BrokenEmbedder)
    result = CliRunner().invoke(cli.main, ["index", "--vault", str(vault), "--state", str(state)])
    assert result.exit_code != 0
    assert not (state / "index_cache.json").exists()
    assert (state / "chroma").exists()


def test_server_first_load_does_not_write_embedding_cache(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "a.md").write_text("# A\n")
    state = tmp_path / "state"
    monkeypatch.setattr(server, "VAULT_PATH", vault)
    monkeypatch.setattr(server, "STATE_DIR", state)
    monkeypatch.setattr(server, "GRAPH_PATH", state / "graph.pkl")
    monkeypatch.setattr(server, "_state", {"embedder": object(), "store": object(),
                                           "graph": None, "graph_mtime": 0.0})
    _, _, g = server._ensure_loaded()
    assert "a.md" in g
    assert (state / "graph.pkl").exists()
    assert not (state / "index_cache.json").exists()


@pytest.fixture(autouse=True)
def _no_real_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNAPSE_CHROMA_PATH", "")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
