"""Indexer unit tests against a synthetic mini-vault."""

from pathlib import Path

import pytest

from synapse.indexer import parse_note, walk_vault, IndexCache, index_vault


@pytest.fixture
def tiny_vault(tmp_path):
    (tmp_path / "alpha.md").write_text(
        "---\ntype: note\ntags: [foo, bar]\n---\n"
        "# Alpha\n\nSee [[Beta]] for context.\n"
    )
    (tmp_path / "beta.md").write_text(
        "---\ntype: note\ntags: [bar]\n---\n"
        "# Beta\n\nReferences [[Alpha]] and [[Missing]].\n"
    )
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "config").write_text("ignored")
    return tmp_path


def test_walk_vault_skips_hidden(tiny_vault):
    files = list(walk_vault(tiny_vault))
    assert len(files) == 2
    assert all(".obsidian" not in str(f) for f in files)


def test_parse_note_extracts_frontmatter_and_links(tiny_vault):
    note = parse_note(tiny_vault / "alpha.md", tiny_vault)
    assert note.title == "Alpha"
    assert note.note_type == "note"
    assert "foo" in note.tags
    assert "Beta" in note.wikilinks


def test_parse_note_handles_dangling_links(tiny_vault):
    note = parse_note(tiny_vault / "beta.md", tiny_vault)
    assert "Alpha" in note.wikilinks
    assert "Missing" in note.wikilinks


def test_index_cache_skips_unchanged(tiny_vault, tmp_path):
    cache_path = tmp_path / "cache.json"
    changed1, _ = index_vault(tiny_vault, cache_path)
    assert len(changed1) == 2
    # Second pass: nothing changed
    changed2, _ = index_vault(tiny_vault, cache_path)
    assert len(changed2) == 0


def test_index_cache_detects_removal(tiny_vault, tmp_path):
    cache_path = tmp_path / "cache.json"
    index_vault(tiny_vault, cache_path)
    (tiny_vault / "beta.md").unlink()
    _, removed = index_vault(tiny_vault, cache_path)
    assert removed == ["beta.md"]
