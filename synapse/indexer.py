"""Vault indexer.

Walks a markdown vault, parses frontmatter and wikilinks, and produces a
list of Note records. mtime-based incremental: only re-reads files whose
mtime has changed since the last index.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator

import frontmatter

# [[wikilink]] or [[wikilink|alias]] or [[wikilink#section]]
_WIKILINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
# Fenced code blocks: a "# comment" or "[[x]]" inside one isn't a title or a link.
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
# ![[diagram.png]] embeds an attachment, not a note.
_ATTACHMENT = re.compile(r"\.(png|jpe?g|gif|svg|webp|pdf|mp3|mp4|webm|wav|canvas|excalidraw)$", re.I)


def _strip_code(body: str) -> str:
    return _FENCE.sub("", body)


@dataclass
class Note:
    """One markdown file in the vault."""
    path: str               # relative to vault root, posix style
    title: str              # first H1 if present, else stem
    body: str               # body text only (frontmatter stripped)
    frontmatter: dict = field(default_factory=dict)
    wikilinks: list[str] = field(default_factory=list)   # raw target names
    tags: list[str] = field(default_factory=list)
    note_type: str = ""     # frontmatter.type if present
    mtime: float = 0.0
    size: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_title(body: str, fallback: str) -> str:
    for raw_line in _strip_code(body).splitlines():
        line = raw_line.strip()
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def _extract_wikilinks(body: str) -> list[str]:
    targets = (m.group(1).strip() for m in _WIKILINK.finditer(_strip_code(body)))
    return list(dict.fromkeys(t for t in targets if t and not _ATTACHMENT.search(t)))


def _extract_tags(fm: dict) -> list[str]:
    raw = fm.get("tags", [])
    if isinstance(raw, str):
        # Obsidian allows "tags: a, b" or "tags: #a #b"
        raw = re.split(r"[,\s]+", raw)
    if not isinstance(raw, list):
        return []
    tags = (str(t).strip().lstrip("#") for t in raw if t is not None)
    return list(dict.fromkeys(t for t in tags if t))


def parse_note(path: Path, vault_root: Path) -> Note:
    """Parse a single .md file into a Note."""
    rel = path.relative_to(vault_root).as_posix()
    raw = path.read_text(encoding="utf-8", errors="replace")

    try:
        post = frontmatter.loads(raw)
        fm = dict(post.metadata) if post.metadata else {}
        body = post.content
    except Exception:
        fm = {}
        body = raw

    title = _extract_title(body, path.stem)
    return Note(
        path=rel,
        title=title,
        body=body,
        frontmatter=fm,
        wikilinks=_extract_wikilinks(body),
        tags=_extract_tags(fm),
        note_type=str(fm.get("type", "")),
        mtime=path.stat().st_mtime,
        size=path.stat().st_size,
    )


def walk_vault(vault_root: Path, ignore_dirs: set[str] | None = None) -> Iterator[Path]:
    """Yield .md files in the vault, skipping hidden and ignored directories."""
    ignore = ignore_dirs or {".obsidian", ".git", ".trash", "node_modules"}
    for p in vault_root.rglob("*.md"):
        if any(part.startswith(".") or part in ignore for part in p.relative_to(vault_root).parts):
            continue
        yield p


class IndexCache:
    """mtime cache so we only re-parse changed files."""

    def __init__(self, cache_path: Path):
        self.cache_path = cache_path
        self._data: dict[str, float] = {}
        if cache_path.exists():
            try:
                self._data = json.loads(cache_path.read_text())
            except Exception:
                self._data = {}

    def is_stale(self, path: str, mtime: float) -> bool:
        return self._data.get(path) != mtime

    def update(self, path: str, mtime: float) -> None:
        self._data[path] = mtime

    def remove(self, path: str) -> None:
        self._data.pop(path, None)

    def known_paths(self) -> set[str]:
        return set(self._data.keys())

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._data, indent=2))


def index_vault(
    vault_root: Path,
    cache_path: Path | None = None,
    force: bool = False,
) -> tuple[list[Note], list[str]]:
    """Index a vault. Returns (changed_notes, removed_paths).

    changed_notes are Note records that need re-embedding.
    removed_paths are paths that existed in cache but no longer on disk.
    """
    cache = IndexCache(cache_path) if cache_path else None
    changed: list[Note] = []
    seen: set[str] = set()

    for path in walk_vault(vault_root):
        rel = path.relative_to(vault_root).as_posix()
        seen.add(rel)
        mtime = path.stat().st_mtime
        if cache and not force and not cache.is_stale(rel, mtime):
            continue
        note = parse_note(path, vault_root)
        changed.append(note)
        if cache:
            cache.update(rel, mtime)

    removed: list[str] = []
    if cache:
        for known in cache.known_paths() - seen:
            removed.append(known)
            cache.remove(known)
        cache.save()

    return changed, removed
