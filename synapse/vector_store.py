"""ChromaDB wrapper for note embeddings.

One collection per vault, configured by env. Documents are note bodies
(truncated), metadata is the note's path/title/type/tags, ID is the note path.
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .indexer import Note

# Lives inside the state dir unless SYNAPSE_CHROMA_PATH says otherwise, so
# --state / SYNAPSE_STATE keep each vault's embeddings separate.
DEFAULT_PATH = os.getenv("SYNAPSE_CHROMA_PATH") or str(
    Path(os.getenv("SYNAPSE_STATE", "~/.synapse")) / "chroma")
DEFAULT_COLLECTION = os.getenv("SYNAPSE_COLLECTION", "vault")

# Truncate note bodies to this many chars before embedding. nomic-embed-text
# handles ~8K tokens; we cap conservatively to keep latency reasonable.
MAX_EMBED_CHARS = 6000


class VectorStore:
    def __init__(self, path: str | None = None, collection_name: str | None = None):
        p = Path(path or DEFAULT_PATH).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(p),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name or DEFAULT_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _doc_text(note: Note) -> str:
        """Text used for embedding. Title + body to give title extra weight."""
        body = note.body[:MAX_EMBED_CHARS]
        return f"{note.title}\n\n{body}"

    @staticmethod
    def _metadata(note: Note) -> dict:
        # Chroma metadata values must be primitives.
        return {
            "title": note.title or "",
            "note_type": note.note_type or "",
            "tags": ",".join(note.tags) if note.tags else "",
            "mtime": float(note.mtime),
        }

    def upsert_notes(self, notes: list[Note], embeddings: list[list[float]]) -> None:
        if not notes:
            return
        assert len(notes) == len(embeddings), "notes and embeddings length mismatch"
        self.collection.upsert(
            ids=[n.path for n in notes],
            documents=[self._doc_text(n) for n in notes],
            metadatas=[self._metadata(n) for n in notes],
            embeddings=embeddings,
        )

    def delete_paths(self, paths: list[str]) -> None:
        if not paths:
            return
        self.collection.delete(ids=paths)

    def query(self, embedding: list[float], k: int = 10,
              where: dict | None = None) -> list[dict]:
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where,
        )
        out = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]
        for i, path in enumerate(ids):
            out.append({
                "path": path,
                "document": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "distance": float(dists[i]) if i < len(dists) else 0.0,
            })
        return out

    def count(self) -> int:
        return self.collection.count()
