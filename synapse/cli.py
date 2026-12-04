"""Synapse CLI — index, query, stats, serve."""

from __future__ import annotations

import os
from pathlib import Path

import click

from .embeddings import OllamaEmbedder
from .graph import build_graph, graph_stats, load_graph, save_graph
from .indexer import index_vault
from .retrievers.hybrid import hybrid_search
from .vector_store import VectorStore

DEFAULT_VAULT = Path(os.getenv("SYNAPSE_VAULT", "~/vault")).expanduser()
DEFAULT_STATE = Path(os.getenv("SYNAPSE_STATE", "~/.synapse")).expanduser()


@click.group()
def main():
    """Synapse — GraphRAG over markdown vaults."""


@main.command()
@click.option("--vault", type=click.Path(path_type=Path), default=DEFAULT_VAULT)
@click.option("--state", type=click.Path(path_type=Path), default=DEFAULT_STATE)
@click.option("--force", is_flag=True, help="Re-embed all notes, ignoring cache.")
def index(vault: Path, state: Path, force: bool):
    """Index a vault: build graph, embed changed notes."""
    vault = vault.expanduser().resolve()
    state = state.expanduser()
    state.mkdir(parents=True, exist_ok=True)
    cache_path = state / "index_cache.json"
    graph_path = state / "graph.pkl"

    click.echo(f"vault: {vault}")
    click.echo(f"state: {state}")

    embedder = OllamaEmbedder()
    if not embedder.health():
        raise click.ClickException("Ollama not reachable. Start it and retry.")

    # The indexer marks files done as soon as it reads them. Keep the old cache
    # so a failed embedding run doesn't leave notes marked indexed but never embedded.
    old_cache = cache_path.read_bytes() if cache_path.exists() else None

    click.echo("scanning vault…")
    changed, removed = index_vault(vault, cache_path, force=force)
    click.echo(f"  changed: {len(changed)}  removed: {len(removed)}")

    store = VectorStore(path=_chroma_path(state))
    try:
        _embed_and_store(changed, removed, embedder, store)
    except BaseException:
        if old_cache is None:
            cache_path.unlink(missing_ok=True)
        else:
            cache_path.write_bytes(old_cache)
        raise

    _rebuild_graph(vault, graph_path, store)


def _chroma_path(state: Path) -> str:
    return os.getenv("SYNAPSE_CHROMA_PATH") or str(state / "chroma")


def _embed_and_store(changed, removed, embedder, store) -> None:
    if changed:
        click.echo(f"embedding {len(changed)} notes (model={embedder.model})…")
        # Batch in chunks of 16 to stay friendly to Ollama
        for i in range(0, len(changed), 16):
            batch = changed[i : i + 16]
            texts = [VectorStore._doc_text(n) for n in batch]
            embs = embedder.embed_batch(texts)
            store.upsert_notes(batch, embs)
            click.echo(f"  {min(i + 16, len(changed))}/{len(changed)}")
    if removed:
        store.delete_paths(removed)
        click.echo(f"deleted {len(removed)} from vector store")


def _rebuild_graph(vault: Path, graph_path: Path, store) -> None:
    # Graph: rebuild from full vault (cheap; in-memory)
    click.echo("rebuilding graph…")
    all_notes, _ = index_vault(vault, cache_path=None, force=True)
    g = build_graph(all_notes)
    save_graph(g, graph_path)

    stats = graph_stats(g)
    click.echo(f"graph: {stats['nodes_real']} real notes, {stats['nodes_dangling']} dangling, "
               f"{stats['edges_total']} edges")
    click.echo(f"  edges by kind: {stats['edges_by_kind']}")
    click.echo(f"vector store: {store.count()} embeddings")
    click.echo("done.")


@main.command()
@click.argument("query")
@click.option("-k", default=10, type=int, help="Number of results")
@click.option("--state", type=click.Path(path_type=Path), default=DEFAULT_STATE)
def query(query: str, k: int, state: Path):
    """Run a hybrid search against the indexed vault."""
    state = state.expanduser()
    graph_path = state / "graph.pkl"

    g = load_graph(graph_path)
    if g is None:
        raise click.ClickException("no graph found — run `synapse index` first")

    embedder = OllamaEmbedder()
    store = VectorStore(path=_chroma_path(state))
    results = hybrid_search(query, embedder, store, g, k=k)

    if not results:
        click.echo("(no results)")
        return

    for i, r in enumerate(results, 1):
        click.echo(f"\n[{i}] {r.title}  ({r.note_type or 'note'})")
        click.echo(f"    {r.path}")
        click.echo(f"    score={r.score:.3f}  vec={r.vector_score:.3f}  "
                   f"graph_boost={r.graph_boost:.3f}  via={r.via}")
        if r.snippet:
            click.echo(f"    {r.snippet}")


@main.command()
@click.option("--state", type=click.Path(path_type=Path), default=DEFAULT_STATE)
def stats(state: Path):
    """Show indexer and graph stats."""
    state = state.expanduser()
    g = load_graph(state / "graph.pkl")
    if g is None:
        click.echo("no graph found — run `synapse index` first")
        return
    s = graph_stats(g)
    for k, v in s.items():
        click.echo(f"{k}: {v}")
    store = VectorStore(path=_chroma_path(state))
    click.echo(f"embeddings: {store.count()}")


@main.command()
def serve():
    """Run the MCP server (stdio transport)."""
    from .server import main as server_main
    server_main()


if __name__ == "__main__":
    main()
