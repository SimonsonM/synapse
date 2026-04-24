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

    # Indexer
    click.echo("scanning vault…")
    changed, removed = index_vault(vault, cache_path, force=force)
    click.echo(f"  changed: {len(changed)}  removed: {len(removed)}")

    # Embeddings
    embedder = OllamaEmbedder()
    if not embedder.health():
        raise click.ClickException("Ollama not reachable — start it and retry")

    store = VectorStore()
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
    store = VectorStore()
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
    store = VectorStore()
    click.echo(f"embeddings: {store.count()}")


@main.command()
def serve():
    """Run the MCP server (stdio transport)."""
    from .server import main as server_main
    server_main()


if __name__ == "__main__":
    main()
