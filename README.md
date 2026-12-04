# synapse

GraphRAG MCP server over Obsidian-style markdown vaults. The read layer
for accumulated knowledge.

## What it is

An MCP server that exposes a knowledge graph over a markdown vault.
Given a query, it returns ranked notes by combining vector similarity
with graph proximity. Notes that connect to other strong matches get a
cluster-reinforcement boost; the top results' neighbors join the pool
with discounted scores.

## Why

Most RAG over personal knowledge bases is intellectually useless because
vector search alone optimizes for semantic similarity, not for the
relationships you actually built into your notes. Wikilinks, frontmatter
tags, and shared metadata encode structure that pure embeddings throw away.

Synapse uses the structure you already have. It builds a graph from
wikilinks and frontmatter (no LLM extraction, no token spend at index
time), embeds note content with a local Ollama model, then blends the
two signals at query time.

## Status

**Phase 1 (shipped):** indexer, NetworkX graph, ChromaDB vector store,
hybrid retriever with cluster reinforcement and graph expansion, two MCP
tools (`search_vault`, `get_note`), CLI for index/query/stats/serve.

**Phase 2 (this commit):** four more MCP tools — `get_neighbors`,
`find_path` (weighted by edge kind), `cluster_summary` (centrality +
bridge analysis), `recent_activity` (pure metadata, no embeddings).
Graph-mtime reload so `synapse index` runs are picked up by a running
MCP server without restart.

**Phase 3:** BGE reranker for retrieval quality lift.

**Phase 4:** wire-up with [Agent_dream_cycle](https://github.com/SimonsonM/Agent_dream_cycle)
deep-research phase and [lumen](https://github.com/SimonsonM/lumen) room
synthesis.

## Architecture

```
vault (markdown files)
  │
  │  indexer (mtime-based incremental)
  ▼
notes ── frontmatter + wikilinks ──▶ graph (NetworkX)
  │
  │  ollama nomic-embed-text
  ▼
ChromaDB (vector store)

query ──▶ hybrid_search (vector + graph) ──▶ ranked results
```

## Install

```bash
git clone https://github.com/SimonsonM/synapse
cd synapse
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Requires Ollama with nomic-embed-text pulled:
ollama pull nomic-embed-text
```

## Usage

```bash
# Index your vault (default: ~/vault)
synapse index

# Query
synapse query "AVISE prompt injection security framework"

# Stats
synapse stats

# Run as MCP server (stdio)
synapse serve
```

Configure via env:

```bash
SYNAPSE_VAULT=~/my-vault              # default: ~/vault
SYNAPSE_STATE=~/.synapse              # default: ~/.synapse
SYNAPSE_EMBED_MODEL=nomic-embed-text  # default: nomic-embed-text
SYNAPSE_CHROMA_PATH=~/.synapse/chroma  # default: $SYNAPSE_STATE/chroma
OLLAMA_BASE_URL=http://localhost:11434
```

If search misses notes you know are in the vault, run `synapse index --force` once. Versions before Dec 2026 could mark notes as indexed without embedding them (when the MCP server started before the first index, or when Ollama failed partway through).

## MCP integration

Add to your Claude Desktop config (`~/.config/Claude/claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "synapse": {
      "command": "/path/to/synapse/.venv/bin/synapse",
      "args": ["serve"],
      "env": {
        "SYNAPSE_VAULT": "/home/you/vault"
      }
    }
  }
}
```

Six tools exposed (Phases 1 + 2):

- `search_vault(query, k=10)` — hybrid vector + graph retrieval
- `get_note(path)` — fetch a specific note's content
- `get_neighbors(path, depth=1, edge_kinds="")` — graph neighbors,
  optionally filtered by edge kind (wikilink, shared_tag, shared_room,
  shared_track). Comma-separated kind filter.
- `find_path(from_path, to_path)` — shortest weighted path between two
  notes. Edge weights encode preference: wikilink (1.0) > shared_room
  (1.5) > shared_track (2.0) > shared_tag (3.0). Returns the chain of
  hops with via_kind for each.
- `cluster_summary(query, k=8)` — runs hybrid retrieval, induces a
  subgraph from candidates + neighbors, returns central nodes (degree),
  bridge nodes (betweenness), and sub-clusters (connected components).
  Evidence-only — no LLM in the loop.
- `recent_activity(days=7, types="", k=30)` — pure metadata query over
  stored mtimes. Optional comma-separated note-type filter. The tool
  for "what have I been working on lately?" — no content keywords
  needed.

## Limitations (Phase 1)

- No reranker yet — Phase 3 will add BGE for ~30% retrieval quality lift.
- Graph rebuilds in full on every `synapse index` run. Acceptable for
  vaults under ~10K notes; will become incremental in a later phase.

## Related

- [`SimonsonM/v01d`](https://github.com/SimonsonM/v01d) — installs and
  configures the broader stack this is part of
- [`SimonsonM/lumen`](https://github.com/SimonsonM/lumen) — session-scoped
  memory; writes lumen-session notes that synapse indexes
- [`SimonsonM/Agent_dream_cycle`](https://github.com/SimonsonM/Agent_dream_cycle)
  — nightly research agent; writes paper notes that synapse indexes

See [`DECISIONS.md`](DECISIONS.md) for design rationale.

## License

MIT.
