# Design decisions

## Why a graph, not just vectors

Vector search over a personal knowledge base is intellectually useless
beyond a certain scale. It optimizes for "semantically near" but throws
away the structure you spent time building — wikilinks, tags, shared
frontmatter. Asking "how does X relate to Y" returns notes with similar
words, not notes with actual relationships.

The graph encodes the structure that's already there. Vector similarity
is one signal. Graph proximity is another. Combining them is what works.

## Why structure-first, not LLM-extracted entities

LightRAG, microsoft/graphrag, and most newer GraphRAG tools use an LLM
to extract entities and relationships from note bodies. That's powerful
when input is unstructured prose. But:

- It's expensive: every note costs tokens at index time
- It's non-deterministic: same input, different graph
- It's noisy: extracted entities need cleanup
- It throws away structure you already have

Synapse uses wikilinks (already there) plus frontmatter (already there).
The graph that emerges *is* your taxonomy. Zero LLM cost at index time.
LLM extraction can be added later as an optional augmentation pass.

## Why NetworkX, not Neo4j

Personal vaults are small — 10K to 100K nodes for years of notes.
NetworkX in-memory handles that easily. Neo4j would mean a daemon, a
schema, and a separate DSL. Adds infrastructure for a problem you don't
have.

If a vault ever outgrows NetworkX (it won't), the swap is contained to
one module.

## Why ChromaDB

Already in the stack (Lumen uses it). One fewer dependency to learn or
maintain. Same canonical-store-vs-projection pattern as everything else
— vault is the source of truth, ChromaDB is the index.

## Why nomic-embed-text via Ollama

Local, free, no API spend. Already in the stack. 768-dim, fast on CPU,
designed for retrieval. Stays under typical worker timeouts on modest
hardware.

The retrieval quality difference between nomic-embed-text and OpenAI's
text-embedding-3-small is real but not large. For a personal vault
where privacy and cost matter more than the last 5% of recall, local
wins.

## Why mtime-based incremental indexing

The naive approach (re-embed everything) burns compute and slows down
every index. The next-step-up (file hashing) is more correct but more
expensive than mtime, which is good enough for the failure mode that
matters (someone edited a file, we want the new content embedded).

Edge case: editing a file's mtime without changing content triggers a
re-embed. That's fine — re-embedding is cheap and idempotent.

## Why dangling nodes

When a wikilink points at a note that doesn't exist (yet), most
GraphRAG systems drop the edge. We keep it as an edge to a placeholder
"dangling" node.

This matters because the dangling targets are concepts you've referenced
but haven't yet noted. They're a roadmap of what you almost-know. A
later tool could surface high-traffic dangling nodes as "you keep
mentioning this — write the note?"

## Why hybrid scoring is additive, not multiplicative

Multiplicative (vector × graph) over-penalizes notes with weak vector
scores even if they're graph-central. Additive lets a strong graph
signal rescue a borderline vector match, which is the cluster
reinforcement effect we want.

The downside is that the score range isn't bounded — graph_boost can
push scores above 1.0. That's documented in the result schema and not
a problem in practice.

## Why no LLM in the retrieval path

Synapse returns evidence. The calling LLM (Claude Desktop, Claude Code,
Dream Cycle's research phase) does the synthesis. This keeps Synapse
fast, deterministic, and auditable, and lets each calling context apply
its own reasoning style to the retrieved material.

## Open questions

- Whether to add LLM-extracted entity augmentation as Phase 5 (probably
  yes, optional, off by default)
- Whether `find_path` should rank paths by edge weight (probably yes,
  weighted by edge kind: wikilink > shared_room > shared_tag)
- Whether to support multiple vaults (probably no — keep it one-vault,
  let users run multiple servers if they need)


## Why edge weights for path-finding (Phase 2)

`find_path` would be misleading without weighted edges. shared_tag is a
weak signal — two unrelated notes can share the same generic tag — so a
shortest path that prefers shared_tag hops produces meaningless chains.

The weights:

  - wikilink: 1.0  (explicit author intent)
  - shared_room: 1.5  (specific Lumen-session context)
  - shared_track: 2.0  (specific Dream Cycle track)
  - shared_tag: 3.0  (generic, often noisy)

Lower is preferred. The path-finder collapses MultiDiGraph parallel
edges to the lowest-weight one, then runs NetworkX shortest_path with
weight='weight'. Total weight is returned alongside the path so the
caller can judge path quality at a glance.

## Why cluster_summary returns structure, not narrative (Phase 2)

The temptation: have cluster_summary call an LLM to write a paragraph
summarizing what the cluster represents. That would be more immediately
useful but reintroduces the LLM at query time, which we explicitly
chose to avoid in Phase 1.

Returning structure (central nodes, bridges, sub-clusters) lets the
calling LLM (Claude Desktop, Claude Code, Dream Cycle's research phase)
do the synthesis. It can apply its own style, weight different signals,
and integrate the cluster info with whatever else it's working on.
Synapse stays evidence-only and deterministic.

## Why recent_activity is metadata-only (Phase 2)

Generic temporal queries ("what have I been working on") have no
content keywords, so vector retrieval handles them poorly. They also
don't need vector retrieval — the answer is "look at the most recent
mtimes." Building a separate code path that touches only the graph
(which already stores mtimes from indexing) is faster, cheaper, and
more correct than trying to coerce vector search into doing temporal
reasoning.

Same principle applies to type filtering: the graph nodes already carry
note_type, so filtering is a single comprehension. No need to push
type into a vector store metadata filter.

## Why graph state mtime-reloads in the running server (Phase 2)

The Phase 1 server cached the graph indefinitely. When `synapse index`
re-ran, the running MCP server still served the stale graph until
restart. That's a real foot-gun.

Phase 2 stat()'s the graph pickle on every `_ensure_loaded()` call and
reloads if the on-disk mtime is newer than the cached copy. The check
is cheap (a single stat call), and reloading happens only when needed.
