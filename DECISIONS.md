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
