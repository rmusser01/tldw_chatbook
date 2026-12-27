# RAG pipeline: chunking, embedding, retrieval, grounded answers

This document describes the RAG stack: the shared RAG service (embeddings + vector store + chunking + cache + search legs), hybrid retrieval and reranking, the Library's four-seam keyword search and grounded answer generation, incremental indexing off ingestion, and the failure/honesty model.

## Authoritative files

| File | Role |
| --- | --- |
| `RAG_Search/ingestion_indexing.py` | The only constructor of the shared service (`get_shared_rag_service`), the daemon `IngestionIndexer`, post-ingest hooks, `backfill_semantic_index()` |
| `RAG_Search/simplified/rag_service.py` | `RAGService` — `index_batch_optimized`, `search`, `_semantic_search`, `_keyword_search` (per-DB sub-legs), `_hybrid_search`, `_fuse_hybrid_results`, `_chunk_document` |
| `RAG_Search/simplified/enhanced_rag_service.py` / `_v2.py` | `EnhancedRAGServiceV2` — the runtime class; adds reranking + experiment tracking |
| `RAG_Search/simplified/rag_factory.py` | `create_rag_service(profile, config)` — must receive the full profile or reranking config is lost |
| `RAG_Search/simplified/config.py` | `RAGConfig` (embedding/vector-store/chunking/search sections); hybrid constants |
| `RAG_Search/state_paths.py` | Live Chroma/profile directory resolution without importing optional RAG/ML services; legacy getters delegate to this owner |
| `RAG_Search/simplified/vector_store.py` | `VectorStore` Protocol, `ChromaVectorStore`, `InMemoryVectorStore`, `create_vector_store` |
| `RAG_Search/simplified/embeddings_wrapper.py` + `Embeddings/Embeddings_Lib.py` | `EmbeddingsServiceWrapper` over `EmbeddingFactory` — exactly two providers: local HuggingFace transformers and OpenAI API |
| `RAG_Search/chunking_service.py` | `ChunkingService` — the only door from RAG into `Chunking/` |
| `DB/RAG_Indexing_DB.py` | `RAGIndexingDB` — incremental-indexing **state** DB (not the vector store) |
| `RAG_Search/reranker.py` | Reranker families incl. `CrossEncoderReranker` (local model reranking) |
| `RAG_Search/fusion.py` | RRF + interleaving used by the Library keyword merge |
| `RAG_Search/scope_evidence.py` | Console/chat retrieval scope resolution, prompt-boundary evidence authorization and citation capture. Receives the `storage` and `workspace` slices and the citation trace repository, never the app; `Event_Handlers/Chat_Events/chat_rag_events.py` is its event wiring (ADR-250) |
| `Chat/rag_scope.py` | Scope contracts and immutable request-session identity. Console evidence wiring captures that identity before loading the optional evidence service on a worker; capture and authorization then run on the owning loop. `scope_evidence` retains the identity exports for existing consumers. |
| `RAG_Search/pipeline_builder_simple.py` | `execute_pipeline`, the built-in pipelines and their search entry points (`perform_plain_rag_search` and the semantic and hybrid variants). Only `RAG_Search/pipeline_loader.py` calls them, and nothing in production imports the loader |
| `Library/library_local_rag_search_service.py` | The Library Search/RAG canvas backend: four keyword seams + semantic leg |
| `Library/library_rag_answer_service.py` | `generate_library_rag_answer()` — grounded answer generation |

## Search flow (user query → cited answer)

1. **Library canvas**: the user picks Search vs RAG Answer mode and source scopes (notes / media / conversations / prompts).
2. **Search mode (keyword)**: the Library service runs four FTS seams (media DB FTS, ChaCha notes FTS, conversations FTS, prompts FTS). Each seam reports `SeamState` AVAILABLE/UNAVAILABLE/FAILED; failed seams are excluded **and disclosed** ("N seams failed — results exclude them") rather than silently returning zero. The seams merge via `fusion.interleave_rankings`.
3. **RAG Answer mode**: retrieval follows the active RAG profile's `default_search_mode` (plain → keyword path; semantic → vector; hybrid → both legs with scope pushed into both).
4. **Engine**: `EnhancedRAGServiceV2.search` → `RAGService.search`: scope allowlist frozen; incompatible scoping kwargs raise `ValueError` rather than being ignored; cache lookup keyed on query/type/top_k/filters/scope **and the resolved fusion params** (else different `rrf_k` values share stale entries).
5. **Semantic leg**: async query embedding, then vector search with citations (a multi-entry allowlist becomes one store query per entry, merged by score).
6. **Hybrid leg**: each leg fetches `top_k × hybrid_pool_multiplier`; the keyword leg's per-DB sub-legs use strict implicit-AND FTS MATCH with per-row prefix/OR fallback (row-stamped `fts_match` provenance); fusion is RRF (default alpha 0.7 vector, k=5).
7. **Rerank (optional)**: reranking can never fail a search — construction failure, exception, or degraded outcome tags the result `reranking_skipped`/`reranking_degraded` and returns the unreranked base. Outcome counts come from this call, not the shared reranker singleton.
8. **Answer**: the canvas renders the Answer region **above** the evidence rows. `generate_library_rag_answer` builds an evidence bundle; with no citable references it returns `no_evidence` **without any provider call**; otherwise exactly one `chat_api_call` (max_tokens 1200, 6000 for reasoning-typed models, temperature 0.2) under an honesty-contract system prompt; citations validate against the evidence grammar shared with Console cited answers; the whole body never raises into the calling worker.
9. **Unavailability is honest**: "RAG unavailable" surfaces a recovery state with the `pip install "tldw_chatbook[embeddings_rag]"` instruction; "Index empty" points at ingest/backfill.

Library RAG Answer resolves the DeepSeek credential through the same provider readiness check as Console immediately before dispatch. The credential goes directly to the provider request and stays out of the panel state and answer record.

Console send-time retrieval calls `LibraryLocalRagSearchService.prewarm()` under a separate 60-second initialization budget before the existing 5-second search budget (`Chat/console_library_search.py`). Both initial preparation and explicit dispatch retry use these bounds; initialization failure/timeout remains a retrieval pause or retry refusal. `prewarm()` returns False when the runtime did not build, and the send then pauses at once instead of retrying the build inside the search budget; concurrent callers join the one shared build in flight (TASK-33621.20). While the search runs the run chip reads "Searching Library…" and Stop pauses the send (`library_retrieval_stopped`); cancelling the send itself still propagates. The enhanced public search does not forward `query_embedding` to the base search; a supplied non-None vector is rejected explicitly because that public base method computes its own embedding.

## Indexing flow (document → chunk → embed → store)

1. Ingestion fires a registered **post-commit** hook (`add_media_with_keywords` and the notes/conversation equivalents); a cheap availability gate (find-spec probe + the `[…rag.indexing] enabled` kill switch) runs first; hook errors are swallowed — ingestion is never affected.
2. Entry builders produce documents `{id: "media_<id>", content, title, metadata}` for media, notes, and conversations.
3. The daemon `IngestionIndexer` queues row references for file-backed media and reads their current bodies on its worker thread, one batch at a time. Thread-private in-memory databases submit snapshots. Each batch uses the same worker event loop and isolates failures.
4. Within each uninterrupted set of writes, retain the newest revision per source and the last submission on a timestamp tie. A removal separates writes from a later restore. Per item: skip when `RAGIndexingDB.needs_reindexing` is false (last-modified unchanged); best-effort `delete_document` first (Chroma `add` upserts-by-id-keeping-old); then `index_batch_optimized`; on success only the search cache clears (the embedding cache survives); the whole batch is marked indexed in one transaction.
5. Inside the service: chunking runs on a dedicated thread pool → `ChunkingService` → `Chunk_Lib.improved_chunking_process` → the vendored `Chunking/engine/` `Chunker` (legacy validation: size>0, 0≤overlap<size; flat `start_char/end_char/word_count/chunk_index` contract with rich metadata).
6. Embed: local transformers (cache dir `<user_data_dir>/models/embeddings`) or OpenAI API (model prefixed `openai/`); circuit breaker and memory metrics wrap it.
7. Store: Chroma collection names are config-fingerprinted (an embedding-model or config change opens a different collection); a legacy `default` collection is adopted.
8. Incremental state lives in `<user_data_dir>/rag_indexing.db` (`indexed_items` keyed `(item_id, item_type)` with `last_modified`; WAL, thread-local connections). Vectors live in ChromaDB; source content stays in the media/ChaCha DBs.
9. Backfill reconciles tracked-but-deleted media, then batches the selected sources. The CLI opens the same installation owner as the application and requires a positive source page size. The incremental skip makes reruns resumable.

## Chunking Lab sample imports

`UI/Screens/chunking_lab_screen.py` owns sample-file and explicit-excerpt reads; `UI/Chunking_Lab_Modules/sample_region.py` tracks accepted editor changes before their messages bubble. Each read is bound to its originating session, sample identity, request and editor revision. The existing canonical edit queue checks that authority before computation and immediately before publication, so a later edit, clear or file selection keeps its text and Undo baseline. Sample echoes also preserve accepted sample keys whose Changed message has not reached the screen yet. The edit consumer owns its final echo of the sample and the configuration fields: a competing same-session status render cannot supersede it, because that render may defer both while the consumer is running. Session identity, current targets, input generations, sample editor revisions and queued edits still gate publication; background guarded/save-status updates continue during preparation. Revision counts (`RevisionCounter`) cover the sample and JSON editors (TASK-47537) and every configuration Input and the method picker (TASK-47538): a render leaves the fields alone until the screen has handled each accepted change. A configuration field's count travels on its change message, because one read when the message is handled may already include the next key.

The same counts tell `drain_edits` what to wait for before Run, Pin, Save, the Files / Recovery menu and leaving the Lab use the draft (TASK-47541). It waits until the screen has handled every accepted change, for at most `EDIT_WAIT_TURNS` turns of 10 ms. After `EDIT_NOTICE_TURNS` the message line says that the Lab waits. At the limit an action does nothing and the message line names the fields. Only Export recovery goes on, without the change, and says so: it is the way out when saving fails as well. Once the change arrives, the next render takes such a message back. Leaving is refused, with the reason, and a later leave goes without the changes the user was told about, without waiting again, so a stuck change cannot keep the user in the Lab. A leave that was already queued when the reason appeared (a second Escape, say) starts within `REFUSAL_READ_SECONDS` and is refused too. An edit that arrives while the Lab is being left is applied like any other. `_settle_edits` applies only the edits the screen already has. Cancel, Retry, unmounting and the step after an action's own edit use it, because they must not wait for a change or fail over one.

Untouched reads retain exact text and provenance. Missing, oversized or invalid UTF-8 input keeps authored state and the existing SQLite recovery path. This follows ADR-118/033; TASK-36695 adds mounted controls for both read kinds, queued delivery and recovery.

## Rerankers

Families: cross-encoder (local, offline — loads with `local_files_only=True`; a missing model degrades to retrieval order rather than downloading mid-search; a chat-model name in the config falls back to a measured default), plus pointwise (one scoring request per candidate), pairwise (repeated comparison requests while merging), and listwise (one ranking request per search). These counts describe uncached scoring/ranking operations before retries; pointwise caching can avoid requests and `top_k_to_rerank` caps the pool. Construction is via `create_reranker_from_config`; the profile must carry the reranking section or rerankers silently disappear (see gotchas).

## Config keys

- `[rag.service] profile` — default `hybrid_basic`; profiles: bm25_only / vector_only / hybrid_basic / hybrid_enhanced / hybrid_full.
- `[AppRAGSearchConfig.rag.<section>]` — `vector_store` (type/persist_directory, `auto` resolves chroma-with-deps else in-memory), `indexing` (`enabled` kill switch), `retriever` (`hybrid_alpha`), search/cache keys.
- `[Embeddings]` — `embedding_provider` (default openai), `embedding_model` (default text-embedding-3-large; dataclass default for local profiles `mxbai-embed-large-v1`), `onnx_model_path`, `chunk_size`/`overlap` (defaults 400/100 words), api url/key.
- Dataclass defaults: top_k 10, inline citations on, cache TTL 3600 s, `hybrid_alpha` 0.7, `rrf_k` 5, pool multiplier 2.

Protected-file checks use the lightweight `RAG_Search/state_paths.py` accessors; they do not initialize the optional RAG runtime to locate its state. The existing getters in `simplified/config.py` and `config_profiles.py` retain their no-argument APIs and live configuration/user-data seams. Chroma priority remains `RAG_PERSIST_DIR` → current vector-store setting → legacy Chroma setting → user-data `chromadb`; profiles remain user-data `rag_profiles`. Resolution is live, with no new directory cache or change to sensitive-path memoization. [ADR-357](../../backlog/decisions/357-lightweight-rag-state-path-resolution.md) records the import boundary and compatibility requirements.

Ordinary Backfill tracks progress for each native Chroma collection UUID. Previous unqualified receipts trigger a one-time rebuild. Conversation backfill compares a text-free message revision before opening the transcript and reads changed chats in complete chronological order without selecting attachment blobs. See [ADR-370](../../backlog/decisions/370-rag-collection-progress-and-complete-transcripts.md).

Keyword media and conversation results carry short excerpts centered on a matching body passage. Title-only media remains browsable and supplies no answer evidence. This projection avoids the saved-state queries used to decorate normal Media browsing.

## Boundaries

- `RAG_Search/simplified/` owns the engine; `RAG_Search/chunking_service.py` is the only door into `Chunking/`; `DB/RAG_Indexing_DB.py` owns incremental bookkeeping, not vectors.
- `ingestion_indexing.py` is the **only** constructor of the shared service (two-lock + generation design so a frozen UI can never hold the fast lock during a build).
- Media backfill and active-ID reconciliation share ascending primary-key
  pagination. Each page resumes after the last visited row, including a row
  that doesn't produce an index entry. Active and trash filters apply on every page.
- Native Notes backfill seeks most recent first by the stored modification
  timestamp and rowid. The iterator closes each SQLite cursor before yielding
  entries and advances from the last visited row even when its body is skipped.
- The Library service owns the four-seam keyword path and UI recovery states; answer generation deliberately lives outside it as a pure seam with an injected `chat` callable.
- `RAG_Search/simplified/search_service.py` exposes MCP-facing search that falls back to keyword FTS when the RAG runtime is unavailable (fallback rows carry `score: None`, never a fabricated 1.0).

Completed keyword searches retain a thread-affine SQLite pool until explicit
retirement. During local backup/recovery, `RuntimeMaintenance` closes this pool
owner only after all accepted RAG, Chroma and embedding work has settled. The
pool map lock covers construction through publication; the empty-map fast path
uses a nonblocking lock attempt. Cleanup runs on each pool's native thread,
then joins that thread before removing its map entry. The original remaining
deadline bounds the wait, while a retained task owns physical cleanup through
timeout or cancellation. Resume joins that task before reopening intake. A
failed or silently refused close retains the pool and executor and refuses
searches; it cannot silently replace the native owner (ADR-126).

## Console citation key readiness

`Chat/citation_key_first_use.py` separates finite owned SQLite snapshot and
publication callbacks from a retained key-only `Thread`/`Future`. First use
loads the original key; only an empty protected record set permits adoption
of a fresh unpublished key ID by an immediate identity compare-and-swap.
Original keys remain loadable with existing records. Repository readers use
the published identity/codec pair; transactional writer guards reject a stale
repository identity, including legacy migration journal writes.

Cancelling a key waiter does not physically cancel its OS keyring operation.
That worker owns no DB, UI or native lease and cannot publish state on its own.
An already-issued finite DB callback instead drains its actual outcome through
cancellation. An unused fresh key may remain as an inert keyring entry; no
opportunistic deletion or generic lifecycle service is introduced (ADR-024).

Console edits and forks await readiness before classifying cited owners and
recheck their original targets. Sources hydration waits for Textual's mounted
event before checking liveness, including eager worker scheduling. Authorization
shrink retains candidate ranks while prompt markers stay contiguous. Failed
capture sends only authorized unlabelled evidence without repair instructions;
this is a prompt guarantee, not removal of unsolicited model labels.

## Governing decisions and docs

ADR-288 (invest in local RAG mirroring tldw server), ADR-289 (plain-text vs FTS match boundary), ADR-024 (citation provenance and source resolution), ADR-003/030 (library RAG defaults, derived-index lifecycle). User guide: `Docs/User_Guide/library/search-and-rag.md`. QA evidence: `Docs/superpowers/qa/2026-08-14-rag-answer-first-query-hang/` (first-query stall — model load), `2026-08-17-cross-encoder/`, `2026-08-18-*` (merge tiering, granularity, prompts seam).

## Verified gotchas

1. `create_rag_service` must receive the whole profile; a bare `RAGConfig` silently disabled every reranker.
2. "Answer-first" means two different things in the docs: the QA dir name refers to the first-query stall; the UI meaning is the Answer panel rendered above Evidence.
3. Chroma `add` keeps existing ids — re-index paths must delete first.
4. Hybrid cache keys must include the **resolved** fusion params.
5. `SeamState` enum members are all truthy — compare with `is`, never truthiness.
6. Cross-encoder runs a local model; LLM strategies use the configured provider, which may also be local. Request counts depend on the strategy and candidate pool.

## Workspace folder keyword indexes

[Optional folder-bound indexes](./project-indexing.md) serve `fs_search_index` evidence inside explicitly admitted Console runs. They do not enter the Library's four search seams, create Media/Notes records, or alter saved Library controls/scopes. Keyword search requires no embeddings package. Optional per-folder semantic search uses a separately approved embedding destination and can be disabled without changing keyword or Library behavior; a missing optional package leaves keyword search available.
