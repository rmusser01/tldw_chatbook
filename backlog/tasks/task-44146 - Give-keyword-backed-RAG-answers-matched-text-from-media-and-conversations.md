---
id: TASK-44146
title: Give keyword-backed RAG answers matched text from media and conversations
status: Done
created_date: 2026-12-02 16:50
priority: high
references:
- tldw_chatbook/Library/library_local_rag_search_service.py
- tldw_chatbook/Library/library_rag_answer_service.py
- tldw_chatbook/UI/Views/RAGSearch/search_handoff.py
- tldw_chatbook/Media/local_media_reading_service.py
updated_date: 2026-12-02 19:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LIB-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Select media or conversations in a keyword-backed RAG Answer and query a fact in their bodies. Rows count as available evidence and trigger a provider request, but the provider receives only the media type or message count. It cannot ground an answer in the matching body, even when the answer is present verbatim.

Reached through Library → Search/RAG → RAG Answer on the BM25-only profile → keyword search → build_library_rag_evidence_bundle → answer provider.. Affected code is _media_row:1747; _conversation_row:1759; _search_plain_profile:563; generate_library_rag_answer:714.

Evidence (measured). library-keyword.json: real SQLite FTS returned a chat containing 'The laboratory lotus weighed exactly 43.28 milligrams.' plus matching media. Its cited evidence snippet was 'Matched conversation · 1 message'; every media reference said 'Matched media · document'. The keyword-only route sent one request to a local recording provider; its staged snippets excluded the fact. The media leg also issued 5/20/50 read-it-later PK selects for 5/20/50 hits, all fields discarded by _media_row.

Smallest improvement. Return bounded matching text with stable source identity from the keyword seams and format the prompt from those excerpts. A narrow batch projection can avoid loading unrelated saved-state/provenance decorations.

Related work. Searched snippets/excerpts, 'Matched media', 'Matched conversation', ground/evidence terms, archived tasks. TASK-2376 (Done) explicitly limited its repair to direct reader-to-Console handoffs and retained RAG behavior. TASK-407 concerns media dedup, and TASK-249 introduced RAG Answer. No matching keyword-answer repair.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each source class, a distinctive fact in a non-title match appears in the actual grounded-answer prompt and the associated citation opens the correct source.
- [x] #2 Excerpts are bounded, markup-safe and scope-correct; a metadata-only result is distinguished from substantive evidence and cannot alone trigger a fact-based answer.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/288-invest-in-local-rag-mirroring-tldw-server.md. Restore bounded keyword evidence using the existing local RAG service and source identities. Verify the submitted answer prompt, metadata-only abstention and citation IDs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The real SQLite media and conversation search now return bounded, match-centered plain text. The grounding provider receives eligible source facts, and a title-only media hit remains browsable without enabling an unsupported answer. Existing evidence validation and source navigation retain the original identities. The search and answer modules passed 139 focused tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
