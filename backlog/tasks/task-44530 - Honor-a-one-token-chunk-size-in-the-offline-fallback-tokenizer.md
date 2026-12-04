---
id: TASK-44530
title: Honor a one-token chunk size in the offline fallback tokenizer
status: Done
created_date: 2026-12-02 18:22
priority: low
references:
- tldw_chatbook/Chunking/token_chunker.py
- tldw_chatbook/Chunking/__init__.py
updated_date: 2026-12-02 19:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding LX-03 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Use the supported fallback tokenizer with nonempty text, max_tokens=1 and overlap_tokens=0, including installations without the optional transformers tokenizer. The smallest admitted chunk size fails for offline package consumers with a range() error.

Reached through The tldw_chatbook.Chunking package exports TokenBasedChunker and create_token_chunker. Consumers can invoke chunk_by_tokens directly. Internal Chunk_Lib call sites use this object for token counting, so this is a public Python API defect.. Affected code is TokenBasedChunker.chunk_by_tokens and _chunk_by_word_approximation.

Evidence (measured). library_extra_probes.py constructs create_token_chunker and selects its real FallbackTokenizer. With 'one two three', max_tokens=2 yielded three single-word chunks. max_tokens=1 raised ValueError('range() arg 3 must not be zero'). The guard accepts 1 but int(1 * 0.75) produces zero chunk size and zero stride.

Smallest improvement. Ensure the approximation always makes forward progress for admitted positive limits while retaining overlap validation and token-counter compatibility.

Related work. Searched Backlog including completed and archive by token_chunker.py, TokenBasedChunker, chunk_by_tokens, approx_max_words and word-based approximation, plus the original module audit. No issue covers the one-token fallback.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A real fallback tokenizer given three words and max_tokens=1 returns a sequence of nonempty chunks that reconstructs the words without an exception.
- [x] #2 Cover empty text, max_tokens=2, and an overlap equal to the limit, preserving current rejection for invalid overlap.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Reproduce the smallest valid offline size, preserve overlap validation, and check empty and two-token controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Clamp the offline word estimate to one word for positive token budgets. The public tokenizer now reconstructs all three words at a budget of one, preserves the two-token result, and rejects invalid overlap. All 10 chunking regressions pass and changed files pass Ruff lint and formatting.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
