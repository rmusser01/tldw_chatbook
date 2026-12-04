---
id: TASK-44662
title: Require terminal success before Ollama Lab reports completion
status: In Progress
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-03 04:36'
labels:
  - code-audit
  - ollama
dependencies: []
references:
  - 'tldw_chatbook/Local_Inference/ollama_model_mgmt.py:132-171'
  - >-
    tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events_ollama.py:637-651
  - >-
    tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events_ollama.py:754-769
  - >-
    tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events_ollama.py:826-840
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-08 (P2) on dev f6f6e6c5a4.

An HTTP 200 response that ends after one progress line, or before any valid line, is treated as successful by the streaming helper. A recording session reproduced the result for an interrupted response format. Pull, Create and Push display completion based on the absence of an error.

Source evidence

- tldw_chatbook/Local_Inference/ollama_model_mgmt.py:132-171
- tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events_ollama.py:637-651,754-769,826-840

Existing work checked

Searched Ollama false success, terminal record, incomplete responses and truncation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Pull, Create and Push complete only on their defined terminal success record.
- [ ] #2 Empty, truncated, malformed and explicit error responses produce stable user-visible failure and release the response.
- [ ] #3 Streaming progress and non-streaming response contracts continue to work.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Local_Inference/ollama_model_mgmt.py and add or run the focused regression before modifying production code.
2. Pull, Create and Push complete only on their defined terminal success record.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Streaming progress and non-streaming response contracts continue to work.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
23 Ollama management and destination tests passed. Pull, Create and Push require terminal success and close the response for progress-only, empty, malformed and explicit-error streams. [Implementation PR #3941](https://github.com/rmusser01/tldw_chatbook/pull/3941).
<!-- SECTION:NOTES:END -->
