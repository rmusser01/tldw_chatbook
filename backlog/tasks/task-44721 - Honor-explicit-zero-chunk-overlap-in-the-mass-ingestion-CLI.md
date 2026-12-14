---
id: TASK-44721
title: Honor explicit zero chunk overlap in the mass-ingestion CLI
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:42'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'Helper_Scripts/Mass-Ingestion/mass_ingest.py:308'
  - 'tldw_chatbook/Local_Ingestion/local_file_ingestion.py:1793'
  - Tests/Local_Ingestion/test_local_file_ingestion.py
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit mass-zero (P2).

The CLI tests the truthiness of args.chunk_overlap. A real invocation with --chunk-method words --chunk-size 200 --chunk-overlap 0 on 640 words returned success with seven overlapping chunks. The service defaulted back to 100 when the CLI omitted zero; four disjoint chunks were requested.

Distinguish an omitted overlap from integer zero at the CLI boundary and keep range validation separate.

Related work and boundaries

The chunking engine is vendored. The value is already lost upstream of its adapter.

Evidence locations

- Helper_Scripts/Mass-Ingestion/mass_ingest.py:308
- tldw_chatbook/Local_Ingestion/local_file_ingestion.py:1793
- Tests/Local_Ingestion/test_local_file_ingestion.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit zero produces four disjoint chunks for the 640-word fixture and every original word occurs once across the chunks.
- [x] #2 Omitted overlap retains the configured default. Positive overlap and invalid CLI values follow the documented behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/078-chunking-template-convergence.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Helper_Scripts/Mass-Ingestion/mass_ingest.py and add or run the focused regression before modifying production code.
2. Distinguish an omitted overlap from integer zero at the CLI boundary and keep range validation separate.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Omitted overlap retains the configured default. Positive overlap and invalid CLI values follow the documented behavior.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Nine checks passed. Separate CLI and app processes agreed on profile and explicit database paths. A 640-word zero-overlap input produced four disjoint stored chunks. [Implementation PR #3925](https://github.com/rmusser01/tldw_chatbook/pull/3925).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Local_Ingestion/test_mass_ingest_cli.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
