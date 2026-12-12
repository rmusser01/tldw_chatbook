---
id: TASK-44661
title: Detach nested Chatbook registry metadata at public boundaries
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - chatbooks
dependencies: []
references:
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:158-164'
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:175-202'
  - 'tldw_chatbook/Chatbooks/local_chatbook_service.py:284-311'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-07 (P2) on dev f6f6e6c5a4.

CRUD results share nested metadata containers with the warm registry cache. Mutating a returned list changed later reads while on-disk JSON retained the old value. Creating an unrelated Chatbook then silently persisted the unrequested mutation.

Source evidence

- tldw_chatbook/Chatbooks/local_chatbook_service.py:158-164,175-202,284-311

Existing work checked

Searched nested metadata, result aliasing, detached registry snapshots and existing shallow-copy tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Mutations to an input payload or returned nested metadata cannot affect later reads or files.
- [x] #2 Explicit edits retain supported nested metadata and provenance behavior.
- [x] #3 A public API test validates the returned data, warm cache, unrelated write and reopened persisted state.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/172-library-artifacts-browse-and-navigation.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Chatbooks/local_chatbook_service.py and add or run the focused regression before modifying production code.
2. Mutations to an input payload or returned nested metadata cannot affect later reads or files.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A public API test validates the returned data, warm cache, unrelated write and reopened persisted state.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All nine local registry tests passed, including fresh-reader verification after nested input/result mutation. The additional snapshot suite had one separate bundle-validation failure. [Implementation PR #3927](https://github.com/rmusser01/tldw_chatbook/pull/3927).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Chatbooks/test_local_chatbook_service.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
