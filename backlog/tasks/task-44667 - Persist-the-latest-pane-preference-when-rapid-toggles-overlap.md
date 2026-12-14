---
id: TASK-44667
title: Persist the latest pane preference when rapid toggles overlap
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - tui
dependencies: []
references:
  - 'tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py:338-365'
  - 'tldw_chatbook/UI/Screens/home_screen.py:986-1024'
  - 'tldw_chatbook/UI/Screens/library_screen.py:21159-21180'
  - 'tldw_chatbook/UI/Screens/library_screen.py:21208-21214'
  - 'tldw_chatbook/config.py:6927-6948'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-13 (P2) on dev f6f6e6c5a4.

Independent preference workers can write stale whole-subsection snapshots. An Artifacts probe gated the first close save, completed the later open save, then released the close. The mounted pane remained open while its saved value became closed. Home and Library use the same writer pattern. The bool-returning save API also reports failure without raising.

Source evidence

- tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py:338-365
- tldw_chatbook/UI/Screens/home_screen.py:986-1024
- tldw_chatbook/UI/Screens/library_screen.py:21159-21180,21208-21214
- tldw_chatbook/config.py:6927-6948

Existing work checked

Searched pane preference races and rail persistence order. Watchlists already coordinates writes in watchlists_collections_screen.py:3661-3752.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rapid inverse toggles leave the latest choice persisted across remount for Artifacts, Home and Library.
- [x] #2 A shared writer or equivalent consistent ordering keeps unrelated preference values and flushes at the appropriate lifecycle boundary.
- [x] #3 Tests force out-of-order completions and exercise false-return failure handling.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Library_Modules/library_artifacts_controller.py and add or run the focused regression before modifying production code.
2. Rapid inverse toggles leave the latest choice persisted across remount for Artifacts, Home and Library.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Tests force out-of-order completions and exercise false-return failure handling.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
30 focused tests and 291 inventory architecture checks passed. The six final ordering/shutdown/error tests pass. Mounted Home, Library and Artifacts preserve successive pane preferences, False and raised saves issue a warning, private exception text stays out of the log, and shutdown waits for outstanding writes. [Implementation PR #3961](https://github.com/rmusser01/tldw_chatbook/pull/3961).

CI verification on December 3. The Library route-focus regression now isolates the shared config write, which both the previous controller and the app-owned writer use. The mounted F1, Artifacts and F6 journey passed on current dev and the corrected PR. Disabling the bound-route check made the focus assertion fail. Both affected suites passed all 20 tests. https://github.com/rmusser01/tldw_chatbook/commit/480e3975a1c7f94c9555f6fe5292593609182be0

The refreshed CI head cdf471a8a2 has the identical source tree as the corrected test merge. The seven-file diff selects 21 smoke targets. The earlier event used a stale base and omitted the pane preference suite and 14 Library focus cases. The CI triage section links both comparisons and the replacement run.

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/UI/test_pane_preference_ordering.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
