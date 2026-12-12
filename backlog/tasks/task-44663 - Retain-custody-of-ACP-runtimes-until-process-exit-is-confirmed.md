---
id: TASK-44663
title: Retain custody of ACP runtimes until process exit is confirmed
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - process-lifecycle
dependencies: []
references:
  - 'tldw_chatbook/ACP_Interop/runtime_process.py:168-175'
  - 'tldw_chatbook/ACP_Interop/runtime_process.py:193-203'
  - 'tldw_chatbook/ACP_Interop/runtime_process.py:266-299'
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-09 (P2) on dev f6f6e6c5a4.

When both terminate and kill waits time out, stop drops the process handle despite the last observation that the process had not exited. A fake Popen verified the manager exposed Launch, hid Stop, and had no handle to the unreaped child.

Source evidence

- tldw_chatbook/ACP_Interop/runtime_process.py:168-175,193-203,266-299

Existing work checked

TASK-60.4.1 is the original process-lifecycle work. Searched ACP timeout, reap, stop and restart follow-ups.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A timed-out child remains owned, visible and actionable until it exits.
- [x] #2 The manager prevents a second launch and supports retrying cleanup while the prior process is still alive.
- [x] #3 Deterministic tests cover two timeouts, later exit, and a successful replacement launch.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/ACP_Interop/runtime_process.py and add or run the focused regression before modifying production code.
2. A timed-out child remains owned, visible and actionable until it exits.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Deterministic tests cover two timeouts, later exit, and a successful replacement launch.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All eight ACP process tests passed, including a real child and deterministic repeated timeouts, later exit and a successful replacement launch. [Implementation PR #3940](https://github.com/rmusser01/tldw_chatbook/pull/3940).

On December 12, 2026, verified the fix delivered by [#4001](https://github.com/rmusser01/tldw_chatbook/pull/4001) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/ACP/test_runtime_process.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
