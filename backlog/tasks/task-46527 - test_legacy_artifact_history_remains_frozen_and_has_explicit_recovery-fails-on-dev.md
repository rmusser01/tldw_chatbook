---
id: TASK-46527
title: test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery fails on dev
status: Done
assignee: []
created_date: '2026-12-13 20:07'
updated_date: '2026-12-18 22:32'
labels:
  - dev-red
  - console
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 1d6794e3f4, both `[cancel]` and `[send_without_capture]` of `Tests/Chat/test_console_trace_surface_identity.py::test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery` fail at line 326, `assert refused.accepted and len(app.http_payloads) == 2`. The run gets 3 payloads with `refused.accepted` True. They fail serially and at -n 4, with dev's `Tests/Chat/conftest.py`; the TASK-45922 review saw the same two nodes fail identically on dev 4473443786. TASK-45910 and TASK-45922 both ruled them out as their own causes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The commit that introduced the third request is named
- [x] #2 The test is re-pinned to the shipped behaviour with a negative control (test drift), or the product is fixed (regression), with the evidence recorded
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Closed by #4197 (TASK-46527, merged 2026-12-14, dev c78dd88242), which never updated this file. AC#1: the third request came from e8e5f90461, owner decision 17 of ADR-337 (TASK-33621.242), merged in #4014 (4dd235e983); 39ab807a1e, f97e4904ed and f670dc24e8 pass, 4dd235e983 and e8e5f90461 fail (scratch worktrees, per #4197). AC#2: test drift; #4197 re-pinned the test as (shape, action) pairs, with [skip_at_end-capture] pinning the shipped capture and [unskippable-*] as the negative control (unanswered_reply patched to None restores the old refusal). Re-checked 2026-12-18 on dev 9408f19d0d: -k legacy_artifact 5 passed. #4197 left one owner question open: ADR-337's point-8 note and decision 15's parenthetical still describe this test as keeping a legacy ledger frozen.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
