---
id: TASK-46527
title: test_legacy_artifact_history_remains_frozen_and_has_explicit_recovery fails on dev
status: To Do
assignee: []
created_date: '2026-12-13 20:07'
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
- [ ] #1 The commit that introduced the third request is named
- [ ] #2 The test is re-pinned to the shipped behaviour with a negative control (test drift), or the product is fixed (regression), with the evidence recorded
<!-- AC:END -->
