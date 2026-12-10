---
id: TASK-45832
title: Compact-setup ownership test flakes at the action-task check under load
status: To Do
assignee: []
created_date: '2026-12-10 23:37'
labels:
  - follow-up
  - flaky-test
dependencies: []
priority: medium
references:
  - Tests/Performance/test_compact_setup_ownership.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_compact_setup_retains_owner_source_choices_and_native_callback` fails intermittently at its child script's `assert gate.action_task is not None and gate.action_task.done()` (script line 224), right after mount and the remove/dispose jobs are awaited. The test is run by Perf Guard's "UI latency guardrails" job.

Seen on 2026-12-10:
- CI: PR #4068 ([choice] and [missing_providers]); codex/verify-4059-ci-* (two runs, 3 and 1 failing lines).
- Locally on dev: 1 failure in 3 runs of the file (15 params each); 2–4 per run under heavier machine load.

Line 224 assumes the gated action has finished once the jobs it raced are awaited. Under load it has not always finished yet. This is distinct from TASK-43844 (a child retired at its deadline).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is named: either the product lets the action outlive the awaited jobs (a product bug, fixed in the product), or the test checks before a completion it never awaited
- [ ] #2 The file passes 40/40 runs under 4 concurrent loops of 10, against a measured failure rate on dev under the same load
- [ ] #3 The assertion still fails when the action is left unfinished (negative control)
<!-- AC:END -->
