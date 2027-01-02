---
id: TASK-43844
title: "Tests/Performance compact-setup ownership test fails in perf-guard: its child process is retired at the deadline during app boot (follow-up to TASK-36390)"
status: To Do
assignee: []
created_date: '2026-12-01 15:40'
updated_date: '2026-12-01 15:40'
labels:
- follow-up
- ci
- tests
- flaky
priority: low
references:
- Tests/Performance/test_compact_setup_ownership.py
- Tests/Backup_Recovery/test_home_citation_retirement.py
dependencies:
- TASK-36390
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Performance/test_compact_setup_ownership.py::test_compact_setup_retains_owner_source_choices_and_native_callback[dispose]` failed in "UI latency guardrails", step "Run Console compact-setup gates", on PR #3860's run for head `81fcd475fb` (2026-12-01), with `AssertionError` at `Tests/Backup_Recovery/test_home_citation_retirement.py:347` (`assert returncode == 0, stdout[-7000:]`): the test's child process exited non-zero.

The child's log tail is ordinary startup output and ends at `INFO:root:Splash screen: None`. That is consistent with the child being retired at the test's deadline before it finished booting, which the harness does on `TimeoutError` (`test_home_citation_retirement.py:340-341`); it was not confirmed.

It passed on the next run of the same PR (head `909d3b28c4`) and the whole file passes locally, on that branch and on a clean `origin/dev` checkout (`b6af34c6f1`, 15 tests, all 15 parameters of this one included), so it is intermittent.

History: TASK-36390 (Done 2026-10-24) found the compact-setup gate red on dev for a different reason, a stale pinned-attribute list (14 nodes then), and had it added to the perf-guard lane. This is a different assertion, in that lane.

Not known: whether the deadline is too tight under CI load, or the child stalls on something.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause of the non-zero child exit is identified and recorded here, with the child's own error rather than the parent's assertion.
- [ ] #2 Every test in `Tests/Performance/test_compact_setup_ownership.py` passes on three consecutive runs of the perf-guard lane.
- [ ] #3 If the product rather than the test or its deadline is at fault, the product defect is filed as its own task and linked here.
<!-- AC:END -->
