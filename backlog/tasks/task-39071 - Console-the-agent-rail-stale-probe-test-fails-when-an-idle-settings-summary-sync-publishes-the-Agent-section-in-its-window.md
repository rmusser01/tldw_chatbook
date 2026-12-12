---
id: TASK-39071
title: >-
  Console: the agent-rail stale-probe test fails when an idle settings-summary
  sync publishes the Agent section in its window
status: Done
assignee: []
created_date: '2026-11-06 16:11'
labels:
  - console
  - tests
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_console_agent_rail.py::test_full_log_slow_probe_is_off_thread_and_rejects_stale_target replaces the screen's _sync_console_agent_section with a recorder and asserts that nothing published between the stale probe's release and the workers' completion (published == []). An idle settings-summary sync also calls the Agent section sync (the credential-readiness poll or a native UI sync, through the config sync's render and _apply_console_settings_summary_state), with the probe's cache still False, so the test fails whenever one lands in that window. Measured 2026-11-06 while rebasing TASK-36571.1, host load 66-119 from other agents' load generators, runs interleaved: dev 2684e5453f failed 5 of 8 runs and TASK-36571.1's branch 7 of 8, each with assert [False] == [] or [False, False] == []. A stack probe on both trees (2026-11-05, dev 29592ecc9b and the branch) named config_sync.render -> _sync_console_settings_summary -> _apply_console_settings_summary_state as the publisher. Over 20 s of idle the settings summary synced 0-5 times per run on both trees, only from those two entry points (head 14, dev 12 in 5 runs each). The test runs in the CI Tests/UI shards, so it can fail any PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test fails when the stale probe's result (run-a's availability) is published after the target moved to run-b, and passes when only unrelated Agent-section syncs run in that window
- [x] #2 A mutant that publishes the stale probe's result still fails the test
- [x] #3 The test passes 10 of 10 runs on dev under concurrent load (for example two other pytest processes running)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Closed 2026-12-11: already fixed on dev; no code change.** Duplicate of TASK-42469 (Done), fixed by `64991d97d2` "test(console): agent rail doubles answer the Console's own tick; badge and rail files laned": `Tests/UI/test_console_agent_rail.py` counts only Agent-section syncs inside the probe's own publication (`_record_probe_publications`), so unrelated syncs from the Console's own tick no longer reach `published` (second half of AC#1). TASK-42469's soak covers AC#3: 20 whole-file runs at `-n 4`, as two concurrent loops of 10 beside other agents' load (1-minute load average 56-98), 20 of 20 passed.

TASK-42469's negative control was a different mutant (a product edit that publishes twice), and TASK-42469 records that this test did not fail in its runs, so neither covers AC#2. The stale-target mutant was therefore run on its own (2026-12-11/12, review of PR #4110):
- Mutant: in `tldw_chatbook/UI/Console_Modules/agent.py`, `_publish_console_agent_log_availability`, `if available is None or not self._run_log_target_matches(bridge, selection):` became `if available is None:`, so run-a's probe result is published after the target moved to run-b. `test_full_log_slow_probe_is_off_thread_and_rejects_stale_target` was run twice with the mutant and failed both times. Only the second run's output was kept (the first was cut short by a `tail`); it stops at `assert published == []` (`Tests/UI/test_console_agent_rail.py:1541`) with `assert [True] == []`. This meets AC#2 and the first half of AC#1.
- Product code restored with `git restore`: the same test passed (1 passed in 140 s).
- All three runs (two with the mutant, one restored) used the private-profile runner on Windows (`-q -p no:cacheprovider -p no:xdist`) in a dev-based checkout whose `agent.py` and test file are identical to dev `82280a724f`.

Re-checked: private-profile runner on Windows, dev `82280a724f`, 2026-12-11: `Tests/UI/test_console_agent_rail.py` passed. All 3 open acceptance criteria are met by the change and tests named above.
<!-- SECTION:NOTES:END -->
