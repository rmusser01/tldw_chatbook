---
id: TASK-46312
title: Staged-evidence send test reads the Sources chip before it updates after the send
status: To Do
assignee: []
created_date: '2026-12-12 10:16'
labels:
  - console
  - ui
  - tests
  - flaky
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_staged_evidence_sessions.py::test_a_temporary_chats_send_shows_its_staged_sources_on_its_reply` failed in UI Fast Lane shard 14 in run 48924868092, attempt 1 (PR #4136, 2026-12-12), and passed on re-run.

The failure was at line 395, `_assert_nothing_staged(console, sent=2)`, at its line 229 check: `assert 'Sources: 0' in 'Sources: 2'`. The send had consumed the staged evidence (the asserts just before it on `capture` and the request text passed), but the control bar's Sources chip still showed the 2 staged sources. Before its staged assertion the test forces a control-bar sync (`_sync_console_control_bar_now`, line 386); after `_send` it checks the chip with no sync and no wait.

It is not known whether a user can also see the stale "Sources: 2" briefly after a send, or only a test that reads too early.

Source: CI failure seen during the 2026-12-12 PR reviews (PR #4136).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Whether the chip can stay stale for a user after a send (and for how long) is measured and recorded
- [ ] #2 If it can, the chip updates as part of the send's own state change; otherwise the test waits for the chip's sync before asserting
- [ ] #3 The test passes repeatedly in a loaded run that reproduced the failure before the fix, with the counts recorded
<!-- AC:END -->
