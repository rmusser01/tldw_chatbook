---
id: TASK-46600
title: >-
  test_a_temporary_chats_send_shows_its_staged_sources_on_its_reply reads the
  staged-sources chip before it clears
status: To Do
assignee: []
created_date: '2026-12-13 02:24'
labels:
  - test-health
  - flaky-test
  - console
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The test is in `Tests/UI/test_console_staged_evidence_sessions.py`, whose waits were last tightened by TASK-45800 (9a46a7c99d). It failed in CI on PR #4113, which touches no Console evidence code:

- **Run:** head b664f25128, queue run 49020831392, job 150783973825 (UI Fast Lane shard 14), 2026-12-12.
- **Assertion:** after the send, `_assert_nothing_staged(console, sent=2)` (`:395`) found `assert 'Sources: 0' in 'Sources: 2'`. The header chip still showed the two staged sources when the test read it.
- **Consequence:** the queue evicted the PR after the required check failed twice; its retry re-runs only the gate, which reads the same failed lane.

On the PR head and on a sibling branch, the file passed 6 of 6 local runs. The likely cause is that the assertion reads the chip before the post-send refresh has repainted it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the post-send state it asserts (the chip clears and the reply footer appears) before reading it, with a bounded wait that names what it was waiting for on timeout
- [ ] #2 The file passes 20 consecutive runs on dev while two other pytest processes run alongside it
- [ ] #3 A negative control shows that the wait still fails when the chip never clears after a send
<!-- AC:END -->
