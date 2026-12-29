---
id: TASK-52631
title: >-
  Repair four durable-turn tests red on dev and keep a resumed reply's citation
  repair
status: Done
assignee: []
created_date: '2026-12-28 19:40'
labels:
  - console
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four tests about turns that are saved before their reply starts fail on plain `dev` (seen on 097186b3c3, 2026-12-28). They are in no required check, so every session that touches this code finds them again: TASK-47960 and TASK-49401 both list them as known failures and leave them. A test that is always red protects nothing. The first three guard that a stopped turn is not reported as a finished one, the fourth that a failed and resumed turn keeps the record of its sources.

- `Tests/Chat/test_console_durable_turn_acceptance.py::test_explicit_accepted_cancellation_settles_stopped_without_receipt`, three cases: `user_stop`, `session_close` and `app_shutdown`.
- `Tests/Chat/test_console_terminal_citation_persistence.py::test_settlement_failure_after_arming_keeps_the_armed_finalizer`.

For each, the question is whether the test is out of date or the product is wrong.

Reading the second one's cause turned up a fault next to it. When a saved turn fails before its reply is set up and the user presses **Retry response**, a citation repair can no longer change that reply: the repaired text is thrown away and the reply says the repair was unavailable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The change that turned each test red is named, and shown by running the test on the code right before it came into `dev` and on the code with it
- [x] #2 The three cancellation cases pass, and still fail when a stopped turn saves a terminal receipt or an unseen mark
- [x] #3 The finalizer test passes with its assertions unchanged, and still fails when a recovery owner is published again over an armed finalizer
- [x] #4 A turn that failed before its reply was set up keeps its citation repair when it is resumed: the repaired text is shown and saved
- [x] #5 A failed turn still gets its own recovery card when an old card without a checkpoint is showing in the chat
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run each test at the suspected commit and at the one before it.
2. Decide for each whether the test or the product is wrong; do not loosen a test that found a product fault.
3. Write the missing tests first (repair kept on resume, own card over an old one) and see them fail or pass on unfixed code.
4. Fix, then break each protected behaviour on purpose and check that its test fails.
5. Neighbouring tests, CI's picks, preflight, Opus review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cancellation cases (3): the test was out of date.** Commit 7970fbcada (PR 3346, merged 2026-11-02) marks every accepted reply's saved row with its mix-in attempt. The test expected a row without metadata, which has not existed since. At 7970fbcada all three cases fail on that line; at 2dcf038cb8, the commit before the merge, they pass. The test now pins that the row holds the mix-in mark and nothing else, and that a stopped turn leaves exactly that behind. This is stricter than before: a terminal receipt or any other new field fails it.

**Finalizer case: the test was right about the rule, and nothing was lost.** Commit 3e618d7119 (PR 3023, merged as 14e13bb82c on 2026-10-16) gave the failure arm of `resume_durable_postcommit` a second path, for turns with a native owner. The older path publishes a recovery owner only when there is none (TASK-22617); the new one always published. The case passes at 8b2120305d, the last commit on `dev` before that merge, and fails at the merge on the `publish_calls == []` assertion. (The run used d418ef2e40, the parent of 3e618d7119, whose code and tests are the same as at 8b2120305d.) 3e618d7119 itself is unfinished work and cannot run the test: `AgentRuns_DB.py` does not import (line 3537, `KeyError: 'connection'`), and with that relaxed the chat database does not open (`KeyError: '_get_connection'`).

TASK-47960 had already traced this and measured that the second publish loses no trace: the store never clears an armed finalizer. It called gating the publish or re-pinning the test an owner decision. This task settles it by gating, because the same call needed changing anyway for the fault below, and because then neither path publishes a second time. The test's assertions are unchanged.

**The fault next to it.** The new path also left out `defer_terminal_persistence`. When a turn failed before its reply was set up, that path creates the live reply, and a reply created without the mark refuses `replace_deferred_terminal_body`. **Retry response** then ran the citation repair, threw its answer away and kept the first text.

**The fix.** `publish_failed_turn_recovery_owner` in `console_native_commit.py` publishes nothing when this reply already has its owner, and otherwise passes the mark. The helper compares reply ids and not `is None`: a stale card without a checkpoint is no owner of this turn, and the store replaces it. The older path keeps its `is None` check; that gap is TASK-33621.199, which now points here. The missing mark was the only part of this a user could notice.

The helper is outside the controller because that file is exactly at its size limit; a comment there lost one line to make room for the import.

**Tests.** Two new cases in `test_console_terminal_citation_persistence.py`: the repair is kept when **Retry response** is pressed (fails on the old code), and a failed turn replaces a stale card (passes on the old code; it guards the id comparison). The four 1-second waits in `test_console_durable_turn_acceptance.py` are now 30 seconds: they only end a hung turn, and on a busy Mac they ended healthy ones.

Each protected behaviour was broken on purpose, and its test failed:

| Break | Test that fails |
|---|---|
| a stopped turn saves a terminal receipt | the three cancellation cases |
| a stopped turn saves an unseen mark and no receipt | the three cancellation cases |
| the owner is always published again | finalizer case |
| any card counts as this turn's owner | stale-card case |
| the repair mark is left out | repair case |
| no owner is ever published | the case for a failure before arming, and four others |

The older path's own publish is not covered by these tests: with an error raised in front of it, the four cancellation cases and the six cases about a failed turn's recovery owner still pass. Its comment now says so.

**In the app** (scratch profile, scripted local model, one source handed to the send, the turn's identity step failing once): the card came up, one press of **Retry response** sent the request and the repair, and the reply reads and is saved as the repaired text, with "Citations repaired · View original attempt".

**Modified files:** `console_native_commit.py`, `console_chat_controller.py`, `test_console_terminal_citation_persistence.py`, `test_console_durable_turn_acceptance.py`. No User Guide change: nothing there described the lost repair.
<!-- SECTION:NOTES:END -->
