---
id: TASK-48718
title: Buddy modal tests read a decision card before it is parked
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 22:30'
labels:
  - tests
  - ui
  - flaky
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_cold_home_saved_buddy_bootstraps_only_after_explicit_open` failed on CI with `KeyError: 'question'` while PR 4364, which touches neither the test nor the interrupt code, was landing (UI Fast Lane 9, job 159718751895).

A decision round is registered first and its card payload is parked later, on the worker thread. The test waits for the registration, pauses once and reads the payload, so a slow runner can read it too early. Other tests of the same modal wait the same way.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With the gap between registration and parking widened, the Buddy modal tests that read a card or its payload fail before the change and pass after it
- [x] #2 No test timeout is raised, and tests that fail when the round ends early still do
- [x] #3 The real Buddy modal opened inside the gap shows the card once it is parked, without an error
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Delay the worker between registration and `run_round` and confirm the same `KeyError`.
2. Make each affected wait look for what the test reads next instead of the registration count.
3. Rerun with the delay and without it; probe the real modal inside the gap.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`pending_total()` counts registrations. `request_user_questions` and the other request methods register a round, then do more work (at least reading the timeout and building the payload), and only `run_round` parks it. The affected waits now look for what the test reads next: the parked payload, or the displayed card. Product code is unchanged.

- `test_buddy_conversation_modal.py`: five waits, in the cold-home test (both kinds of its loop) and in four others. One of them drops a fixed 0.3 s pause and waits for the card instead.
- `test_buddy_conversation_layout.py`: `test_pending_decision_is_reachable_while_reading_history` had the same wait.
- In the three tests that close the modal first, the wait runs before the modal is opened again, so they now also prove that the payload was parked with no modal open. The `pending.done()` checks stay.

Evidence, on dev e8c95f5b4e with a scratch plugin that held the worker between registration and `run_round` until the test itself read the payload:

- Before: the cold-home test failed with the CI error (`KeyError: 'question'`, line 1626), and the seven other cases that read a payload failed too. With a plain 1 s delay the other test in the modal file and the three layout cases failed.
- After: all twelve cases pass under the same hold or delay.
- The real modal, opened inside the gap, raised nothing, showed no card, and then showed it on its own 0.5 to 1.3 s after parking, for all four card kinds.

The Mac was at a load average of about 150, so the cold-home runs used a scratch plugin that raised its 30 s wait. The repo keeps 30 s.

The whole modal file under that load: 50 passed and 4 failed, all on fixed waits in tests this change does not touch (three send tests and one bulk-read test). The same four pass with those waits stretched by a scratch plugin. The layout file: 9 passed.

Left alone: `test_console_navigation_decisions.py` also waits on `pending_total()`, then sleeps 1.2 s before it counts notices, so only a gap longer than that could fail it.

No lesson was added: `lessons-testing-evidence.md` already says to wait for the terminal publication and not for an intermediate step.
<!-- SECTION:NOTES:END -->
