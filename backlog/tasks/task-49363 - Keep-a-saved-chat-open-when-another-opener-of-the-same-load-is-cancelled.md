---
id: TASK-49363
title: Keep a saved chat open when another opener of the same load is cancelled
status: Done
assignee: []
created_date: '2026-12-25 23:30'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two parts of the app can open the same saved chat while it is still loading, and they share one store-owned load (ADR-244). When the opener that started the load was cancelled, the chat was rolled back as it was handed to the other opener, which then failed with "Unknown Console chat session". The reachable case is a Console resume that is still loading when the user opens the same chat from Roleplay: that action cancels the resume and joins its load. The user sees the resume-failure notice and has to retry. No saved data is lost.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An opener that joins a load whose first opener was cancelled, before or after the join, receives a session that stays in the store
- [x] #2 The surviving opener can still undo its own unpublished open, and the cancelled opener cannot
- [x] #3 When every opener is cancelled or fails, the unpublished session is rolled back
- [x] #4 While two openers are live, one failing does not remove the session from the other, and a published session is never rolled back
- [x] #5 Openers without a cleanup owner still publish the session, and joining their load gives no cleanup rights
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with two-owner store tests and one test through the real Console openers.
2. Record cleanup custody per live opener instead of one creator plus an abandoned flag.
3. Release a joined claim when a character open is cancelled before it returns its handle.
4. Update the saved-session ownership text in Docs/Architecture/console.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A saved-session operation now records its cleanup custody as a list of live openers (`cleanup_owners`) in place of one creator (`cleanup_owner`) and an `abandoned` flag. `None` means published or never provisional; an empty list means nobody holds a claim. Joining an unpublished load adds a claim, cancelling or failing releases only that claim, and the row is rolled back when the last claim goes and nobody is still waiting for it. Moving the single owner to the newest opener was not enough: whichever opener was cancelled second could still take the row from the other.

- `workspace_activation.py`: a character open cancelled before it returns its handle releases its claim. Before, only the creator could hold one.
- `workspace.py`: reopening a row found after the tree load keeps the caller's claim instead of publishing the row early.
- `workspace_activation.py`: `refresh_resumed_session` holds the agent step markers and live character/persona name that only the Console resume used to apply. The "already open" path now calls it too when the row it joined was still unpublished, because the opener that began the load may be gone.
- `console_saved_sessions.py`: the creator's claim is recorded with the operation, before the load task starts. Textual starts tasks eagerly, so a load that never suspends ends inside `create_task`; it used to find no claim and remove its own row. Such a finished task is also no longer kept as `operation.task`, which would have blocked the rollback of an open that was then refused. No load in the app finishes without suspending today.
- `buddy_conversation.py`: a cancelled Buddy restore releases its claim.
- `Docs/Architecture/console.md`: states the shared-claim rule. ADR-244 is unchanged; the store still owns the load.

Reachability: a character activation cannot be the cancelled opener, because it is shielded once it commits and activations are serialized. The cancelled opener is the Console's own saved-chat resume, which `retire_resume_navigation_startup` cancels just before a Roleplay activation. `test_character_open_survives_the_cancelled_console_resume_it_joined` drives the real Console resume and the real saved-chat open a character activation uses; before the fix it ended in `KeyError: Unknown Console chat session` and the resume-failure notice.

Tests are in `Tests/Chat/test_console_shared_saved_owner.py`. `test_switcher_reuse_decisions.py` gained the claim assertion and the `_screen` stand-in that its reuse test had been missing. The fake session in `test_warm_open_scope_error_is_nonfatal_but_activation_failures_restore` gained `persisted_conversation_id`; without it the three cases already failed on `dev`.

### An overlapping open cancelled after it has switched

If opener A has already switched to the chat, a second opener B records that chat as the previously active one and skips its own switch. If A is then cancelled, it goes back to the chat before, and B returned `True` with that one showing. This is older than this task; a probe with the two real openers reproduced both halves.

- While B prepares tokens: fixed. A rollback records on the store which chat it switched away from and the activation epoch it made (`failed_open_left`). After the preparation B switches back only when that record is still the latest activation and names its chat. A failed character activation rolls back twice, once in its opener and once itself, so a second rollback with nothing activated in between keeps the chat the first one recorded. The record is on the store, not the workspace controller: the store can outlive the Console screen, so the next opener may run on a new one.
- A user who changes tabs during that preparation stays on their chat when the opened one was in front at the start. The first version of this fix (`b8f95b9d48`) could not tell the two apart and pulled the user back; review caught it before merge. When the opened chat was not in front at the start, B still switches to it, as before this task.
- The workspace follows the chat in front. An open whose chat is no longer shown used to set the active workspace to its own chat's anyway, both after the preparation and when a conversation-list row finished opening. That was older than this task.
- While B presents: left alone. Returning `None` there could later pull the user back to a chat they had left, and the store cannot tell a second Console opener, whose chat should stay in front, from a phone, whose chat should not.

From reading the callers, two openers can be cancelled while the app keeps running. The Console's startup resume is cancelled by leaving the Console, without waiting for it to settle; it keeps its request, so coming back opens the chat again. A Library resume finishing on a visible Console runs in the `resume-saved-conversation` worker group, where a newer request replaces it; the newer request does its own reads and navigation before it opens anything. A click inside the Console cannot overlap the first, since leaving is queued behind the click on the same message pump.

### A switcher test that fails now and then, here and on `dev`

`test_ordinary_caller_cannot_claim_underlay_and_source_consumes_once` first looked like a regression: 5 of 14 runs failed here and none of 14 on the base commit. It is the dropped Enter of TASK-50118, which is older than this task.

- Five versions side by side, 8 traced runs each: the base failed 4, `0978a97c8b` 3, `9756297370` 1, `b8f95b9d48` 3, and `b8f95b9d48` with the TASK-50118 fix 0.
- All 11 failures were the same event on every version: a later list reload overtook the one Enter had started, and no open began.
- The test's first open was rolled back in all 40 runs and left the same single chat, so this task leaves nothing behind.
- Over all runs the base failed 4 of 22 and this branch 8 of 22. The traces show no difference in the order of events, but this many runs cannot rule out a small shift in timing.

### Slow first send in CI

The first CI run (job 160471150666) failed one older case, `test_terminal_presentation_cleanup_preserves_adopted_native_turn[True-cancel]`, with "Native provider did not enter": the provider was not called within 5 s of an accepted send. The cause is the random splash card over the test, not this change. One `digital_rain` frame costs about 83 ms of UI-thread CPU at 100x32 and is due every 50 ms, so each return to the event loop was delayed about 106 ms on average (1.9 ms with the static `default` card).

- Side by side on unmodified `dev`, with the splash held open: 29.0 s from accepted send to provider call with `digital_rain`, 28.8 s of it event-loop lag, against 4.3 s with `default`.
- The branch and `dev` took the same time under the same card: 18.5 s against 17.9 s, and 10.5 s against 10.4 s.
- No `dev` log with the exact "Native provider did not enter" message survives: the early ones were lost in a reboot, and the later runs had the 5 s limit lifted to measure the send.

The two first-send tests in `test_console_shared_saved_owner.py` now wait for the send to reach the point they need or to end, and show its real error. The 60 s limit only guards against a hang. The cost of `digital_rain` itself is separate work.

The splash stays on for these tests. With it off, one whole-file run failed `[True-error]`: the send came back `refused`. Without a splash the Library screen mounts during these tests and a worker saves `library.rail_state.lifecycle`; with the splash on it never mounts, even after the splash closes. A config write forced in just after the send began failed 23 of 24 runs, one of them with the same `refused` receipt. The failed run did not record its own reason, so the link to that write is inferred.
<!-- SECTION:NOTES:END -->
