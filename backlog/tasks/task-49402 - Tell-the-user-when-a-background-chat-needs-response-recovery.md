---
id: TASK-49402
title: Tell the user when a background chat needs response recovery
status: Done
assignee: []
created_date: '2026-12-26 02:42'
labels:
  - console
  - bug
dependencies:
  - TASK-49400
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a turn cannot be closed after a failure, its chat waits for the user to choose Retry response or Discard. If that chat is not the open one, nothing says so: failure notices are published only for turns that completed or failed, and a chat in recovery is blocked. Its queue stops and the user finds out only on opening the chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 When a turn in a chat that is not open goes to response recovery and the user can choose Retry or Discard for it, the user gets a notice that names the chat; the exits under "Not covered" in the notes are outside this task
- [x] #2 A chat that is open gets no extra notice
- [x] #3 A turn that completed or failed still produces exactly one notice
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace every exit that leaves a chat in response recovery, and which surfaces already show it.
2. Write tests that reach those exits with another chat open, and watch them fail without the change.
3. Announce recovery where every exit passes, with the failed turn's marker, toast and sound.
4. Update the User Guide, then compare neighbouring tests with the base.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A chat that is not open now says so when its response needs Retry or Discard: one toast ("Agent in <tab> (<workspace>) needs you to retry or discard its response."), the `✗` tab marker, and the "run failed" sound and OS notification when those are turned on.

- **What was already shown:** only the `⛔` icon on the chat's row in the left rail. The toast, tab marker, sound, OS notification and activity receipt were all missing.
- **Where it is announced:** `publish_background_recovery` (`console_prompt_queue_coordinator.py`), called by `_set_run_state` on every state change. Most recovery exits use `_restore_dispatch_recovery_after_settlement_failure`, but two (delivery unknown, and a cancelled send that cannot be closed) block the chat themselves. `publish_queue_chain_terminal` could not do it: a queued chat in recovery is not eligible there, and it drops a blocked turn.
- **Not covered:** an exit that marks recovery and leaves the ending to its caller is announced only if that caller blocks the chat. A mix-in save does. A reply whose worker is cancelled outright, without Stop, does not. An action-capture failure ends as failed. The continuation hand-off and the native commit whose chat or database changed were not traced to a notice.
- **Another window's reply:** when that window dies, the chat is announced within a second or so while Console is on screen. `poll_dispatch_liveness` (`UI/Console_Modules/dispatch_recovery.py`) re-checks every chat held by another window, not only the open one. Added after review; the evidence below is from before it.
- **Not news:** a Library search and `/compact` put the blocked state back when they end, and Discard restores its owner before it settles it. `known_recovery` keeps those quiet when the user has left. A Retry or Discard that is then refused raises its own warning, which now names the chat when it is not the open one. One that fails after it started gives both that warning and the notice.
- **Once per recovery:** the marker and the announced reply are the guard, and opening the chat clears the marker. An older `✗` does not hide a new recovery. A retry that fails again after that is announced again. A queue chain that ends on an exception no longer adds a "failed" toast to a recovery already announced.
- **Order changed:** the delivery-unknown exit now marks the recovery owner before it blocks the chat, so the state change can see it. An empty reply now fails its chat only after the reply is saved, as the other endings do; before, a refused save outside a queue chain gave "failed" and then the recovery notice. If that save failed twice with an ordinary database error, a retried reply left its chat marked as running until Stop, as a completed or failed one already did; TASK-57043 ends it as failed.
- **Retry after a queued trace failure:** when a queued message's trace record and its closing write both fail, Retry response was refused every time at this branch's head and only Discard worked. TASK-49873 fixed that: both work now.
- **No activity receipt:** it would still say "Failed" after the response was recovered.
- **No notice:** a refused send, a send paused on the trace callout, the hidden chat of a setup probe, a reply another window is still writing (its Retry and Discard are both disabled), and a reply whose card has no buttons, such as an unconfirmed one that says to send a new message.
- **Left as it is:** an open chat gets no notice even when the user is on another screen of the app.
- **A toast that raises** is logged and does not stop the steps after it.
- **Size limits:** the controller and `chat_screen.py` are unchanged in length. The sound call dropped a check that `notify_terminal_audio_event` already makes.

Evidence, 2026-12-28, on `dev` `097186b3c3`, on the code after two reviews:
- The notice, queued-trace, audio, repeated-action and canvas-owner tests: 89 pass. Taking out the "nothing to choose" guard fails its two cases, and the empty-reply test fails on the code before that fix.
- Controller, setup-probe and mix-in retry tests: 514 pass, 2 fail. The size and identity ratchets: 335 pass, 2 fail (`test_code_identity_ratchet.py`). The four fail with the same assertions on plain `dev`.
- `test_console_parallel_runs.py` with `bootstrap_profile` added from outside: 32 pass, 2 fail. `test_needs_approval_tab_marker_click_routes_to_review_action` fails the same way on `dev`. `test_skill_script_park_toast_survives_a_re_invocation_for_the_same_round` found no toast after 0.3 s on a loaded Mac, and passes alone here and on `dev`.
- The rest of the tests CI picks for this PR pass, and so does preflight.
- Retry response after a queued trace failure was still refused then, twice, and Discard then worked (TASK-49873 fixed it later).
- Running app (scratch profile, slow local model server, the write that closes the reply refused): leaving a chat with a reply under way, and one whose reply came back empty, gave one toast each, naming the chat, with `✗` on its tab and no "failed" toast. Opening it cleared the mark and showed the card, and Discard worked. The same fault in an open chat showed the card and no toast. The empty reply took the default agent path there; the reordered direct path is covered by the test only.

Evidence, 2026-12-26, on PR 4466's head `3022fa4413`:
- `Tests/Chat/test_console_background_recovery_notice.py`: 17 pass with the change. Without it, the 4 that first expected a notice fail; removing any one of the guards or orderings makes a test fail.
- `test_a_background_chat_in_recovery_gets_its_own_toast_wording` checks the new wording. It is not a case of `test_background_run_toast_escapes_projected_raw_identity`: changing that file makes CI run all of it, and its older tests stop at `RecoveryRequired: raw_source_selection_changed` without `bootstrap_profile`.
- `Tests/UI/test_console_dispatch_recovery_repeated_actions.py`: 22 pass. Its new `test_a_refused_recovery_names_its_chat_once_the_user_has_left` covers a refused Retry and Discard after the user opened another chat or closed that one.
- Related Console suites on the final code: 644 passed and 24 failed. None of the 24 comes from this change:
  - `test_a_reply_that_could_not_be_saved_is_named` and `test_a_reply_whose_complete_write_alone_failed_is_not_saved` fail with the same assertions on the base.
  - `test_retry_cancel_settlement_failure_retains_exact_preterminal_owner` gives the retry one second to reach the model, and loads modules inside that second. It is timing: this worktree failed 6 of 6 runs alone, but the same commit checked out beside the base passed 6 of 6, where the base passed 4 of 6.
  - Nineteen in `test_console_parallel_runs.py` stop at `raw_source_selection_changed` before the app is built, alone and on the base too. With `bootstrap_profile` added from outside the repository, that file gives 33 passed and 1 failed here, and 32 passed and 1 failed on the base.
  - The one left in that file, `test_needs_approval_tab_marker_click_routes_to_review_action`, fails the same way on the base. TASK-36571.1 records it failing there on some runs.
  - `test_installed_hook_aggregate_admission_and_teardown` timed out in the full run and passes alone on both.
- Other Console suites (controller, fleet wake, first send, runtime ownership, tab strip) ran before the review fixes only. Their five failures pass alone with the change and on the base.
- `Tests/Architecture`: 1,691 passed. Preflight, the Ruff gate and the size ratchets pass.
- Running app (scratch profile, slow local model server, the write that closes the reply refused): leaving the chat gave one toast naming it and `✗` on its tab. Opening the chat cleared the mark and showed the card, and Discard worked. The same fault in an open chat showed the card and no toast. The sound and the OS notification were not checked live.
- Running app again after the review: leaving the chat while **Retry anyway** searched the Library raised no recovery notice, and the reply finished with one "finished" toast and `✓`. This needed `[canvas] enabled = false`: with Canvas on, which is the default, that Retry failed even in the open chat, with `canvas_assistant_owner_already_registered`. That fault is separate from this change and is filed as TASK-49707.
- Running app after the second review: leaving during a **Retry anyway** whose Library search then failed gave one warning, "find my notes about whales: Library search failed; the retry was not sent.", with no recovery notice and no request sent.
- Seen there and not changed: after Discard the chat's row keeps `⛔` until you switch chats, because Discard does not reset the blocked run state.
<!-- SECTION:NOTES:END -->
