---
id: TASK-54573
title: Console rails and chat updates can stop after a covering screen closes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 17:00'
updated_date: '2026-12-28 21:30'
labels:
  - console
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-54387 found that work the Console asks for while another screen covers it can be lost when that screen closes at once. The request stays marked as scheduled, so later requests do nothing. That task (PR 4553, open when this was written) repairs the Console's main update only.

Other Console updates keep the same kind of mark: the agent section, both rails, their sections, the workspace tree's hover, the unread reminder and the transcript's trimming of old rows. If one is lost, the user can see that part of the Console stop updating until the Console is rebuilt.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each of these updates it is shown, with the order forced, whether a covering screen that closes at once stops it for good, and what the user then sees
- [x] #2 Every update shown to stop keeps working after such a screen closes, and each has a test that fails on dev without the fix
- [x] #3 Updates that measure layout still run after a refresh
- [x] #4 The existing tests of the rails, sections, transcript, agent section and unread reminder pass, or are shown to fail the same way on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the order for each update on unmodified dev with a covering screen that never runs what is queued on it.
2. Queue updates that measure layout on the asking widget's own screen; queue the others on the Console itself, as TASK-54387 did.
3. Run the forced tests, the neighbouring tests and preflight, then a local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Work the Console asks for under another screen now stays with the Console.

**Cause.** Textual hands a `call_after_refresh` callback to the screen on top. If that screen closes before its next idle, the callback is gone, and the "scheduled" flag that only the callback clears stays set.

**Shown with the order forced.** All of these stop for good on dev and keep working with the fix:

| Update | What the user would see on dev |
|---|---|
| Agent section | rows and counts no longer change |
| Inspector (`_outer_reconcile_scheduled`) | no "more sections" hint for content below the fold |
| Left rail (`_allocation_reconcile_scheduled`) | the same, after the terminal gets shorter |
| Workspace tree (`_workspace_tree_reflow_check_scheduled`) | a stale hover highlight stays |
| Unread reminder (`_manual_read_scheduled`) | later chats keep their unread reminder |
| Rail sections (`_reconcile_scheduled`) | long content is no longer capped and gets no hint |
| Transcript (`_prune_check_scheduled`, not in the first list) | old rows are no longer trimmed |

The loss was not looked for unforced; TASK-54387 saw none in 98 requests made under Settings.

**Fix.**
- The rails, their sections and the transcript measure layout. The mixin `OwnScreenRefresh` queues their after-refresh work on their own screen. No call site changed. It uses Textual's private `Screen._invoke_later`, as Textual's own handler does.
- The agent section and the unread reminder measure nothing and use `call_later`. The reminder still waits until its chat's transcript is shown.
- Under another screen, dev ran this work before the Console's new layout. It now runs after it.

**Tests.** `test_console_requests_outlive_covering_screen.py`: one test per update, each failing on dev, and one that the callback sees the new layout; that one fails when the callback is made to run early. `test_console_agent_fleet_sync_coalescing.py` was red on dev only because it lacked the `bootstrap_profile` marker its sibling has; with it the file passes.

**Red with and without this change:**
- `test_console_left_rail.py`, `test_console_resize_reflow.py` and nine transcript files, run alone, for the same missing marker. With the marker added both trees give the same results.
- `test_selecting_a_windowed_out_message_reveals_it_contiguously`, `test_selected_tool_and_system_messages_share_the_selected_treatment`, `test_no_timer_path_update_defaults_to_layout_true`.
- Now and then `test_resize_priority_hands_inspector_focus_to_reveal_button` and `test_an_inspector_opened_after_chat_switches_matches_one_open_throughout`. The second waits a fixed 0.5 s for a rail that takes up to about a second on both trees; given longer it passed 12 of 12 on each, with the same layout.

`test_focus_recovery_waits_for_the_focused_rows_own_rebuild` and `test_poll_landing_yields_to_a_move_to_ANOTHER_ROW_in_the_same_rail` each failed once under load with this change; repeated, they passed 24 of 24 and 12 of 12 on both trees.

**Not done here.** The review found two more waits with the same cause, confirmed by reading only: the hand-off of a send (`send_acknowledgement.py`) and the rename that waits for the conversation list (`console_workspace_context.py`).

**Files:** `Widgets/Console/console_bounded_section.py`, `Widgets/Console/console_transcript.py`, `UI/Console_Modules/left_rail.py`, `right_rail.py` and `session.py`, `UI/Screens/chat_screen.py`, three test files, `backlog/docs/lessons-textual.md`.
<!-- SECTION:NOTES:END -->
