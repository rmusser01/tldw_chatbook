---
id: TASK-72960
title: A refused branch change is an error and Retry adds a false note
status: Done
assignee:
- '@claude'
created_date: '2026-12-30 17:25'
labels:
- bug
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The database refuses to change a chat's branch while a saved turn's reply is still being written, in this window or in another one. Pressing `<` / `>`, restoring with `/rewind` or undoing a rewind then raises an error instead of telling the user why. Restoring to the first prompt says "Rewound for this session" although nothing moved.

Separately, Retry on a send's card adds the note "A run is already running in this tab." to the chat, and then sends the message anyway.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `<` / `>` during a running reply in a saved chat shows a short warning and keeps the branch, whichever window writes the reply
- [x] #2 `/rewind` and Undo last rewind do the same, and keep the draft and the earlier undo position
- [x] #3 A refused `<` / `>` leaves a turn that is live in this window alone: no recovery card appears for it, and a card's Retry goes on
- [x] #4 Retry on a send's card adds no "already running" note
<!-- AC:END -->

## Implementation Plan

1. Reproduce each refusal on a mounted Console, with the reply held in this window and in a second store on the same file.
2. Route the three branch moves in the message controller through one helper that uses `branch_move_refused` and `pending_dispatch_refusal_copy`.
3. Write the double-send guard's note only for a send that the guard stops.

## Implementation Notes

A refused branch change now shows a warning and keeps the branch, the draft and the undo position. On `dev` it was worse than a missing message: on a mounted Console, pressing `<` on an older answer while a later reply ran raised out of the button handler and ended the app.

**Branch moves.** `<` / `>`, `/rewind` and Undo last rewind go through `_branch_move_refused` in `UI/Console_Modules/message.py`. `/rewind` and Undo already refuse while this window's own reply runs; the gap was a reply that another window started after this one opened the chat. A refused restore keeps the draft and the earlier undo position. A refused restore to the first prompt used to say "Rewound for this session"; it now gives the real reason.

**A live turn is left alone.** `pending_dispatch_refusal_copy` re-reads the chat's owner so that another window's card appears. The re-read owner is never a live one, so it no longer replaces an owner that is live in this window. Without this, `<` during a card's Retry that was still checking its provider ended the Retry. Regenerate and Edit & resend use the same function. If the pending reply ended between the refusal and the re-read, the text says to try again instead of naming a response that is gone.

**Response rules.** `set_active_leaf` reset the chat's response rules before the write that can be refused. It now does so after it.

**Retry note.** The double-send guard refuses a resumed send too, and that refusal is ignored on purpose. The guard's note is now written only for a send it stops.

**Limits.** Temporary chats, and replies the app starts itself (agent wake, goals), have no dispatch checkpoint, so the branch can still be changed while they run, as before. A refused restore to the first prompt still bumps the chat's payload revision and context epoch in `set_active_path_before`, as before; `/rewind` is refused earlier while a prompt queue, the reader of that epoch, controls the chat.

**Files:** `message.py`, `chat_screen.py`, `console_dispatch_repository.py`, `console_chat_store.py`, `console_chat_controller.py`, `branching-and-rewind.md`. Tests: `test_console_refused_branch_change.py` (mounted), `test_console_refused_branch_keeps_live_owner.py`, `test_console_retry_adds_no_run_note.py`.

**Checked** on 2026-12-30 against `dev` 51fe8fd9b4 (macOS, scratch profile). The new tests failed on the unfixed code first: four of the five mounted cases with the `RuntimeError`, the first-prompt case with the false "Rewound for this session". On the branch the new tests, the neighbouring rewind, sibling, resend, two-window, regenerate and checkpoint suites, the size ratchets and the 15 targets that `tier_policy.select_changes()` picks pass. Six neighbouring tests fail the same way on plain `dev`: `test_repair_rereads_owner_after_read_pass`, `test_late_canvas_compile_refusal_cannot_replace_stale_draft` (3 cases), `test_console_run_and_sync_workers_use_disjoint_groups` and `test_console_rewind_restore_edit_summarize_resume_leak_rule`. The two sibling-nav files need the `bootstrap_profile` marker to run on their own; they were run with it added from outside.
