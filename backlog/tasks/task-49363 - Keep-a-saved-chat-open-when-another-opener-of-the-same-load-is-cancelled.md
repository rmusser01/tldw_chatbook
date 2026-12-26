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
- `buddy_conversation.py`: a cancelled Buddy restore releases its claim.
- `Docs/Architecture/console.md`: states the shared-claim rule. ADR-244 is unchanged; the store still owns the load.

Reachability: a character activation cannot be the cancelled opener, because it is shielded once it commits and activations are serialized. The cancelled opener is the Console's own saved-chat resume, which `retire_resume_navigation_startup` cancels just before a Roleplay activation. `test_character_open_survives_the_cancelled_console_resume_it_joined` drives the real Console resume and the real saved-chat open a character activation uses; before the fix it ended in `KeyError: Unknown Console chat session` and the resume-failure notice.

Tests are in `Tests/Chat/test_console_shared_saved_owner.py`. `test_switcher_reuse_decisions.py` gained the claim assertion and the `_screen` stand-in that its reuse test had been missing. The fake session in `test_warm_open_scope_error_is_nonfatal_but_activation_failures_restore` gained `persisted_conversation_id`; without it the three cases already failed on `dev`.
<!-- SECTION:NOTES:END -->
