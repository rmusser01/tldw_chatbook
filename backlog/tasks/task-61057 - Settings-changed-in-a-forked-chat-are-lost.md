---
id: TASK-61057
title: Settings changed in a forked chat are lost
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 22:00'
updated_date: '2026-12-29 22:00'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Changing the model, sampling or context settings in a forked Console chat works until the chat is closed. A change made in the settings form is never saved, and no warning is shown, so the fork reopens with the settings it was created with.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Settings changed in a saved fork are saved with the fork, the first time and later times, whether or not the source chat had its own context settings
- [x] #2 Settings changed in a temporary fork after it was saved are saved
- [x] #3 Context settings changed in any temporary chat after it was saved are saved, and saving it reports no failed setting
- [x] #4 A voice turn can record where it started in a fork
- [x] #5 A settings form opened before a fork was closed cannot apply to the same fork opened again
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with real forks on a real SQLite file.
2. Give a registered fork the settings bookkeeping that create_session gives a new chat, and the saved baselines its commit wrote.
3. Run the fork, settings, voice and promotion tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`register_fork_snapshot` skipped three things a settings save relies on:

- The session incarnation. Without one every save was dropped as stale, silently. `snapshot_voice_promotion_origin` raised `KeyError` for the same reason.
- What the database already holds (`generation_durable_snapshot`, `context_policy_durable_revision`). With only the incarnation set, the save would have been refused as superseded. The new `fork_saved_settings_kwargs` in `console_chat_fork.py`, next to the code that writes those values, returns them.
- The binding revision left by a closed session with the same id, as `create_session` reads it.

The missing incarnation also dropped saves of the chosen mix-ins.

Review found the same fault one step later: saving any temporary chat writes its context settings but did not record the revision, so the next change was refused, and a chat whose own settings had been changed reported a failed setting right after saving. `_promote_ephemeral_session_atomically` now records it.

`console_chat_store.py` keeps its exact size limit: three statements beside the changes were shortened.

Files: `console_chat_store.py`, `console_chat_fork.py`, `Tests/Chat/test_console_fork_settings_saved.py`.
<!-- SECTION:NOTES:END -->
