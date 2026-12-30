---
id: TASK-64391
title: 'A persona chat loses its prompt template when sent, forked or saved'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 23:30'
updated_date: '2026-12-29 23:30'
labels:
  - console
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A persona chat keeps the persona's prompt template, so that a new display name reaches the system prompt. The template was dropped when the chat was first sent, forked, or saved from a temporary chat, and when the display name was changed in the settings form. After that the prompt kept the old name for good. A fork also showed no persona name until it was reopened.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A persona chat that was sent and reopened puts a new display name into its system prompt, and that prompt is saved
- [x] #2 The same holds for a saved fork, a temporary fork that is then saved, and a temporary persona chat that is then saved
- [x] #3 A fork of a persona chat shows the persona's name at once, without reopening
- [x] #4 Changing the display name in the settings form keeps the persona template
- [x] #5 A system prompt typed by the user in a persona chat is kept when the display name changes, also after reopening
- [x] #6 After Buddy settings give a chat another persona or none, the old persona's prompt and name do not come back
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each path with the real store and a SQLite file, reopening the chat in a second store.
2. Build the saved roleplay context in one place, and carry the template and name through the fork snapshot.
3. Let a typed system prompt replace a persona template, as it already does for a character template.
4. Run the store, fork, promotion and persistence tests; get a review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Reported for forks and saved temporary chats. Reproducing it showed that every persona chat lost its template at its first send, because each place that wrote the roleplay context listed its fields by hand and most left the persona template out.

- `session_roleplay_context` in `console_roleplay_metadata.py` now builds the context for the name-change write, the guard on system prompt writes and the save of a temporary chat. The first send still lists its fields: it leaves the character name out on purpose, because a name that is not display-safe would refuse the send.
- The fork snapshot carries `persona_system_template` and `assistant_name`, and both are part of its fingerprint.
- `set_session_system_prompt` clears the persona template, as it did for characters; otherwise a template that now survives would replace a typed prompt. Applying the prompt again also finishes a clear that failed to save.
- Review found that a persona change in Buddy settings left the old template and name in place. The lost template had hidden this, so `console_persona_assignment.py` now clears them in the same transaction.

Templates that were already lost are not restored: ADR-346 rejects reading the persona's prompt again on reopen.

Files: `console_chat_store.py` (33 lines shorter, size limit lowered), `console_chat_fork.py`, `console_roleplay_metadata.py`, `console_persona_assignment.py`. Tests: `Tests/Chat/test_console_persona_template_saved.py`, `test_console_persona_assignment.py`, `test_console_chat_fork.py`.
<!-- SECTION:NOTES:END -->
