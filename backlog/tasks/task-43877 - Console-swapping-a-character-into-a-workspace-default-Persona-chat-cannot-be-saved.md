---
id: TASK-43877
title: "Console: swapping a character into a chat that started as the workspace default Persona applies it in memory but cannot save it"
status: Done
assignee: []
created_date: '2026-12-01 17:15'
updated_date: '2026-12-01 17:45'
labels:
- console
- characters
- personas
- bug
priority: medium
references:
- tldw_chatbook/UI/Console_Modules/session.py
- tldw_chatbook/Chat/console_chat_store.py
- tldw_chatbook/DB/ChaChaNotes_DB.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-01 while confirming, in the real app, that a character can be attached to a chat inside a workspace (`origin/dev` `b6af34c6f1`, real app in an isolated profile, driven through the Console's own character picker).

**It works on a plain chat in a workspace.** With "Assistant: General" showing, choosing a character in the picker and pressing **Swap in this chat** made the same chat a character chat: saved, the character's greeting added, the status strip reading `Character: <name>`.

**It does not work on a chat that started as the workspace's default Persona.** Open a new chat in a workspace whose default Persona is set (it starts as that Persona, `assistant_kind="persona"`, `persona_memory_mode="read_only"`), then swap a character into it:

- the character is applied in memory (`assistant_kind="character"`, the character's system prompt, `character_name`);
- a toast says **"Character changed for this session, but the change could not be saved."**;
- nothing is saved (`persisted_conversation_id` still false, no greeting);
- the status strip still reads the **Persona's** name, and `settings.character_label` still holds it, because the swap returns before the screen is refreshed.

**Cause.** The save is refused by the database:

```text
InputError: persona_memory_mode is only valid for persona-backed conversations.
  ChaChaNotes_DB._normalize_conversation_identity  (a "character" conversation may not carry a memory mode)
  <- add_conversation <- chat_persistence_service.create_conversation
  <- _persist_session_if_needed
```

`_swap_console_session_character` (`UI/Console_Modules/session.py`) rebinds `runtime_backend`, `assistant_kind`, `assistant_id`, `assistant_authority_id` and `character_id`, and the store's `_swap_session_character_roleplay` retires the persona name and system template, but neither clears the session's `persona_memory_mode`. The database rule dates from 2026-04-20 and the swap from 2026-08; Persona sessions with a memory mode arrived with workspace assistant defaults (ADR-325, 2026-08-29), after the swap was written.

A second gap in the same path: the warning is logged as `Character swap: roleplay template seed failed (error_type=InputError)`, the exception's type only, so the log does not say why. The message above was recovered by wrapping the store call.

Not known:
- what the user sees after restarting the app with that chat (nothing was saved, so the Persona is expected back; not observed);
- whether Roleplay's **Chat now** into a Persona chat has the same fault (it uses a different entry point, `_start_character_console_session`);
- whether the picker's **Default Assistant** choice, going the other way on a character chat, has an inverse problem.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Swapping a character into a chat that started as a Persona is saved like it is on a plain chat: no warning toast, the conversation row exists afterwards, and the character's greeting is present when the chat was empty.
- [x] #2 After that swap the session carries no Persona identity: `persona_memory_mode` and the Persona's label are cleared, and the status strip shows the character's name.
- [x] #3 The swapped chat still belongs to the same workspace.
- [x] #4 A failed save on this path logs the exception's message and traceback, not only its type.
- [x] #5 Roleplay's "Chat now" is checked against the same database rule and either passes or is filed as its own task. (The picker's "Default Assistant" row is the built-in character card, so it takes the swap path #1 covers.)
- [x] #6 A test drives the picker's "Swap in this chat" on a workspace-default-Persona chat through the real Console and asserts #1 to #3.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A (bug fix inside the swap's existing contract: ADR-346's one-name-set invariant already says a character swap retires the persona identity)
Reason: No storage, boundary or contract changes; the swap clears state it already claims to retire.
```

1. Tests first. A store test with a real persistence service: swap a character into a persona session that carries a memory mode and a label, and expect a saved conversation with the persona state cleared. A real-Console test: a workspace-default-Persona chat, the picker's "Swap in this chat", asserting the save, the cleared state, the same workspace and the status strip.
2. Fix in the one place that already owns the invariant, the store's `_swap_session_character_roleplay`: clear the session's `persona_memory_mode`, and the persona memory mode and label on its settings. The Console module keeps setting the kind and id fields as before.
3. Make the Console's warning log the exception (message and traceback), not only its type.
4. Check Roleplay's "Chat now" against the same rule and record the result.
5. Raise the `console_chat_store.py` size-ratchet row by this change's own lines, with a dated comment.

## Implementation Notes

- **Approach.** The fix is in the one place that already owns the invariant, the store's `_swap_session_character_roleplay`: where it retires the Persona's name and system template (ADR-346's one-name-set invariant), it now also clears the session's `persona_memory_mode`, and the Persona memory mode and label on the session's settings when either is set. The Console module still sets the kind and id fields before calling the store, unchanged. Ten lines in `Chat/console_chat_store.py`.
- **Decisions.**
  - The settings are replaced only when they carry a Persona value, matching the file's habit of replacing settings only on a change.
  - `settings.character_label` is cleared as well as the memory mode: the status strip and headers read that label, and on the broken path it kept showing the Persona's name.
  - The warning in `UI/Console_Modules/session.py` now logs the exception with its traceback (`logger.opt(exception=True)`) instead of its type name, which is one line shorter than before.
- **Tests (written first, red on the old code).**
  - `test_character_swap_off_persona_session_with_memory_mode_is_saved`: a store over a real database; fails on the old code with `InputError: persona_memory_mode is only valid for persona-backed conversations` at `ChaChaNotes_DB.py:10989` and passes on the new one; also reads the saved conversation row back.
  - `test_chat_now_cannot_take_over_a_workspace_default_persona_chat`: pins the precondition behind AC#5. Roleplay's **Chat now** only repurposes a chat that is pristine against the canonical defaults (`is_pristine_session`), and a workspace-default-Persona chat's baseline carries the Persona's prompt, so it never qualifies. The picker's **Default Assistant** row is the built-in character card every database has, so it takes the swap path the fix covers.
  - `test_character_swap_on_a_workspace_default_persona_chat_is_saved` (real Console, isolated profile): a workspace whose default Persona is set, a new chat that starts as that Persona, the picker opened from the status strip's assistant segment by keyboard, **Swap in this chat**; asserts the save, the cleared Persona state, the greeting, the same workspace, no warning toast and the strip showing the character.
- **Verification.** 69 passed on the store tests for personas, swaps, repurposing and pristine sessions; 322 passed across the real-Console test, the roleplay/workspace file, the character prompt-seed, controller, picker, context and chip-action suites, the module size ratchet and the boot-budget guard. Both lint gates pass. Red checks were run both ways for the store test (fix removed, original error; fix restored, pass).
- **Pins.** `Tests/Architecture/test_module_size_ratchet.py`: `Chat/console_chat_store.py` 22280 -> 22290 (+10, the change's own lines); `UI/Console_Modules/session.py` 7012 -> 7011 (it shrank).
- **Documentation.** One sentence in `Docs/Architecture/character-chat.md` recording that a character swap retires the Persona memory mode and label. A lesson in `backlog/docs/lessons-testing-evidence.md`: a store test without a persistence service cannot see a refused save.
- **Modified or added files.** `tldw_chatbook/Chat/console_chat_store.py`, `tldw_chatbook/UI/Console_Modules/session.py`, `Tests/Chat/test_console_chat_store.py`, `Tests/UI/test_console_roleplay_model_workspace.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Docs/Architecture/character-chat.md`, `backlog/docs/lessons-testing-evidence.md`, this task.
- **Not verified.** No restart of the app on a chat that had been left in the unsaved state by the old code (those chats were never saved, so nothing is expected to repair or to break). No message was sent to a model.
- **ADR check.** No new ADR: a bug fix inside the invariant ADR-346 already states.
