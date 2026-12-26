---
id: TASK-43877
title: "Console: swapping a character into a chat that started as the workspace default Persona applies it in memory but cannot save it"
status: To Do
assignee: []
created_date: '2026-12-01 17:15'
updated_date: '2026-12-01 17:15'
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
- [ ] #1 Swapping a character into a chat that started as a Persona is saved like it is on a plain chat: no warning toast, the conversation row exists afterwards, and the character's greeting is present when the chat was empty.
- [ ] #2 After that swap the session carries no Persona identity: `persona_memory_mode` and the Persona's label are cleared, and the status strip shows the character's name.
- [ ] #3 The swapped chat still belongs to the same workspace.
- [ ] #4 A failed save on this path logs the exception's message and traceback, not only its type.
- [ ] #5 Roleplay's "Chat now" and the picker's "Default Assistant" are each checked against the same database rule, and either pass or are filed as their own task.
- [ ] #6 A test drives the picker's "Swap in this chat" on a workspace-default-Persona chat through the real Console and asserts #1 to #3.
<!-- AC:END -->
