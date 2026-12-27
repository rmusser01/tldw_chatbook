---
id: TASK-38935
title: List current conversation outputs with provenance
status: Done
created_date: 2026-11-05 16:08
updated_date: 2026-12-25 18:01
labels:
- console
- artifacts
- library
priority: high
references:
- https://uxplanet.org/anthropic-just-shipped-claude-2-0-bbb46a9c1383
documentation:
- Docs/Architecture/artifacts.md
- Docs/Architecture/canvas.md
- Docs/Architecture/console-file-authority.md
- backlog/decisions/172-library-artifacts-browse-and-navigation.md
- backlog/decisions/121-local-versioned-canvas-artifacts-and-browser-sandbox.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give users one reliable place to find deliverables created during a conversation. Preserve the distinction between temporary output, saved content, and generated files that are no longer available.

This task is the read-only list. Acting on an entry (open, revise, export, locate in Library) is separate follow-up work that builds on it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A current-conversation Outputs section lists supported generated files, Canvas revisions, and saved notes/artifacts only when their existing owners establish a valid relationship to that conversation.
- [x] #2 Each entry identifies its type, actual source turn/run where known, and temporary/saved/missing status; unlinked or legacy provenance is labeled unknown.
- [x] #3 The list is read-only: it offers no open, revise, export, or locate actions, and rendering it changes no item.
- [x] #4 Items retain their canonical storage and lifecycle owners; the feature creates no aggregate artifact database, duplicate content store, or automatic retention promise.
- [x] #5 Entries follow exact conversation, branch/revision, workspace, and file authority; missing files, revoked bindings, and owner read failures remain explicit.
- [x] #6 Mounted and targeted owner-integration checks cover mixed output kinds, revisions, empty/unavailable states, and session switching without stale entries.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Implementation planning records ADR required: yes/no, ADR path, and reason; any required new or amended ADR is accepted and linked before implementation begins.
- [x] #2 Automated tests (unit + integration) cover any new logic, the linter and formatter pass, and `./scripts/preflight.sh` passes, per CLAUDE.md's Definition of Done.
- [x] #3 Relevant user guidance and living Architecture documentation describe the delivered behavior and its limits.
<!-- DOD:END -->

## Implementation Plan

Plan: Docs/superpowers/plans/2026-12-25-conversation-outputs.md
Design: Docs/superpowers/specs/2026-12-22-conversation-outputs-design.md (approved by the owner 2026-12-25)
ADR required: yes. ADR path: backlog/decisions/436-console-conversation-outputs-read-projection.md (accepted). Reason: a new read projection over six owners, and a new link recorded on save.
1. Record the conversation and saved reply on every Console save
2. Entry types and row wording
3. Read the six owners
4. The panel section
5. Guides, live run and final checks

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The Console Inspector has a read-only **Outputs** section below Tools. It lists the generated images and videos, Canvases, changed files, notes and Chatbook artifacts of the current conversation, each with its source reply and what is known about it now.

Main decisions (ADR-436):
- The list is composed at read time from the six existing owners. There is no table, migration or copy of content.
- An item is listed only when its owner's own record ties it to the conversation. Items of replies on another branch are left out. A reply that cannot be found is shown as "source reply unknown".
- Each owner fails on its own and is named, so a failed read never looks like an empty list.
- Every Console note save now records `conversation:<id>`, and note and Chatbook saves record the saved message ID instead of the in-memory one, which changed on every reload. Both come from the chat that owns the message, not the active one.
- Reads run on a worker thread, only while the section is open, and never per streamed chunk. The change-review publication revision is watched too, because changed files are recorded after the run has ended.

Limits:
- Rows cannot be opened, exported or changed (TASK-42311).
- An undo from a reply's file card shows by itself. An undo on the Change Review screen, adding an image version, unlinking or deleting a folder, and deleting a note in Library show after Refresh or the next read.
- "On disk" means the folder is there; single files are not checked.
- At most 50 rows, newest reply first and, within a reply, newest item first. Older notes saved without a conversation keyword stay unlisted.
- At most two reads run at once. If both hang, for example on a network folder that stopped answering, the list waits for them, in other chats too.
- Files rows go when Change Review deletes its records (30 days by default).

Verified live on fefe41743e, 2026-12-25, in a scratch profile at 235x60 with a scripted local model: a real `fs_edit` turn whose Files row appeared without Refresh (6 s and 3 s after the reply ended, load average about 70); a note, a Chatbook and a Canvas appearing by themselves; a second Canvas revision; regenerating a reply and switching between its versions; folder missing, undone and no longer linked; a note deleted in Library; switching chats; a temporary chat; and a restart with the section open. Image, video, older-note and more-than-50 rows used seeded data. Failed reads and tracking errors are covered by tests only.

Checks on 4eeb622790: preflight and lint clean; Architecture 416 passed; 601 of the 608 tests in the files this branch changes passed. The other 7 (five in `test_console_generation_actions.py`, two in `test_console_native_chat_flow_messages.py`) failed the same way on dev, because their stand-ins and steps were out of date; they are updated here, since CI runs every test file a PR changes.

Files: `Chat/console_outputs.py`, `Chat/console_outputs_reader.py`, `DB/conversation_output_queries.py`, `UI/Console_Modules/outputs_section.py` (new); `Chat/console_rail_state.py`, `Chat/console_chat_controller.py`, `Chat/console_save_targets.py`, `Chatbooks/artifact_registry_snapshot.py`, `DB/AgentRuns_DB.py`, `UI/Console_Modules/{inspector_data,message,review_selection,right_rail,wiring}.py`, `Utils/timestamps.py`; `Docs/User_Guide/console.md`, `Docs/User_Guide/console/{chat-basics,context-and-rag}.md`, `Docs/User_Guide/library/notes.md`, `Docs/Architecture/{artifacts,console}.md`.
<!-- SECTION:NOTES:END -->
