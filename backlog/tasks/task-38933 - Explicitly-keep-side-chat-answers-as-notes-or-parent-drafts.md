---
id: TASK-38933
title: Explicitly keep side-chat answers as notes or parent drafts
status: Done
created_date: 2026-11-05 16:08
updated_date: 2026-12-11 02:03
labels:
- console
- side-chat
- notes
priority: medium
references:
- https://uxplanet.org/anthropic-just-shipped-claude-2-0-bbb46a9c1383
- TASK-17167
- TASK-37300
documentation:
- Docs/superpowers/specs/2026-08-14-console-selection-annotations-design.md
- Docs/superpowers/specs/2026-10-28-console-copy-all-response-trace-design.md
- Docs/User_Guide/console/text-selection-and-feedback.md
- tldw_chatbook/Chat/console_side_chat.py
- backlog/decisions/068-console-text-selection-and-annotations.md
assignee:
- '@codex'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users retain a useful side-chat answer through deliberate actions while keeping ordinary side chats disposable. Make the distinction between saving an answer, continuing the parent conversation, and changing Personal Context clear.

Notes are created the way TASK-37300 built them for transcript selections: one Notes creation path behind the **Create Note** and **Create+Go to Note** actions (`ConsoleSelectionNoteRequested`, handled by the Console screen off the UI thread). This task reuses that path and those labels; it adds no second note writer and no "Save as note" action.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A completed or visibly partial side-chat answer offers explicit Create Note, Create+Go to Note and Add to parent draft actions, with partial answers labeled; the note actions carry the same labels and help text as the transcript selection menu's.
- [x] #2 Both note actions save through TASK-37300's Notes creation path and record only valid source provenance; success is acknowledged only after persistence succeeds, and only Create+Go to Note opens the created note.
- [x] #3 Adding to the originating parent stages a user-reviewable draft without sending it, overwriting an existing draft, switching workspaces, or interrupting active work.
- [x] #4 Closed, deleted, changed-authority, or unavailable parent/note destinations produce a clear refusal or recovery choice rather than selecting a different destination.
- [x] #5 Dismissal alone persists no side-chat content, and neither action promotes content into Personal Context or copies the entire parent context.
- [x] #6 Targeted checks cover retained content accuracy, destination errors, existing parent drafts, duplicate activations, and late completion after navigation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/068-console-text-selection-and-annotations.md (accepted amendment)
Reason: Explicitly transfer ephemeral output into existing Notes and draft owners.
Reuse the Notes writer and draft owner. Test retention, partials, failures and duplicate activation.
PR #4071 review follow-up. Enforce the existing ADR-068 source and destination checks through the navigation queue and at screen ownership transfer. Cover a saved-note request whose origin changes during navigation, including the existing retry handoff.
<!-- SECTION:PLAN:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Implementation planning records ADR required: yes/no, ADR path, and reason; any required new or amended ADR is accepted and linked before implementation begins.
- [x] #2 Automated tests (unit + integration) cover any new logic, the linter and formatter pass, and `./scripts/preflight.sh` passes, per CLAUDE.md's Definition of Done.
- [x] #3 Relevant user guidance and living Architecture documentation describe the delivered behavior and its limits.
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added Create Note, Create+Go to Note and Add to parent draft for complete and partial answers. The existing selection-note worker writes the exact displayed answer with side-question provenance and returns its SQLite note ID. The originating composer appends an undoable edit while preserving staged attachments and existing text. Destination changes, preview-only dismissal, duplicate actions, late completion and navigation are covered in mounted and SQLite tests. Updated Console guide and chat-pipeline architecture per amended ADR-068 (backlog/decisions/068-console-text-selection-and-annotations.md). Verification: 151 targeted tests passed, including both UI entry points, the independent main stream, modal ownership and SQLite Notes. Ruff passed on the edited lines and new files. All repository preflight checks passed.
PR #4071 independent review follow-up. The existing source and Notes authority checks now follow Create+Go to Note and its retry through queued navigation and the final screen switch. A changed source leaves the note saved and reports the receipt. A changed endpoint path revokes retention even when the displayed origin stays the same. The combined run passed 135 targeted tests, including the new delayed-navigation and retention regressions. Targeted Ruff and repository preflight passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
