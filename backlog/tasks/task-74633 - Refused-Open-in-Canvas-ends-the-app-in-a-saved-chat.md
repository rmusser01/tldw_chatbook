---
id: TASK-74633
title: Refused Open in Canvas ends the app in a saved chat
status: Done
assignee:
  - '@claude'
created_date: '2026-12-31 03:10'
labels:
  - console
  - canvas
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
"Open in Canvas" on an HTML block that Canvas refuses, for example one with an external script, ends the whole app when the chat is saved. In a temporary chat the same click puts a repair request into the composer. A saved chat reports the refusal with a different error, which nothing catches, and an error that leaves a Console button handler closes the app.

Found while six red Console tests were repaired (TASK-73847).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 In a saved chat, opening a refused block puts the same repair request into the composer as in a temporary chat, and the app stays open
- [x] #2 In both kinds of chat the draft stays as it is when Canvas is turned off, the source message changes or another chat is selected while the block is checked
- [x] #3 Any other failure Canvas reports for that click gives a short notice, leaves the draft alone and does not end the app
- [x] #4 No Canvas source reaches the error, its context, the notice or the log
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check on the real `TldwCli` whether the error ends the app.
2. Tests for saved chats: repair request, stale cases, other failures.
3. Raise one error for a refused document from the controller both kinds of chat use.
4. Turn the remaining Canvas failures into a notice where the click is handled.
5. Guide, preflight, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
On the real app, with the keep-alive for handler errors switched on, the click ended the app with return code 1: the error belongs to the Console screen itself, and nothing live is beneath it.

- `ConsoleCanvasController.prepare_import` now raises `CanvasCompileError` with the issues for saved chats too, as it did for temporary ones. It is raised outside the handler, so its context stays empty. The repair request and the late-refusal check that already existed then work for both, and `chat_screen.py` is unchanged. A refusal without issues stays a `CanvasServiceError`: there is nothing to repair.
- The click handler in `UI/Console_Modules/message.py` turns every other failure of the open, or of placing the repair request, into a notice, and logs the class and place only. Examples are a full quota, a busy compiler, a stale source and a composer that is gone. Those ended the app in temporary chats as well.
- `_document_title` in `Canvas/native_authority.py` no longer fails on text such as `<![foo`, which Canvas accepts but Python's `HTMLParser` refuses with an error that quotes the source. The block now opens. Found in review.

`test_late_canvas_compile_refusal_cannot_replace_stale_draft` expected the stale refusal to leave the handler as a `RuntimeError`. It now expects a notice, and runs for both kinds of chat.

Tests: `Tests/UI/test_console_message_controller.py`, `Tests/Canvas/test_service.py`, `Tests/Canvas/test_native_authority.py`. All saved-chat cases fail without the fix; the temporary repair case passes either way and pins that both behave alike.

Local review on Opus: one important finding (a closed list of caught errors missed the title failure above) and six minor ones, all fixed.

Red on dev before this change: `test_scope_shape_is_exact_immutable_and_list_resolution_ignores_clocks`. Its field list missed `CanvasScope.ephemeral` (added by 40dc6c053a); corrected here because it blocks this PR's checks.

Only older Python patch releases raise on `<![foo` (3.12.11 does, 3.12.13 and later do not, and read it as the title), so the title test accepts both results.
<!-- SECTION:NOTES:END -->
