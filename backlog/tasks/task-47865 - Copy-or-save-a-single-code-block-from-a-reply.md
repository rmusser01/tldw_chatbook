---
id: TASK-47865
title: Copy or save a single code block from a reply
status: Done
created_date: 2026-12-19 21:15
updated_date: '2026-12-19 22:30'
labels:
- console
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). Copy copies the whole message (Chat/console_message_actions.py:1239-1244); More… offers Open in Canvas only for html/mermaid fences (:775-783); nothing copies or saves one code block.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 More… offers Copy code N and Save code N… for each fenced block, reusing the existing fence parser
- [x] #2 Save writes through the existing path validation and reports the saved path
- [x] #3 Regression tests cover copy and save for an untagged and a tagged fence
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reuse the existing fence parser: lift the MarkdownIt fence walk out of assistant_canvas_html_blocks into assistant_code_blocks(message) -> ((language, source), ...) and have the Canvas parser use it.
2. Message actions: add Copy code N / Save code N… per fence to the overflow (More…) group; dispatch copy-code-N to a clipboard result holding only that block, save-code-N to a result carrying the block; save-code is gated off in a temporary chat like Save image.
3. Screen routing (Console_Modules/message.py): keep the whole-message presentation override for "copy" only (it would otherwise replace the block); route save-code-N to a small save_code_block helper that reuses the Save .md path prompt and write (validate_path_simple, "Saved X to folder." toast).
4. Tests (red first): service listing/dispatch for an untagged and a tagged fence, temporary-chat gating, the save write through validation (both fences + a refused path), and the real screen routing for copy and the save prompt. Docs in chat-basics.md.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Copy copied the whole message (Chat/console_message_actions.py "copy" dispatch, message.content) and More… only had Canvas actions for html/mermaid fences.

- Parser: `assistant_code_blocks(message)` in Chat/console_message_actions.py is the existing MarkdownIt fence walk lifted out of `assistant_canvas_html_blocks`, which now filters its output (identities and ordinals unchanged). Complete assistant replies only; language = first info word, case-folded.
- Actions: each fence adds `copy-code-N` "Copy code N" and `save-code-N` "Save code N…" to the More… group. Dispatch returns the block as `clipboard_text` (toast "Copied code block N to clipboard.") or, for save, as `target_content`. A stale/out-of-range N is refused ("That code block is no longer available."). Save is disabled in a temporary chat through a new `save-code` row in `EPHEMERAL_BLOCKED_ACTIONS` (same rule as Save image), and the screen re-checks it before prompting.
- Screen: `UI/Console_Modules/message.py` replaced every clipboard result with the whole-message presentation text; that override is now limited to `copy` (a mutation run with the old line makes the new UI test copy the full reply). `save-code-N` calls `markdown_export.save_code_block`, which reuses `ConsoleSaveMarkdownModal` (new optional `title`, "Save code to…") and the existing `_write_and_report` write: `validate_path_simple`, folder creation, per-file lock, and the "Saved <name> to <folder>." toast (markup=False). Suggested path `~/Downloads/code-N<ext>`, extension from `FileExtractor.LANGUAGE_EXTENSIONS` (`.txt` when untagged).
- Tests: Tests/Chat/test_console_message_actions.py::test_more_offers_copy_and_save_for_each_untagged_and_tagged_fence, ::test_save_code_is_disabled_in_a_temporary_chat_and_copy_is_not; Tests/Console/test_console_markdown_export.py::test_save_code_prompts_writes_through_validation_and_names_the_path[untagged|tagged], ::test_save_code_refused_path_is_reported_not_written; Tests/UI/test_console_native_chat_flow_messages.py::test_more_copy_code_copies_one_block_and_save_code_asks_for_a_path. All red before the change (missing helper/actions), green after.
- Docs: Docs/User_Guide/console/chat-basics.md (More… contents and a "take one code block" paragraph).

Files: tldw_chatbook/Chat/console_message_actions.py, tldw_chatbook/Chat/console_ephemeral.py, tldw_chatbook/UI/Console_Modules/message.py, tldw_chatbook/UI/Console_Modules/markdown_export.py, tldw_chatbook/Widgets/Console/console_save_markdown_modal.py, the three test files, chat-basics.md.
Review fixes (2026-12-20):
- Major: Save code N… overwrote without asking. The suggested `~/Downloads/code-N.ext` is now the first free name (`code-1-2.py`, …), worked out off the UI loop before the prompt opens (`_free_path`). A typed path that exists is opened with exclusive create ("x"), so nothing is replaced unasked. The resulting `MarkdownFileExists` asks through `ConfirmationDialog` ("Replace file?"), and Replace writes it over. Save .md for a whole chat keeps its existing replace behaviour.
- Tests (red at 1a73363bf1): Tests/Console/test_console_markdown_export.py::test_save_code_suggests_a_name_no_file_has_yet and ::test_save_code_asks_before_replacing_a_typed_path_that_exists[cancel|replace]. Docs: chat-basics.md.
Round 3 review fixes (2026-12-20):
- `except FileExistsError` also caught `parent.mkdir`'s error (a dangling-link folder), even with replace=True. Replace then re-prompted forever, and Save .md prompted for a file that did not exist. Only the `open("x")` maps to `MarkdownFileExists` now; mkdir's error is a plain "Could not save" failure.
- `_free_path` uses `os.path.lexists`, so a dangling link is never suggested as free. A replacing write refuses a link at the target ("it is a link to another file") instead of writing through it. This also applies to Save .md.
- Tests (red first): test_console_markdown_export.py::test_a_dangling_link_parent_is_a_plain_failure_not_a_replace_prompt[replace|create], ::test_replace_does_not_write_through_a_link_at_the_target, ::test_save_code_never_suggests_a_dangling_link_as_free. Docs: chat-basics.md and sessions-tabs-workspaces.md.
Round 4 review fixes (2026-12-20):
- Round 3's link refusal applied to every replacing write, which also blocked Save .md onto a linked dotfile, and its `is_symlink` check ran apart from the write (a TOCTOU gap). Now only Save code's Replace refuses a link (`follow_links=False`, passed by `_ask_to_replace`, which only Save code reaches). It opens with `O_NOFOLLOW`, so the check and the write are one call; ELOOP (EMLINK on BSD) gives the same plain message. Windows has no `O_NOFOLLOW`, so there it checks `is_symlink` first. Save .md writes through a link as before, and its User Guide line is reverted.
- Tests (red first): test_console_markdown_export.py::test_save_md_still_writes_through_a_link_at_the_target, ::test_save_code_replace_refuses_a_link_at_the_target_in_one_step (patches `Path.is_symlink` to False, so the refusal must come from the open).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
