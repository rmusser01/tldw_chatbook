---
id: TASK-46457
title: >-
  Chatbook import reads a file outside the bundle through a character or media
  item id
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 02:30'
updated_date: '2026-12-12 04:30'
labels:
  - chatbooks
  - security
  - import
dependencies: []
priority: high
references:
  - tldw_chatbook/Chatbooks/chatbook_importer.py
  - Tests/Chatbooks/test_chatbook_item_id_containment.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a file people receive from someone else, so every manifest value is untrusted text, item ids included. The importer builds the character and media file paths from the manifest item id with no check (`character_<id>.json`, `media_<id>.json`, `media_<id>.txt`). The conversation and kept-briefing fallbacks build the same kind of name and run it through `validate_filename` first. A crafted id such as `x/../../../../<somewhere>/card` therefore walks out of the extraction directory: the importer reads that local file and stores its fields in the user's character or media database, where they can later be exported, synced or shared.

Found while auditing the importer's manifest-derived paths for TASK-46240 (PR #4157, the note `file_path` fix). A probe on dev `87e7233194` imported an outside `.json` file's contents into `character_cards` and into `Media`. Prompt ids are already checked against a fixed pattern and are out of scope.

PR #4157's review then showed that a path inside the bundle can still be no file. On Windows a device name resolves inside any directory and `exists()`, and reading it reads the device: `CON` or `CONIN$` waits on console input. `validate_filename` refuses `CON` and `NUL`, but not `CONIN$` or `CONOUT$`. So a conversation or kept-briefing manifest path such as `content/conversations/CONIN$` passes the strict check, and those readers, like the character and media ones, open whatever `exists()`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No character or media item id in a chatbook manifest can make the import read a file outside the extracted bundle, whether as the character card, the media metadata or the media text
- [x] #2 Only the item with the crafted id is refused, counted as a failed item with an error naming it; the bundle's other items of the same type still import
- [x] #3 No error, warning or result message from the import carries the outside file's contents
- [x] #4 A regression test imports real crafted bundles through `ChatbookImporter.import_chatbook` into file-backed SQLite and fails on the code before the fix, for each of the three paths
- [x] #5 Every reader of a bundle path (character card, media metadata and text, conversation, kept briefing, and the Canvas same-identity compare) treats a non-file there as missing (a directory, or a Windows device name such as `CONIN$`) and never opens it; a regression test shows each reader red before the fix without opening a device
- [x] #6 Character and media import errors are length-bounded, as conversation errors already are
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List every path in `chatbook_importer.py` built from a manifest item id; check which are already validated (conversation and kept-briefing fallbacks, prompt ids) and which are not (character card, media metadata, media text).
2. Write the regression test first: real ZIPs whose manifest pairs one legitimate item with one crafted id walking out of the bundle with `/` (and `\` on Windows), with a negative control that the crafted name really resolves to the outside file. Cover the media text path with an id that keeps the metadata inside the bundle while the text resolves outside it. Show all red on dev.
3. Add one helper that runs the id-built name through `validate_filename`, as the conversation fallback does, then resolves it with the strict `_safe_manifest_relative_path` containment check. Use it at the three call sites. A refused id raises inside each item's existing `try`, whose `except` records the failure and an error naming the id.
4. Check whether absolute or rooted ids can escape at all, given the fixed `character_`/`media_` prefix.
5. Run `Tests/Chatbooks/` and compare the failure set with dev's; ruff gate, size ratchet, preflight; check `git merge-tree` against PR #4157.
6. Record the TASK-46240 lesson (`validate_filename` cannot check title-built names) in `backlog/docs/lessons-testing-evidence.md`.
7. After PR #4157's review: switch every bundle-path reader from `exists()` to `is_file()` and bound the character and media error text. Test with directories, which pass the same checks and `exists()`, so no test opens a device. Trace whether the Canvas same-identity attachment compare can be reached with path text. Record the device-name lesson.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A new `ChatbookImporter._bundle_item_file_path(extract_dir, item_dir, file_name)` resolves the character card (`character_<id>.json`), media metadata (`media_<id>.json`) and media text (`media_<id>.txt`). It runs the id-built name through `validate_filename`, as the conversation and kept-briefing fallbacks do (that refuses a separator or `..`), then resolves it with the strict `_safe_manifest_relative_path` containment check. A refused id raises into each item's existing `except`, which records the failure and an error naming the id. Every bundle-path reader now checks `is_file()` instead of `exists()`, and the character and media `except` blocks use `_bounded_error_text(e)`.

**Reachable on dev `87e7233194`.** All six crafted-id tests (three paths, each with `/` and, on Windows, `\`) put the outside file's text into `character_cards` or `Media`. The media text path sits one directory above the metadata path, so one id can keep the metadata inside the bundle (`extract/<target>.json`) while the text resolves outside it. Absolute, rooted, UNC and drive-relative ids stay inside the bundle, because the fixed `character_`/`media_` prefix makes the first component relative (for example `character_C:\Users\...` lands inside `characters/`). Only a `..` walk escapes.

**Non-file readers (PR #4157 review).** A stat-only probe gave `exists() True`, `is_file() False`, mode `c---------` for `CONIN$`, `conin$`, `CONIN$.json` and `CONOUT$.json` as well as the classic names. `validate_filename` accepts `CONIN$`, `CONOUT$` and `CONIN$.json`. So a conversation or kept-briefing manifest path naming one of them passed the strict check, and the reader would have opened the console. The same applies to the Canvas same-identity compare, which reads the conversation file through the same helper. That compare now raises `same_identity_conflict` for a non-file. An id-built name cannot form a device name, because of its prefix, but the character and media readers check `is_file()` too, so every reader follows one rule. The tests put a directory at each path. A directory passes the same checks and `exists()`, and opening it fails with `PermissionError` naming the profile path. So no test opens a device.

**Canvas same-identity attachment compare (traced; not reachable from a bundle).** It opens `extract_dir / attachment["file"]` only after the archived message equals the projection of the stored one. That `file` is built by `ChatbookCreator._export_message_attachments` from the local message id (`content/conversations/attachments/<message_id>-<position><ext>`). The importer never keeps a bundle's message ids. Graph messages get `uuid5(NAMESPACE_URL, "chatbook:<new conversation id>:<old id>")`, and the others get a generated id (`add_message` without `id`). So a bundle alone cannot put path text there. One local writer does keep an outside id: `ChatSyncSource.append_chat_message` takes the message id from the Sync stable key (`conversation_id:message_id`) and checks only that it is non-empty. A message id carrying path text from a Sync server would reach this compare, and before that it would reach the creator's export, which writes `attachments/<message_id>-<position><ext>`. That is outside this task and reported as a follow-up.

**Not changed.** The kept-briefing `except` still uses `str(e)`. Its paths pass the strict check, so a containment failure cannot reach it. `_safe_manifest_relative_path` itself is unchanged here; PR #4157 adds its anchor check and fixed error text, and the two merge cleanly.

Files: `tldw_chatbook/Chatbooks/chatbook_importer.py`, `Tests/Chatbooks/test_chatbook_item_id_containment.py` (new), `backlog/docs/lessons-testing-evidence.md` (two entries).

Verified on Windows, base `87e7233194`, private-profile runner:
- New file, 12 tests. With dev's importer: 12 failed. The six crafted-id tests found the outside text in the DB, the five non-file rows opened the directory (error instead of the not-found warning; the media text row failed its item), and the Canvas compare raised `PermissionError` instead of `CanvasArchiveValidationError`. With this branch's first commit `728d6396a0`: the six crafted-id tests passed and the six non-file tests failed the same way. With the fix: 12 passed.
- The crafted-id tests skip when the profile temp root and `tmp_path` are on different drives (`os.path.relpath` raises there).
- `Tests/Chatbooks/ -n 2`: 695 passed, 8 skipped, 52 failed, 31 errors. Of those 83 nodes, 79 are in the dev failure set recorded for TASK-46240 (80 nodes; the 80th passed this time), most of them the `RecoveryRequired: raw_source_selection_changed` profile trap. The other 4 are `test_note_frontmatter_round_trip.py::test_frontmatter_separator_preserves_body_newlines` rows, which failed in the Notes vault discovery under load (`KeyError: 'notes.md'` from `_import_once`) after a worker died. The file passes 67/67 alone on this branch. None of the 83 is in the new file.
- Both PRs' test files on the tree merged with TASK-46240's branch (`2212d07315`): 19 passed.
- `git merge-tree` against TASK-46240's branch (local `2212d07315` and pushed `80a4da5ec5`), PR #4116 (`b97441e214`) and dev: clean.
- Pinned ruff 0.16.6 gate: passed. Preflight: only "Canvas Mermaid generated assets" fails, as it does on every branch here (Python 3.12.10, stale CRLF copies of `-text` Canvas assets).
- Size: `chatbook_importer.py` is 3,851 lines on dev, 3,899 here, 3,947 merged with TASK-46240, and 3,983 on PR #4116. The size ratchet requires a `_BUDGETS` row at 4,000 lines, so after #4116 lands the next of these to land needs one (or a split).
<!-- SECTION:NOTES:END -->
