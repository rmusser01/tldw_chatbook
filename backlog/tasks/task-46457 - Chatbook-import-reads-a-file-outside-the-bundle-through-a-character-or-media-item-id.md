---
id: TASK-46457
title: >-
  Chatbook import reads a file outside the bundle through a character or media
  item id
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 02:30'
updated_date: '2026-12-12 18:20'
labels:
  - chatbooks
  - security
  - import
dependencies: []
priority: high
references:
  - tldw_chatbook/Chatbooks/chatbook_importer.py
  - tldw_chatbook/Chatbooks/bundle_names.py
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
- [x] #5 The character card, media metadata and media text readers, the conversation and kept-briefing readers, and the Canvas same-identity compare (its conversation file and each attachment) treat a non-file at their path (a directory, or a Windows device name such as `CONIN$`) as missing or as a conflict, and never open it; a regression test shows each red before the fix without opening a device (the prompt reader keeps `exists()`: its id must match a numeric pattern)
- [x] #6 Character, media, conversation and kept-briefing import errors are length-bounded, and a status message (error or warning, including a not-found file name built from an id) quotes at most the first 120 characters of a manifest item id
- [x] #7 A conversation or kept-briefing manifest path with an anchor (such as the drive-relative `Q:x`) is refused as not relative, with an error that names no profile path
- [x] #8 An id-built file name over 255 bytes (character, media, and the conversation and kept-briefing fallbacks), any manifest path component over 255 bytes or whole path over the archive preflight's member limits of 1,024 bytes or 32 components (strict or note), and a strict manifest path component that names a Windows device (`CONIN$`, `CONOUT$`, `COM0`, the superscript ports, or a trailing-space form such as `NUL .json`), are refused by name before anything touches the filesystem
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
8. After PR #4160's review: rebase onto PR #4157 so the shared helper refuses anchors with fixed text; bound the kept-briefing error and every quoted item id; refuse an over-255-byte built name and a strict device-named component by name; add `is_file()` to the Canvas attachment compare; unit-test `_bundle_item_file_path` and the device-name helper with the filesystem forbidden.
9. After PR #4160's second review: build the conversation and kept-briefing fallbacks through `_bundle_item_file_path`; move the 255-byte limit into `_safe_manifest_relative_path` for every component in both modes; bound the conversation and kept-briefing not-found names and the conversation messages that quote the id; widen the no-filesystem test guard to `os.stat`/`lstat` and `os.path.realpath`/`exists`/`isfile`.
10. Before PR #4160's third review: apply the archive preflight's 1,024-byte and 32-component member limits to manifest paths in `_safe_manifest_relative_path`, both modes, by name and with fixed text, reusing the existing constants.
11. After PR #4160's third review: let the strict-device test accept #4162's refusal wording too, so the merge needs no test edit; correct the #4162 merge recipe and check it by running all three containment files on the resolved merge.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Stacked on PR #4157 (TASK-46240): this branch is rebased onto `9368178b4d`, so the shared `_safe_manifest_relative_path` refuses any anchor before `resolve()` and reports a containment failure as fixed text. Land #4157 first; if this lands first it brings #4157's commits with it.

**Item-id paths.** A new `ChatbookImporter._bundle_item_file_path(extract_dir, item_dir, file_name)` resolves the character card (`character_<id>.json`), media metadata (`media_<id>.json`) and media text (`media_<id>.txt`). It works in this order:
- It refuses a built name over 255 bytes. Linux allows no longer component, and there `is_file()` raised `ENAMETOOLONG` with the full path.
- `validate_filename` refuses a separator or `..`, as the conversation fallback does.
- The strict helper then refuses an anchor or a device name, still before any filesystem call, and resolves the rest inside `extract_dir`.

A refused id raises into the item's existing `except`, which records one failure and an error naming the id.

**Reachable on dev `87e7233194`.** All six crafted-id tests (three paths, each with `/` and, on Windows, `\`) put the outside file's text into `character_cards` or `Media`. The media text path sits one directory above the metadata path, so one id can keep the metadata inside the bundle while the text resolves outside it. Absolute, rooted, UNC and drive-relative ids cannot escape, because the fixed prefix makes the first component relative. Only a `..` walk escapes.

**Non-file readers (PR #4157 review).** On Windows a device name resolves inside any directory and `exists()`. `validate_filename` accepts `CONIN$`, `CONOUT$`, `COM0`, the superscript ports and trailing-space forms (`NUL .json`). So the conversation and kept-briefing readers, and the Canvas same-identity compare that reads the conversation file through the same helper, could have opened the console. Now:
- The character, media, conversation and kept-briefing readers check `is_file()`.
- The Canvas compare raises `same_identity_conflict` for a non-file conversation file or attachment.
- The strict helper refuses a device-named component by name (`is_windows_device_name`), so `resolve()` never opens a handle to it. Strict names come from ids, so no real export is refused. The note path (non-strict, named from titles) keeps #4157's `is_file()` rule.
- The prompt reader keeps `exists()`: its id must match `_PROMPT_ARCHIVE_ITEM_ID`.

**Error text.**
- Before the stack, a drive-relative manifest path (`Q:x`) passed `validate_filename` and was not `is_absolute()`. The conversation and kept-briefing errors then carried `relative_to`'s message naming the profile path (the kept one unbounded). After the stack it is refused as "must be relative".
- The kept-briefing `except` now uses `_bounded_error_text`, which the notes for the previous round wrongly said it did not need.
- Character, media and kept-briefing errors quote at most the first 120 characters of an id (`bounded_item_id`). `ContentItem.from_dict` checks neither the type nor the length of an id.

**Canvas same-identity attachment compare.** The path is built from the local message id, which a bundle cannot set: graph messages get `uuid5(...)` under the new conversation, and the others get a generated id. A missing or directory member used to surface as a fatal error naming the extraction path; it is now a conflict. `ChatSyncSource.append_chat_message` keeps a Sync-supplied message id unchecked, and that is being judged on PR #4160 separately.

**Out of scope (separate security PR).** Archive extraction through a `D:` component, and the attachment reader resolving UNC paths. This rebase did not touch those lines.

**Conversation and kept-briefing fallbacks (PR #4160 second review).** With no manifest `file_path`, `conversation_<id>.json` and `kept_briefing_<id>.json` are built from the id, and they now go through `_bundle_item_file_path` like the character and media names, so they get the same rules: one component, no device, contained. The 255-byte limit moved into `_safe_manifest_relative_path` and applies to every component in both modes, so #4157's note paths get it too. The archive preflight already refuses a longer member, so no real export names one. The not-found warnings (`Conversation file not found`, `Kept briefing file not found`), the missing-character warning and the conversation error quote the name or id through `bounded_item_id`. Before this, a V1 conversation with a 5,000-character id and no `file_path` warned with the whole name, and on Linux (by reading) `is_file()` would raise `ENAMETOOLONG`, whose text names the profile path. Logger lines are unchanged.

**Whole-path limits (before the third review).** `_safe_manifest_relative_path` also refuses, by name and in both modes, a path over the archive preflight's member limits (`_MAX_ARCHIVE_PATH_BYTES` = 1,024, `_MAX_ARCHIVE_PATH_DEPTH` = 32, reused as they are), with the fixed text "file path is too long". No extracted member is longer, so such a path names nothing in the bundle. On Linux, by reading, a deep path of short components past `PATH_MAX` made `is_file()` raise `ENAMETOOLONG` quoting the full path. On Windows a 4,089-character path reads as missing, so the test asserts only that the path is refused by name with no filesystem call.

**Name rules module.** The two name-level helpers live in a new stdlib-only module, `tldw_chatbook/Chatbooks/bundle_names.py`: `is_windows_device_name` (with `WINDOWS_DEVICE_STEMS`) and `bounded_item_id` (with `MAX_REPORTED_ITEM_ID_CHARS`). They need no importer state, and the importer imports them. The second review added `is_name_too_long` (with `MAX_NAME_BYTES = 255`). The move keeps `chatbook_importer.py` under the 4,000-line row; behaviour is unchanged.

Files: `tldw_chatbook/Chatbooks/chatbook_importer.py`, `tldw_chatbook/Chatbooks/bundle_names.py` (new), `Tests/Chatbooks/test_chatbook_item_id_containment.py` (new), `backlog/docs/lessons-testing-evidence.md` (two entries).

Verified on Windows, private-profile runner:
- Rounds 0 and 1, base `87e7233194`. Dev's importer failed all 12 tests: the crafted ids read the secret, the non-file rows opened directories, and the Canvas compare raised `PermissionError`. `728d6396a0` failed the six non-file rows. With the fix: 12 passed.
- Round 2 (this file now has 57 tests; 9 more in the TASK-46240 file):
  - With the importer at the pre-stack round-1 head `4538bc9805`: 42 failed. Both `Q:x` rows failed, their errors naming the profile path (`'Q:outside-46457.json' is not in the subpath of 'C:\\...\\import_...'`). The other 40 are listed in the next bullet.
  - With the rebased round-1 head `e30b2b64ec`: 40 failed. The `Q:x` rows pass there, because the stack fixes them.
    - The Canvas attachment rows raised `FileNotFoundError` or `PermissionError` with the extraction path.
    - The long-id rows produced only a not-found warning, with the whole id in the name. The separator row's error quoted all 202 characters of the id.
    - The helper and strict-path device rows touched the filesystem (`Path.resolve` was patched to fail), and so did the over-255-byte row.
    - The 24 device-table rows failed because the helper did not exist.
  - With the fix: 57 passed, and the TASK-46240 file passed 9.
- `Tests/Chatbooks/ -n 2`: 732 passed, 8 skipped, 69 failed, 31 errors. All 80 nodes of the dev failure set fail. The 20 others are in `test_note_frontmatter_round_trip.py`, where the Notes vault discovery raised `ImportSelectionError` under load. That file passes 67/67 alone on this branch. None is in either new file.
- Pinned ruff 0.16.6 gate: passed. Preflight: only "Canvas Mermaid generated assets" fails, as on every branch here. The diagnostic inventory verifies, since no logger call changed.
- Round 3 (the helper move into `bundle_names.py`):
  - The item-id file now has 62 tests (a 5-row `bounded_item_id` table added; the device table imports from `bundle_names`). It passed 62, and the TASK-46240 file passed 9.
  - All of `Tests/Architecture/` at `-n 2`: 62 failed, 1546 passed, 6 skipped. The same 12 files at `1e280210d1` (pre-move) failed 63: the same 62 plus `test_every_module_of_the_guard_size_has_a_row`, which named `chatbook_importer.py` there and passes after the move. None of the 62 mentions Chatbooks: they are the local recovery-entrypoint, backup-inventory, cp1252 decode and source-census failures, and the pre-existing `watchlists_collections_screen.py` budget row.
  - No census needs a row for the new module. It imports only `re`, logs nothing, holds no path or timestamp, and is not a package export. The tier policy treats an added file as an ordinary change.
- Round 4 (PR #4160 second review), 70 tests in the item-id file:
  - With the importer at `8db825013b`: 8 failed, exactly the new rows. The two fallback guard rows did not raise (the name was built and returned unchecked). The strict and note component guard rows touched the filesystem. The four import rows (conversation and kept-briefing, fallback and over-long manifest component) recorded no error at all: they failed only through a not-found warning. The other 62 passed under the wider guard.
  - With the fix: 70 passed, and the TASK-46240 file passed 9.
  - `Tests/Chatbooks/` with `test_module_size_ratchet.py` at `-n 2`: 974 passed, 8 skipped, 55 failed, 31 errors. The ratchet's one failure is dev's `watchlists_collections_screen.py` budget row, and `test_every_module_of_the_guard_size_has_a_row` passes. Outside `test_note_frontmatter_round_trip.py`, the 79 failing nodes are exactly round 2's, most of them the local `RecoveryRequired: raw_source_selection_changed` profile trap. The 6 frontmatter failures are the Notes vault-discovery `ImportSelectionError` (`selection_changed`) under load, and that file passes 67/67 alone. Ruff gate passes; preflight fails only "Canvas Mermaid generated assets", and the diagnostic inventory verifies.
- Pass 4 (the #4162 merge story):
  - Merged with #4162 at `a4cea3674b`, #4162's `has_unsafe_component` refuses strict device names first, with "names a reserved file". The four rows of `test_a_strict_manifest_path_naming_a_device_is_refused_by_name` pinned "cannot name a device" and failed after a clean text merge (the reviewer's run). The test now asserts refusal by name with no filesystem call and accepts either wording.
  - Against #4157's head `9368178b4d`, the changed test still fails all 4 rows: the filesystem was touched, because `resolve()` was reached.
  - This branch merged with #4162 at `a4cea3674b`, resolved with the corrected recipe below (4,030 lines), passes all three containment files: 145 tests (62 + 74 + 9). The same merged tree with this branch's previous test file (`a6b7e97277`) fails those 4 rows with "Regex pattern did not match".
  - On this branch: 74 passed, and the TASK-46240 file passed 9.
- Pass 3 (whole-path limits), 74 tests in the item-id file:
  - With the importer at `551fa51408`: 4 failed, exactly the new rows (over 1,024 bytes and deeper than 32, each strict and note). Each one reached `resolve()`, which the guard fails. The other 70 passed.
  - With the fix: 74 passed, and the TASK-46240 file passed 9.
  - `Tests/Chatbooks/` at `-n 2`: 749 passed, 8 skipped, 69 failed, 31 errors. Outside `test_note_frontmatter_round_trip.py`, the 79 failing nodes are exactly round 2's. The 21 frontmatter failures are the Notes vault-discovery `ImportSelectionError` under load and the `KeyError`s that follow from it; that file passes 67/67 alone. Ruff gate passes; preflight fails only "Canvas Mermaid generated assets", and the diagnostic inventory verifies.
- Size: `chatbook_importer.py` is 3,851 lines on dev, 3,907 with #4157, and 3,992 on this branch.
  - With #4116 at `b97441e214` it comes to 4,124 (`git merge-tree`). The one note-check conflict is resolved by keeping #4116's casefold fallback and `is_file()` for both checks.
    - One narrow edge case: the new limits run before #4116's casefold fallback, so a note whose manifest path is the longer normalization form (NFC against NFD) and goes past a limit gets an error instead of the fallback match.
  - With #4162 at `a4cea3674b` it comes to 4,030. There are three hunks:
    - keep both imports;
    - in the manifest helper, take #4162's `is_anchored_path` and `has_unsafe_component` checks, then keep this branch's whole-path limit check, which git puts inside the same hunk. After the merge the strict device branch is redundant (harmless; the consolidation is TASK-46333);
    - in the note reader, keep #4162's anchor raise, then its `has_unsafe_component` not-found block, in that order, then #4157's `_safe_manifest_relative_path(..., strict_names=False)` call, and drop only the raw join. Without the anchor raise, #4157's `[absolute]` and drive-qualified rows become not-found warnings (2 failures). #4157's call alone fails #4157's `NUL` test and both rows of #4162's device-note test (3 failures).
    - After rebasing onto the other PR, run all three containment files (`test_chatbook_note_path_containment.py`, `test_chatbook_item_id_containment.py`, `test_chatbook_archive_extraction_anchors.py`). CI's tier policy maps no Chatbooks source to tests, and a clean text merge broke 4 tests.
  - `test_every_module_of_the_guard_size_has_a_row` requires a `_BUDGETS` row at 4,000 lines (`_ROW_REQUIRED_AT_LINES`). This branch is under it; this branch plus #4116, and this branch plus #4162, are not. So whichever lands second of this PR and either of those needs a row or a further split. The light tier (`run_light.py` / `tier_policy.py`) never selects that test for this file, so that PR's own check stays green and dev turns red. No row is added here; the owner decides.
<!-- SECTION:NOTES:END -->
