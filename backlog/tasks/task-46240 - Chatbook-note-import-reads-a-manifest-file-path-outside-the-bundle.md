---
id: TASK-46240
title: Chatbook note import reads a manifest file path outside the bundle
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 23:50'
updated_date: '2026-12-12 05:30'
labels:
  - chatbooks
  - notes
  - security
  - import
dependencies: []
priority: high
references:
  - tldw_chatbook/Chatbooks/chatbook_importer.py
  - Tests/Chatbooks/test_chatbook_note_path_containment.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a file people receive from someone else, so everything in its `manifest.json` is untrusted text. Importing notes joins the extraction directory with each note item's manifest `file_path` and opens the result with no containment check, while the conversation and kept-briefing imports send the same manifest field through the importer's containment helper. The archive preflight validates ZIP member names only, never the manifest's `file_path` strings. A crafted bundle whose note item names `../<somewhere>/secret.txt` or an absolute path therefore makes the importer read that local file and store its text as a note in the user's notes database, where it can later be exported, synced or shared.

Found by a code reviewer reading PR #4116 (TASK-34000.81, which edits the same note import loop). Reproduced on dev `87e7233194` with a real crafted bundle through `ChatbookImporter.import_chatbook`: both a relative traversal and an absolute path imported the outside file's text as a note, and the import reported "Successfully imported 2/2 items".
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Importing a chatbook whose manifest gives a note a `file_path` that resolves outside the extracted bundle (a `..` traversal anywhere in the path, an absolute, rooted or drive-qualified path, or a Windows device name such as `NUL`, which counts as outside the bundle) reads nothing outside the bundle and writes none of it to the notes database
- [x] #2 Only the offending note is refused, counted as a failed note with an error naming the item, the same way the conversation import refuses an escaping path; the bundle's other notes still import
- [x] #3 No error, warning or result message from the import carries the outside file's contents, and the refusal error names neither the profile path nor the bundle-chosen target
- [x] #4 A regression test imports a real crafted bundle through `ChatbookImporter.import_chatbook` into file-backed SQLite and fails on the code before the fix
- [x] #5 A path with an anchor (a root, a drive, or a UNC or device prefix) is refused before anything resolves it, so the import never opens an anchored target the bundle named (an unanchored device name such as `content/notes/NUL` still reaches `resolve()`, which opens it with no access rights, before `is_file()` refuses it)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm reachability on origin/dev: check whether the archive preflight or the manifest model validates a note's `file_path` (it does not; preflight checks ZIP member names, `ContentItem.from_dict` copies the string), then reproduce with a real crafted bundle.
2. Write the regression test first: one note inside the bundle, one whose manifest path escapes it, parametrized over a relative traversal and an absolute path, with a negative control that the crafted path really names the outside file. Show it failing on dev.
3. Route `_import_notes`'s path join through `_safe_manifest_relative_path`, the helper the conversation and kept-briefing imports already use. An escaping path raises inside the existing per-note `try`, whose `except` records the failure and an error, as the conversation import's does. Keep the change to that one join so it merges cleanly with PR #4116, which edits the same loop further down.
4. Audit the other manifest-derived path joins in the importer (characters, media, prompts, kept briefings, Canvas sources, attachments) and report any further gap rather than widening this change.
5. Run `Tests/Chatbooks/`, the module size ratchet, the pinned ruff gate and preflight; check `git merge-tree` against PR #4116's branch.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_import_notes` now resolves a note's manifest `file_path` through `_safe_manifest_relative_path(extract_dir, file_path, strict_names=False)` instead of `extract_dir / file_path`.

**Reachable on dev `87e7233194`.** `_preflight_archive` validates ZIP member names (`_validated_archive_parts`) and Canvas source paths, never a content item's `file_path`, and `ContentItem.from_dict` copies the string as given. The new test's three crafted cases (a `../` traversal, an absolute path, and on Windows a drive-less rooted path) each imported the outside file's text as a note; the import reported "Successfully imported 2/2 items".

**Refusal matches the conversation import.** An escaping path raises `ValueError` inside the existing per-note `try`; its `except` records the failure and adds the error "Error importing note <id>: <reason>", as the conversation import's generic `except` does. So it is an error, not a warning, and only that item fails. The reason is the helper's fixed text ("must be relative" or "cannot contain parent directory references"), never file contents. The drive-less rooted case is caught by the resolved containment check, whose message names the resolved local path.

**Deviation: `strict_names=False` for notes.** The strict mode runs every component through `validate_filename`, which refuses any `..` substring. Conversation and kept-briefing files are named from ids, but a note file is named from its title (`sanitize_filename` keeps dots), so a real export of a note titled "Ideas... for later" would be refused. The round-trip test shows it: it failed with the strict call ("Failed to import any items from chatbook") and passes on dev and with this fix. The relaxed mode keeps the absolute-path check, refuses any `..` component, and keeps the resolve plus `relative_to` containment check. The conversation and kept-briefing calls are unchanged (the keyword defaults to strict).

**Other manifest-derived joins audited.** Conversations and kept briefings already use the helper; prompt ids must match `_PROMPT_ARCHIVE_ITEM_ID`; Canvas source paths must equal validated archive members; message attachments have their own dot-component and containment check; the conflict scan reads archive members by name only. Characters and media build their paths from the manifest item id with no check (`character_{id}.json`, `media_{id}.json`, `media_{id}.txt`). A scratch probe on dev imported an outside `.json` file's contents into `character_cards` and `Media` through an id of the form `x/../../../../<path>`. That gap is left out of this task and reported as a follow-up.

Files: `tldw_chatbook/Chatbooks/chatbook_importer.py` (helper keyword and docstring, one call site), `Tests/Chatbooks/test_chatbook_note_path_containment.py` (new).

Verified on Windows, base `87e7233194`, private-profile runner:
- New file with dev's importer: 3 failed (the containment cases; outside text in the notes table), 1 passed. With the fix: 4 passed.
- `Tests/Chatbooks/ -n 2`: 691 passed, 8 skipped, 48 failed, 31 errors. Those 79 nodes, plus one flaky node from an earlier run, all fail on dev's importer too (49 failed, 31 errors). 71 of them are the `RecoveryRequired: raw_source_selection_changed` profile trap.
- `Tests/Architecture/test_module_size_ratchet.py` plus `test_application_services_bundle.py`: 233 passed, 2 failed. The ratchet row for `watchlists_collections_screen.py` (+74 over budget) fails the same way on dev; this change does not touch that file. `test_every_alias_is_still_the_bundle_field_after_mount` errored once at teardown under load, then passed alone with the fix and on dev.
- Pinned ruff 0.16.6 gate: passed. Preflight: every check passed except "Canvas Mermaid generated assets", which is expected here (Python 3.12.10, and stale CRLF copies of `-text` Canvas assets in this worktree). The diagnostic inventory is unchanged, since no logger call changed.
- `git merge-tree --write-tree origin/fix/task-34000.81-chatbook-note-name-collision HEAD` (PR #4116 head `196c1ea8a8`): clean, no conflicts.

**Review round 1 (PR #4157, 2026-12-12).** AC1 and AC3 widened and AC5 added for these findings.
- Windows device names: `content/notes/NUL` (or `CON`, `COM1`, `CONIN$`) passes containment. On Windows 10 with Python 3.12, `resolve()` returns the lexical path inside the bundle, `exists()` is True in any existing directory, and `open()` reads the device. `NUL` imported an empty note, and `CON` would wait on console input. The reviewer's stat-only probe here showed `NUL`, `CON`, `AUX`, `COM1`, `LPT1`, `NUL.md`, `CON.md`, `CONIN$` and `CONOUT$` as `exists() True`, `is_file() False`, mode `c---------` (`NUL`, `CON` and `NUL.md` also checked under an existing `content/notes`). `COM0`, `LPT0`, `COM¹` and `LPT²` do not exist. The note reader now checks `is_file()`, as the attachment reader does, so a device reads as "Note file not found".
- Anchors: the helper now refuses `path.is_absolute() or path.drive or path.root` in both modes, before `resolve()`. `\\host\share` is absolute and was already refused. The forms that reached `resolve()` (which opens the target) before `relative_to` refused them were the non-absolute anchored ones (`PureWindowsPath` on 3.12): a server-only `\\host` or `\\?\UNC\host`, a `\\?\C:` or `\\.\X` device prefix, a rooted `\x` and a drive-relative `D:x`. No real export writes an anchored path.
- Error text: the helper re-raises a containment failure as a fixed "resolves outside the chatbook" (the `relative_to` text named the profile path and the target), and the note `except` uses `_bounded_error_text(e)`, as the conversation import does.
- Tests: the relative rows skip when the profile temp root and `tmp_path` are on different drives (`os.path.relpath` raised there). New rows: a mid-path `content/../../<path>`, an other-drive `Q:outside-46240.txt` (Windows; the letter is an unmounted one, so no run touches a real drive), and `content/notes/NUL` (Windows; never `CON`). The secret row now also checks that no reported text names the profile temp root or the secret, in plain, `repr` or `/` form.
- Red runs with the round-1 test file. With dev's importer, 6 failed and 1 passed (the dotted title): the traversal rows (mid-path included), absolute and rooted read the secret, `Q:` produced no error, and `NUL` imported an empty note. With the importer at `80a4da5ec5`, 3 failed: rooted (its error named the secret's path), `Q:` (error named the profile path, not "must be relative"), and `NUL` (empty note imported). The mid-path row passed there, because round 0 already refused any `..` component. With the fix, 7 passed.
- `Tests/Chatbooks/ -n 2` with round 1: 682 passed, 8 skipped, 60 failed, 31 errors. All 80 nodes of the earlier dev failure set fail again. The 11 others are in `test_note_frontmatter_round_trip.py`: the Notes vault discovery raised `ImportSelectionError: selection_changed` under load (those tests run the Notes vault discovery, not the chatbook importer; dev's set already held one from that file), and the file passes 67/67 alone with the fix. Pinned ruff gate: passed. Preflight: only "Canvas Mermaid generated assets" fails, as before.
- Merge with #4116: #4116 has since added a fallback `if not note_file.exists():` immediately above the not-found check, so this one-line change to that check is an adjacent-hunk conflict. Resolution: keep #4116's fallback block and change only the second check (the "Note file not found" one) to `is_file()`.

**Review round 2 (PR #4157, 2026-12-12).**
- Wording: the helper comment, the `Q:` test docstring and the Anchors note above now list the anchored forms that really reached `resolve()` (the reviewer's `PureWindowsPath` probe). AC5 is narrowed to anchored paths. The helper's Raises text says that only the containment message names no path; in strict mode, `validate_filename`'s reserved-name message quotes the component.
- The not-found warning names the bundle's `file_path` instead of the resolved path under the profile directory, as the conversation import names only the file. The kept-briefing `except` is outside this PR's scope and unchanged.
- The fixed containment message had no test once the rooted row stopped at the anchor check. New `test_a_path_that_resolves_outside_raises_fixed_text_naming_no_path[strict|notes]` calls the helper on a base holding a link to an outside folder. It uses a symlink, or on Windows without the symlink privilege a junction (`_winapi.CreateJunction`, which `resolve()` follows); it skips when neither can be made. It asserts the fixed text and that the message names neither path. Red with only the `from None` re-raise reverted: both rows failed, the message being `relative_to`'s `'<profile tmp>\outside\secret.txt' is not in the subpath of '<profile tmp>\bundle'`. Symlink creation fails here (WinError 1314), so the junction branch is the one that ran.
- The `NUL` test skips, instead of failing, when a Windows build does not map a bare `NUL` inside a directory. It now also asserts the warning `Note file not found: content/notes/NUL` and that no reported text names the profile temp root (red on `2212d07315`, whose warning held the full profile path).
- Run on a temporary worktree of this branch with the agent worktree's venv; `rootdir` was the temporary tree, and the new helper test's `strict_names` argument exists only in this branch's code. The file: 9 passed. Pinned ruff gate: passed.
<!-- SECTION:NOTES:END -->
