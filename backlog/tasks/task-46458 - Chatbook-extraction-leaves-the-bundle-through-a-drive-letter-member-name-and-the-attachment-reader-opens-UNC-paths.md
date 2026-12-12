---
id: TASK-46458
title: Chatbook extraction leaves the bundle through a drive-letter member name, and
  the attachment reader opens UNC paths
status: Done
created_date: 2026-12-12 11:48
assignee:
- '@claude'
labels:
- chatbooks
- security
- import
priority: high
updated_date: 2026-12-12 13:28
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a ZIP a user imports or previews, so every member name and manifest field is untrusted. Two defects were reported on dev 87e7233194. (1) The archive member check refuses only a FIRST path component ending in a colon. A member whose later component carries a drive letter (x/D:dir/evil.txt) passes preflight, and on Windows the extraction join becomes a path on another drive, outside the extraction directory. Preview extracts too, so previewing a bundle runs this. Components that are Windows device names, alternate data streams (a:b) or names with trailing dots or spaces are also accepted. (2) The message-attachment reader resolves the manifest's attachment path before its containment check. On Windows an attachment such as //host/share/x.png is a UNC path, and resolve() opens it, which can send outbound SMB or WebDAV authentication before the path is refused; the read-failure warning also echoes OSError text that names local paths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No chatbook member name can make extraction (import or preview) create a directory or file outside the extraction directory, including a mid-path drive-letter component such as x/D:dir/evil.txt
- [x] #2 An anchored attachment path (UNC, rooted, drive-qualified, or a device/extended prefix) is skipped with a warning before any filesystem call is made on it
- [x] #3 Attachment read failures report fixed, bounded text that names no local path
- [x] #4 Regression tests drive real ZIPs through the real preflight/extract, preview and import entry points, are shown red on dev's code, and never open a Windows device or contact a host
- [x] #5 Every other importer or preview site that resolves or opens a member- or manifest-derived path before a containment check is listed in the Implementation Notes, and those in the same class are fixed
- [x] #6 Member path components containing a colon or another character Windows reserves (<>"|?*), or ending in a dot or space, make preflight, preview and import refuse the whole bundle before anything is written; the raw stored member name is checked, not only the one zipfile normalizes
- [x] #7 A member with a Windows device-name component (CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript COM/LPT digits, any case, with or without an extension) or a control character, both of which older exports wrote from note titles, is never written; the rest of the bundle previews and imports, and the import reports a bounded warning naming the member
- [x] #8 The attachment reader, the conversation/kept-briefing manifest path helper and the note reader refuse a bundle path with a device-name or reserved-character component before any filesystem call; a device-named note is reported missing while the other notes import
- [x] #9 A note whose title would give a device-named or otherwise unsafe file name is exported under a safe, unique, id-derived file name that the manifest points at, and it round-trips
- [x] #10 Every bundle path echoed in an attachment warning, the invalid-position warning included, is bounded
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Re-verify both defects on dev 87e7233194 with lexical/stat-only probes: compute the extraction join for x/D:dir/evil.txt, D:x/y and a:b (no write), and record which filesystem calls _load_message_attachments makes for //host.invalid/share/x.png (monkeypatched, no network).
2. Add a small module tldw_chatbook/Chatbooks/archive_paths.py with two predicates: an anchored-path check (the PR #4157 rule, is_absolute or drive or root, applied under both Windows and POSIX path rules so a bundle is judged the same on every platform) and an unsafe-member-component check (colon, Windows device names after the trailing-dot/space and first-dot rule, trailing dot or space).
3. _validated_archive_parts refuses unsafe components; _extract_private_archive also checks lexically that the joined target keeps the extraction directory's parts plus the member's parts before any mkdir or open.
4. _load_message_attachments refuses anchored paths before any filesystem call and reports read failures with fixed text.
5. Sweep the importer and the preview path for other member- or manifest-derived resolves/opens before containment; fix those in the same class, list all with file:line.
6. New test file Tests/Chatbooks/test_chatbook_archive_extraction_anchors.py: real ZIPs through preflight/extract, preview_chatbook and import_chatbook; unmounted-drive letter picked at runtime; device names and a:b; UNC attachments with Path.resolve/os.stat recorders; Linux-meaningful rows. Show red on dev by swapping product files back.
7. Run the new tests and Tests/Chatbooks/ (compare with dev's failure set), ruff check/format, markup census, backlog checks, size ratchet; Implementation Notes; PR body draft.
Review pass 1 (PR #4162):
8. archive_paths: has_unsafe_component; reserved characters and control characters; split the refuse-the-bundle rule from device names.
9. Importer: refuse has_unsafe_component next to each is_anchored_path (attachment reader, _safe_manifest_relative_path, note reader); leave device-named (and, see the notes, control-character) members unwritten with a bounded warning; check orig_filename for backslash and NUL; bound the invalid-position warning.
10. Creator: a note file name that is device-named or otherwise unsafe becomes note-<sha256(id)[:12]>.md.
11. Tests with a GetFullPathNameW device recorder, an older-export Aux.md bundle and a device-title round trip; red on dev and on the pass-1 head.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both defects were re-verified on dev 87e7233194 (Windows 10, Python 3.12.10) with lexical and recorder-only probes, nothing written outside a temp dir and no host contacted:
- P1: `_validated_archive_parts` accepted `x/Q:dir/evil.txt`, `Q:x/evil.txt` and `x/a:b`, whose joins are `Q:dir\evil.txt`, `Q:x\evil.txt` and `a:b` (other drives). It also accepted `ab:stream`, `NUL`, `CONIN$`, `com1.txt`, `trailing.` and `trailing `. On dev, the new tests' guards recorded preview and import trying to create `Q:dir`, `Q:x` and `a:`.
- P2: `_load_message_attachments` called `resolve()` on `\\host.invalid\share\x.png` (recorded and refused by a patched `Path.resolve`) before its containment check.

Approach (pass 1 and review pass 1):
- New stdlib-only `tldw_chatbook/Chatbooks/archive_paths.py` (110 lines), name-only predicates:
  - `is_windows_device_name`: strip trailing dots and spaces, take the part before the first `.` or `:`, strip trailing spaces, match in any case against CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript digits. PR #4160 carries an equivalent rule, to be consolidated once both land. (`Utils/windows_files.py::_component` holds a third, private one: no COM0/LPT0.)
  - `is_refused_member_component`: a colon, one of `<>"|?*`, or a trailing dot or space. The creator writes none of these (`sanitize_filename` strips `<>:"/\|?*`; every file name ends with its extension).
  - `is_unwritable_member_component`: a device name or a control character (0-31). The creator wrote both from note titles: `sanitize_filename` keeps `Aux`, and keeps 0x00-0x08 and 0x0E-0x1B (measured).
  - `is_unsafe_member_component` (either of the two) and `has_unsafe_component(text)` (any `PureWindowsPath(text).parts` part, `.`/`..` left to the callers).
  - `is_anchored_path`: PR #4157's `is_absolute() or drive or root`, under both PureWindowsPath and PurePosixPath.
  - `skipped_members_warning`: the bounded warning text (3 names, 300 characters, control characters shown as `?`).
- Archive check, `_validated_archive_parts`: refuses the bundle for a refused component anywhere, and for `\` or NUL in `orig_filename` as well as `filename` (on Windows ZipInfo turns `\` into `/`, and it cuts at NUL everywhere, so the old check never fired there).
- `_extract_private_archive`: builds every target during validation and refuses one whose parts are not the extraction dir's parts plus the member's, before any mkdir or open. A member with an unwritable component is not written; the method returns those names, and `import_chatbook` adds one bounded warning. Preview ignores them. Preflight accepts them.
- Readers, by name and before any filesystem call, next to each `is_anchored_path`:
  - `_load_message_attachments`: `has_unsafe_component` joins the anchor and dot checks (fixed warning text). The invalid-position warning no longer echoes the position; every echoed path is cut to 200 characters; read failures carry no OSError text.
  - `_safe_manifest_relative_path` (conversations, kept briefings): raises "Chatbook manifest file path names a reserved file" (`validate_filename` misses `CONIN$`, `COM1 .json`, `COM¹`).
  - Note reader: an anchored path raises as before; a path with an unsafe component is reported as "Note file not found: <path>" (bounded) and counted as a failed note, so the other notes import.
- Creator: a note file name that is unsafe (`is_unsafe_member_component`: device name, control character) becomes `note-<sha256(str(note id))[:12]>.md`, and the manifest `file_path` follows it, as `_safe_conversation_file_id` does for conversations.

Deviation from the review, for the coordinator's call: the review said only device names get skip-not-refuse. Control characters are also skipped here, because the creator wrote them from titles; refusing them would reject a Linux-made export of a note titled with one. Before this branch such a bundle met no name check, so on Linux it should have imported (not run on Linux); on Windows pass 1's preview failed with `[Errno 22] Invalid argument` naming the private temp path. To refuse instead, move `_CONTROL_CHARACTERS` from `is_unwritable_member_component` into `is_refused_member_component` and move the `control-character` test row.

Exactly what the note reader gets here: anchored forms (UNC, rooted, drive) are refused, and device or reserved names are reported missing, both before `exists()`. Containment is NOT fixed here: `content/notes/../../x.md` still reaches `exists()`/`open()` outside the extraction directory until PR #4157 lands.

Other bundle-derived path sites (dev line numbers), checked:
- Fixed here: extraction join 786 (P1), attachment resolve 2585 and OSError echo 2597 (P2), invalid-position echo 2569, `_safe_manifest_relative_path` resolve 2643 (used at 2628 and 3531), note `exists()`/`open()` 2731/2734/2744 (anchors and unsafe names only, see above).
- Not in this class, owned elsewhere: character 3020/3021/3029 and media 3329/3337/3359/3362 build `character_<id>`/`media_<id>` names with no containment. That is TASK-46457, PR #4160. The fixed prefix keeps the join relative, so no anchor is possible.
- Safe as is:
  - prompts 3236/3246: the id is pattern-checked at 3200;
  - Canvas sources 1954/2185/2237: they must equal `canvas/<uuid>/<uuid>.html.txt` and an archive member;
  - same-identity attachment compare 2099-2100: the path comes from the local export and is opened only after the archived message equals it;
  - conflict scan 927-960: reads ZIP members only;
  - preview manifest read 862 and import manifest 1165: fixed names.
- Suggested follow-up, not done: `preview_chatbook` extracts the whole bundle only to re-read `manifest.json`, which `_preflight_archive` already parsed.

Tests: `Tests/Chatbooks/test_chatbook_archive_extraction_anchors.py`, 62 rows on Windows, all green on this branch.
- On dev's product files (importer and creator, `archive_paths.py` removed): 61 failed, 1 passed (the control, a real export of `Ideas... for later: part 1`).
- On the pass-1 head baacb7b951's product files: 27 failed, 35 passed. The 27 are every row added or changed for the review: 6 reserved-character refusals, 2 raw names, 8 left-out members, 3 device attachments, 4 device manifest paths, 2 device notes, the device-title round trip, and the lexical row (its patch now uses `raising=True` on `is_refused_member_component`, absent there).
- Guards: the extraction's `os.open`/`secure_private_directory` refuse an outside, colon or device-named target; `Path.resolve`/`os.stat`/`os.lstat` refuse `host.invalid` and outside paths; a device recorder refuses `resolve`/`stat`/`lstat`/`ntpath._getfinalpathname` on a path that is device-named by name or that `nt._getfullpathname` (GetFullPathNameW, lexical) maps to `\\.\`; the creator's module-level `open` is guarded the same way. No test opens a device or contacts a host.
- On the pass-1 head the device rows show what the fix prevents: `resolve` reached `...\attachments\COM1.png`, `conin$.png`, `NUL`, `CONIN$.json`, `COM1 .json`, `COM¹.json`, `conout$.json`; the note reader `stat`ed `...\CONIN$.md`; an older-export `content/notes/Aux.md` bundle was refused whole; the device-title export opened `notes\Aux.md`, `con.txt.md` and `NUL.md` (refused by the guard) and could not create `bell\x07.md` (`[Errno 22]`), so it collected none of its 4 notes; the reserved-character rows failed mid-extraction with `[Errno 22]` text naming the private temp path.
- Platforms: the two drive rows and the lexical row are Windows-only. The raw backslash row discriminates only on Windows (Linux already refused it). Everything else runs on Linux too; the device recorder falls back to names there. Not run on Linux here.

Size: `chatbook_importer.py` 3,851 -> 3,895 (+44; +25 over pass 1). `chatbook_creator.py` 2,325 -> 2,333.

Regression check, `Tests/Chatbooks/` plus `Tests/Backup_Recovery/test_skills_chatbooks_lifetimes.py`, Windows, private profile, `-n 2`:
- This branch: 104 failed or errored (73 failed, 31 errors; 746 passed, 8 skipped). Dev's product files, `Tests/Chatbooks/` only (pass-1 run): 82.
- Every test that failed on dev also failed here; none failed on dev alone.
- The 22 that failed only here: 21 Notes `add_from_files` round trips in `test_note_frontmatter_round_trip.py` (`_DirectoryChanged`, "A selected source changed during inspection"), all of which passed on a rerun of that file with the new file and the lifetimes file (150 passed, 1 failed); and `test_actual_script_waiter_detaches_while_native_output_drains`, which also fails on dev's product files (its file was not in the dev baseline run).
- `test_chatbook_image_round_trip.py` still fails on both trees with the known local `raw_source_selection_changed`.

Merge notes:
- #4157 (`git merge-tree`: 2 text conflicts, both in `chatbook_importer.py`). Resolution, checked in a scratch worktree that has since been removed:
  - `_safe_manifest_relative_path`: keep this branch's side (`is_anchored_path`, then the new `has_unsafe_component` refusal).
  - Note reader: replace `extract_dir / note_item.file_path` with #4157's `_safe_manifest_relative_path(..., strict_names=False)` call, and keep both of this branch's blocks before it: the anchor raise and the `has_unsafe_component` "Note file not found" block.
  - Dropping the anchor lines, as review pass 1 suggested, failed 2 of #4157's rows (`[absolute]` and the drive-qualified row). A drive path holds a colon, so the unsafe-name block caught it first and reported a missing note instead of #4157's "must be relative" error.
  - With both blocks kept, `test_chatbook_note_path_containment.py` plus the new file: 71 passed on the resolved tree.
- #4116 (`git merge-tree`: 1 text conflict, at the creator's note file name). Taking #4116's `_NoteFileNamer` whole (also checked in a scratch worktree) passes 61 of the new file's 62 rows. The device-title round trip fails: #4116 names those notes `_Aux.md`, `_con.txt.md` and `_NUL.md`, and could not create `bell\x07.md` on Windows. Keep #4116's namer, give it the control-character case (for example fall back when `is_unsafe_member_component(name)`), and change that test's expected names to the namer's.
- #4160 (`git merge-tree`: no conflict): its device rule and `is_windows_device_name` are equivalent; consolidate once both land.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
