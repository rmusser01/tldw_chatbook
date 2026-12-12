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
updated_date: 2026-12-12 12:26
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a ZIP a user imports or previews, so every member name and manifest field is untrusted. Two defects were reported on dev 87e7233194. (1) The archive member check refuses only a FIRST path component ending in a colon. A member whose later component carries a drive letter (x/D:dir/evil.txt) passes preflight, and on Windows the extraction join becomes a path on another drive, outside the extraction directory. Preview extracts too, so previewing a bundle runs this. Components that are Windows device names, alternate data streams (a:b) or names with trailing dots or spaces are also accepted. (2) The message-attachment reader resolves the manifest's attachment path before its containment check. On Windows an attachment such as //host/share/x.png is a UNC path, and resolve() opens it, which can send outbound SMB or WebDAV authentication before the path is refused; the read-failure warning also echoes OSError text that names local paths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 No chatbook member name can make extraction (import or preview) create a directory or file outside the extraction directory, including a mid-path drive-letter component such as x/D:dir/evil.txt
- [x] #2 Member path components containing a colon, Windows device names (CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript COM/LPT digits, any case, with or without an extension), or trailing dots or spaces are refused before anything is written
- [x] #3 An anchored attachment path (UNC, rooted, drive-qualified, or a device/extended prefix) is skipped with a warning before any filesystem call is made on it
- [x] #4 Attachment read failures report fixed, bounded text that names no local path
- [x] #5 Regression tests drive real ZIPs through the real preflight/extract, preview and import entry points, are shown red on dev's code, and never open a Windows device or contact a host
- [x] #6 Every other importer or preview site that resolves or opens a member- or manifest-derived path before a containment check is listed in the Implementation Notes, and those in the same class are fixed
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
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both defects were re-verified on dev 87e7233194 (Windows 10, Python 3.12.10) with lexical and recorder-only probes, nothing written outside a temp dir and no host contacted:
- P1: `_validated_archive_parts` accepted `x/Q:dir/evil.txt`, `Q:x/evil.txt` and `x/a:b`, whose joins are `Q:dir\evil.txt`, `Q:x\evil.txt` and `a:b` (other drives). It also accepted `ab:stream`, `NUL`, `CONIN$`, `com1.txt`, `trailing.` and `trailing `. On dev, the new tests' guards recorded preview and import trying to create `Q:dir`, `Q:x` and `a:`.
- P2: `_load_message_attachments` called `resolve()` on `\\host.invalid\share\x.png` (recorded and refused by a patched `Path.resolve`) before its containment check.

Approach:
- New stdlib-only `tldw_chatbook/Chatbooks/archive_paths.py` (64 lines) holds three name-only predicates:
  - `is_windows_device_name`: the same name and rule as PR #4160's copy, so the coordinator can merge the two once both land. Strip trailing dots and spaces, take the part before the first `.` or `:`, strip trailing spaces, then match in any case against CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript digits.
  - `is_unsafe_member_component`: any colon, a trailing dot or space, or a device name.
  - `is_anchored_path`: PR #4157's `is_absolute() or drive or root`, checked under both PureWindowsPath and PurePosixPath, so a bundle is refused for the same text on every platform.
- `_validated_archive_parts` applies the component check to every part, not only the first. `_extract_private_archive` builds every target during validation and refuses one whose parts are not the extraction dir's parts plus the member's, before any mkdir or open. This is a second line of defence, with its own Windows test.
- `_load_message_attachments` refuses an anchored path together with the dot-part check, before `resolve()`. The read-failure warning no longer carries OSError text, and every echoed bundle path is cut to 200 characters.
- The same anchor refusal, by name, in two more places, which PR #4157 also covers:
  - `_safe_manifest_relative_path`: `Q:x` passed `is_absolute()` and `validate_filename('Q:')` and reached `resolve()` on another drive (a mapped network drive is a network open). Conversation and kept-briefing paths go through it.
  - Before `_import_notes`'s `exists()`: a UNC `file_path` reached `os.stat`.
- O_CREAT|O_EXCL on a device-named member was not tested, and no test opens a device. Device names are refused by name before extraction, which makes the question moot.

Other bundle-derived path sites (dev line numbers), checked:
- Fixed here: extraction join 786 (P1), attachment resolve 2585 and OSError echo 2597 (P2), `_safe_manifest_relative_path` resolve 2643 (used at 2628 and 3531), note `exists()`/`open()` 2731/2734/2744.
- Not in this class, owned elsewhere: character 3020/3021/3029 and media 3329/3337/3359/3362 build `character_<id>`/`media_<id>` names with no containment. That is TASK-46457, PR #4160. The fixed prefix keeps the join relative, so no anchor is possible.
- Safe as is:
  - prompts 3236/3246: the id is pattern-checked at 3200;
  - Canvas sources 1954/2185/2237: they must equal `canvas/<uuid>/<uuid>.html.txt` and an archive member;
  - same-identity attachment compare 2099-2100: the path comes from the local export and is opened only after the archived message equals it;
  - conflict scan 927-960: reads ZIP members only;
  - preview manifest read 862 and import manifest 1165: fixed names.
- Suggested follow-up, not done: `preview_chatbook` extracts the whole bundle only to re-read `manifest.json`, which `_preflight_archive` already parsed. Using the preflight result would take extraction out of preview entirely.

Tests: `Tests/Chatbooks/test_chatbook_archive_extraction_anchors.py` has 42 rows on Windows, all green on this branch. On dev's importer (with `archive_paths.py` removed) 41 are red and 1 is green: the control, a real export of a note titled `Ideas... for later: part 1` that still previews and imports. 13 of the rows pin the device-name rule directly.
- Real ZIPs go through `_preflight_archive`, `preview_chatbook` and `import_chatbook`.
- The extraction's `os.open` and `secure_private_directory` are guarded: an outside, device-named or colon target is recorded and refused without the real call.
- `Path.resolve`, `os.stat` and `os.lstat` record and refuse calls on `host.invalid` or outside paths.
- Platforms: the two drive rows and the lexical row are Windows-only. The colon, device and trailing rows run on Linux and check the name rule there, which protects portability rather than blocking an escape. The attachment, note and manifest rows run everywhere; they were not run on Linux here.

Size: `chatbook_importer.py` 3,851 -> 3,870 (+19).

Merge: `git merge-tree` shows two small text conflicts with PR #4157:
- `_safe_manifest_relative_path`'s anchor line: either side works; keep `is_anchored_path`, a superset;
- the note reader: take #4157's `_safe_manifest_relative_path(..., strict_names=False)` call, which carries the anchor refusal.

There are no conflicts with PRs #4160 or #4116.

Regression check on `Tests/Chatbooks/`, Windows, private profile, `-n 2`:
- This branch: 98 failed or errored. Dev's importer: 82, with the new file left out.
- Every test that failed on dev also failed here; none failed on dev alone.
- The 16 that failed only on this branch were 15 Notes `add_from_files` round trips (`_DirectoryChanged`, "A selected source changed during inspection") and one Windows `PermissionError` in the concurrency test. None goes through the changed code. A rerun of both files on this branch passed all of them (110 passed, the new file included).
- `test_chatbook_image_round_trip.py` (the attachment reader's own tests) fails on both trees with the known local `raw_source_selection_changed` (no `bootstrap_profile` marker). A temporary copy carrying the marker passed 4/4 on this branch and on dev; the copy was deleted.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
