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
updated_date: 2026-12-12 15:24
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
- [x] #11 A member name stored with a backslash is read as if it used "/" on every platform: a re-zipped export previews and imports, "..\x" is refused, and "a\b" plus "a/b" is refused as a duplicate
- [x] #12 Every bundle path echoed in a note or attachment warning shows control characters and bidi marks as "?"
- [x] #13 Preview reports the files extraction leaves out, and the import wizard lists them before import
- [x] #14 An attachment path longer or deeper than any archive member is skipped by name before any filesystem call, and the rest of the conversation imports
- [x] #15 The User Guide describes the whole-bundle refusals, left-out files, backslash zips and the note-<hash>.md export name
- [x] #16 The import wizard shows bundle text exactly as written in its preview step (name, description, author, preview error), its conflict list and its import-failure status: text holding markup such as [/] or [b] is neither parsed nor able to crash the wizard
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

Approach (pass 1 and review passes 1-4; the over-long attachment path came from #4160's pass-3 review):
- New stdlib-only `tldw_chatbook/Chatbooks/archive_paths.py` (142 lines), name-only predicates and warning text:
  - `is_windows_device_name`: strip trailing dots and spaces, take the part before the first `.` or `:`, strip trailing spaces, match in any case against CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript digits. PR #4160 carries an equivalent rule, to be consolidated once both land. (`Utils/windows_files.py::_component` holds a third, private one: no COM0/LPT0.)
  - `is_refused_member_component`: a colon, one of `<>"|?*`, or a trailing dot or space. The creator writes none of these (`sanitize_filename` strips `<>:"/\|?*`; every file name ends with its extension).
  - `is_unwritable_member_component`: a device name or a control character (0-31). The creator wrote both from note titles: `sanitize_filename` keeps `Aux`, and keeps 0x00-0x08 and 0x0E-0x1B (measured).
  - `is_unsafe_member_component` (either of the two) and `has_unsafe_component(text)` (any `PureWindowsPath(text).parts` part, `.`/`..` left to the callers).
  - `is_anchored_path`: PR #4157's `is_absolute() or drive or root`, under both PureWindowsPath and PurePosixPath.
  - `is_past_member_limits(text, max_bytes, max_depth, max_component_bytes)`: longer, deeper or with a longer component than an archive member may be, counted in UTF-8 with `surrogatepass` as PR #4160 counts; the importer passes its own `_MAX_ARCHIVE_PATH_*` constants. Components are measured split both as Windows splits them and as POSIX does (at `/` only), so a `\` cannot hide a long one (pass 3).
  - `bundle_text_for_warning`: bundle text fit to echo, with C0/C1 controls, DEL and the bidi marks and overrides (U+061C, U+200E/F, U+202A-E, U+2066-9) and the line and paragraph separators (U+2028/9, pass 3) shown as `?`, cut to 200 characters. `skipped_members_warning` uses it (3 names, 300 characters).
- Archive check, `_validated_archive_parts`: refuses the bundle for a refused component anywhere, and for a NUL in `orig_filename`, the header name. ZipInfo cuts `filename` at NUL, and Python 3.12's zipfile takes it from a 0x7075 Unicode Path extra field whose CRC matches the header name; the cut `filename` is the name validated and written, and opening a member checks its local header against `orig_filename` (comment corrected in pass 3). `\` is a separator on every platform (pass 2): Windows PowerShell's `Compress-Archive` stores it, and ZipInfo reads it as `/` only on Windows, so pass 1's refusal of a stored `\` refused a re-zipped bundle that dev imported on Windows. `_archive_members` rewrites `ZipInfo.filename` in place (as ZipInfo does on Windows) for preflight, extraction and the conflict scan, so the canonical-name check, the duplicate and casefold checks, the file-versus-directory map, `is_dir()`, the manifest lookup and the scan's member lookup all see one name; opening a member still compares the stored `orig_filename`. `..\x` is `../x` and refused; `a\b` plus `a/b` is a duplicate.
- `_extract_private_archive`: builds every target during validation and refuses one whose parts are not the extraction dir's parts plus the member's, before any mkdir or open. A member with an unwritable component is not written; the method returns those names. `import_chatbook` adds one bounded warning, and `preview_chatbook(path, warnings)` appends the same warning to a caller's list (pass 2); the import wizard's preview step lists it, markup-escaped, and `LocalChatbookService.preview_chatbook` returns it as `warnings`. The wizard's import step shows no warnings (`status.warnings` is rendered nowhere and not logged), so there a note in a left-out file shows only as a failed note. Preflight accepts them.
- Readers, by name and before any filesystem call, next to each `is_anchored_path`:
  - `_load_message_attachments`: the `file` text is read with `\` as `/` before every check and the join (pass 3), as the members were extracted, so no check measures a different path from the one opened; `is_past_member_limits` measures the stored text under both readings, deliberately conservative: any reading past the member limits is skipped (accepted in pass 4: no split can leak, and no path the creator writes is refused). The warnings echo the stored text. `has_unsafe_component` and `is_past_member_limits` join the anchor and dot checks (fixed warning text). No member is past those limits, so no such file was extracted; on Linux `is_file()` raised ENAMETOOLONG for one, outside any try (non-strict `resolve()` swallows it), and the conversation failed with an error naming the profile path (by reading, from #4160's pass-3 review; not run on Linux here). The invalid-position warning no longer echoes the position; every echoed path goes through `bundle_text_for_warning`; read failures carry no OSError text.
  - `_safe_manifest_relative_path` (conversations, kept briefings): raises "Chatbook manifest file paths cannot name a device or a reserved name" (`validate_filename` misses `CONIN$`, `COM1 .json`, `COM¹`). The text starts as #4160's refusal does, so #4160's rows that match "cannot name a device" pass on a merged tree.
  - Note reader: an anchored path raises as before; a path with an unsafe component is reported as "Note file not found: <path>" and counted as a failed note, so the other notes import. Both note-not-found warnings echo the bundle path through `bundle_text_for_warning`; the one after `exists()` used to print the joined profile path (#4157 makes the same change, unneutralized).
- Creator: a note file name that is unsafe (`is_unsafe_member_component`: device name, control character) becomes `note-<sha256(str(note id))[:12]>.md`, and the manifest `file_path` follows it, as `_safe_conversation_file_id` does for conversations.

Deviation from review pass 1, accepted in pass 2: the review said only device names get skip-not-refuse. Control characters are also skipped here, because the creator wrote them from titles; refusing them would reject a Linux-made export of a note titled with one (that bundle imported on Linux before; on Windows its extraction failed with an `[Errno 22]` error naming the private temp path).

Exactly what the note reader gets here: anchored forms (UNC, rooted, drive) are refused, and device or reserved names are reported missing, both before `exists()`. Containment is NOT fixed here: `content/notes/../../x.md` still reaches `exists()`/`open()` outside the extraction directory until PR #4157 lands.

Other bundle-derived path sites (dev line numbers), checked:
- Fixed here: extraction join 786 (P1), attachment resolve 2585 and OSError echo 2597 (P2), invalid-position echo 2569, `_safe_manifest_relative_path` resolve 2643 (used at 2628 and 3531), note `exists()`/`open()` 2731/2734/2744 (anchors and unsafe names only, see above).
- Not in this class, owned elsewhere: character 3020/3021/3029 and media 3329/3337/3359/3362 build `character_<id>`/`media_<id>` names with no containment. That is TASK-46457, PR #4160. The fixed prefix keeps the join relative, so no anchor is possible, but by name an id can still walk to a device: `characters\character_x\..\CON.json` and `media_x/../../../../NUL.txt` reach `exists()` (this branch's lines 3081 and 3390/3422) until #4160 lands.
- Safe as is:
  - prompts 3236/3246: the id is pattern-checked at 3200;
  - Canvas sources 1954/2185/2237: they must equal `canvas/<uuid>/<uuid>.html.txt` and an archive member;
  - same-identity attachment compare 2099-2100: the path comes from the local export and is opened only after the archived message equals it;
  - conflict scan 927-960: reads ZIP members only;
  - preview manifest read 862 and import manifest 1165: fixed names.
- Suggested follow-up, not done: `preview_chatbook` extracts the whole bundle only to re-read `manifest.json`, which `_preflight_archive` already parsed.

Import wizard (passes 3 and 4): bundle text reaches no markup parser. The preview step's name, description and author and its preview error (pass 3), and the conflict list's two names and the import step's failure status, returned or raised (pass 4), go through `escape_markup`, per the TASK-1513 convention. A `[/]` in any of them raised `MarkupError` in the mounted step; the realistic case is re-importing a bundle with a note titled `x [/] y`, whose conflict row crashed the step. Sweep of every non-constant argument to `Static(...)`, `.update(...)`, `notify(...)`, `Tree.add(...)` and `_update_status(...)` in `ChatbookImportWizard.py` (listed with an AST walk): three more runtime values were escaped in pass 4: the chosen file's path (`#selected-path`), the server-import blocker list (content-type values from the manifest), and the file dialog's error `notify`, which now passes `markup=False` and retires its `scripts/markup_interpolation_census.tsv` row. Everything else interpolates counts, fixed nouns, the manifest's date and version enum, or the outcome titles and banners built from counts.

Tests: `Tests/Chatbooks/test_chatbook_archive_extraction_anchors.py`, 80 rows on Windows, all green on this branch (with the wizard blocking file: 88 passed).
- On review pass 3's head c6f5055767: 3 failed, 77 passed, the 3 pass-4 rows (a conflict titled `x [/] y`, and an import failure quoting it, returned and raised), each raising `MarkupError: auto closing tag ('[/]') has nothing to close` in the mounted step.
- On review pass 2's head 82f847e787 (pass-3 file, 77 rows): 4 failed, 73 passed, the 4 pass-3 rows: the backslash-hidden 405-byte component (`resolve` reached it, refused by the recorder), the U+061C/U+2028/U+2029 echo, and the two wizard rows (name `x [/] y` with a `[b]` description, and a preview error holding `[/]`), each raising `MarkupError: auto closing tag ('[/]') has nothing to close` in the mounted step.
- On dev's product files (importer, creator, wizard, local service; `archive_paths.py` removed): 74 failed, 6 passed. The 6: the real-export control (`Ideas... for later: part 1`), and five backslash rows that pin what dev did on Windows, where ZipInfo already reads `\` as `/`: the re-zipped export imports, the conflict scan finds the backslash member, `..\x` and `a\..\..\x` are refused, and `a\b` plus `a/b` is refused as a duplicate.
- On review pass 1's head a4cea3674b's product files (pass-2 file, 73 rows): 22 failed, 51 passed. Three are the over-long attachment rows (a component over 255 bytes, a path over 1,024 bytes, 34 parts): there `resolve` reached each path, refused by the recorder; on Windows the import then reported the file missing. Four are the device-named manifest rows, red there by message only (the old "names a reserved file"). The other 15 are the pass-2 review rows: the re-zipped export and the conflict scan (refused there), the duplicate row (refused there for the backslash with "Unsafe archive member path", not as a duplicate), the 8 left-out rows (no preview warning), 2 echoed-attachment rows, the echoed-note row and the wizard row. The two `..\x` rows pass there (refused by the old backslash rule).
- On the pass-1 head baacb7b951's product files (pass-1 file, 62 rows): 27 failed, 35 passed, every row review pass 1 added or changed.
- Guards: the extraction's `os.open`/`secure_private_directory` refuse an outside, colon or device-named target; `Path.resolve`/`os.stat`/`os.lstat` refuse `host.invalid` and outside paths; a device recorder refuses `resolve`/`stat`/`lstat`/`ntpath._getfinalpathname` on a path that is device-named by name or that `nt._getfullpathname` (GetFullPathNameW, lexical) maps to `\\.\`; the creator's module-level `open` is guarded the same way. No test opens a device or contacts a host.
- On the pass-1 head the device rows show what the fix prevents: `resolve` reached `...\attachments\COM1.png`, `conin$.png`, `NUL`, `CONIN$.json`, `COM1 .json`, `COM¹.json`, `conout$.json`; the note reader `stat`ed `...\CONIN$.md`; an older-export `content/notes/Aux.md` bundle was refused whole; the device-title export opened `notes\Aux.md`, `con.txt.md` and `NUL.md` (refused by the guard) and could not create `bell\x07.md` (`[Errno 22]`), so it collected none of its 4 notes; the reserved-character rows failed mid-extraction with `[Errno 22]` text naming the private temp path.
- Platforms: the two drive rows and the lexical row are Windows-only. The backslash rows run everywhere; on Linux they are where dev differs (dev refused a stored `\` there). Everything else runs on Linux too; the device recorder falls back to names there. Not run on Linux here.

Size: `chatbook_importer.py` 3,851 -> 3,931 (+80; +9 over review pass 2), under the 4,000 lines at which `test_every_module_of_the_guard_size_has_a_row` wants a `_BUDGETS` row. `chatbook_creator.py` 2,325 -> 2,333. `ChatbookImportWizard.py` 1,678 -> 1,703, `local_chatbook_service.py` +2.

User Guide: `Docs/User_Guide/library/import-and-export.md`, one paragraph at the end of "Conversation and `.chatbook` portability": the whole-bundle refusals, left-out files (named in the preview step; the import shows only its counts), the `note-<hash>.md` export name, and zips made with PowerShell's `Compress-Archive`.

Regression check, `Tests/Chatbooks/` on review pass 2's tree (`82f847e787`; pass 3 reran only the files named below), Windows, private profile, `-n 2`:
- 101 failed or errored (70 failed, 31 errors; 738 passed, 8 skipped). Dev's product files (pass-1 run): 82.
- 81 failed on both. The 20 that failed only here are all `test_note_frontmatter_round_trip.py` rows, the known local Notes `add_from_files` flake (`_DirectoryChanged`, "A selected source changed during inspection"); a rerun of that file passed 67 of 67. The one that failed only on dev is a row of the same file.
- `test_chatbook_image_round_trip.py` fails on both trees with the known local `raw_source_selection_changed`.

Checks: ruff 0.16.6 check and format (format hunks in changed files are all on dev already), `Tests/lint/ruff_gate.py`, `scripts/check_markup_interpolation.py`, `scripts/check_guide_claim_strings.py` on the User Guide page (exit 0). `scripts/preflight.sh`: every check passes except "Canvas Mermaid generated assets", because this Windows checkout converts `canvas_shell.css` to CRLF (10,688 bytes on disk against 10,408 in git); no Canvas file is changed here.

Merge notes (each checked with `git merge-tree`, then resolved in a scratch worktree with rerere off, tested there and removed; no rr-cache entry left):
- #4157 (`9368178b4d`): 3 text conflicts, all in `chatbook_importer.py`.
  - `_safe_manifest_relative_path`: keep this branch's side (`is_anchored_path`, then the `has_unsafe_component` refusal).
  - Note reader: replace `extract_dir / note_item.file_path` with #4157's `_safe_manifest_relative_path(..., strict_names=False)` call, and keep both of this branch's blocks before it: the anchor raise and the `has_unsafe_component` "Note file not found" block. Dropping the anchor lines, as review pass 1 suggested, failed 2 of #4157's rows (`[absolute]` and the drive-qualified row): a drive path holds a colon, so the unsafe-name block reported a missing note instead of #4157's "must be relative" error.
  - The note-not-found line after the read check: both sides echo the bundle path now; keep this branch's neutralized one.
  - Resolved (pass 3): `test_chatbook_note_path_containment.py`, the new file and the wizard blocking file, 94 passed; importer 3,978 lines.
- #4116 (`b97441e214`): 1 text conflict, at the creator's note file name; none in the importer or the User Guide page. Keep #4116's `_NoteFileNamer` and give it a fallback to the hash name when `is_unsafe_member_component(name)`: it prefixes device stems with `_` but does not handle control characters, and on Windows it could not create `bell\x07.md`. Change the device-title round trip's expected names to the namer's. Merged importer: 4,063 lines. Under #4116's namer a device-name title such as "Aux" exports as `_Aux.md`, not `note-<hash>.md`, so at that merge the User Guide sentence on the export name and AC #15's `note-<hash>.md` wording need rewording too.
- #4160: no conflict at its earlier head `4538bc9805`. Its later heads `a6b7e97277`, `551fa51408` and the current `315948b228` each conflict in 4 hunks of `chatbook_importer.py`: the imports (keep both), `_safe_manifest_relative_path` (keep this branch's anchor and unsafe-name refusals, then #4160's length check), and the two note-reader hunks it carries from #4157 (the #4157 recipe). This branch's manifest refusal text starts "cannot name a device", as #4160's does: with the old text 4 of #4160's strict device rows failed on the merged tree. Resolved at `315948b228` (pass 3): #4160's two test files, the new file and the wizard blocking file, 168 passed; importer 4,063 lines (pass 2, at `a6b7e97277`: 156 passed; at `551fa51408`: 152 passed). `is_windows_device_name` and #4160's rule are equivalent; consolidate once both land.
- Size: this branch with either #4116 or #4160 takes `chatbook_importer.py` past 4,000 lines, where `test_every_module_of_the_guard_size_has_a_row` requires a `_BUDGETS` row; whichever lands second needs the owner-waived row or a split.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
