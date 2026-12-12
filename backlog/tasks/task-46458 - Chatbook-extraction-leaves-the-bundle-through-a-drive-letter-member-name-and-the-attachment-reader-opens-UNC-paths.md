---
id: TASK-46458
title: Chatbook extraction leaves the bundle through a drive-letter member name, and
  the attachment reader opens UNC paths
status: In Progress
created_date: 2026-12-12 11:48
assignee:
- '@claude'
labels:
- chatbooks
- security
- import
priority: high
updated_date: 2026-12-12 11:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A chatbook is a ZIP a user imports or previews, so every member name and manifest field is untrusted. Two defects were reported on dev 87e7233194. (1) The archive member check refuses only a FIRST path component ending in a colon. A member whose later component carries a drive letter (x/D:dir/evil.txt) passes preflight, and on Windows the extraction join becomes a path on another drive, outside the extraction directory. Preview extracts too, so previewing a bundle runs this. Components that are Windows device names, alternate data streams (a:b) or names with trailing dots or spaces are also accepted. (2) The message-attachment reader resolves the manifest's attachment path before its containment check. On Windows an attachment such as //host/share/x.png is a UNC path, and resolve() opens it, which can send outbound SMB or WebDAV authentication before the path is refused; the read-failure warning also echoes OSError text that names local paths.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No chatbook member name can make extraction (import or preview) create a directory or file outside the extraction directory, including a mid-path drive-letter component such as x/D:dir/evil.txt
- [ ] #2 Member path components containing a colon, Windows device names (CON, PRN, AUX, NUL, CONIN$, CONOUT$, COM0-9, LPT0-9 and the superscript COM/LPT digits, any case, with or without an extension), or trailing dots or spaces are refused before anything is written
- [ ] #3 An anchored attachment path (UNC, rooted, drive-qualified, or a device/extended prefix) is skipped with a warning before any filesystem call is made on it
- [ ] #4 Attachment read failures report fixed, bounded text that names no local path
- [ ] #5 Regression tests drive real ZIPs through the real preflight/extract, preview and import entry points, are shown red on dev's code, and never open a Windows device or contact a host
- [ ] #6 Every other importer or preview site that resolves or opens a member- or manifest-derived path before a containment check is listed in the Implementation Notes, and those in the same class are fixed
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

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
