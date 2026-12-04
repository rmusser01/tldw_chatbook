---
id: TASK-44329
title: Windows build preflight requires NSIS for a portable ZIP and ignores an explicit
  compiler location
status: Done
created_date: 2026-12-02 17:28
priority: medium
references:
- Packaging/windows/build_windows.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:29
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-03 on 23b402e74f47f5f5377f5829dd376da8396a945c.

In the documented Nuitka Windows builder, request --portable without NSIS, or provide --nsis-path to an existing makensis outside PATH and the two conventional locations. The builder exits 1 before compilation in both cases. Portable ZIP generation has no NSIS stage. The installer cannot use the explicitly provided compiler.

Reached through Packaging/README.md documents python build_windows.py --portable and --nsis-path. main performs the same implicit makensis check before choosing create_portable_zip or build_installer.. Affected code is check_requirements (line 19) and main (line 204).

Evidence (measured). Called the pinned public main with successful Nuitka version probe and empty makensis PATH. Both commands returned 1 with “NSIS not found.” The explicit path existed in a disposable directory. The later build_installer accepts that path when reachable. No Windows compilation was attempted.

Smallest improvement. Derive requirements from the selected output and pass the requested compiler location into a single NSIS resolver shared with the installer.

Related work. Searched --nsis-path, check_requirements, makensis and portable/NSIS behavior across tasks, archives and drafts. Done TASK-37205 and TASK-37269 cover the distinct embedded-runtime/WezTerm prototype, not the Nuitka/NSIS builder.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Portable ZIP preflight succeeds without NSIS when its own prerequisites are present.
- [x] #2 Installer preflight accepts a valid explicit --nsis-path outside PATH and the customary directories.
- [x] #3 An installer with no available compiler fails with a specific prerequisite error.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise the Windows build entry with portable, explicit compiler and missing prerequisite inputs. Resolve the installer compiler once before compilation.

ADR required: no
ADR path: N/A
Reason: Restore established launch arguments, optional components and process exit codes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Portable preflight now needs only Nuitka. Installer preflight resolves one explicitly supplied, PATH or standard compiler location and passes that path through to compilation. Covered portable success, an explicit nonstandard path and missing compiler failure.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
