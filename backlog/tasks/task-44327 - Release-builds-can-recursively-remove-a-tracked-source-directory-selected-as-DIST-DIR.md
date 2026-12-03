---
id: TASK-44327
title: Release builds can recursively remove a tracked source directory selected as
  DIST_DIR
status: Done
created_date: 2026-12-02 17:27
priority: high
references:
- Packaging/common/dist_path.py
- Packaging/build_dist.sh
- Packaging/build_release.sh
assignee:
- '@codex'
updated_date: 2026-12-02 19:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

A maintainer selects an existing repository subtree as the output directory during an otherwise successful clean-source release build. The promotion step removes all contents at that location, including tracked sources and any ignored files, before copying the wheel and sdist. This risks local data loss even with a clean tracked worktree.

Reached through Packaging/build_release.sh:20 calls Packaging/build_dist.sh, which resolves the inherited DIST_DIR before building and replaces that directory once build and manifest checks pass.. Affected code is resolve_dist_dir (dist_path.py:8) and artifact promotion (build_dist.sh:48).

Evidence (established by code inspection). The pinned resolve_dist_dir accepted tldw_chatbook, Docs and backlog, while rejecting the repository root. Lines 48–50 of build_dist.sh unconditionally remove the validated directory, recreate it, and copy only release artifacts. The validation probe was read-only and did not execute artifact promotion.

Smallest improvement. Promote explicit wheel and source-archive files without recursively clearing arbitrary output directories. Refuse destinations containing tracked sources and preserve unrelated files.

Related work. Searched active, Done, archived and draft tasks for resolve_dist_dir, DIST_DIR, build_dist.sh and output cleanup. Done TASK-21506 tested repository root and outside paths. Its acceptance criteria do not protect tracked or unrelated files inside a permitted subtree.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A tracked subtree selected as DIST_DIR is rejected before its contents are modified.
- [x] #2 A pre-existing unrelated or ignored file survives a release using its directory as output, or the build refuses the directory without modifying it.
- [x] #3 Valid default and custom artifact directories receive the verified wheel and source archive. Existing root and outside-repository rejection still pass.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Exercise destination admission with a disposable checkout and replace wholesale directory deletion with safe publication of verified artifacts.

ADR required: no
ADR path: N/A
Reason: Repair existing release and packaging behavior without changing the release format.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The release publisher rejects tracked trees and promotes just the verified wheel and source archive using same-filesystem replacements. Both output modes preserve unrelated files. The real clean-source build, manifest checks and Twine validation passed for a custom artifact directory alongside 29 targeted tests.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
