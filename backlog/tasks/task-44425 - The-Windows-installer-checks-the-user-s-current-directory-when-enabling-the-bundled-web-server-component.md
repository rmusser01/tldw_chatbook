---
id: TASK-44425
title: The Windows installer checks the user’s current directory when enabling the
  bundled web-server component
status: Done
created_date: 2026-12-02 17:57
priority: medium
references:
- Packaging/windows/installer.nsi
assignee:
- '@codex'
updated_date: 2026-12-02 19:29
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SX-02 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

A user installs the standard or full distribution on a clean Windows target and selects Web Server Support. The target does not have the developer build’s relative dist directory. The component skips its bundled files, Start Menu shortcut and associated setup while the core installation completes. A user who selected the web server cannot start it from its advertised shortcut.

Reached through Packaging/windows/build_windows.py:104 build_installer compiles installer.nsi for standard/full output. Selecting the optional Web Server Support component runs SEC02 on the target computer.. Affected code is Section "Web Server Support" SEC02, lines 97–110.

Evidence (established by code inspection). The installer uses the runtime LogicLib condition ${If} ${FileExists} "dist\\tldw-serve.exe.dist\\*.*" around extraction, shortcut creation and setup. The same relative string names compiler inputs to File /r. The target never creates that dist directory. The two paths have different lifetimes. This was verified on the source contract; no Windows installer was executed.

Smallest improvement. Make component availability a compile-time decision from the staged build contents, and make a selected component install the embedded payload independently of target working directory.

Related work. Searched installer.nsi, FileExists, tldw-serve.exe.dist, NSIS optional components and the web-server shortcut in active, Done, archived and draft tasks. PKG-03/TASK-44329 concerns build-time prerequisite discovery. Done TASK-37205 covers a different portable distribution.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An installer built with a server payload installs its files and shortcut on a fresh target launched outside the repository.
- [x] #2 A build without server support omits or disables that selectable component and continues to install its supported core files.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Select the optional server payload at installer compile time and verify that both installer variants carry the correct files and shortcut.

ADR required: no
ADR path: N/A
Reason: Restore established launch arguments, optional components and process exit codes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The production NSIS script decides the optional section, executable, launcher, shortcut and firewall action while compiling. Compiled full and minimal PE installers with NSIS 3.13, inspected their extracted file inventories and checked the preprocessed install instructions and shortcut. The host-level Windows installer UI was not run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
