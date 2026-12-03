---
id: TASK-44328
title: The macOS application launcher splits ordinary command-line arguments before
  Terminal receives them
status: Done
created_date: 2026-12-02 17:27
priority: medium
references:
- Packaging/macos/build_app.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:29
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding PKG-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Launch the generated application wrapper outside Apple Terminal or iTerm with the supported --config option and a path containing a space. The Terminal handoff receives a truncated AppleScript expression and a separate leftover argument. The application cannot start with the requested configuration through this launcher.

Reached through MacOSBuilder.build calls create_launcher_script for successful py2app and Nuitka builds. The generated Contents/MacOS/tldw_chatbook is the bundled terminal wrapper.. Affected code is MacOSBuilder.create_launcher_script (line 205).

Evidence (measured). Generated the wrapper in a disposable fake .app. With a capture-only osascript executable the non-Terminal branch sent three arguments: -e, an expression ending at --config, and a separate config-file path carrying the closing quote. The Apple_Terminal branch forwarded exactly --config and the complete path. No GUI or AppleScript was executed.

Smallest improvement. Pass launch arguments to a fixed AppleScript as a separate argument vector and quote each path and argument when constructing the Terminal command.

Related work. Searched create_launcher_script, Apple_Terminal, AppleScript/Terminal argument quoting and macOS application packaging across active, Done, archived and draft tasks. Done TASK-21506 covers Python distribution publication and contains no bundle argument handoff.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The generated launcher preserves a config path containing spaces and multiple ordinary arguments when starting in a terminal and when handing off to Terminal.
- [x] #2 The no-argument bundle launch continues to start the executable. An argument-vector capture test checks both branches without requiring GUI automation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Capture the generated bundle's Terminal handoff and direct argument vector around config paths, empty values and no arguments.

ADR required: no
ADR path: N/A
Reason: Restore established launch arguments, optional components and process exit codes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The generated launcher passes a literal argument vector as osascript inputs. Terminal constructs its command with AppleScript quoting and starts in the bundle directory. Six executable capture cases verified empty and multiple arguments across Apple Terminal, iTerm and the Terminal handoff.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
