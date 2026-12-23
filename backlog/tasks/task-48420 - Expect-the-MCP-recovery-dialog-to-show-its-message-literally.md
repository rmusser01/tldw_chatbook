---
id: TASK-48420
title: Expect the MCP recovery dialog to show its message literally
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
- mcp
priority: low
references:
- Tests/Backup_Recovery/test_mcp_recovery_compact.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two keyboard cases of `test_mcp_recovery_compact.py` compare the screen with the message after removing its markup. Since TASK-46190 (bfcce4d1df) the dialog shows the message literally, so the text `[bold]` is visible and the comparison fails. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The keyboard test compares the full message as the dialog shows it, in the dark and the light theme
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the change of TASK-46190
2. Compare the literal message
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test compares the message as it is. It still requires that every line can be reached with the keyboard.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file passes.
<!-- SECTION:NOTES:END -->
