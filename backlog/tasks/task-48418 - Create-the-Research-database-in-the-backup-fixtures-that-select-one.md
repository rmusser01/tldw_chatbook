---
id: TASK-48418
title: Create the Research database in the backup fixtures that select one
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- backup
- tests
priority: medium
references:
- Tests/Backup_Recovery/test_selected_local_options_roundtrip.py
- Tests/Backup_Recovery/test_tts_retained_references_roundtrip.py
- Tests/Backup_Recovery/test_workspace_shadow_roundtrip.py
- Tests/Backup_Recovery/test_briefing_audio_restore.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Four backup round-trip tests fail with `missing_required`. Their config names a path for the Research database, but the app only creates that file at its first use, and the fixture never uses it. A backup correctly reports a selected database that does not exist (TASK-21105, TASK-40306). Other fixtures of the suite already open the store once; these four were missed. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The selected options, retained voice, workspace history and briefing audio round trips get past the capture
- [x] #2 The rule that a selected but missing database is reported stays unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare the failing fixtures with one that passes
2. Open the Research store in each seed step
3. Give the captures the limit of TASK-41116
4. Run the briefing audio test, which is skipped here because `pydub` is not installed
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Each seed step now lists the Research sessions once, which creates the database, as the passing fixtures do.

The captures in the same four files also cancelled themselves after a fixed 50 s. They now use the limit of TASK-41116 (540 s, 300 s on Windows).

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. The selected options, both retained voice tests and the workspace history pass; on dev three of the four fail with `missing_required`. The briefing audio round trip passes through the restore with a small scratch stand-in for `pydub` that reads and writes one WAV segment. It was not run with the real package, which is not installed here.
<!-- SECTION:NOTES:END -->
