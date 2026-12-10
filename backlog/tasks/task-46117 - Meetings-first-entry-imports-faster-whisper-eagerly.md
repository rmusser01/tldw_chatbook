---
id: TASK-46117
title: 'Meetings first entry imports faster-whisper eagerly'
status: To Do
assignee: []
created_date: '2026-12-10 20:00'
labels:
  - meetings
  - performance
dependencies: []
references:
  - tldw_chatbook/Local_Ingestion/transcription_service.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Meetings' mount-time prepare imports faster-whisper at module level (transcription_service.py ~103), measured at 3.0-3.5 s of a 4.1-4.7 s first prepare on macOS (TASK-46101's in-test probe), pulling in torch and transformers even where parakeet-mlx is the preferred engine. It exists on dev today; the burn-down does not fix it (TASK-46101's tests only wait, bounded, for the prepare). Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; TASK-46101's review; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The first Meetings prepare imports no transcription backend the selected engine does not use, measured before and after on the same machine with the numbers in the notes
- [ ] #2 A test fails if the prepare path imports faster-whisper when another engine is selected (named mutation)
<!-- AC:END -->
