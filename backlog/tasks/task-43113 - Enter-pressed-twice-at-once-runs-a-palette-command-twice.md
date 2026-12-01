---
id: TASK-43113
title: Enter pressed twice at once runs a palette command twice
status: To Do
assignee: []
created_date: '2026-11-29 22:25'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - navigation
  - bug
dependencies: []
priority: low
references:
  - tldw_chatbook/UI/stable_command_palette.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Enter keys handled in one batch run the chosen command palette command twice. TASK-43106 stopped the second one from closing the screen under the palette, but the command still runs a second time. Found by a probe during TASK-43106.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Two Enter presses in one batch run the chosen command once, shown red first
- [ ] #2 Choosing a command, then opening the palette again and choosing another, still runs each once
<!-- AC:END -->
