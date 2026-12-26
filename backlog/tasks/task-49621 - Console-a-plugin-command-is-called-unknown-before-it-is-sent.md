---
id: TASK-49621
title: 'Console: a plugin command is called unknown before it is sent'
status: To Do
assignee: []
created_date: '2026-12-26 05:20'
labels:
  - console
  - plugins
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Typing an enabled plugin command (`/plugin:command`) in the Console composer and pressing Enter shows "Unknown command ... Press Enter again to send as text". A second Enter runs the command correctly. The hint is wrong and makes a working command look broken. Seen in the real app on 2026-12-25, while checking TASK-49395. By reading, the hint comes from `UI/Console_Modules/command_handoff.py`, which does not know plugin commands.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An enabled plugin command is sent at the first Enter, with no "Unknown command" hint
- [ ] #2 A command that no plugin and no built-in provides still shows the hint
<!-- AC:END -->
