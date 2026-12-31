---
id: TASK-51233
title: Quitting while Roleplay is still opening ends the app with an error
status: To Do
assignee: []
created_date: '2026-12-26 17:40'
labels:
  - roleplay
  - ui
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Quitting while the Roleplay screen is still opening raises `NoMatches: No nodes match '#personas-library-pane'`, so the app ends with an error instead of closing cleanly.

Once the app is exiting, Textual creates no more child widgets but still sends the screen its `Mount` event. `PersonasScreen.on_mount` then calls `_sync_responsive_workbench`, whose second loop looks up the three panes without allowing for their absence (its first loop does allow for it). The calls after it in `on_mount` look up children too.

Reproduced on dev 183d6a5712 on 2026-12-26 with the real app in a scratch profile: `app.exit()` as soon as Roleplay became the current screen failed. Moving to Home at the same moment did not fail, and neither did letting Roleplay finish opening. TASK-47123 covers leaving Roleplay during a delete or a New create, not this moment.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Quitting at any point while Roleplay opens closes the app without an error, shown by a test that fails on dev
- [ ] #2 Opening Roleplay normally lays out the same panes and rails as before
<!-- AC:END -->
