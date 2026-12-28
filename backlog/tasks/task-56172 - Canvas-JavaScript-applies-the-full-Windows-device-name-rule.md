---
id: TASK-56172
title: Canvas JavaScript applies the full Windows device-name rule
status: To Do
assignee: []
created_date: '2026-12-28 23:30'
labels:
  - canvas
  - windows
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six regexes in `Canvas/static/` keep the older Windows device-name rule: `canvas_renderer.js`, `canvas_renderer_v2.js`, `canvas_runtime_worker.js`, `canvas_runtime_worker_v2.js` and two in `canvas_shell.js`. They accept `CON .txt`, `COM0.txt` and `CONIN$.txt`, which the Python rule (TASK-46333) refuses.

For downloads, Python checks the name again, so the user only sees a later refusal. The title used to save runnable HTML in `canvas_shell.js` is checked only in JavaScript.

Source: review of PR #4577.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each of the six checks refuses the names the Python rule refuses
- [ ] #2 The runnable-HTML save uses its fallback title for every device name
- [ ] #3 A test compares the JavaScript answers with the Python rule on one shared table
<!-- AC:END -->
