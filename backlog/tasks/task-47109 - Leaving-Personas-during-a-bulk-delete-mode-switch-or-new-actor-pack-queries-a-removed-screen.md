---
id: TASK-47109
title: Leaving Personas during a bulk delete, mode switch or new actor pack queries a removed screen
status: To Do
assignee: []
created_date: '2026-12-14 05:50'
labels:
  - personas
  - ui
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47106's survey found two Personas workers that query the screen's children after an await, with no check that the screen is being removed (Textual 8.2.8 drops children before `on_unmount`, and `is_mounted` never resets). Line numbers are from the TASK-47106 branch (base dbac09a11f).
- **Fatal.** `UI/Screens/personas_screen.py` `_delete_marked_worker` (def 15510) runs under `self.run_worker` (15497) with the default `exit_on_error`. It deletes each marked item with awaited backend calls (15528), then repaints. If the user navigates away meanwhile, the screen is removed: Personas is not a reusable route, and `confirm_navigation` joins only save owners (`roleplay_draft_guard.py:204-226`). The repaint then raises `NoMatches` and ends the app.
- **Non-fatal.** `_apply_mode` (4661, a worker at 1186 with `exit_on_error=False`) has no removal check after the DOM awaits at 4745 and 4757, before its lookups at 4761, 4762 and 4790.
- **Fatal after Discard.** `_begin_create_actor_pack` (8035), reached through `_run_new_choice` → `_run_guarded`, is not joined by navigation on a clean draft. If it resumes in the window after `_drain_to_thread` (8054), it reaches `_ensure_center_view` / `query_one(PersonasInspectorPane)` (8120). On the clean path (`personas-io`, `exit_on_error=False`) that gives a stray "Could not start" toast. On the post-Discard path (`personas-guard`, default `exit_on_error`) it ends the app.

`personas_screen.py` is exactly at its module size budget, so the guards need an offsetting extraction (a budget raise needs owner sign-off under ADR-097).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Leaving Personas while a confirmed bulk delete runs ends with the deletes applied and the app running, shown by a real-path test (backend delete held, screen popped) that fails on dev
- [ ] #2 A mode switch finishing after Personas is left paints nothing and logs no error, shown by a test that fails on dev
- [ ] #3 Starting a new actor pack after Discard, then leaving Personas, ends with the app running, shown by a test that fails on dev
- [ ] #4 personas_screen.py stays within its size budget without a budget raise
<!-- AC:END -->
