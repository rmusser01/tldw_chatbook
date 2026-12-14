---
id: TASK-46330
title: Home canvas heading shows backslashes in titles that contain brackets
status: To Do
assignee: []
created_date: '2026-12-12 12:19'
labels:
  - home
  - ui
  - copy
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On Home, selecting an item whose title contains square brackets shows a stray backslash in the canvas heading. A note titled `Dungeon [/] notes` appears as `Dungeon \[/] notes`.

On origin/dev 87e7233194, Home's active-work producers escape each title once, because HomeRail shows it in markup-parsing places (Button labels, tooltips, `notify()`):
- recent notes and other content: `UI/Screens/home_screen._home_content_recent_items` (line 328-331);
- in `Home/active_work_adapter.py`: watchlist items (line 770), `_watchlist_run_title` (line 1017-1029), `_ingest_job_title` (line 1076-1088), and `_chatbook_title` through `_safe_payload_text` (line 1039-1044, 1186-1204).

The same escaped `item.title` then becomes the canvas title (`Home/dashboard_state.build_home_triage_state`, line 1458-1459). The canvas paints it in a `Static(..., markup=False)` (`Widgets/Home/home_canvas.py:85-90`), so the escape is shown.

Probe, 2026-12-12, dev's source: `build_home_triage_state` given an item whose title is `escape_markup("Dungeon [/] notes")` returned the canvas title `'Dungeon \\[/] notes'`.

Found while checking: `_safe_payload_text` also HTML-escapes, so a Chatbook named `Tom & Jerry` would read `Tom &amp; Jerry` in the rail and the canvas alike. It may be wanted for the Console launch payload, which uses the same helper. TASK-32802.4 tracks the same kind of bug (escaped text shown on markup-off surfaces) in the Console.

A possible direction, not a requirement: keep the item's title raw and escape at each markup-parsing sink, or carry a raw title for the canvas.

Source: local review of PR #4161 (TASK-46328), 2026-12-12.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Home item titled `Dungeon [/] notes`, when selected, shows that title exactly in the canvas heading
- [ ] #2 HomeRail's label and tooltip, and any `notify()` that names the item, still show the title literally and raise no MarkupError
- [ ] #3 A test with a `[/]` title covering the canvas heading and the rail fails on dev and passes with the fix
<!-- AC:END -->
