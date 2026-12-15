---
id: TASK-47512
title: Chunking Lab load and action-support probes are not removal-aware
status: To Do
assignee: []
created_date: '2026-12-15 02:04'
labels:
  - ui
  - bug
  - textual
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47111 made `ChunkingLabScreen._refresh_session` and `ResultsRegion`'s inspection worker refuse while their view is being removed. Tracing their callers found three more probe-then-sibling sites in the same views that it left alone (line numbers from TASK-47111's branch, base c44b958915):

- `UI/Screens/chunking_lab_screen.py` `_load` (a worker with `exit_on_error=False`, so non-fatal): its `except` path probes `#lab-message` (about line 399), then looks up the same-depth `#lab-status` and `#lab-retry`. An exception raised while the Lab is being removed (a lookup in `_load_local_media`, say) reaches them with `#lab-message` still present.
- `chunking_lab_screen.py` `_refresh_action_support`, reached from `_load`'s `finally` after its awaits: probes `#lab-run`, then sets its sibling buttons in `#lab-actions`. `#lab-run` is the first child, so in Textual's removal order it normally leaves first; the race needs another order.
- `UI/Chunking_Lab_Modules/results_region.py` `_load.prepare`: probes `#comparison-status`, then repaints deeper nodes (`#column-*`, `#status-*`, the tables). Deeper nodes leave after the probe in Textual's removal order, so this is reachable only out of that order (as `Tests/UI/removal_window.py` holds it).

Related: TASK-47112 (the survey of post-await lookups reached through helper methods); `_refresh_action_support`, reached from `_load`'s `finally`, is exactly that shape.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each site refuses while its view is pruning or closing, shown by a removal-window test that fails before the fix
- [ ] #2 No guard skips persisting a result
<!-- AC:END -->
