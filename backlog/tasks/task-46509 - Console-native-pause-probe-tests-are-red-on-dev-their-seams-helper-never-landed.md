---
id: TASK-46509
title: Console native pause probe tests are red on dev; their seams helper never landed
status: To Do
assignee: []
created_date: '2026-12-12 22:15'
labels:
  - dev-red
  - performance
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Performance/test_console_native_pause_probe.py` fails 7 of its 8 nodes on dev 02768d14b8. Since 077e5bfa09 (2026-10-31), the file imports `Tests.Performance.console_native_pause_seams.PassivePauseProbeSeams`. That module exists only on `claude/console-send-admission-cost`, the branch of the closed PR #3049, so it never reached dev. Any PR whose affected-test selection picks the file goes red on it; #4166's CI did (reported by another session).

Copying the helper over from that branch (550 lines, written 2026-10-05) is not enough. With it on dev, 4 of 8 still fail:
- `test_native_console_pause_probe`
- `test_cache_observer_preserves_checked_display_for_real_import_orders[early]`
- `test_cache_observer_preserves_checked_display_for_real_import_orders[late]`
- `test_passive_probe_preserves_actual_stock_sensitive_bundle`

The helper probes Console's native seams as they were in October, so it and the probe have both drifted from the product since.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Every node of `Tests/Performance/test_console_native_pause_probe.py` passes on dev, with the seams it needs committed beside it
- [ ] #2 Each probe still fails when the Console pause behaviour it measures regresses (a negative control per probe)
<!-- AC:END -->
