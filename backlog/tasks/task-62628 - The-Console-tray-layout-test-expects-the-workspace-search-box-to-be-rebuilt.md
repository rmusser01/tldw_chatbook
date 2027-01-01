---
id: TASK-62628
title: 'The Console tray layout test expects the workspace search box to be rebuilt'
status: To Do
assignee: []
created_date: '2026-12-30 08:45'
labels:
  - backup-recovery
  - dev-red
dependencies: []
references:
  - TASK-46190
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found on 2026-12-30 by running every backup test file that no workflow names (table: `backlog/docs/backup-tests-without-a-job-2026-12-30.md`, dev 0dd8cc6063).

**Side: the test.**

**Evidence.** `Tests/Backup_Recovery/test_console_tray_layout.py::test_tray_recomposition_waits_for_its_screen_layout[covered|unmount]` fails in its child script at `assert all(child.virtual_region.height == 0 for child in tray.children)`. One of the six children keeps its height of 3: `ConsoleBrowserSearchInput` (`#console-workspace-search`). Without that assertion the rest of both cases passes.

**Cause.** fb4f856841 (TASK-49220, 2026-12-25) keeps the search box mounted when the tray is rebuilt, so that typing in it is not lost. The assertion is older and expects every child to be new.

**Proof.** With the search box left out of that one assertion, for one run and only in memory, all five cases of the file pass.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Both cases pass on dev
- [ ] #2 The test still fails when a rebuilt child gets a height while another screen covers the Console
<!-- AC:END -->
