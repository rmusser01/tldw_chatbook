---
id: TASK-47128
title: Dismissing the first-run wizard as it opens ends the app in ProviderStep.on_mount
status: To Do
assignee: []
created_date: '2026-12-14 19:20'
labels:
  - ui
  - bug
  - textual
  - first-run-wizard
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-47126 (branch arch/bl-five-views-removal, base c44b958915). Once `Tests/UI/test_first_run_wizard_stray_navigation.py` keeps the bootstrap profile, its `test_navigation_resumes_once_the_wizard_leaves_the_stack` gets past config admission and fails for a product reason. The test dismisses `FirstRunSetupWizard` as soon as it is the active screen. `ProviderStep.on_mount` (`UI/Wizards/first_run_provider_step.py:450`) then runs `self.query_one("#setup-provider-skip", Button)` on a step whose children the dismissal has already pruned. The resulting `NoMatches` is raised from the step's Mount handler (`_pre_process`), so it ends the app (`run_test` re-raises it). This is the TASK-47110 removal-window class reached from a Mount handler, not a worker. Other steps' `on_mount` lookups may share it. Reproduce with `RUN_NO_CONFIG_PATH=1 .worktrees/_arch-sdd/run.sh <wt> <label> pytest -p no:xdist Tests/UI/test_first_run_wizard_stray_navigation.py`: 1 failed, 4 passed. `first_run_provider_step.py` is at its size pin.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Dismissing the wizard while its steps are still mounting leaves the app running; the stray-navigation node passes and fails without the fix
- [ ] #2 Every first-run step's on_mount lookup that can meet a pruned child is checked against the same dismissal, and each one found is fixed or filed
<!-- AC:END -->
