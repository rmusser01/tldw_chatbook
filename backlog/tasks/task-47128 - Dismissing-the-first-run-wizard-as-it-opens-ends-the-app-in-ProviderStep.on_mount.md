---
id: TASK-47128
title: Dismissing the first-run wizard as it opens ends the app in ProviderStep.on_mount
status: Done
assignee:
  - '@claude'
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
- [x] #1 Dismissing the wizard while its steps are still mounting leaves the app running; the stray-navigation node passes and fails without the fix
- [x] #2 Every first-run step's on_mount lookup that can meet a pruned child is checked against the same dismissal, and each one found is fixed or filed
<!-- AC:END -->

## Implementation Plan

1. Fix the class once, where every step's lifecycle hooks already route: `SetupStep.__init_subclass__` wraps each subclass's own `on_mount`/`on_show` (TASK-1266, failed compose).
2. Use the stray-navigation node as the red-before; review the first-run hooks outside `SetupStep`.

## Implementation Notes

The fix is in `UI/Wizards/first_run_setup_widgets.py`, commit cdf8291938 on arch/bl-five-views-removal. The `SetupStep.__init_subclass__` wrapper already skips a step's own `on_mount`/`on_show` after a failed compose. It now also skips them while the step is being removed (`self._pruning or self._closing`). That covers every first-run step at once, so no hook in a step can query children the dismissal has already pruned. The `first_run_provider_step.py` size pin is untouched.

**Evidence.** `RUN_NO_CONFIG_PATH=1`, with the module's `bootstrap_profile` marker from TASK-47126. `test_first_run_wizard_stray_navigation.py::test_navigation_resumes_once_the_wizard_leaves_the_stack` raised `NoMatches('#setup-provider-skip')` from `ProviderStep.on_mount` with 63fb6f1e7a's product code. With the fix the file passes 5 of 5. The light-job selection (49 targets) and the wizard regression run are recorded in TASK-47110's notes. No separate test was added: the stray-navigation node is the real dismissal path and fails without the fix.

**AC#2 review.** Every step class (`Welcome`, `Provider`, `Model`, `Voice`, `RAG`, `Speech`, `Tools`, `Appearance`, `ProtectKeys` and `Summary`) gets its hooks through the wrapper. The hooks outside `SetupStep` were read:
- `EngineRadioSet`, `VoiceServiceRadioSet` and `SetupWizardProgress` defer to callbacks that use `query()` or check `is_attached`.
- `FirstRunSetupWizard._sync_size_hint` catches `NoMatches`.
- `SetupRecoveryDialog.on_mount` focuses its Resume button unguarded. It is the separate startup modal, not part of the wizard's dismissal. By reading Textual's `_pre_process` order (not by experiment), a pop during its own mount prunes only the screen before its children compose, so the button should still be found. It was not exercised and is left as is.

**Lane (TASK-47110 review 3).** `Tests/UI/test_first_run_wizard_stray_navigation.py`, this task's regression test, is now in `scripts/ui_pr_gate_census.txt` as a whole-file entry (15.4 s serial).
