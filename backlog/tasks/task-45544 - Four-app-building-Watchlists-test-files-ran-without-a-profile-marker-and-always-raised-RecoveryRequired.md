---
id: TASK-45544
title: Four app-building Watchlists test files ran without a profile marker and always
  raised RecoveryRequired
status: Done
created_date: 2026-12-07 21:47
labels:
- tests
- follow-up
- watchlists
priority: high
updated_date: 2026-12-07 21:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4037's Dev smoke job selected four Tests/Watchlists files (artifacts pane, artifacts selection in place, artifacts script selection in place, briefing presets UI). 149 of their tests failed with RecoveryRequired('raw_source_selection_changed'), and they fail the same way locally on dev a5d53f5798 and 6c52973283. They build the app through Tests/UI/app_factory.py, whose contract (ADR-126, TASK-36381) requires @private_profile_test or bootstrap_profile. These files carried only pytest.mark.ui, so load_settings() hit the per-test config redirect and refused. No CI lane runs them, so the red went unnoticed until a PR selected them as affected.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The four files run on the bootstrap profile and no test in them raises RecoveryRequired
- [x] #2 None of the four files saves config or assigns into app.app_config, as bootstrap_profile requires
- [x] #3 The artifacts pane's generate and cast helpers treat a table missing mid-recompose as not yet, still bounded by their deadline
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace the RecoveryRequired to its contract in Tests/UI/app_factory.py.
2. Mark the four files bootstrap_profile after confirming they do not write config.
3. Tolerate a mid-recompose table lookup in the artifacts helpers.
4. Re-run the four files and file the remaining intermittent failures.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only.

- `pytestmark` in all four files is now `[pytest.mark.ui, pytest.mark.bootstrap_profile]`.
  - `_build_test_app`'s docstring requires `@private_profile_test` or `bootstrap_profile`. Under a plain test's per-test `TLDW_CONFIG_PATH` redirect, `load_settings()` raises `RecoveryRequired("raw_source_selection_changed")` by design (ADR-126, TASK-36381).
  - None of the files calls `save_setting*` or assigns into `app.app_config` directly. One test, `test_a_workbench_rebuild_does_not_reset_has_audio_episodes`, toggles the left rail to force a rebuild, and each toggle persists the region layout (`_persist_layout_worker` -> `save_region_layout`). That test now stubs `screen_module.save_region_layout`. A recorder in its place logged the 2 saves the toggles make, so the stub sits on the real write path.
  - `_restore_bootstrap_profile_config` (TASK-36478) restores the shared profile's config bytes after every such test anyway.
- `_press_generate` and `_press_cast` in `test_watchlists_artifacts_pane.py` query their table with `query(...)`, and treat an empty result (the pane mid-recompose) as not yet. Their 20 s deadline still bounds the wait.

Evidence:
- Before, on dev a5d53f5798 and 6c52973283: 139 failed and 32 passed (first two files), 4 failed and 24 passed (briefing file), all RecoveryRequired.
- After, all four files at `-n 4`, two runs: 3 failed and 179 passed each, with zero RecoveryRequired.
- The 3 remaining failures vary between runs and are all in the artifacts pane file (synthesis audio row, casting script row, export button, failed-audio error text). TASK-45545 owns them, and a CI lane for these files.

No product file changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
