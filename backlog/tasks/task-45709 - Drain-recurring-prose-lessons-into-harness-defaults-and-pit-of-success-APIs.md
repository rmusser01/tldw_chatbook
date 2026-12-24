---
id: TASK-45709
title: Drain recurring prose lessons into harness defaults and pit-of-success APIs
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
updated_date: '2026-12-14T18:05:00Z'
labels:
  - testing
  - architecture
  - docs
  - harness
dependencies: []
references:
  - AGENTS.md
  - backlog/decisions/421-harness-defaults-pit-of-success-and-lessons-archive.md
  - Docs/superpowers/specs/2026-12-14-drain-prose-lessons-design.md
  - Docs/superpowers/plans/2026-12-14-drain-prose-lessons.md
  - backlog/docs/lessons-index.md
  - backlog/docs/lessons-testing-evidence.md
  - backlog/docs/lessons-live-verification.md
  - backlog/docs/lessons-textual.md
  - backlog/docs/lessons-textual-ui-verification.md
  - Tests/Architecture/
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prose lessons in `backlog/docs/lessons-*.md` have grown past 37,000 lines (`lessons-testing-evidence.md` alone exceeds 25,000 lines). Agents cannot load or reliably follow tens of thousands of lines of historical narratives, and many of those lessons describe recurring test-harness divergences or raw Textual footguns that should be eliminated mechanically rather than remembered in prose.

Audit the top recurring failure classes across the lessons docs and AST census guards, push high-frequency traps down into default test-harness behavior and safer `BaseAppScreen`/`app_services` primitives, and reorganize active lessons into a concise, actionable index backed by an archive for historical incident narratives.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The highest-frequency test-harness divergences documented in `lessons-testing-evidence.md` and `lessons-textual.md` (including aligning `run_test` with `asyncio.eager_task_factory` where appropriate and failing loud on stale config-source bindings) are fixed at the harness/API layer with regression tests.
- [x] #2 At least two high-churn AST census footgun categories are simplified by introducing pit-of-success helpers in shared base classes or services and draining existing call sites where safe.
- [x] #3 Active prose rules in `backlog/docs/lessons-*.md` are separated from historical incident archives so the active guidance loaded by contributors and agents stays concise, indexed by subsystem, and drops rules already enforced mechanically by CI.
- [x] #4 `AGENTS.md` links to the reorganized active lessons index and all modified architecture/harness tests pass.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **ADR / Spec / Plan:**
  - `backlog/decisions/421-harness-defaults-pit-of-success-and-lessons-archive.md`
  - `Docs/superpowers/specs/2026-12-14-drain-prose-lessons-design.md`
  - `Docs/superpowers/plans/2026-12-14-drain-prose-lessons.md`
- **AC #1 (Harness defaults & loud stale config-source guards):**
  - Added `EagerTaskFactoryRunTestGuard` to `tldw_chatbook/Utils/text_selection_crash_guard.py` (composed into `TextualAppGuards`, 0 lines in `app.py`, 0 new boot modules) + `eager_task_factory_loop()` in `Tests/textual_test_harness.py` coordinated via `ContextVar` (opt-in `run_test(eager_task_factory=True)` / `eager_task_factory_loop("eager")` while preserving stock lazy `run_test()` for legacy suites).
  - Added `StaleConfigBinding`, `StaleConfigBindingError`, `find_stale_config_bindings`, `assert_no_stale_config_bindings`, and identity-based `rebind_modules` / `check_stale` / `fail_on_empty_namespace` / direct `ModuleType` support to `Tests/Backup_Recovery/config_test_support.py`.
- **AC #2 (Pit-of-success primitives & safe drainage):**
  - Added `BaseAppScreen.run_exclusive_worker` + `BaseAppScreen.run_worker` default-group runtime guard and style-aware `repaint_static` (handling TASK-36012 `Content` spans and `rich.text.Text` layout attributes) in `tldw_chatbook/UI/Navigation/base_app_screen.py` (0 new boot-path modules; `boot-import-weight` 687/688 passed).
  - Tightened `Tests/Architecture/test_worker_exclusive_group_inventory.py` and `Tests/Architecture/test_timer_path_static_update_inventory.py` (fail-closed on spreads/non-constant flags and stale `CLASSIFIED_SITES` rows).
  - Drained 20 verified `BaseAppScreen` exclusive-worker sites across 4 screens (`plugins_screen.py`, `evals_screen.py`, `study_screen.py`, `llm_screen.py`) and 12 timer-path `Static.update` sites across 8 files, retiring 2 `CLASSIFIED_SITES` rows (`BackupRestoreScreen._refresh_status`, `SchedulesWorkbench._update_static_content`).
- **AC #3 & #4 (Active lessons vs lossless archive, `AGENTS.md`, hygiene guard):**
  - Archived the 5 oversized logs verbatim (40,347 lines total, 100% SHA-256 byte-exact at rebase onto `dev`) under `backlog/docs/lessons-archive/`.
  - Published `backlog/docs/lessons-index.md` and distilled the 5 canonical active rulebooks from 40,347 lines down to 265 lines (>99% reduction), dropping rules enforced mechanically.
  - Wired `AGENTS.md` to `backlog/docs/lessons-index.md`, added `Tests/Architecture/test_lessons_docs_hygiene.py` (wired into `scripts/ci/tier_policy.py::BASE_TESTS`), and enrolled `Tests/UI/test_pit_of_success_primitives.py` in `scripts/ui_pr_gate_census.txt` (`MINIMUM_FILES = 3339`).
- **Verification:**
  - `test_text_selection_crash_guard.py` + `test_config_test_support.py`: passed
  - `test_pit_of_success_primitives.py` + `test_timer_path_layout_cost.py` + `test_watchlists_briefing_presets_ui.py`: passed
  - `test_console_hook_review_send_freeze.py` + `test_console_managed_received_acceptance.py`: passed
  - `test_worker_exclusive_group_inventory.py` + `test_timer_path_static_update_inventory.py` + `test_lessons_docs_hygiene.py` + `test_ui_pr_gate_census_checker.py` + `Tests/CI/test_tiered_ci.py`: passed
  - `check_ui_pr_gate_census.py`, `check_adr_numbers.py`, `check_backlog_task_files.py`, `mypy_gate.py`, `ruff_gate.py`: all OK
<!-- SECTION:NOTES:END -->
