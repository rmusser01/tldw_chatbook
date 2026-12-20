# TASK-45709 Implementation Plan: Drain Recurring Prose Lessons into Harness Defaults & Pit-of-Success APIs

```text
ADR required: yes
ADR path: backlog/decisions/415-harness-defaults-pit-of-success-and-lessons-archive.md
Reason: Establishes the cross-module run_test eager-factory contract, pit-of-success BaseAppScreen/Static repaint primitives backed by AST guards, and the permanent active-rulebook vs archive split for backlog/docs/lessons-*.md.
```

> **Worktree:** `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-45709-drain-prose-lessons`
> **Branch:** `feat/task-45709-drain-prose-lessons` (branched from `feat/task-45705-lint-suppression-hardening`)
> **Python invocation rule:** Always invoke pytest/python from the worktree root with `PYTHONPATH=.` using `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest` so imports resolve to the worktree rather than the primary checkout.
> **Design spec:** `Docs/superpowers/specs/2026-12-14-drain-prose-lessons-design.md`

---

## Task 1: Align `run_test` with `asyncio.eager_task_factory` and Fail Loud on Stale Config-Source Bindings (AC #1)

**Files:**
- Modify: `tldw_chatbook/Utils/text_selection_crash_guard.py`
- Modify: `Tests/textual_test_harness.py`
- Modify: `Tests/UI/test_console_hook_review_send_freeze.py`
- Modify: `Tests/App/test_text_selection_crash_guard.py`
- Modify: `Tests/Backup_Recovery/config_test_support.py`
- Modify: `Tests/Backup_Recovery/test_config_test_support.py`

**Steps:**
1. **TDD — Write failing tests first:**
   - In `Tests/App/test_text_selection_crash_guard.py`, add tests for `EagerTaskFactoryRunTestGuard` (via `TextualAppGuards`):
     - Default `run_test()` installs `asyncio.eager_task_factory` inside the block and restores `previous` (`None`) on normal exit and on exception.
     - `run_test(eager_task_factory=False)` leaves `loop.get_task_factory() is None`.
     - Pre-installed custom task factory on the loop is preserved when `eager_task_factory=None` (default).
     - `eager_task_factory_loop("lazy")` keeps `run_test()` lazy while `eager_task_factory_loop("eager")` enforces eager and restores previous on exit.
   - In `Tests/Backup_Recovery/test_config_test_support.py`, add tests for:
     - `find_stale_config_bindings(source, targets=[...])` detects an already-imported module still bound to a retired `config` function/module.
     - `assert_no_stale_config_bindings(source, ...)` raises `StaleConfigBindingError` naming the exact module, attribute, and symbol.
     - `select_config_source(monkeypatch, path, mod)` accepts a `ModuleType` directly and rebinds its config imports cleanly.
     - `select_config_source(..., rebind_modules=(prefix,), check_stale=(prefix,))` rebinds matching already-imported modules, passes stale check, and restores on monkeypatch undo.
     - `select_config_source(..., fail_on_empty_namespace=True)` raises `ValueError` when passed a namespace with zero config imports.
2. **Implement:**
   - Add `_TASK_FACTORY_OVERRIDE_MODE`, `task_factory_override_mode()`, and `EagerTaskFactoryRunTestGuard` to `tldw_chatbook/Utils/text_selection_crash_guard.py`, export in `__all__`, and compose into `TextualAppGuards`.
   - Add `eager_task_factory_loop(mode="eager")` to `Tests/textual_test_harness.py` and rewire `Tests/UI/test_console_hook_review_send_freeze.py::_task_factory` to delegate to it.
   - Implement `StaleConfigBinding`, `StaleConfigBindingError`, `find_stale_config_bindings`, `assert_no_stale_config_bindings`, and upgraded `select_config_source` in `Tests/Backup_Recovery/config_test_support.py`.
3. **Verify:**
   - `PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest --noconftest Tests/App/test_text_selection_crash_guard.py -v`
   - `PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest --noconftest Tests/Backup_Recovery/test_config_test_support.py -v` (or with conftest if `private_paths` permits / outside sandbox)
   - `PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/ruff check tldw_chatbook/Utils/text_selection_crash_guard.py Tests/textual_test_harness.py Tests/UI/test_console_hook_review_send_freeze.py Tests/App/test_text_selection_crash_guard.py Tests/Backup_Recovery/config_test_support.py Tests/Backup_Recovery/test_config_test_support.py`

---

## Task 2: Add Pit-of-Success Primitives (`run_exclusive_worker` & `repaint_static`), Update AST Guards, and Drain Safe Call Sites (AC #2)

**Files:**
- Modify: `tldw_chatbook/UI/Navigation/base_app_screen.py` (adds `repaint_static`, `_static_content_unchanged`, `run_exclusive_worker`, and `run_worker` exclusive-group guard with 0 new boot-path modules per ADR-097)
- Create: `Tests/UI/test_pit_of_success_primitives.py`
- Modify: `Tests/Architecture/test_worker_exclusive_group_inventory.py`
- Modify: `Tests/Architecture/test_timer_path_static_update_inventory.py`
- Drain (`run_exclusive_worker`):
  - `tldw_chatbook/UI/Screens/backup_restore_screen.py` (4 sites)
  - `tldw_chatbook/UI/Screens/plugins_screen.py` (3 sites)
  - `tldw_chatbook/UI/Screens/evals_screen.py` (5 sites)
  - `tldw_chatbook/UI/Screens/study_screen.py` (4 sites)
  - `tldw_chatbook/UI/Screens/llm_screen.py` (8 sites)
- Drain (`repaint_static`):
  - `tldw_chatbook/UI/Screens/backup_restore_screen.py` (`_refresh_status`)
  - `tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py` (`_update_static_content`)
  - `tldw_chatbook/UI/Screens/home_screen.py` (`#home-header-line`)
  - `tldw_chatbook/UI/Console_Modules/left_rail.py`
  - `tldw_chatbook/UI/Console_Modules/right_rail.py`
  - `tldw_chatbook/Widgets/Console/portrait_radio.py` (2 sites)
  - `tldw_chatbook/Widgets/Persona_Widgets/persona_buddy_widget.py` (4 sites)
  - `tldw_chatbook/Widgets/splash_screen.py` (1 site)

**Steps:**
1. **TDD — Write failing unit tests in `Tests/UI/test_pit_of_success_primitives.py`:**
   - `repaint_static` defaults to `layout=False` (passes `layout=False` to `Static.update`).
   - `repaint_static` skips identical `str` values and returns `False`; repaints when `str` changes and returns `True`.
   - `repaint_static` does **NOT** skip `textual.content.Content` with identical `.plain` but different `.spans` (TASK-36012 regression).
   - `repaint_static` does **NOT** skip `rich.text.Text` with identical `.plain` but different `.style`/`.spans`.
   - `repaint_static` does **NOT** skip mixed types or opaque Rich renderables, and respects `skip_unchanged=False`.
   - `BaseAppScreen.run_exclusive_worker` requires `group=` keyword-only, rejects empty/whitespace/`"default"` with `ValueError`, and forwards `exclusive=True, group=...`.
   - `BaseAppScreen.run_worker(..., exclusive=True)` without an explicit non-`"default"` `group` raises `ValueError`; non-exclusive `run_worker(...)` and grouped `run_worker(..., exclusive=True, group="load")` succeed.
2. **Implement primitives:**
   - Add `repaint_static(...)`, style-preserving `_static_content_unchanged(...)`, `run_exclusive_worker`, `run_worker` exclusive-group guard, and `repaint_static = staticmethod(repaint_static)` to `tldw_chatbook/UI/Navigation/base_app_screen.py`.
3. **Update AST guards:**
   - Update `Tests/Architecture/test_worker_exclusive_group_inventory.py` to also scan `run_exclusive_worker` calls (must pass explicit non-empty non-`"default"` `group=`) and add a unit test confirming `run_exclusive_worker(..., group="default")` is flagged.
   - Update `Tests/Architecture/test_timer_path_static_update_inventory.py` to flag clock-reachable `repaint_static(..., layout=True, skip_unchanged=False)` calls while allowing safe `repaint_static(...)` calls without manual `CLASSIFIED_SITES` rows; remove the drained rows (`BackupRestoreScreen._refresh_status`, `SchedulesWorkbench._update_static_content`) and add a unit test proving un-gated `repaint_static(..., layout=True, skip_unchanged=False)` is flagged.
4. **Drain call sites safely:**
   - Migrate the 24 `BaseAppScreen` `run_worker(..., exclusive=True, group=...)` sites listed above onto `self.run_exclusive_worker(..., group=...)`.
   - Migrate the 12+ timer-path `Static.update` sites listed above onto `repaint_static(...)`.
   - Note: check `Tests/UI/test_timer_path_layout_cost.py` and `Tests/Architecture/test_screen_size_ratchet.py` so no line budget or monkeypatch expectation breaks (for `splash_screen.py` / `persona_buddy_widget.py`, verify `test_timer_path_layout_cost.py` passes cleanly).
5. **Verify:**
   - `Tests/UI/test_pit_of_success_primitives.py`
   - `Tests/Architecture/test_worker_exclusive_group_inventory.py`
   - `Tests/Architecture/test_timer_path_static_update_inventory.py`
   - `Tests/Architecture/test_layer_direction.py`
   - `Tests/Architecture/test_module_size_ratchet.py`
   - `Tests/Architecture/test_screen_size_ratchet.py`
   - `Tests/UI/test_timer_path_layout_cost.py`
   - `ruff check` on all modified files.

---

## Task 3: Separate Active Lessons from Historical Archive, Wire `AGENTS.md`, and Add Hygiene Guard (AC #3 & AC #4)

**Files:**
- Create (verbatim lossless copies of current HEAD files):
  - `backlog/docs/lessons-archive/lessons-testing-evidence-archive.md`
  - `backlog/docs/lessons-archive/lessons-live-verification-archive.md`
  - `backlog/docs/lessons-archive/lessons-textual-archive.md`
  - `backlog/docs/lessons-archive/lessons-backlog-hygiene-archive.md`
  - `backlog/docs/lessons-archive/lessons-console-wiring-archive.md`
- Create: `backlog/docs/lessons-index.md`
- Modify (distilled concise active rulebooks, ≤ 200 lines each, dropping rules enforced mechanically):
  - `backlog/docs/lessons-testing-evidence.md`
  - `backlog/docs/lessons-live-verification.md`
  - `backlog/docs/lessons-textual.md`
  - `backlog/docs/lessons-backlog-hygiene.md`
  - `backlog/docs/lessons-console-wiring.md`
- Modify: `AGENTS.md`
- Create: `Tests/Architecture/test_lessons_docs_hygiene.py`

**Steps:**
1. Copy the 5 oversized files verbatim into `backlog/docs/lessons-archive/<stem>-archive.md` (verify byte counts match HEAD 100%).
2. Write `backlog/docs/lessons-index.md` (~100 lines) with:
   - Subsystem routing table linking all 12 active `backlog/docs/lessons-*.md` files + `lessons-archive/`.
   - **"Now Enforced Mechanically (Do Not Duplicate in Prose)"** table mapping retired prose rules to their exact CI/harness/AST guards.
   - Contribution rule: fix mechanically first; keep active files ≤ 250 lines; archive verbose postmortems in `lessons-archive/`.
3. Replace the 5 oversized `backlog/docs/lessons-*.md` files with crisp, high-signal active rulebooks (~80–150 lines each) covering the remaining non-mechanical traps, with header link to `lessons-index.md` and `lessons-archive/<stem>-archive.md`.
4. Update `AGENTS.md` to reference `backlog/docs/lessons-index.md` as the primary entry point alongside the concise active files and note the active-vs-archive rule.
5. Write `Tests/Architecture/test_lessons_docs_hygiene.py` enforcing:
   - `backlog/docs/lessons-index.md` exists and links every `backlog/docs/lessons-*.md` file.
   - Every relative markdown link inside `backlog/docs/lessons-index.md` and `backlog/docs/lessons-*.md` resolves to an existing path.
   - Every active `backlog/docs/lessons-*.md` file is ≤ 250 lines.
   - `AGENTS.md` references `backlog/docs/lessons-index.md`.
6. **Verify:**
   - `PYTHONPATH=. /Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/pytest --noconftest Tests/Architecture/test_lessons_docs_hygiene.py -v`
   - `ruff check Tests/Architecture/test_lessons_docs_hygiene.py`

---

## Task 4: Close `TASK-45709` Backlog Task & Final Targeted Verification (AC #4)

**Files:**
- Modify: `backlog/tasks/task-45709 - Drain-recurring-prose-lessons-into-harness-defaults-and-pit-of-success-APIs.md`

**Steps:**
1. Update `backlog/tasks/task-45709*.md`: set `status: Done`, check ACs `#1`–`#4`, add `ADR-415`, spec, plan, and concise implementation notes / verification evidence.
2. Run the full targeted verification matrix in the worktree (including `scripts/check_backlog_task_files.py`, `scripts/check_ui_pr_gate_census.py`, `Tests/Architecture/test_layer_direction.py`, `test_module_size_ratchet.py`, `test_screen_size_ratchet.py`, `test_worker_exclusive_group_inventory.py`, `test_timer_path_static_update_inventory.py`, `test_lessons_docs_hygiene.py`, `test_text_selection_crash_guard.py`, `test_config_test_support.py`, `test_pit_of_success_primitives.py`, `test_timer_path_layout_cost.py`, `test_console_hook_review_send_freeze.py`, and `ruff check`).
