# ADR-421: Harness Defaults, Pit-of-Success Textual Primitives, and Active/Archive Lessons Split

> Renumbered from ADR-386 → ADR-415 → ADR-421 on 2026-12-22 after `dev` claimed `415`/`416` (`415-calendar-local-caldav-import.md`, `416-calendar-console-agent-tools.md`) and open PRs claimed `417`–`420`.

Status: Accepted 2026-12-14
Date: 2026-12-14
Related Task: [TASK-45709](../tasks/task-45709%20-%20Drain-recurring-prose-lessons-into-harness-defaults-and-pit-of-success-APIs.md)

## Context

`backlog/docs/lessons-*.md` accumulated 37,020 lines of chronological incident narratives (`lessons-testing-evidence.md` alone reached 25,697 lines / 1.8 MB). Contributors and coding agents cannot load or reliably remember tens of thousands of lines of historical prose, and many of the highest-frequency traps documented there are mechanical divergences between test harnesses and production or raw Textual API footguns:

1. **Test-harness `run_test` vs `App.run_async` divergence (TASK-38948):** Textual's `App.run_async()` installs `asyncio.eager_task_factory` on the running event loop, whereas `App.run_test()` installs no task factory. Guards or scheduling branches sensitive to the loop task factory silently behave differently in mounted tests versus production.
2. **Silent stale config-source bindings (TASK-38111):** `Tests/Backup_Recovery/config_test_support.select_config_source()` only rebinds explicitly supplied namespaces. Already-imported `tldw_chatbook.*` modules holding top-level `from ..config import ...` bindings silently fail closed inside product mutation wrappers (`ConfigMutationResult(fully_applied=False)` / `"Hooks unavailable"`) rather than failing loudly in the test fixture.
3. **Exclusive worker default-group cancellation (`test_worker_exclusive_group_inventory.py`):** Textual's `DOMNode.run_worker(..., exclusive=True)` defaults `group="default"`, causing unrelated workers on the same screen to cancel each other via `CancelledError` (`BaseException`, invisible to `except Exception:`).
4. **Timer-path `Static.update()` layout reflow (`test_timer_path_static_update_inventory.py` — 3,174 lines, 31 commits of churn, 143 manual census rows):** Textual's `Static.update()` defaults to `layout=True`, triggering whole-screen `Compositor.reflow` on every timer tick; meanwhile, naive equality gates break on `textual.content.Content.__eq__` (TASK-36012), which compares `.plain` only and ignores `.spans`.

Relying on prose reminders and growing AST allowlists scales poorly. Every recurring trap should be pushed down into a mechanical default or pit-of-success API first, and active lessons prose should remain concise, subsystem-indexed, and backed by an append-only historical archive.

## Decision

1. **Provide opt-in `App.run_async()` eager-task parity on `TldwCli.run_test()` via `TextualAppGuards`:**
   - Add `EagerTaskFactoryRunTestGuard` to `tldw_chatbook/Utils/text_selection_crash_guard.py` (composed into `TextualAppGuards`, adding 0 lines to `app.py` and 0 boot-path modules per ADR-097).
   - `run_test(*, ..., eager_task_factory: bool | None = None, **kwargs)` supports explicit `eager_task_factory=True` (installs `asyncio.eager_task_factory`, matching `App.run_async()`), explicit `eager_task_factory=False` (forces stock lazy `None`), and `None` (follows any active `eager_task_factory_loop(...)` override or preserves the running loop's existing factory, always restoring the prior factory in `finally:`). Keeping `None` non-invasive avoids perturbing legacy `run_test()` suites whose mock `async def` services or splash-transition polls depend on Textual's stock lazy `run_test()` scheduling (empirically verified in PR #4220 CI run 50797709252 across 6 existing UI/perf tests).
   - Expose `eager_task_factory_loop(mode="eager" | "lazy")` in `Tests/textual_test_harness.py` coordinated via a shared `ContextVar` so bare `App` harnesses and dual-mode eager/lazy regression suites both work deterministically.

2. **Make stale config-source bindings loud and rebindable in `Tests/Backup_Recovery/config_test_support.py`:**
   - Preserve the existing custody-lifetime contract (tests that deliberately exercise retired bindings remain unaffected).
   - Provide `StaleConfigBinding`, `StaleConfigBindingError`, `find_stale_config_bindings()`, and `assert_no_stale_config_bindings()`.
   - Extend `select_config_source()` to accept `ModuleType` directly alongside `MutableMapping`, and add opt-in `rebind_modules`, `check_stale`, and `fail_on_empty_namespace` parameters so fixtures fail loudly instead of masking retired-source errors.

3. **Provide pit-of-success primitives for the two highest-pain Textual AST census categories:**
   - **Exclusive workers on `BaseAppScreen`:** Add `BaseAppScreen.run_exclusive_worker(self, work, *, group: str, ...)` requiring a non-empty, non-`"default"` keyword-only `group`, and guard `BaseAppScreen.run_worker()` to raise `ValueError` if called with `exclusive=True` and `group == "default"`. Extend `test_worker_exclusive_group_inventory.py` to validate `run_exclusive_worker` alongside `run_worker` / `@work`.
   - **Timer-path `Static` repaints:** Add `repaint_static(widget, content, *, layout: bool = False, skip_unchanged: bool = True) -> bool` in `tldw_chatbook/UI/Navigation/base_app_screen.py` (re-exported on `BaseAppScreen.repaint_static`, adding 0 boot-path modules per ADR-097). It defaults to `layout=False` and uses style-preserving like-type equality (`str`, `Content(plain, spans)`, `Text(plain, spans, style)`; never skips on mixed/opaque renderables). Extend `test_timer_path_static_update_inventory.py` to flag un-gated `repaint_static(..., layout=True, skip_unchanged=False)` on clock paths while allowing safe `repaint_static` calls to drain manual `CLASSIFIED_SITES` rows.

4. **Enforce an active-rulebook vs historical-archive split for `backlog/docs/lessons-*.md`:**
   - Move full historical incident logs verbatim into `backlog/docs/lessons-archive/` (zero data loss).
   - Maintain `backlog/docs/lessons-index.md` as the canonical routing index (referenced from `AGENTS.md`), including a **"Now Enforced Mechanically"** table so prose never duplicates CI/harness guards.
   - Keep active `backlog/docs/lessons-*.md` files concise (≤ 250 lines each), enforced mechanically by `Tests/Architecture/test_lessons_docs_hygiene.py`.

## Alternatives Considered

- **Monkeypatching `textual.app.App.run_test` globally in `Tests/conftest.py`:** Rejected because global monkeypatches hide coupling, affect tests running with `--noconftest` or bare widget apps, and break tests that deliberately verify non-eager scheduling without an explicit coordination contract. Placing the guard in `TextualAppGuards` makes production and test behavior live on the app class itself.
- **Auto-rebinding every module in `sys.modules` inside `select_config_source` unconditionally:** Rejected because `Tests/Backup_Recovery/*_lifetimes.py` intentionally retain retired config references to verify fail-closed custody (`RecoveryRequired("config_source_not_installed")`). Opt-in `rebind_modules` + loud `check_stale` / `assert_no_stale_config_bindings` preserves custody testing while eliminating silent fixture traps.
- **Deleting historical incident narratives instead of archiving them:** Rejected because historical postmortems retain valuable forensic context (commit hashes, reproducers, task IDs). Moving them verbatim into `backlog/docs/lessons-archive/` keeps active guidance under 1,000 lines total while preserving 100% of history.

## Consequences

- `TldwCli.run_test(eager_task_factory=True)` and `eager_task_factory_loop("eager")` give any test one-line `asyncio.eager_task_factory` parity with `App.run_async()` without silently breaking legacy `run_test()` suites.
- New screens and timer paths fall into the pit of success (`run_exclusive_worker`, `repaint_static`) with runtime and AST enforcement, shrinking boilerplate and manual census rows.
- Contributors and agents load a concise, indexed active rulebook from `backlog/docs/lessons-index.md` and `AGENTS.md`, while CI prevents future prose sprawl via `test_lessons_docs_hygiene.py`.
