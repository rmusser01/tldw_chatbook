# TASK-45709 Design Spec: Drain Recurring Prose Lessons into Harness Defaults & Pit-of-Success APIs

Date: 2026-12-14
Task: [TASK-45709](../../../backlog/tasks/task-45709%20-%20Drain-recurring-prose-lessons-into-harness-defaults-and-pit-of-success-APIs.md)
ADR: [ADR-415](../../../backlog/decisions/415-harness-defaults-pit-of-success-and-lessons-archive.md)

## Problem Statement

1. `backlog/docs/lessons-*.md` totals 37,020 lines across 12 files (`lessons-testing-evidence.md` alone is 25,697 lines). Agents and humans cannot practically load 37k lines of chronological narratives.
2. High-frequency failure modes documented in prose — `run_test` vs `App.run_async` eager task factory divergence (TASK-38948), silent stale config-source bindings after `select_config_source` (TASK-38111), `run_worker(..., exclusive=True)` defaulting to `group="default"`, and `Static.update()` defaulting to `layout=True` on clock ticks — remain manual-memory traps or high-churn AST allowlists.

## Goals & Non-Goals

### Goals
- **AC #1:** Close the `run_test` / `asyncio.eager_task_factory` divergence on `TldwCli` (with explicit `"lazy"` coordination) and add loud stale config-source detection & opt-in rebinding in `Tests/Backup_Recovery/config_test_support.py`, backed by regression tests.
- **AC #2:** Introduce pit-of-success helpers for two high-churn AST census footgun categories (`BaseAppScreen.run_exclusive_worker` + `run_worker` runtime guard; `repaint_static` with style-preserving equality gating), align both AST censuses, and safely drain existing call sites.
- **AC #3:** Losslessly archive the 5 oversized `backlog/docs/lessons-*.md` files under `backlog/docs/lessons-archive/`, publish a concise subsystem-indexed `backlog/docs/lessons-index.md` + active rulebooks dropping rules already enforced mechanically, and guard active-file conciseness with a test.
- **AC #4:** Wire `AGENTS.md` to `backlog/docs/lessons-index.md` and verify all modified harness, UI, and architecture tests pass.

### Non-Goals
- Do not modify `tldw_chatbook/app.py` (at its 5,705-line `test_module_size_ratchet.py` cap).
- Do not alter the custody-lifetime fail-closed guarantees of `tldw_chatbook/Backup_Recovery/config_participants.py`.
- Do not rewrite every one of the 251 `run_worker(exclusive=True)` or 143 `CLASSIFIED_SITES` entries in one PR; drain a clean, representative, well-tested wave and ensure all new/modified code falls into the pit of success.

## Detailed Design

### 1. `EagerTaskFactoryRunTestGuard` & `eager_task_factory_loop` (AC #1)
- **File:** `tldw_chatbook/Utils/text_selection_crash_guard.py`
  - Define `_TASK_FACTORY_OVERRIDE_MODE: contextvars.ContextVar[str | None] = contextvars.ContextVar("tldw_task_factory_override_mode", default=None)` and helper `task_factory_override_mode()`.
  - Add `EagerTaskFactoryRunTestGuard` mixin composed into `TextualAppGuards`:
    ```python
    @asynccontextmanager
    async def run_test(
        self,
        *,
        eager_task_factory: bool | None = None,
        **kwargs: Any,
    ):
    ```
    - Determine target mode:
      - If `eager_task_factory is True`: force `asyncio.eager_task_factory` (when available on `asyncio`).
      - If `eager_task_factory is False`: force `None` (stock lazy task creation).
      - If `eager_task_factory is None`: install `asyncio.eager_task_factory` iff `loop.get_task_factory() is None` and `_TASK_FACTORY_OVERRIDE_MODE.get() != "lazy"`.
    - Restore `previous` task factory unconditionally in `finally:`.
    - Forward all `**kwargs` directly to `super().run_test(**kwargs)`.
- **File:** `Tests/textual_test_harness.py`
  - Add `@contextmanager def eager_task_factory_loop(mode: Literal["eager", "lazy"] = "eager")`:
    - Sets `_TASK_FACTORY_OVERRIDE_MODE` token (`"eager"` or `"lazy"`) AND sets `loop.set_task_factory(asyncio.eager_task_factory if mode == "eager" else None)` on the running loop, restoring both on exit.
- **File:** `Tests/UI/test_console_hook_review_send_freeze.py`
  - Delegate `_task_factory(factory)` directly to `eager_task_factory_loop(factory)` so `"lazy"` cases stay genuinely lazy under `TldwCli.run_test()`.

### 2. Loud Stale Config-Source Binding Detection (AC #1)
- **File:** `Tests/Backup_Recovery/config_test_support.py`
  - `@dataclass(frozen=True) class StaleConfigBinding`: `module_name: str`, `attribute: str`, `symbol: str`, `retired_source_id: int`.
  - `class StaleConfigBindingError(RuntimeError)`: formats actionable multi-line message listing every stale `module.attr -> config.<symbol>` binding and suggesting `rebind_modules=(...)` or passing the module to `select_config_source(...)`.
  - `_retired_config_symbol_map(source: ModuleType) -> dict[int, str]`: maps `id(retired_obj)` for every retired config module in `_CONFIG_SOURCE_INSTALLS` (plus its exported functions/classes whose `__module__ == source.__name__`) to its canonical symbol name (`"<module>"` or `attr_name`).
  - `find_stale_config_bindings(source: ModuleType, *, targets: Iterable[ModuleType | str] | None = None, prefixes: tuple[str, ...] = ("tldw_chatbook.",)) -> list[StaleConfigBinding]`:
    - Scans either exact `targets` (accepting `ModuleType` or module/package prefix strings) or all loaded `sys.modules` matching `prefixes`, excluding `source` itself and any retired `config` modules.
    - Returns deterministic sorted list of `StaleConfigBinding` entries.
  - `assert_no_stale_config_bindings(source: ModuleType, *targets: ModuleType | str, prefixes: tuple[str, ...] = ("tldw_chatbook.",)) -> None`: raises `StaleConfigBindingError` if `find_stale_config_bindings(...)` is non-empty.
  - Enhance `select_config_source(monkeypatch, path, *namespaces, rebind_modules=(), check_stale=(), fail_on_empty_namespace=False)`:
    - Accept `ModuleType` in `*namespaces` (rebind via `monkeypatch.setattr(mod, name, replacement)`), alongside `MutableMapping` (rebind via `monkeypatch.setitem`).
    - When `rebind_modules` is provided (iterable of `ModuleType` or module/package prefix strings), resolve matching loaded `sys.modules` and rebind stale bindings via `monkeypatch.setattr`.
    - When `fail_on_empty_namespace=True`, raise `ValueError` if any explicitly passed item in `*namespaces` had 0 rebound config bindings.
    - When `check_stale` is provided (`True` for all loaded `tldw_chatbook.*`, or an iterable of `ModuleType | str`), invoke `assert_no_stale_config_bindings(...)` immediately.

### 3. Pit-of-Success APIs & Safe Drainage (AC #2)
1. **Exclusive Worker Group (`BaseAppScreen`):**
   - `tldw_chatbook/UI/Navigation/base_app_screen.py`:
     - Add `_validate_exclusive_worker_group(group: str) -> str`: rejects non-`str`, empty/whitespace, or `"default"` with a clear `ValueError` mentioning `run_exclusive_worker(..., group=...)`.
     - Add `BaseAppScreen.run_exclusive_worker(self, work, *, group: str, name: str | None = "", description: str = "", exit_on_error: bool = True, start: bool = True, thread: bool = False) -> Worker[Any]`.
     - Override `BaseAppScreen.run_worker(self, work, name="", group="default", description="", exit_on_error=True, start=True, exclusive=False, thread=False)` matching `DOMNode.run_worker`'s exact signature; if `exclusive` is truthy, validate `group` via `_validate_exclusive_worker_group(group)` before delegating to `super().run_worker(...)`.
   - `Tests/Architecture/test_worker_exclusive_group_inventory.py`:
     - Extend scanner to also inspect `run_exclusive_worker` calls (must pass explicit non-empty non-`"default"` `group=`).
     - Add runtime tests verifying `run_exclusive_worker` works and `run_worker(..., exclusive=True)` without explicit `group=` raises `ValueError`.
   - Drain 24 clean `BaseAppScreen` sites onto `self.run_exclusive_worker(..., group=...)`:
     - `backup_restore_screen.py` (4), `plugins_screen.py` (3), `evals_screen.py` (5), `study_screen.py` (4), `llm_screen.py` (8).

2. **Timer-Path Static Repaint (`repaint_static`):**
   - `tldw_chatbook/UI/Navigation/base_app_screen.py` (already on the boot path, adding 0 boot-path modules per ADR-097):
     - `repaint_static(widget: Static, content: Any, *, layout: bool = False, skip_unchanged: bool = True) -> bool`:
       - Style-preserving equality helper `_static_content_unchanged(current: Any, new: Any) -> bool`:
         - `type(current) is str and type(new) is str`: `current == new`.
         - `type(current) is Content and type(new) is Content`: `current.plain == new.plain and current.spans == new.spans`.
         - `type(current) is Text and type(new) is Text`: `current.plain == new.plain and current.spans == new.spans and current.style == new.style`.
         - Everything else: `False` (never skip).
       - Reads current content from `getattr(widget, "content", None)` (with safe fallback if unavailable).
       - If `skip_unchanged and _static_content_unchanged(current, content)`: returns `False` without calling `widget.update(...)`.
       - Otherwise calls `widget.update(content, layout=layout)` and returns `True`.
   - Re-export `repaint_static` as a static/convenience method on `BaseAppScreen` (`BaseAppScreen.repaint_static = staticmethod(repaint_static)`).
   - `Tests/Architecture/test_timer_path_static_update_inventory.py`:
     - Recognize `repaint_static` calls on clock paths: flag if `layout=True` AND `skip_unchanged=False` (unless classified), while safe `repaint_static(...)` calls need no manual `CLASSIFIED_SITES` row.
     - Drain clean timer-path sites onto `repaint_static`:
       - `backup_restore_screen.py` (`_refresh_status`, `layout=True`, removes `CLASSIFIED_SITES` row)
       - `schedules_workbench.py` (`_update_static_content`, `layout=True`, removes `CLASSIFIED_SITES` row)
       - `home_screen.py` (`#home-header-line`)
       - `left_rail.py` & `right_rail.py` (`hint`)
       - `portrait_radio.py` (2 sites)
       - `persona_buddy_widget.py` (4 sites — live-verified by `test_timer_path_layout_cost.py`)
       - `splash_screen.py` (1 site — live-verified by `test_timer_path_layout_cost.py`)

### 4. Active Lessons vs Historical Archive & Hygiene Guard (AC #3 & AC #4)
- Archive verbatim (byte-for-byte copy before trimming active files) into `backlog/docs/lessons-archive/`:
  - `lessons-testing-evidence-archive.md`
  - `lessons-live-verification-archive.md`
  - `lessons-textual-archive.md`
  - `lessons-backlog-hygiene-archive.md`
  - `lessons-console-wiring-archive.md`
- Create `backlog/docs/lessons-index.md`:
  - Subsystem routing table covering all 12 active `backlog/docs/lessons-*.md` files + the archive directory.
  - **"Now Enforced Mechanically (Do Not Duplicate in Prose)"** table pointing to Ruff/mypy/suppression/layer gates, `TextualAppGuards.run_test`, `config_test_support`, `BaseAppScreen.run_exclusive_worker`, `repaint_static`, and standing AST guards.
  - Rules for appending new lessons (prefer a mechanical check first; keep active rulebooks ≤ 250 lines; move long narratives to `lessons-archive/`).
- Replace the 5 oversized `backlog/docs/lessons-*.md` files with distilled, high-signal active rulebooks (~80–150 lines each) linking to their corresponding archive file.
- Update `AGENTS.md` to link to `backlog/docs/lessons-index.md` as the entry point.
- Add `Tests/Architecture/test_lessons_docs_hygiene.py`:
  - Asserts `backlog/docs/lessons-index.md` exists and references every `backlog/docs/lessons-*.md` file.
  - Asserts every relative markdown link in `lessons-index.md` and active `lessons-*.md` resolves to an existing file.
  - Asserts every active `backlog/docs/lessons-*.md` file is ≤ 250 lines (excluding `backlog/docs/lessons-archive/`).

## Verification Plan
- `Tests/App/test_text_selection_crash_guard.py`
- `Tests/Backup_Recovery/test_config_test_support.py`
- `Tests/UI/test_console_hook_review_send_freeze.py`
- `Tests/UI/test_timer_path_layout_cost.py`
- `Tests/UI/test_pit_of_success_primitives.py` (new unit tests for `repaint_static` + `BaseAppScreen.run_exclusive_worker`)
- `Tests/Architecture/test_worker_exclusive_group_inventory.py`
- `Tests/Architecture/test_timer_path_static_update_inventory.py`
- `Tests/Architecture/test_lessons_docs_hygiene.py`
- `Tests/Architecture/test_layer_direction.py`
- `Tests/Architecture/test_module_size_ratchet.py`
- `Tests/Architecture/test_screen_size_ratchet.py`
- `ruff check` on all modified Python files & `scripts/check_backlog_task_files.py`
