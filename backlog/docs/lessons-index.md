# Lessons Learned Index

Governance: [ADR-421](../decisions/421-harness-defaults-pit-of-success-and-lessons-archive.md) (enforced by `Tests/Architecture/test_lessons_docs_hygiene.py`).

Active rulebooks under `backlog/docs/lessons-*.md` hold concise, high-signal traps that cannot yet be enforced mechanically (strictly **≤ 250 lines** each). Full chronological postmortems, commit hashes, and multi-round reproducers live verbatim in [lessons-archive/](lessons-archive/).

## Active Rulebooks by Subsystem

| Subsystem / Task Area | Active Rulebook | Covers |
| --- | --- | --- |
| Testing & Verification Evidence | [lessons-testing-evidence.md](lessons-testing-evidence.md) | Asyncio/GIL starvation, worker teardown, real vs fake harnesses, isolation, assertion traps |
| Live App & Performance Verification | [lessons-live-verification.md](lessons-live-verification.md) | Real-host timing, load contention, profile/keychain isolation, tmux/terminal captures, local servers |
| Textual UI & Layout | [lessons-textual.md](lessons-textual.md) | Lifecycle/MRO quirks, focus/scrolling, CSS cascade, markup escaping, widget geometry & timing |
| Textual UI Verification | [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md) | Scratch UI diagnostics, fixture plugin requirements, input-delivery witnesses |
| Console & Chat Wiring | [lessons-console-wiring.md](lessons-console-wiring.md) | Readiness caches, stale scope hops, focus/modal hand-back, send/retry paths, shutdown fences |
| Backlog, Git & Shell Hygiene | [lessons-backlog-hygiene.md](lessons-backlog-hygiene.md) | Backlog CLI quirks, ID/ADR collisions, worktree/stash safety, zsh gotchas, rebase/merge hygiene |
| Actor Packs & Portability | [lessons-actor-pack-portability.md](lessons-actor-pack-portability.md) | End-to-end import → activation → reopen → edit → export verification |
| Bounded Artwork Imports | [lessons-bounded-artwork-imports.md](lessons-bounded-artwork-imports.md) | Pre-normalization ZIP member validation and archive size bounds |
| Clipboard Delivery | [lessons-clipboard.md](lessons-clipboard.md) | Verifying real clipboard content across Linux/X11/Wayland/macOS after copy calls |
| Hook Teardown | [lessons-hook-teardown.md](lessons-hook-teardown.md) | SessionEnd disposal alongside real standalone hooks and trusted projections |
| Portrait Performance & Storage | [lessons-portrait-performance.md](lessons-portrait-performance.md) | Nested SQLite savepoints, atomic Apply rollback, portrait caching |
| Source-Bound Switchers | [lessons-switcher-qualification.md](lessons-switcher-qualification.md) | Settled flag snapshots across awaits and real-owner latency qualification |
| Historical Incident Archives | [lessons-archive/](lessons-archive/) | Verbatim pre-split postmortems (`*-archive.md`) preserved for forensic search |

## Historical Archives (Forensic Reference Only)

Do not load these by default into agent context; grep them only when investigating a specific historical `TASK-*` or commit:

- [lessons-testing-evidence-archive.md](lessons-archive/lessons-testing-evidence-archive.md)
- [lessons-live-verification-archive.md](lessons-archive/lessons-live-verification-archive.md)
- [lessons-textual-archive.md](lessons-archive/lessons-textual-archive.md)
- [lessons-backlog-hygiene-archive.md](lessons-archive/lessons-backlog-hygiene-archive.md)
- [lessons-console-wiring-archive.md](lessons-archive/lessons-console-wiring-archive.md)

## Now Enforced Mechanically (Do Not Duplicate in Prose)

These recurring traps are retired from active prose because runtime defaults, pit-of-success APIs, or CI/AST checks enforce them automatically:

| Retired Prose Rule | Mechanical Guard / Default |
| --- | --- |
| `run_test()` vs `App.run_async()` `asyncio.eager_task_factory` divergence (TASK-38948) | `TextualAppGuards.run_test(..., eager_task_factory=True)` (`tldw_chatbook/Utils/text_selection_crash_guard.py`) + `eager_task_factory_loop()` (`Tests/textual_test_harness.py`) |
| Silent stale `config` module bindings after `select_config_source` (TASK-38111) | `StaleConfigBindingError`, `find_stale_config_bindings`, `assert_no_stale_config_bindings`, and `select_config_source(..., rebind_modules=..., check_stale=...)` (`Tests/Backup_Recovery/config_test_support.py`) |
| Exclusive worker `"default"` group cross-cancellation | `BaseAppScreen.run_exclusive_worker` + `BaseAppScreen.run_worker` runtime guard (`tldw_chatbook/UI/Navigation/base_app_screen.py`) + `Tests/Architecture/test_worker_exclusive_group_inventory.py` |
| Timer-path `Static.update()` layout reflow & `Content.__eq__` style-blind trap (TASK-36012) | `repaint_static` (`tldw_chatbook/UI/Navigation/base_app_screen.py`) + `Tests/Architecture/test_timer_path_static_update_inventory.py` |
| `super().on_mount()` MRO double-dispatch | `Tests/Architecture/test_on_mount_super_guard.py` |
| Calling `.clear()` on Textual layout containers | `Tests/Architecture/test_container_clear_guard.py` |
| Mutable `reactive([])` / `reactive({})` shared defaults | `Tests/Architecture/test_reactive_mutable_default_inventory.py` |
| Plain `TextArea` painted after its removal ends the app (`KeyError: text-area--gutter`, TASK-33162) | `_install_removed_widget_style_guard` (`tldw_chatbook/__init__.py`) + `Tests/Widgets/test_detach_safe_text_area.py` |
| Self-awaited surface/screen swaps deadlocking the pump | `tldw_chatbook/UI/Navigation/surface_swap_guard.py` + `Tests/Architecture/test_surface_swap_guard.py` |
| Ruff lint regressions, layer-direction violations, and derived-artifact, backlog/ADR uniqueness, Textual worker-contract, markup-interpolation, and timestamp-writer drift | `Tests/lint/ruff_gate.py`, `Tests/Architecture/test_layer_direction.py`, `scripts/preflight.sh` |
| Unbounded growth or broken links in active lessons docs | `Tests/Architecture/test_lessons_docs_hygiene.py` |

## Adding a New Lesson

1. **Fix mechanically first.** Before writing prose, ask whether the trap belongs in a test harness default, a pit-of-success helper, or a fast unit/AST guard. If you add a mechanical guard, add a row to the table above instead of adding prose.
2. **Distill into an active rulebook (≤ 250 lines).** If the lesson genuinely cannot be enforced mechanically, add a crisp, actionable bullet citing the triggering `TASK-*` or incident to the matching active `backlog/docs/lessons-*.md` file. Keep the file ≤ 250 lines (tighten or retire obsolete bullets if needed).
3. **Archive long narratives.** Put multi-paragraph chronological postmortems, raw benchmark tables, and multi-round debugging logs in the matching file under `backlog/docs/lessons-archive/` and link it from the active rulebook if needed.
