---
id: TASK-45708
title: Expand user-guide capture into a TUI Feature Map proof CLI
status: Done
assignee: []
created_date: '2026-12-14T04:30:00Z'
labels:
  - ui
  - testing
  - verification
  - harness
dependencies: []
references:
  - Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md
  - scripts/capture_user_guide.py
  - backlog/docs/lessons-textual-ui-verification.md
  - Docs/Architecture/app-shell.md
  - Docs/Architecture/web-server.md
  - https://www.youtube.com/watch?v=O_zcc6Xl12g
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mounted UI tests built on the synthetic app factory (`Tests/UI/app_factory._build_test_app`) have repeatedly stayed green while real `TldwCli` flows stalled or behaved differently. `scripts/capture_user_guide.py` already demonstrates isolated real-app execution and SVG capture, but covers only four user-guide targets, and the test suite currently has no visual snapshot checks.

Generalize real-app verification into a shared **Feature Map** CLI that maps every major shell destination and core user journey to a one-command real-`TldwCli` driver emitting deterministic visual (SVG + plain text) and structured UI-state proof artifacts, paired with targeted layout regression checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A documented Feature Map registry and CLI runner executes named real-`TldwCli` user journeys on isolated temporary profiles (loopback-only, real-profile guard active) covering all primary shell destinations (Console, Library, Personas, Settings/Tools & MCP, Watchlists, Study, and Plugins).
- [x] #2 Each journey outputs reproducible proof artifacts: a clean SVG frame, a plain-text screen capture, a structured summary of focused/disabled controls and active route, and journey-specific state/DB assertions.
- [x] #3 Existing `scripts/capture_user_guide.py` targets remain functional (or delegate cleanly to the shared Feature Map engine) without breaking User Guide asset generation.
- [x] #4 At least one deterministic visual/layout regression test suite pins core screen layouts against unintended visual regressions and runs cleanly in headless CI.
<!-- AC:END -->

## Implementation Plan

```text
ADR required: no
ADR path: N/A
Reason: Reusable verification CLI and headless UI regression harness built on existing Textual/Rich dependencies and scripts/capture_user_guide.py's isolation boundary; no runtime, schema, or external dependency changes.
```

See [Docs/superpowers/plans/2026-12-14-tui-feature-map-proof.md](../../Docs/superpowers/plans/2026-12-14-tui-feature-map-proof.md) and [Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md](../../Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md):
1. Extract shared real-`TldwCli` isolation, dual SVG+text capture, state/landmark inspection, and visual invariant checks into `scripts/feature_map_runtime.py`; delegate `scripts/capture_user_guide.py` cleanly while preserving all public exports; add fast unit tests in `Tests/UI/test_feature_map_proof.py`.
2. Add declarative 10-journey Feature Map registry and isolated child-process proof CLI (`scripts/feature_map.py`) plus registry/CLI unit tests.
3. Add parametrized `@pytest.mark.ui` real-`TldwCli` headless layout regression tests covering all 8 core shell destinations, verify live, and close out `TASK-45708`.

## Implementation Notes
<!-- SECTION:NOTES:BEGIN -->
Implemented the shared TUI Feature Map proof engine, CLI, and real-`TldwCli` headless regression suite across three slices:

- **Shared isolation & visual proof runtime (`scripts/feature_map_runtime.py`)**: Extracted real-`TldwCli` isolated-profile setup (`HOME`/`USERPROFILE`/`XDG_*`/`TLDW_CONFIG_PATH`, `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring`, `HF_HUB_OFFLINE=1`, credential/proxy env stripping, `Tests.real_profile_guard`, loopback-only `socket.socket.connect`), `boot_real_app` (with semantic coordination, chat sync hashing, safe capture trimming, and `asyncio.eager_task_factory`), single-render dual capture (`capture_frame` producing cdnjs-free SVG + plain text), structured UI-state/landmark inspection (`inspect_screen_state`), and visual/layout invariant checks (`evaluate_visual_invariants`).
- **User-guide compatibility (`scripts/capture_user_guide.py`)**: Delegated shared isolation/boot/SVG-stripping helpers to `scripts/feature_map_runtime.py` while preserving all public exports (`strip_remote_fonts`, `write_guide_svg`, `guide_gateway`, `TARGETS`, `IMAGES`, `SIZE`).
- **Feature Map registry & CLI (`scripts/feature_map.py`)**: Added declarative 10-journey registry (`JOURNEYS`) covering all 8 core shell destinations (`CORE_DESTINATION_JOURNEYS`: `home`, `console`, `library`, `personas`, `watchlists`, `settings-tools`, `study`, `plugins`) plus 2 end-to-end Library workflows (`library-search-rag`, `library-file-notes`). Each journey runs in a fresh isolated child process (`--_run-one`, `REPO_ROOT` prepended to `PYTHONPATH`, stale artifact cleanup before spawn, `--timeout` default 90 s, guaranteed `frame.svg`/`frame.txt`/`proof.json` emission, plus `summary.json`).
- **Regression suite (`Tests/UI/test_feature_map_proof.py`)**: Added 6 fast unit tests (font stripping, invariant checks, `capture_user_guide` export/target preservation, registry & `--list --json`, viewport size validation, stale artifact unlinking) and 8 parametrized `@pytest.mark.ui` real-`TldwCli` destination proof tests (`test_feature_map_core_destination_proof`).

**Verification evidence:**
- `.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v`: 14 passed in 78.06s (all 8 real-`TldwCli` destinations passed cleanly with zero failures and zero `real_profile_guard` violations: `home` 8.66s, `study` 8.74s, `plugins` 8.82s, `console` 8.98s, `settings-tools` 10.21s, `library` 10.67s, `watchlists` 10.68s, `personas` 10.82s).
- `.venv/bin/pytest Tests/UI/test_feature_map_proof.py -k "test_strip_remote_fonts or home" -v`: 2 passed in 11.76s (confirmed compatibility with `Tests/conftest.py`).
- `.venv/bin/python scripts/check_ui_pr_gate_census.py`: OK (2147 entries, floor 2147).
- `.venv/bin/ruff check scripts/feature_map_runtime.py scripts/feature_map.py scripts/capture_user_guide.py Tests/UI/test_feature_map_proof.py`: All checks passed.
- `.venv/bin/python scripts/check_backlog_task_files.py`: Verified readable frontmatter and owned-section markers.

**Local review fixes (2026-12-22):**
- `library-file-notes` (and the `file-notes` screenshot target) press `#file-notes-empty-choose`: `dev` hides `#file-notes-choose-root` until a folder is linked, so the journey always timed out.
- A required landmark laid out wholly outside the viewport now fails the layout check.
- The parent owns each child's temp directory, so a timed-out journey leaves no profile behind, and its failure carries the tail of the child's output.
- A rerun removes the previous `summary.json` before the first journey.
- The in-process journey test no longer drains the session's `real_profile_guard` record.
- Evidence: all 10 journeys passed on the real `TldwCli` (run with `--timeout 240` on a heavily loaded Mac), and `Tests/CI` gave 2537 passed.
<!-- SECTION:NOTES:END -->
