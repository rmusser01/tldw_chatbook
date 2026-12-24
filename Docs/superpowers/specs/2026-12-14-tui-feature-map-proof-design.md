# Design: TUI Feature Map Proof CLI & Visual Regression Harness (`TASK-45708`)

**Date:** 2026-12-14  
**Task:** [TASK-45708](../../../backlog/tasks/task-45708%20-%20Expand-user-guide-capture-into-a-TUI-Feature-Map-proof-CLI.md)  
**ADR:** Not required (reusable verification CLI/harness reusing existing Textual/Rich dependencies and `scripts/capture_user_guide.py` isolation boundary; no runtime, schema, or external dependency changes)  
**Status:** Proposed for review

---

## 1. Problem & Goals

Mounted UI tests built on the synthetic `Tests/UI/app_factory._build_test_app` factory have repeatedly passed while real `TldwCli` flows stalled (`backlog/docs/lessons-textual-ui-verification.md` TASK-38970). `scripts/capture_user_guide.py` already demonstrates isolated real-`TldwCli` execution and SVG capture, but covers only four User Guide targets, writes only SVGs (no plain-text frames or structured widget/focus state), and has no general CLI catalog or headless layout regression gate across primary shell destinations.

### Goals

- Extract the battle-tested real-`TldwCli` isolation and rendering core into a reusable `scripts/feature_map_runtime.py` module, adding `asyncio.eager_task_factory` parity and single-render dual capture (SVG + plain-text character grid + structured state/geometry JSON).
- Provide a declarative **Feature Map** registry and CLI (`scripts/feature_map.py`) covering all primary shell destinations (`home`, `console`, `library`, `personas`, `watchlists`, `settings-tools`, `study`, `plugins`) plus real interactive journeys (`library-search-rag`, `library-file-notes`).
- Emit reproducible proof artifacts (`frame.svg`, `frame.txt`, `proof.json`, plus `summary.json`) per journey — including on assertion failure so regressions are immediately inspectable.
- Preserve 100% compatibility of `scripts/capture_user_guide.py` (CLI targets `search-rag`, `file-notes`, `watchlists-workflow`, `plugins` and public exports `guide_gateway`, `write_guide_svg`, `strip_remote_fonts`, `TARGETS`, `IMAGES`, `SIZE`).
- Add a headless regression test suite (`Tests/UI/test_feature_map_proof.py`) verifying both fast unit invariants and real-`TldwCli` structural/plain-text layout assertions across core destinations.

### Non-Goals

- Adding `pytest-textual-snapshot` or checked-in golden `.svg`/`.txt` files (zero-churn structural + landmark + geometry assertions were chosen to avoid token/copy churn).
- Replacing `scripts/capture_user_guide.py`'s `Docs/User_Guide/images/` asset workflow.
- Networked provider calls (all Feature Map journeys run strictly loopback-only with `HF_HUB_OFFLINE=1` and null keyring).

---

## 2. Architecture & Components

### 2.1 Shared Real-App Runtime (`scripts/feature_map_runtime.py`)

1. **Profile & Network Isolation (`isolate_profile(profile: Path)`):**
   - Installs `Tests.real_profile_guard.install()`.
   - Creates `home/`, `data/`, `cache/`, `config/` (`0o700`) under `profile`.
   - Drops proxy vars (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `SSH_AUTH_SOCK`) and credential-shaped env vars (`*KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_USERNAME`).
   - Sets `HOME`, `USERPROFILE`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `TLDW_CONFIG_PATH`, `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring`, `HF_HUB_OFFLINE=1`.
   - Writes a minimal clean `config.toml` (`default_tab = "chat"`, `[splash_screen] enabled = false`, `[first_run] setup_completed = true`, `[library.rail_state] lifecycle = "expanded"`).
   - Monkeypatches `socket.socket.connect` to refuse non-loopback `AF_INET`/`AF_INET6` connections.

2. **Composition-Root Boot & Eager Task Factory (`boot_real_app(size, before_boot=None)`):**
   - Calls `install_semantic_coordination()`, `install_chat_sync_hashing()`, `install_safe_capture_trimming()`.
   - Installs `asyncio.eager_task_factory` on `asyncio.get_running_loop()` so `run_test` matches real `App.run_async` (TASK-38948).
   - Runs optional `before_boot()` hook, instantiates real `TldwCli()`, applies optional `arm(app)`, and yields `(app, pilot)` inside `app.run_test(size=size)`.

3. **Single-Render Dual Capture (`capture_frame(app, title=None)`):**
   - Performs one `app.screen._compositor.render_update(full=True, screen_stack=app._background_screens, simplify=False)` into a recording `rich.console.Console(width, height, force_terminal=True, color_system="truecolor", record=True, legacy_windows=False, safe_box=False)`.
   - Extracts BOTH:
     - `svg = strip_remote_fonts(console.export_svg(title=title or app.title, clear=False))`
     - `plain_text = console.export_text(clear=False)`
   - Provides `strip_remote_fonts(svg: str) -> str` and `write_guide_svg(path: Path, svg: str) -> None` (re-exported by `scripts/capture_user_guide.py`).

4. **Screen State Inspection & Visual/Layout Invariants:**
   - `inspect_screen_state(app, required_selectors: tuple[str, ...]) -> dict[str, object]`:
     - `screen_class`: `type(app.screen).__name__`
     - `current_tab`: `getattr(app, "current_tab", None)`
     - `viewport`: `{"width": app.size.width, "height": app.size.height}`
     - `focused`: `{"id": ..., "class": ..., "disabled": ...}` or `None`
     - `controls`: summary counts (`visible_buttons`, `disabled_buttons`, `visible_inputs`) plus bounded list of visible button IDs/labels (up to 40)
     - `landmarks`: map of each required CSS selector to `{"found": bool, "visible": bool, "display": bool, "region": {"x", "y", "width", "height"} | None}`
   - `evaluate_visual_invariants(plain_text, state, *, expected_screen, required_selectors, required_text) -> list[str]`:
     - Fails if `plain_text.strip()` is empty.
     - Fails if any `BROKEN_TEXT_PATTERNS` (`Traceback`, `Unhandled exception`, `Unable to mount`, `Internal Error`) or `RAW_OBJECT_REPR` (`<[\w.]+ object at 0x[0-9a-fA-F]+>`) appears in `plain_text`.
     - Fails if `state["screen_class"] != expected_screen`.
     - Fails if any selector in `required_selectors` is missing, not visible/displayed, or has `region.width <= 0` or `region.height <= 0`.
     - Fails if any token in `required_text` (case-insensitive) is absent from `plain_text`.

5. **Helpers:**
   - `wait_until(pilot, ready, what: str, timeout_s: float = 30.0)`
   - `screen_named(app, name: str) -> bool`

### 2.2 Feature Map Registry & CLI (`scripts/feature_map.py`)

1. **Declarative `FeatureJourney` registry (`JOURNEYS: dict[str, FeatureJourney]`):**
   Each entry specifies `journey_id`, `destination`, `shortcut`, `expected_screen`, `required_selectors`, `required_text`, `description`, `drive` coroutine (returning optional extra `metrics: dict[str, object]`), and optional `before_boot`. Every landmark selector below was verified directly in the screen's `compose()`:
   - `home` — Home (`ctrl+1`, `HomeScreen`, landmarks: `#home-header-line`, `#home-rail`, `#home-canvas`)
   - `console` — Console (`ctrl+2`, `ChatScreen`, landmarks: `#console-native-composer`, `#console-native-transcript`)
   - `library` — Library (`ctrl+3`, `LibraryScreen`, landmarks: `#library-row-browse-notes`, `#library-row-browse-search`)
   - `personas` — Roleplay / Personas (`ctrl+4`, `PersonasScreen`, landmarks: `#personas-shell`, `#personas-workbench`)
   - `watchlists` — Watchlists (`ctrl+5`, `WatchlistsCollectionsScreen`, landmarks: `#watchlists-collections-shell`, `#watchlists-header-bar`)
   - `settings-tools` — Settings → Tools & MCP (`ctrl+9`, `SettingsScreen`, landmarks: `#settings-shell`, `#settings-category-strip`, `#settings-tools-hub`)
   - `study` — Study (`NavigateToScreen("study")`, `StudyScreen`, landmarks: `#study-shell`, `#study-destination-header`, `#study-section-bar`)
   - `plugins` — Plugins (`f8`, `PluginsScreen`, settles off `"loading"`, landmarks: `#plugins-scope`)
   - `library-search-rag` — Creates a real note in Library and queries Search/RAG (landmarks: `#library-rag-panel-title`, `.library-rag-result-card`)
   - `library-file-notes` — Opens real folder picker and loads `welcome.md` in File Notes workspace (landmarks: `#file-notes-tree`)

2. **CLI Commands:**
   - `python scripts/feature_map.py --list [--json]` — prints catalog of journeys (`schema_version: 1`).
   - `python scripts/feature_map.py run <journey...> [--all] [--out-dir PATH] [--size WxH] [--timeout S] [--json]`:
     - Runs journeys **sequentially** (avoiding multi-launch CPU contention spikes documented in `lessons-testing-evidence.md` TASK-40306), spawning one isolated child subprocess per journey (`[sys.executable, str(SCRIPT_PATH), "--_run-one", journey_id, "--out-dir", ..., "--size", ...]`) with `PYTHONPATH` explicitly prepending `REPO_ROOT` and a per-journey timeout (default `90` s; on timeout, kills child, records `"timed out after Ns"` in `summary.json`, and continues remaining journeys).
     - Per-journey child (`--_run-one`) runs inside `isolate_profile` + `boot_real_app`, drives the journey, captures `frame.svg` + `frame.txt`, inspects state, runs `evaluate_visual_invariants` + journey assertions, checks `real_profile_guard.take_violations()`, writes `frame.svg`, `frame.txt`, and `proof.json` (even on assertion failure!), deletes temp profile, flushes stdio, and calls `os._exit(status)`.
     - Parent collects per-journey results into `<out_dir>/summary.json` (`schema_version: 1`, `passed`, `total`, `failed`, `journeys: [...]`), prints summary (text or JSON), and returns `0` iff all journeys passed.

### 2.3 Back-Compat Delegation (`scripts/capture_user_guide.py`)

- Imports `isolate_profile`, `strip_remote_fonts`, `write_guide_svg`, `wait_until`, `screen_named`, `DEFAULT_SIZE` from `scripts.feature_map_runtime` and re-exports `strip_remote_fonts`, `write_guide_svg`, `guide_gateway`, `TARGETS`, `IMAGES`, `SIZE`.
- Keeps `capture_user_guide.py {search-rag,file-notes,watchlists-workflow,plugins}` writing directly to `Docs/User_Guide/images/...` with identical CLI usage.

---

## 3. Proof Artifact Schema (`proof.json` & `summary.json`, `schema_version: 1`)

```json
{
  "schema_version": 1,
  "journey_id": "console",
  "destination": "console",
  "passed": true,
  "duration_s": 2.41,
  "failures": [],
  "real_profile_violations": [],
  "artifacts": {
    "svg": "console/frame.svg",
    "text": "console/frame.txt"
  },
  "state": {
    "screen_class": "ChatScreen",
    "current_tab": "chat",
    "viewport": {"width": 235, "height": 52},
    "focused": {"id": "...", "class": "...", "disabled": false},
    "controls": {"visible_buttons": 12, "disabled_buttons": 1, "visible_inputs": 1, "buttons": []},
    "landmarks": {
      "#console-native-composer": {"found": true, "visible": true, "display": true, "region": {"x": 1, "y": 40, "width": 233, "height": 6}}
    }
  },
  "metrics": {}
}
```

---

## 4. Testing Strategy (`Tests/UI/test_feature_map_proof.py`)

1. **Fast unit tests (run in <1 s, no app boot):**
   - Registry completeness: all 8 primary destinations (`home`, `console`, `library`, `personas`, `watchlists`, `settings-tools`, `study`, `plugins`) + interactive journeys present with unique IDs and non-empty metadata; `--list --json` schema v1 check.
   - `evaluate_visual_invariants` tests: catches `Traceback`, `<Foo object at 0x1a2b>`, wrong `screen_class`, missing selector, `0x0` region, missing required text; passes valid inputs.
   - `strip_remote_fonts` removes cdnjs `@font-face` URLs while preserving `local(...)`.
   - `scripts/capture_user_guide.py` preserves `guide_gateway`, `write_guide_svg`, `strip_remote_fonts`, and all 4 `TARGETS`.
2. **Real-`TldwCli` headless layout regression tests (`@pytest.mark.ui`):**
   - Parametrized per destination (`@pytest.mark.parametrize("journey_id", ("home", "console", "library", "personas", "watchlists", "settings-tools", "study", "plugins"))`) so each destination has independent pass/fail attribution and timing, invoking `scripts/feature_map.py run <journey_id>` into `tmp_path` and asserting exit `0`, valid `summary.json`, `passed is True`, `failures == []`, `real_profile_violations == []`, non-empty `frame.svg` (no cdnjs URLs), and non-empty `frame.txt`.
   - Verified adding `Tests/UI/test_feature_map_proof.py` does not break `scripts/check_ui_pr_gate_census.py` (which enforces monotonic non-shrinkage of `scripts/ui_pr_gate_census.txt`).
