# TUI Feature Map Proof CLI (`TASK-45708`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

```text
ADR required: no
ADR path: N/A
Reason: Reusable verification CLI and headless UI regression harness built on existing Textual/Rich dependencies and scripts/capture_user_guide.py's isolation boundary; no runtime, schema, or external dependency changes.
```

**Goal:** Build a reusable real-`TldwCli` Feature Map verification engine (`scripts/feature_map_runtime.py`) and CLI (`scripts/feature_map.py`) covering all primary shell destinations and interactive journeys, keep `scripts/capture_user_guide.py` 100% compatible via shared delegation, and add headless visual/layout regression tests in `Tests/UI/test_feature_map_proof.py`.

**Architecture:** `scripts/feature_map_runtime.py` encapsulates isolated profile creation, `Tests.real_profile_guard`, loopback-only socket fencing, composition-root port installation, `asyncio.eager_task_factory`, single-render dual SVG + plain-text capture, widget/landmark state inspection, and visual/layout invariant checks. `scripts/feature_map.py` declares the 10-journey Feature Map registry and runs each journey sequentially in its own `PYTHONPATH`-pinned child process (`--_run-one`), emitting `frame.svg`, `frame.txt`, `proof.json` (even on failure), and `summary.json`. `scripts/capture_user_guide.py` delegates to `feature_map_runtime` while preserving all public exports and User Guide targets.

**Tech Stack:** Python >= 3.12, Textual 8.2.8 (`app.run_test`, `_compositor.render_update`), Rich (`Console.export_svg`, `Console.export_text`), `Tests.real_profile_guard`, `pytest`.

**Spec:** `Docs/superpowers/specs/2026-12-14-tui-feature-map-proof-design.md`

## Global Constraints

- All real-app runs must isolate `HOME`, `USERPROFILE`, `XDG_*`, `TLDW_CONFIG_PATH`, set `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring`, `HF_HUB_OFFLINE=1`, drop proxy & credential env vars, install `Tests.real_profile_guard`, and restrict `socket.socket.connect` to loopback only.
- `boot_real_app` must install `install_semantic_coordination`, `install_chat_sync_hashing`, `install_safe_capture_trimming`, and `asyncio.eager_task_factory` on the running loop.
- Remote cdnjs `@font-face` URLs must be stripped from every exported SVG (`strip_remote_fonts`).
- Every child process spawned by `feature_map.py run` must have `REPO_ROOT` prepended to `PYTHONPATH`, run sequentially by default, honor `--timeout` (default `90` s), and emit `frame.svg`, `frame.txt`, and `proof.json` even when an invariant fails; only the `--_run-one` child calls `os._exit(status)`.
- `scripts/capture_user_guide.py` must preserve public exports `strip_remote_fonts`, `write_guide_svg`, `guide_gateway`, `TARGETS`, `IMAGES`, and `SIZE`.

---

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `scripts/feature_map_runtime.py` | Create | Shared isolation, real-`TldwCli` boot, single-render SVG+text capture, state/landmark inspection, visual invariant evaluator. |
| `scripts/capture_user_guide.py` | Modify | Delegate isolation, font stripping, wait/screen helpers to `feature_map_runtime` while keeping all exports and 4 User Guide targets intact. |
| `scripts/feature_map.py` | Create | Declarative 10-journey Feature Map registry (`JOURNEYS`) and CLI (`--list`, `run`, `--_run-one`). |
| `Tests/UI/test_feature_map_proof.py` | Create | Fast unit tests (invariants, font stripping, registry, `capture_user_guide` compat) + parametrized real-`TldwCli` headless layout regression tests (`@pytest.mark.ui`). |
| `backlog/tasks/task-45708 - ...md` | Modify | Track status, plan, implementation notes, and checked ACs. |

---

### Task 1: Shared real-app runtime (`scripts/feature_map_runtime.py`), unit tests, and `capture_user_guide.py` delegation

**Files:**
- Create: `Tests/UI/test_feature_map_proof.py`
- Create: `scripts/feature_map_runtime.py`
- Modify: `scripts/capture_user_guide.py`

**Interfaces:**
- Consumes: `Tests.real_profile_guard`, `tldw_chatbook.app.TldwCli`, Textual/Rich compositor.
- Produces:
  - `scripts/feature_map_runtime.py`:
    - `REPO_ROOT: Path`
    - `DEFAULT_SIZE: tuple[int, int] = (235, 52)`
    - `BROKEN_TEXT_PATTERNS: tuple[str, ...]`
    - `RAW_OBJECT_REPR: re.Pattern[str]`
    - `strip_remote_fonts(svg: str) -> str`
    - `write_guide_svg(path: Path, svg: str) -> None`
    - `isolate_profile(profile: Path) -> None`
    - `wait_until(pilot, ready, what: str, timeout_s: float = 30.0) -> Awaitable[None]`
    - `screen_named(app, name: str) -> bool`
    - `capture_frame(app, title: str | None = None) -> tuple[str, str]`
    - `inspect_screen_state(app, required_selectors: tuple[str, ...] = ()) -> dict[str, object]`
    - `evaluate_visual_invariants(plain_text: str, state: dict[str, object], *, expected_screen: str, required_selectors: tuple[str, ...] = (), required_text: tuple[str, ...] = ()) -> list[str]`
    - `boot_real_app(size: tuple[int, int] = DEFAULT_SIZE, before_boot=None)` (async context manager yielding `(app, pilot)`)

- [ ] **Step 1: Write failing unit tests in `Tests/UI/test_feature_map_proof.py`**

Create `Tests/UI/test_feature_map_proof.py`:

```python
"""Unit tests and headless real-TldwCli Feature Map proof checks (TASK-45708)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_strip_remote_fonts_drops_cdnjs_and_keeps_local() -> None:
    from scripts.feature_map_runtime import strip_remote_fonts

    svg = (
        '@font-face { src: local("Fira Code"), '
        'url("https://cdnjs.cloudflare.com/ajax/libs/fira/fira.woff2") format("woff2"); }'
    )
    cleaned = strip_remote_fonts(svg)
    assert "cdnjs.cloudflare.com" not in cleaned
    assert 'local("Fira Code")' in cleaned


def test_evaluate_visual_invariants_flags_broken_text_repr_screen_and_landmarks() -> None:
    from scripts.feature_map_runtime import evaluate_visual_invariants

    good_state = {
        "screen_class": "ChatScreen",
        "landmarks": {
            "#console-native-composer": {
                "found": True,
                "visible": True,
                "display": True,
                "region": {"x": 1, "y": 40, "width": 200, "height": 5},
            }
        },
    }
    assert (
        evaluate_visual_invariants(
            "Console ready to send",
            good_state,
            expected_screen="ChatScreen",
            required_selectors=("#console-native-composer",),
            required_text=("console",),
        )
        == []
    )

    bad_failures = evaluate_visual_invariants(
        "Traceback (most recent call last): <Widget object at 0x1234abcd>",
        {
            "screen_class": "WrongScreen",
            "landmarks": {
                "#console-native-composer": {
                    "found": True,
                    "visible": True,
                    "display": True,
                    "region": {"x": 0, "y": 0, "width": 0, "height": 0},
                },
                "#missing-landmark": {
                    "found": False,
                    "visible": False,
                    "display": False,
                    "region": None,
                },
            },
        },
        expected_screen="ChatScreen",
        required_selectors=("#console-native-composer", "#missing-landmark"),
        required_text=("expected-copy",),
    )
    joined = "\n".join(bad_failures)
    assert "Traceback" in joined
    assert "object repr" in joined.lower()
    assert "WrongScreen" in joined
    assert "#console-native-composer" in joined
    assert "#missing-landmark" in joined
    assert "expected-copy" in joined


def test_capture_user_guide_preserves_public_exports_and_targets() -> None:
    from scripts import capture_user_guide as guide

    for name in ("strip_remote_fonts", "write_guide_svg", "guide_gateway", "TARGETS", "IMAGES", "SIZE"):
        assert hasattr(guide, name), f"capture_user_guide missing {name}"
    assert set(guide.TARGETS) == {
        "search-rag",
        "file-notes",
        "watchlists-workflow",
        "plugins",
    }
```

- [ ] **Step 2: Run tests to verify RED**

Run: `.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.feature_map_runtime'`)

- [ ] **Step 3: Implement `scripts/feature_map_runtime.py`**

Create `scripts/feature_map_runtime.py`:

```python
#!/usr/bin/env python3
"""Shared real-TldwCli isolation, dual SVG+text capture, and invariant checks (TASK-45708)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import ipaddress
import os
import re
import socket
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIZE = (235, 52)

_DROPPED_VARS = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "SSH_AUTH_SOCK"}
_CREDENTIAL_VAR = re.compile(r"(KEY|_TOKEN|_SECRET|_PASSWORD|_USERNAME)$")
_REMOTE_FONT = re.compile(
    r',\s*url\("https://cdnjs\.cloudflare\.com/[^"]+"\) format\("woff2?"\)'
)

BROKEN_TEXT_PATTERNS: tuple[str, ...] = (
    "Traceback",
    "Unhandled exception",
    "Unable to mount",
    "Internal Error",
)
RAW_OBJECT_REPR = re.compile(r"<[\w.]+ object at 0x[0-9a-fA-F]+>")


def strip_remote_fonts(svg: str) -> str:
    """Drop cdnjs ``@font-face`` sources from exported Textual SVGs; keep ``local(...)``."""
    return _REMOTE_FONT.sub("", svg)


def write_guide_svg(path: Path, svg: str) -> None:
    """Write a clean SVG screenshot without remote cdnjs font URLs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(strip_remote_fonts(svg), encoding="utf-8")


def isolate_profile(profile: Path) -> None:
    """Point this process at ``profile`` before ``tldw_chatbook`` is imported."""
    from Tests import real_profile_guard

    real_profile_guard.install()
    home = profile / "home"
    config = profile / "config" / "config.toml"
    for directory in (home, profile / "data", profile / "cache", config.parent):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    for name in list(os.environ):
        upper = name.upper()
        if upper in _DROPPED_VARS or _CREDENTIAL_VAR.search(upper):
            del os.environ[name]

    os.environ.update(
        HOME=str(home),
        USERPROFILE=str(home),
        XDG_CONFIG_HOME=str(config.parent),
        XDG_DATA_HOME=str(profile / "data"),
        XDG_CACHE_HOME=str(profile / "cache"),
        TLDW_CONFIG_PATH=str(config),
        PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
        HF_HUB_OFFLINE="1",
    )
    config.write_text(
        "[general]\n"
        'users_name = "guide"\n'
        'default_tab = "chat"\n\n'
        "[splash_screen]\nenabled = false\n\n"
        "[first_run]\nsetup_completed = true\n\n"
        '[library.rail_state]\nlifecycle = "expanded"\n',
        encoding="utf-8",
    )

    real_connect = socket.socket.connect

    def loopback_only(sock: socket.socket, address: Any) -> Any:
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            if not ipaddress.ip_address(address[0]).is_loopback:
                raise ConnectionRefusedError(f"capture refuses {address[0]}")
        return real_connect(sock, address)

    socket.socket.connect = loopback_only  # type: ignore[method-assign]


async def wait_until(
    pilot: Any,
    ready: Callable[[], bool],
    what: str,
    timeout_s: float = 30.0,
) -> None:
    """Poll ``ready()`` via ``pilot.pause`` until true or ``timeout_s`` expires."""
    deadline = time.monotonic() + timeout_s
    while not ready():
        if time.monotonic() > deadline:
            raise TimeoutError(f"feature-map never reached: {what}")
        await pilot.pause(0.05)
    await pilot.pause()


def screen_named(app: Any, name: str) -> bool:
    """Return True when ``app.screen`` is a mounted instance of ``name``."""
    return type(app.screen).__name__ == name and bool(app.screen.is_mounted)


@contextlib.asynccontextmanager
async def boot_real_app(
    size: tuple[int, int] = DEFAULT_SIZE,
    before_boot: Callable[[], Callable[[Any], None] | None] | None = None,
) -> AsyncIterator[tuple[Any, Any]]:
    """Boot a real ``TldwCli`` in headless ``run_test`` with eager task factory."""
    from tldw_chatbook.app import TldwCli
    from tldw_chatbook.Chat.console_exchange_capture import install_safe_capture_trimming
    from tldw_chatbook.Chat.console_semantic_revision import (
        install_semantic_coordination,
    )
    from tldw_chatbook.Sync_Interop.chat_sync_source import install_chat_sync_hashing

    loop = asyncio.get_running_loop()
    if hasattr(asyncio, "eager_task_factory"):
        loop.set_task_factory(asyncio.eager_task_factory)

    install_semantic_coordination()
    install_chat_sync_hashing()
    install_safe_capture_trimming()

    arm = before_boot() if before_boot else None
    app = TldwCli()
    if arm is not None:
        arm(app)
    async with app.run_test(size=size) as pilot:
        await pilot.pause(0.5)
        yield app, pilot


def capture_frame(app: Any, title: str | None = None) -> tuple[str, str]:
    """Render the active screen once and return ``(clean_svg, plain_text)``."""
    from rich.console import Console

    width, height = app.size
    console = Console(
        width=width,
        height=height,
        file=io.StringIO(),
        force_terminal=True,
        color_system="truecolor",
        record=True,
        legacy_windows=False,
        safe_box=False,
    )
    screen_render = app.screen._compositor.render_update(
        full=True,
        screen_stack=app._background_screens,
        simplify=False,
    )
    console.print(screen_render)
    svg = strip_remote_fonts(console.export_svg(title=title or app.title, clear=False))
    plain_text = console.export_text(clear=False)
    return svg, plain_text


def inspect_screen_state(
    app: Any,
    required_selectors: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Collect active screen, focus, control counts, and landmark geometry."""
    from textual.widgets import Button, Input, TextArea

    screen = app.screen
    focused = app.focused
    focused_info = (
        {
            "id": getattr(focused, "id", None),
            "class": type(focused).__name__,
            "disabled": bool(getattr(focused, "disabled", False)),
        }
        if focused is not None
        else None
    )

    visible_buttons = 0
    disabled_buttons = 0
    button_summary: list[dict[str, Any]] = []
    for btn in screen.query(Button):
        is_vis = bool(btn.display and btn.visible)
        if not is_vis:
            continue
        visible_buttons += 1
        if btn.disabled:
            disabled_buttons += 1
        if len(button_summary) < 40:
            button_summary.append(
                {
                    "id": btn.id,
                    "label": str(btn.label),
                    "disabled": bool(btn.disabled),
                }
            )

    visible_inputs = sum(
        1 for w in screen.query(Input) if bool(w.display and w.visible)
    ) + sum(1 for w in screen.query(TextArea) if bool(w.display and w.visible))

    landmarks: dict[str, dict[str, Any]] = {}
    for selector in required_selectors:
        matches = list(screen.query(selector))
        if not matches:
            landmarks[selector] = {
                "found": False,
                "visible": False,
                "display": False,
                "region": None,
            }
            continue
        widget = matches[0]
        region = getattr(widget, "region", None)
        landmarks[selector] = {
            "found": True,
            "visible": bool(widget.visible),
            "display": bool(widget.display),
            "region": (
                {
                    "x": int(region.x),
                    "y": int(region.y),
                    "width": int(region.width),
                    "height": int(region.height),
                }
                if region is not None
                else None
            ),
        }

    return {
        "screen_class": type(screen).__name__,
        "current_tab": getattr(app, "current_tab", None),
        "viewport": {"width": int(app.size.width), "height": int(app.size.height)},
        "focused": focused_info,
        "controls": {
            "visible_buttons": visible_buttons,
            "disabled_buttons": disabled_buttons,
            "visible_inputs": visible_inputs,
            "buttons": button_summary,
        },
        "landmarks": landmarks,
    }


def evaluate_visual_invariants(
    plain_text: str,
    state: dict[str, Any],
    *,
    expected_screen: str,
    required_selectors: tuple[str, ...] = (),
    required_text: tuple[str, ...] = (),
) -> list[str]:
    """Return a list of visual/layout invariant failure messages (empty = pass)."""
    failures: list[str] = []
    if not plain_text.strip():
        failures.append("rendered plain_text frame is empty")

    for pattern in BROKEN_TEXT_PATTERNS:
        if pattern in plain_text:
            failures.append(f"broken text pattern found in frame: {pattern!r}")

    repr_match = RAW_OBJECT_REPR.search(plain_text)
    if repr_match:
        failures.append(f"raw Python object repr leaked into frame: {repr_match.group(0)}")

    actual_screen = state.get("screen_class")
    if actual_screen != expected_screen:
        failures.append(
            f"screen mismatch: expected {expected_screen!r}, got {actual_screen!r}"
        )

    landmarks = state.get("landmarks") or {}
    for selector in required_selectors:
        info = landmarks.get(selector)
        if not info or not info.get("found"):
            failures.append(f"required landmark missing: {selector}")
            continue
        if not info.get("display") or not info.get("visible"):
            failures.append(f"required landmark not visible: {selector}")
            continue
        region = info.get("region")
        if not region or region.get("width", 0) <= 0 or region.get("height", 0) <= 0:
            failures.append(f"required landmark has zero rendered size: {selector} ({region})")

    lower_text = plain_text.lower()
    for token in required_text:
        if token.lower() not in lower_text:
            failures.append(f"required text not found in plain_text frame: {token!r}")

    return failures
```

- [ ] **Step 4: Update `scripts/capture_user_guide.py` to delegate to `scripts/feature_map_runtime.py`**

Replace the duplicated isolation/font-stripping/wait/screen helpers at the top of `scripts/capture_user_guide.py` with imports from `scripts.feature_map_runtime` (`DEFAULT_SIZE as SIZE`, `REPO_ROOT`, `isolate_profile as _isolate`, `screen_named as _screen_named`, `strip_remote_fonts`, `wait_until as _wait`, `write_guide_svg`), keeping `IMAGES`, `guide_gateway`, `TARGETS`, and `main` 100% compatible.

- [ ] **Step 5: Verify unit tests and Ruff**

Run:
```bash
.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v
.venv/bin/ruff check scripts/feature_map_runtime.py scripts/capture_user_guide.py Tests/UI/test_feature_map_proof.py
```
Expected: 3/3 tests PASS, Ruff 0 findings.

- [ ] **Step 6: Commit Task 1**

```bash
git add scripts/feature_map_runtime.py scripts/capture_user_guide.py Tests/UI/test_feature_map_proof.py
git commit --only -m "feat(qa): extract shared real-TldwCli feature_map_runtime and invariants (TASK-45708)" -- scripts/feature_map_runtime.py scripts/capture_user_guide.py Tests/UI/test_feature_map_proof.py
```

---

### Task 2: Declarative Feature Map registry & CLI (`scripts/feature_map.py`)

**Files:**
- Create: `scripts/feature_map.py`
- Modify: `Tests/UI/test_feature_map_proof.py`

**Interfaces:**
- Consumes: `scripts/feature_map_runtime.py`, `scripts/capture_user_guide.py` (`_search_rag`, `_file_notes`).
- Produces:
  - `scripts/feature_map.py`:
    - `SCHEMA_VERSION = 1`
    - `FeatureJourney` dataclass (`journey_id`, `destination`, `shortcut`, `expected_screen`, `required_selectors`, `required_text`, `description`, `drive`, `before_boot=None`)
    - `JOURNEYS: dict[str, FeatureJourney]` (10 journeys: `home`, `console`, `library`, `personas`, `watchlists`, `settings-tools`, `study`, `plugins`, `library-search-rag`, `library-file-notes`)
    - `CORE_DESTINATION_JOURNEYS: tuple[str, ...]` (the 8 primary destination journeys)
    - `parse_size(raw: str) -> tuple[int, int]`
    - `run_single_journey(journey_id: str, out_dir: Path, size: tuple[int, int]) -> int`
    - `run_journeys_cli(journey_ids: list[str], out_dir: Path, size: tuple[int, int], timeout_s: float) -> dict[str, Any]`
    - `main(argv: list[str] | None = None) -> int`

- [ ] **Step 1: Add failing registry & CLI unit tests to `Tests/UI/test_feature_map_proof.py`**

Append to `Tests/UI/test_feature_map_proof.py`:

```python
def test_feature_map_registry_and_list_cli_json() -> None:
    import io
    import json
    from contextlib import redirect_stdout
    from scripts import feature_map

    expected_core = {
        "home",
        "console",
        "library",
        "personas",
        "watchlists",
        "settings-tools",
        "study",
        "plugins",
    }
    assert expected_core <= set(feature_map.JOURNEYS)
    assert set(feature_map.CORE_DESTINATION_JOURNEYS) == expected_core
    for jid, journey in feature_map.JOURNEYS.items():
        assert journey.journey_id == jid
        assert journey.expected_screen
        assert journey.required_selectors

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = feature_map.main(["--list", "--json"])
    assert rc == 0
    payload = json.loads(buf.getvalue())
    assert payload["schema_version"] == 1
    listed_ids = {item["journey_id"] for item in payload["journeys"]}
    assert expected_core <= listed_ids


def test_parse_size_validation() -> None:
    import pytest
    from scripts.feature_map import parse_size

    assert parse_size("235x52") == (235, 52)
    assert parse_size("120X40") == (120, 40)
    with pytest.raises(ValueError):
        parse_size("bad")
    with pytest.raises(ValueError):
        parse_size("0x52")
```

- [ ] **Step 2: Run test to verify RED**

Run: `.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v`
Expected: FAIL (`ImportError: cannot import name 'feature_map'`)

- [ ] **Step 3: Implement `scripts/feature_map.py`**

Create `scripts/feature_map.py`:

```python
#!/usr/bin/env python3
"""TUI Feature Map registry and real-TldwCli proof runner CLI (TASK-45708).

Usage:
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py --list [--json]
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py run console library --out-dir /tmp/proofs
    PYTHONPATH=. .venv/bin/python scripts/feature_map.py run --all --out-dir /tmp/proofs --json

Each journey executes in its own isolated child process (real_profile_guard,
loopback-only sockets, null keyring, HF_HUB_OFFLINE=1, asyncio.eager_task_factory)
and writes ``<out_dir>/<journey_id>/{frame.svg,frame.txt,proof.json}`` plus
``<out_dir>/summary.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.feature_map_runtime import (
    DEFAULT_SIZE,
    boot_real_app,
    capture_frame,
    evaluate_visual_invariants,
    inspect_screen_state,
    isolate_profile,
    screen_named,
    wait_until,
)

SCHEMA_VERSION = 1
SCRIPT_PATH = Path(__file__).resolve()


@dataclass(frozen=True)
class FeatureJourney:
    """Declarative entry in the TUI Feature Map."""

    journey_id: str
    destination: str
    shortcut: str
    expected_screen: str
    required_selectors: tuple[str, ...]
    required_text: tuple[str, ...]
    description: str
    drive: Callable[[Any, Any], Awaitable[dict[str, Any]]]
    before_boot: Callable[[], Callable[[Any], None] | None] | None = None


async def _drive_home(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+1")
    await wait_until(pilot, lambda: screen_named(app, "HomeScreen"), "HomeScreen")
    await wait_until(
        pilot, lambda: bool(app.screen.query("#home-header-line")), "Home header"
    )
    await pilot.pause(0.3)
    return {"route": "home"}


async def _drive_console(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+2")
    await wait_until(pilot, lambda: screen_named(app, "ChatScreen"), "ChatScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#console-native-composer")),
        "Console composer",
    )
    await pilot.pause(0.3)
    return {"route": "chat"}


async def _drive_library(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+3")
    await wait_until(pilot, lambda: screen_named(app, "LibraryScreen"), "LibraryScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#library-row-browse-notes")),
        "Library navigation rail",
    )
    await pilot.pause(0.3)
    return {"route": "library"}


async def _drive_personas(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+4")
    await wait_until(
        pilot, lambda: screen_named(app, "PersonasScreen"), "PersonasScreen"
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#personas-workbench")),
        "Personas workbench",
    )
    await pilot.pause(0.3)
    return {"route": "personas"}


async def _drive_watchlists(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+5")
    await wait_until(
        pilot,
        lambda: screen_named(app, "WatchlistsCollectionsScreen"),
        "WatchlistsCollectionsScreen",
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#watchlists-collections-shell")),
        "Watchlists shell",
    )
    await pilot.pause(0.4)
    return {"route": "watchlists_collections"}


async def _drive_settings_tools(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("ctrl+9")
    await wait_until(
        pilot, lambda: screen_named(app, "SettingsScreen"), "SettingsScreen"
    )
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#settings-tools-hub")),
        "Settings Tools & MCP hub",
    )
    await pilot.pause(0.4)
    return {"route": "settings", "category": "tools"}


async def _drive_study(app: Any, pilot: Any) -> dict[str, Any]:
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    await app.handle_screen_navigation(NavigateToScreen("study"))
    await wait_until(pilot, lambda: screen_named(app, "StudyScreen"), "StudyScreen")
    await wait_until(
        pilot,
        lambda: bool(app.screen.query("#study-section-bar")),
        "Study section bar",
    )
    await pilot.pause(0.4)
    return {"route": "study"}


async def _drive_plugins(app: Any, pilot: Any) -> dict[str, Any]:
    await pilot.press("f8")
    await wait_until(pilot, lambda: screen_named(app, "PluginsScreen"), "PluginsScreen")
    screen = app.screen
    await wait_until(
        pilot,
        lambda: not getattr(screen, "_loading", False)
        and "loading" not in str(screen.query_one("#plugins-scope").render()).lower(),
        "Plugins Installed view",
    )
    await pilot.pause(0.4)
    return {"route": "plugins"}


async def _drive_library_search_rag(app: Any, pilot: Any) -> dict[str, Any]:
    from scripts.capture_user_guide import _search_rag

    await _search_rag(app, pilot)
    cards = len(list(app.screen.query(".library-rag-result-card")))
    return {"route": "library", "rag_result_cards": cards}


async def _drive_library_file_notes(app: Any, pilot: Any) -> dict[str, Any]:
    from scripts.capture_user_guide import _file_notes
    from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
        LibraryFileNotesWorkspace,
    )

    await _file_notes(app, pilot)
    workspace = app.screen.query_one(LibraryFileNotesWorkspace)
    return {"route": "library", "current_path": workspace.current_path}


JOURNEYS: dict[str, FeatureJourney] = {
    "home": FeatureJourney(
        journey_id="home",
        destination="home",
        shortcut="ctrl+1",
        expected_screen="HomeScreen",
        required_selectors=("#home-header-line", "#home-rail", "#home-canvas"),
        required_text=("Home",),
        description="Home dashboard, triage rail, and canvas.",
        drive=_drive_home,
    ),
    "console": FeatureJourney(
        journey_id="console",
        destination="console",
        shortcut="ctrl+2",
        expected_screen="ChatScreen",
        required_selectors=("#console-native-composer", "#console-native-transcript"),
        required_text=("Console",),
        description="Live Console screen with native composer and transcript.",
        drive=_drive_console,
    ),
    "library": FeatureJourney(
        journey_id="library",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#library-row-browse-notes", "#library-row-browse-search"),
        required_text=("Library",),
        description="Library hub navigation rail and workspace canvas.",
        drive=_drive_library,
    ),
    "personas": FeatureJourney(
        journey_id="personas",
        destination="personas",
        shortcut="ctrl+4",
        expected_screen="PersonasScreen",
        required_selectors=("#personas-shell", "#personas-workbench"),
        required_text=("Roleplay",),
        description="Roleplay / Personas workbench shell.",
        drive=_drive_personas,
    ),
    "watchlists": FeatureJourney(
        journey_id="watchlists",
        destination="watchlists_collections",
        shortcut="ctrl+5",
        expected_screen="WatchlistsCollectionsScreen",
        required_selectors=("#watchlists-collections-shell", "#watchlists-header-bar"),
        required_text=("Watchlists",),
        description="Watchlists monitored sources and briefings destination.",
        drive=_drive_watchlists,
    ),
    "settings-tools": FeatureJourney(
        journey_id="settings-tools",
        destination="settings",
        shortcut="ctrl+9",
        expected_screen="SettingsScreen",
        required_selectors=(
            "#settings-shell",
            "#settings-category-strip",
            "#settings-tools-hub",
        ),
        required_text=("Tools",),
        description="Settings destination deep-linked onto Tools & MCP hub.",
        drive=_drive_settings_tools,
    ),
    "study": FeatureJourney(
        journey_id="study",
        destination="study",
        shortcut="route:study",
        expected_screen="StudyScreen",
        required_selectors=(
            "#study-shell",
            "#study-destination-header",
            "#study-section-bar",
        ),
        required_text=("Study",),
        description="Study flashcards and quizzes destination.",
        drive=_drive_study,
    ),
    "plugins": FeatureJourney(
        journey_id="plugins",
        destination="plugins",
        shortcut="f8",
        expected_screen="PluginsScreen",
        required_selectors=("#plugins-scope",),
        required_text=("Plugins",),
        description="Plugins destination settled on Installed view.",
        drive=_drive_plugins,
    ),
    "library-search-rag": FeatureJourney(
        journey_id="library-search-rag",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#library-rag-panel-title", ".library-rag-result-card"),
        required_text=("Release review",),
        description="End-to-end note creation and Library Search/RAG query.",
        drive=_drive_library_search_rag,
    ),
    "library-file-notes": FeatureJourney(
        journey_id="library-file-notes",
        destination="library",
        shortcut="ctrl+3",
        expected_screen="LibraryScreen",
        required_selectors=("#file-notes-tree",),
        required_text=("welcome.md",),
        description="End-to-end File Notes folder picker and welcome.md open.",
        drive=_drive_library_file_notes,
    ),
}

CORE_DESTINATION_JOURNEYS: tuple[str, ...] = (
    "home",
    "console",
    "library",
    "personas",
    "watchlists",
    "settings-tools",
    "study",
    "plugins",
)


def parse_size(raw: str) -> tuple[int, int]:
    """Parse ``WxH`` viewport string into ``(width, height)``."""
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Expected WxH size (e.g. 235x52), got {raw!r}")
    width, height = int(parts[0]), int(parts[1])
    if width < 20 or height < 10:
        raise ValueError(f"Viewport too small: {width}x{height} (min 20x10)")
    return width, height


def run_single_journey(
    journey_id: str,
    out_dir: Path,
    size: tuple[int, int] = DEFAULT_SIZE,
) -> int:
    """Execute one isolated journey inside a child process and emit proof artifacts."""
    journey = JOURNEYS[journey_id]
    journey_dir = out_dir / journey_id
    journey_dir.mkdir(parents=True, exist_ok=True)
    svg_path = journey_dir / "frame.svg"
    txt_path = journey_dir / "frame.txt"
    proof_path = journey_dir / "proof.json"

    profile = Path(tempfile.mkdtemp(prefix=f"tldw-fmap-{journey_id}-")).resolve()
    isolate_profile(profile)
    started = time.monotonic()

    svg = ""
    plain_text = ""
    state: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    failures: list[str] = []

    async def _execute() -> None:
        nonlocal svg, plain_text, state, metrics
        async with boot_real_app(size=size, before_boot=journey.before_boot) as (
            app,
            pilot,
        ):
            try:
                metrics = await journey.drive(app, pilot)
            finally:
                # Always capture whatever rendered so failures carry visual proof.
                try:
                    svg, plain_text = capture_frame(app, title=f"FeatureMap: {journey_id}")
                    state = inspect_screen_state(app, journey.required_selectors)
                except (RuntimeError, LookupError, ValueError, OSError, AssertionError) as cap_exc:
                    failures.append(f"frame capture failed: {cap_exc!r}")

    try:
        asyncio.run(_execute())
    except BaseException as exc:
        failures.append(f"journey error: {type(exc).__name__}: {exc}")
        traceback.print_exc()

    if state or plain_text:
        failures.extend(
            evaluate_visual_invariants(
                plain_text,
                state,
                expected_screen=journey.expected_screen,
                required_selectors=journey.required_selectors,
                required_text=journey.required_text,
            )
        )

    shutil.rmtree(profile, ignore_errors=True)
    from Tests import real_profile_guard

    violations = list(real_profile_guard.take_violations())
    if violations:
        failures.append(f"real_profile_guard recorded {len(violations)} violation(s)")

    svg_path.write_text(svg, encoding="utf-8")
    txt_path.write_text(plain_text, encoding="utf-8")

    passed = not failures and not violations
    proof = {
        "schema_version": SCHEMA_VERSION,
        "journey_id": journey_id,
        "destination": journey.destination,
        "passed": passed,
        "duration_s": round(time.monotonic() - started, 3),
        "failures": failures,
        "real_profile_violations": violations,
        "artifacts": {
            "svg": f"{journey_id}/frame.svg",
            "text": f"{journey_id}/frame.txt",
        },
        "state": state,
        "metrics": metrics,
    }
    proof_path.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    return 0 if passed else 1


def run_journeys_cli(
    journey_ids: list[str],
    out_dir: Path,
    size: tuple[int, int] = DEFAULT_SIZE,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run one or more journeys sequentially in isolated child subprocesses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    child_env = dict(os.environ)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )

    results: list[dict[str, Any]] = []
    size_arg = f"{size[0]}x{size[1]}"
    for jid in journey_ids:
        started = time.monotonic()
        cmd = [
            sys.executable,
            str(SCRIPT_PATH),
            "--_run-one",
            jid,
            "--out-dir",
            str(out_dir),
            "--size",
            size_arg,
        ]
        proof_path = out_dir / jid / "proof.json"
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proof_path.is_file():
                entry = json.loads(proof_path.read_text(encoding="utf-8"))
                if proc.returncode != 0 and entry.get("passed"):
                    entry["passed"] = False
                    entry.setdefault("failures", []).append(
                        f"child exited {proc.returncode}"
                    )
            else:
                entry = {
                    "schema_version": SCHEMA_VERSION,
                    "journey_id": jid,
                    "destination": JOURNEYS[jid].destination,
                    "passed": False,
                    "duration_s": round(time.monotonic() - started, 3),
                    "failures": [
                        f"child exited {proc.returncode} without writing proof.json: "
                        f"{(proc.stderr or proc.stdout).strip()[-400:]}"
                    ],
                    "real_profile_violations": [],
                    "artifacts": {},
                    "state": {},
                    "metrics": {},
                }
        except subprocess.TimeoutExpired:
            entry = {
                "schema_version": SCHEMA_VERSION,
                "journey_id": jid,
                "destination": JOURNEYS[jid].destination,
                "passed": False,
                "duration_s": round(time.monotonic() - started, 3),
                "failures": [f"timed out after {timeout_s}s"],
                "real_profile_violations": [],
                "artifacts": {},
                "state": {},
                "metrics": {},
            }
        results.append(entry)

    failed_count = sum(1 for r in results if not r.get("passed"))
    summary = {
        "schema_version": SCHEMA_VERSION,
        "out_dir": str(out_dir),
        "viewport": {"width": size[0], "height": size[1]},
        "total": len(results),
        "passed": len(results) - failed_count,
        "failed": failed_count,
        "all_passed": failed_count == 0,
        "journeys": results,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Feature Map catalog and real-TldwCli proof runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list registered Feature Map journeys")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--_run-one", dest="run_one", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--out-dir", type=Path, default=None, help="artifact output directory")
    parser.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}", help="viewport WxH")
    parser.add_argument("--timeout", type=float, default=90.0, help="per-journey timeout seconds")
    parser.add_argument("--all", dest="run_all", action="store_true", help="run all registered journeys")
    parser.add_argument("--core", dest="run_core", action="store_true", help="run the 8 core destination journeys")
    parser.add_argument("command_and_journeys", nargs="*", help="use `run <journey...>`")
    args = parser.parse_args(argv)

    if args.list:
        catalog = {
            "schema_version": SCHEMA_VERSION,
            "journeys": [
                {
                    "journey_id": j.journey_id,
                    "destination": j.destination,
                    "shortcut": j.shortcut,
                    "expected_screen": j.expected_screen,
                    "required_selectors": list(j.required_selectors),
                    "description": j.description,
                }
                for j in JOURNEYS.values()
            ],
        }
        if args.json:
            print(json.dumps(catalog, indent=2))
        else:
            for j in JOURNEYS.values():
                print(
                    f"{j.journey_id:<20}  {j.shortcut:<12}  {j.expected_screen:<28}  {j.description}"
                )
        return 0

    try:
        size = parse_size(args.size)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.run_one is not None:
        if args.run_one not in JOURNEYS:
            print(f"ERROR: unknown journey {args.run_one!r}", file=sys.stderr)
            return 2
        out_dir = (args.out_dir or Path(tempfile.mkdtemp(prefix="tldw-fmap-out-"))).resolve()
        status = run_single_journey(args.run_one, out_dir, size=size)
        sys.stdout.flush()
        sys.stderr.flush()
        # Real TldwCli worker threads can stall interpreter shutdown (TASK-36521).
        os._exit(status)

    tokens = list(args.command_and_journeys)
    if tokens and tokens[0] == "run":
        tokens = tokens[1:]

    if args.run_all:
        selected = list(JOURNEYS.keys())
    elif args.run_core:
        selected = list(CORE_DESTINATION_JOURNEYS)
    else:
        selected = tokens

    if not selected:
        parser.print_help(sys.stderr)
        return 2

    unknown = [j for j in selected if j not in JOURNEYS]
    if unknown:
        print(
            f"ERROR: unknown journey(s): {', '.join(unknown)}. Use --list to see valid ids.",
            file=sys.stderr,
        )
        return 2

    out_dir = (args.out_dir or Path(tempfile.mkdtemp(prefix="tldw-feature-map-"))).resolve()
    summary = run_journeys_cli(selected, out_dir=out_dir, size=size, timeout_s=args.timeout)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Feature Map proof: {summary['passed']}/{summary['total']} passed -> {out_dir}"
        )
        for item in summary["journeys"]:
            mark = "PASS" if item["passed"] else "FAIL"
            print(
                f"  [{mark}] {item['journey_id']:<20} ({item['duration_s']:.2f}s) "
                f"screen={item.get('state', {}).get('screen_class', '?')}"
            )
            for fail in item.get("failures", []):
                print(f"         - {fail}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run unit tests, `--list`, and Ruff**

Run:
```bash
.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v
.venv/bin/python scripts/feature_map.py --list
.venv/bin/ruff check scripts/feature_map.py Tests/UI/test_feature_map_proof.py
```
Expected: 5/5 unit tests PASS, catalog prints cleanly, Ruff 0 findings.

- [ ] **Step 5: Commit Task 2**

```bash
git add scripts/feature_map.py Tests/UI/test_feature_map_proof.py
git commit --only -m "feat(qa): add TUI Feature Map registry and isolated proof CLI (TASK-45708)" -- scripts/feature_map.py Tests/UI/test_feature_map_proof.py
```

---

### Task 3: Parametrized real-`TldwCli` headless layout regression tests, live verification & `TASK-45708` closeout

**Files:**
- Modify: `Tests/UI/test_feature_map_proof.py`
- Modify: `scripts/feature_map.py` (only if live real-`TldwCli` verification reveals any subtle landmark/timing adjustment on one of the 8 destinations)
- Modify: `backlog/tasks/task-45708 - Expand-user-guide-capture-into-a-TUI-Feature-Map-proof-CLI.md`

**Interfaces:**
- Consumes: `scripts/feature_map.py` (`CORE_DESTINATION_JOURNEYS`, `run_journeys_cli`).
- Produces: Parametrized `@pytest.mark.ui` headless layout regression tests covering all 8 core shell destinations + closed-out `TASK-45708`.

- [ ] **Step 1: Add parametrized real-`TldwCli` headless regression tests to `Tests/UI/test_feature_map_proof.py`**

Append to `Tests/UI/test_feature_map_proof.py`:

```python
import pytest
from scripts.feature_map import CORE_DESTINATION_JOURNEYS, run_journeys_cli


@pytest.mark.ui
@pytest.mark.parametrize("journey_id", CORE_DESTINATION_JOURNEYS)
def test_feature_map_core_destination_proof(journey_id: str, tmp_path: Path) -> None:
    summary = run_journeys_cli([journey_id], out_dir=tmp_path, timeout_s=90.0)
    assert summary["total"] == 1
    result = summary["journeys"][0]
    assert result["passed"] is True, f"{journey_id} failed: {result['failures']}"
    assert result["failures"] == []
    assert result["real_profile_violations"] == []

    svg_path = tmp_path / journey_id / "frame.svg"
    txt_path = tmp_path / journey_id / "frame.txt"
    proof_path = tmp_path / journey_id / "proof.json"
    assert svg_path.is_file() and txt_path.is_file() and proof_path.is_file()

    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "cdnjs.cloudflare.com" not in svg_text
    assert txt_path.read_text(encoding="utf-8").strip() != ""
```

- [ ] **Step 2: Run ALL 8 real-`TldwCli` core destination proofs + `capture_user_guide` compat test + `check_ui_pr_gate_census.py`**

Run:
```bash
.venv/bin/pytest --noconftest Tests/UI/test_feature_map_proof.py -v
.venv/bin/python scripts/check_ui_pr_gate_census.py
.venv/bin/ruff check scripts/feature_map_runtime.py scripts/feature_map.py scripts/capture_user_guide.py Tests/UI/test_feature_map_proof.py
```
If any destination reports a missing selector or text token in its real-`TldwCli` `proof.json`, inspect the emitted `frame.txt` and `proof.json` to calibrate the exact rendered landmark/text in `scripts/feature_map.py` (never weakening the assertion!) and re-run until 8/8 real destinations + all unit tests PASS.

- [ ] **Step 3: Close out `TASK-45708` (`status: Done`, checked ACs `#1`–`#4`, Implementation Plan & Implementation Notes)**

Update `backlog/tasks/task-45708 - Expand-user-guide-capture-into-a-TUI-Feature-Map-proof-CLI.md` and run `.venv/bin/python scripts/check_backlog_task_files.py`.

- [ ] **Step 4: Commit Task 3**

```bash
git add Tests/UI/test_feature_map_proof.py scripts/feature_map.py backlog/tasks/task-45708*.md
git commit --only -m "test(ui): add real-TldwCli Feature Map layout regression suite and close TASK-45708" -- Tests/UI/test_feature_map_proof.py scripts/feature_map.py backlog/tasks/task-45708*.md
```
