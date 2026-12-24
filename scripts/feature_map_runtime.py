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
    viewport = state.get("viewport")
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
        elif viewport and not (
            -region["width"] < region["x"] < viewport["width"]
            and -region["height"] < region["y"] < viewport["height"]
        ):
            failures.append(f"required landmark is off screen: {selector} ({region})")

    lower_text = plain_text.lower()
    for token in required_text:
        if token.lower() not in lower_text:
            failures.append(f"required text not found in plain_text frame: {token!r}")

    return failures
