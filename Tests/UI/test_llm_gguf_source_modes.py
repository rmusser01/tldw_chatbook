from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from textual.widgets import Button, Collapsible, Input, Select, Static
from textual.widgets._select import SelectCurrent, SelectOverlay

from Tests.app_module_patches import set_app_global
from Tests.Model_Artifacts.gguf_test_helpers import (
    BOOL,
    STRING,
    UINT32,
    MetadataFixture,
    make_gguf,
)
from Tests.private_profile import private_profile_test
from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.app import TldwCli
from tldw_chatbook.config import get_cli_setting as _real_get_cli_setting
from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
    GGUFSourceMode,
    GGUFSourceSelection,
    ManagedGGUFChoice,
    managed_gguf_choices,
)
from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
    ServerLaunchClaim,
    current_server_claim,
    release_server_claim,
    reserve_server_launch,
)
from tldw_chatbook.Model_Artifacts import (
    ArtifactOperationLease,
    ArtifactRef,
    LeaseMode,
    ModelArtifactService,
)
from tldw_chatbook.UI import LLM_Management_Window as window_module
from tldw_chatbook.UI.LLM_Management_Window import LLMManagementWindow
from tldw_chatbook.UI.Screens import llm_screen as llm_screen_module
from tldw_chatbook.UI.Screens.llm_screen import LLMScreen

REF_A = ArtifactRef("managed-a", "a" * 40, "q4_k_m")
REF_B = ArtifactRef("managed-b", "b" * 40, "q8_0")
PRIVATE_MANAGED_PATH = "/private/chatbook-model-store/managed-a/model.gguf"
EXTERNAL_AUTHORITY = "Outside Chatbook · integrity unknown"
EXTERNAL_CONTRACT = (
    "This file is used in place and is not imported, copied, deleted, or "
    "selected globally."
)


class _InventoryService:
    def __init__(self, result: tuple[object, ...] = ()) -> None:
        self.result = result
        self.thread_ids: list[int] = []
        self.error: BaseException | None = None

    def list_installed(self) -> tuple[object, ...]:
        self.thread_ids.append(threading.get_ident())
        if self.error is not None:
            raise self.error
        return self.result


class _BlockingInventoryService(_InventoryService):
    def __init__(self, result: tuple[object, ...] = ()) -> None:
        super().__init__(result)
        self.started = threading.Event()
        self.release = threading.Event()

    def list_installed(self) -> tuple[object, ...]:
        self.thread_ids.append(threading.get_ident())
        self.started.set()
        self.release.wait(timeout=3)
        return self.result


@pytest.fixture(autouse=True)
def _deterministic_models_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    async def probe_down(host: str = "127.0.0.1", port: int = 11434) -> bool:
        return False

    def no_splash(section: str, key: str | None = None, default: Any = None) -> Any:
        if section == "splash_screen" and key == "enabled":
            return False
        return _real_get_cli_setting(section, key, default)

    monkeypatch.setattr(llm_screen_module, "_probe_local_server", probe_down)
    set_app_global(monkeypatch, "get_cli_setting", no_splash)


def _rendered_text(root: Any) -> str:
    rendered: list[str] = []
    for widget in root.query("*"):
        try:
            rendered.append(str(widget.render()))
        except Exception:
            continue
    return "\n".join(rendered)


async def _mount_models(
    monkeypatch: pytest.MonkeyPatch,
    *,
    size: tuple[int, int] = (120, 40),
    choices: tuple[ManagedGGUFChoice, ...] = (),
    service: _InventoryService | None = None,
    mount_llamafile: bool = True,
):
    # Real app mounts use the bootstrap profile or a private-profile child.
    inventory_service = service or _InventoryService()
    monkeypatch.setattr(window_module, "managed_service", lambda: inventory_service)
    monkeypatch.setattr(
        window_module,
        "managed_gguf_choices",
        lambda _installed: choices,
    )
    app = _build_test_app()
    assert app.CSS_PATH == TldwCli.CSS_PATH
    context = app.run_test(size=size)
    pilot = await context.__aenter__()
    try:
        screen = LLMScreen(app)
        await app.push_screen(screen)
        for _ in range(4):
            await pilot.pause()
        window = screen.query_one(LLMManagementWindow)
        await _settle_pilot_until(
            pilot,
            lambda: (
                window.active_view == "llama-cpp"
                and len(window.query("#llm-view-remote")) == 1
            ),
            message="deferred model views did not finish mounting",
        )
        # Most of this module compares both GGUF providers. Under the lazy-once
        # lifecycle, visit llamafile once so those comparison tests retain their
        # original two-pane fixture while the dedicated deferral tests cover the
        # true first-arrival shape.
        if mount_llamafile:
            window.active_view = "llamafile"
            await _settle_pilot_until(
                pilot,
                lambda: len(window.query("#llamafile-gguf-source-mode")) == 1,
                message="llamafile pane did not populate on first selection",
            )
            window.active_view = "llama-cpp"
            await pilot.pause()
    except BaseException:
        await _close_context(context)
        raise
    return app, pilot, context, screen, window, inventory_service


async def _close_context(context: Any) -> None:
    await context.__aexit__(None, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("mount setup failed"),
        asyncio.CancelledError("mount setup cancelled"),
    ],
    ids=("error", "cancelled"),
)
@private_profile_test
async def test_mount_setup_exception_closes_its_app(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    failure: BaseException,
) -> None:
    app = _build_test_app()
    context = app.run_test(size=(120, 40))
    monkeypatch.setattr(app, "run_test", lambda **_kwargs: context)
    monkeypatch.setattr(f"{__name__}._build_test_app", lambda: app)

    async def fail_after_mount(pilot: Any, predicate: Any, *, message: str) -> None:
        assert pilot.app is app
        assert app.screen.query_one(LLMManagementWindow).is_mounted
        raise failure

    monkeypatch.setattr(f"{__name__}._settle_pilot_until", fail_after_mount)
    try:
        with pytest.raises(type(failure)) as raised:
            await _mount_models(monkeypatch)
        assert raised.value is failure
        assert app._task.done()
        assert not app.is_running
    finally:
        # The failing baseline must release its real app before pytest teardown.
        await _close_context(context)


def _select_values(select: Select) -> tuple[object, ...]:
    return tuple(value for _label, value in select._options if value is not Select.NULL)


def _assert_painted_inside(app: Any, widget: Any, view: Any) -> None:
    """Assert real compositor visibility inside both parent and view bounds."""

    assert widget in app.screen._compositor.visible_widgets
    assert widget.is_on_screen
    assert widget.region.width > 0 and widget.region.height > 0
    assert widget.parent is not None
    for bounds in (widget.parent.content_region, view.content_region):
        assert widget.region.x >= bounds.x
        assert widget.region.right <= bounds.right
        assert widget.region.y >= bounds.y
        assert widget.region.bottom <= bounds.bottom


def _assert_overlay_painted_on_screen(app: Any, overlay: SelectOverlay) -> None:
    """Assert an expanded Select overlay is compositor-painted inside the screen."""

    assert overlay in app.screen._compositor.visible_widgets
    assert overlay.is_on_screen
    assert overlay.region.width > 0 and overlay.region.height > 0
    bounds = app.screen.content_region
    assert overlay.region.x >= bounds.x
    assert overlay.region.right <= bounds.right
    assert overlay.region.y >= bounds.y
    assert overlay.region.bottom <= bounds.bottom
    strips = app.screen._compositor.render_strips()
    painted_rows = set()
    for y in range(overlay.region.y, overlay.region.bottom):
        for x in range(overlay.region.x, overlay.region.right):
            try:
                owner, _region = app.screen.get_widget_at(x, y)
            except Exception:
                continue
            if owner is not overlay and overlay not in owner.ancestors:
                continue
            if any(
                segment.text and segment.text[0].isalnum()
                for segment in strips[y].crop(x, x + 1)
            ):
                painted_rows.add(y)
    assert len(painted_rows) >= overlay.option_count


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    channels = tuple(
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        for value in (channel / 255 for channel in rgb)
    )
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(
    foreground: tuple[int, int, int], background: tuple[int, int, int]
) -> float:
    lighter, darker = sorted(
        (_relative_luminance(foreground), _relative_luminance(background)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


def _painted_text_contrast(
    app: Any,
    widget: Any,
) -> tuple[float, frozenset[tuple[tuple[int, int, int], tuple[int, int, int]]]]:
    """Measure final compositor colors for alphanumeric glyphs owned by a control."""

    strips = app.screen._compositor.render_strips()
    painted: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    for y in range(widget.region.y, widget.region.bottom):
        for x in range(widget.region.x, widget.region.right):
            try:
                owner, _region = app.screen.get_widget_at(x, y)
            except Exception:
                continue
            if owner is not widget and widget not in owner.ancestors:
                continue
            cell = strips[y].crop(x, x + 1)
            for segment in cell:
                if not segment.text or not segment.text[0].isalnum():
                    continue
                style = segment.style
                if style is None or style.color is None or style.bgcolor is None:
                    continue
                foreground = tuple(style.color.get_truecolor())
                background = tuple(style.bgcolor.get_truecolor())
                painted.append((foreground, background))
    assert painted, f"no compositor-painted text colors for {widget.id}"
    return min(_contrast_ratio(*colors) for colors in painted), frozenset(painted)


async def _press_until_focus(
    pilot: Any,
    target: Any,
    *,
    key: str = "tab",
    limit: int = 80,
) -> tuple[str | None, ...]:
    """Traverse real keyboard focus until target, returning every visited id."""

    visited: list[str | None] = []
    for _ in range(limit):
        await pilot.press(key)
        await pilot.pause()
        focused = pilot.app.focused
        visited.append(focused.id if focused is not None else None)
        if target.has_focus:
            return tuple(visited)
    raise AssertionError(f"{key} did not reach {target.id}; visited={visited}")


# Textual's Windows timer sleep (textual/_win_sleep.py) parks a default-executor
# thread for each sleeping timer and needs a free one to cancel it. The 4-vCPU
# windows-latest runner's pool has 8 threads, all seen parked in `wait_inner`,
# so a screen recompose's timer teardown queues for seconds (TASK-38206: over
# 10 s in CI; 12.8-23.6 s under a local 8-thread proxy, ~1 s with 64 threads).
# So Windows settles share one deadline per test instead of 10 s each: the
# Windows UI jobs kill a node at --timeout=180, and per-wait budgets could sum
# past that and turn a failed settle's assertion into a timeout kill.
_SETTLE_SECONDS = 10.0
_WINDOWS_TEST_SETTLE_SECONDS = 120.0
_WINDOWS = sys.platform == "win32"
_settle_clock = time.monotonic  # injectable: tests drive the deadline with a fake
_windows_settle_deadline = 0.0


@pytest.fixture(autouse=True)
def _windows_settle_deadline_per_test() -> None:
    global _windows_settle_deadline
    _windows_settle_deadline = _settle_clock() + _WINDOWS_TEST_SETTLE_SECONDS


async def _settle_pilot_until(
    pilot: Any,
    predicate: Any,
    *,
    message: str,
) -> None:
    """Pump bounded Pilot cycles until deferred Textual work reaches a condition."""

    seconds = (
        max(0.0, _windows_settle_deadline - _settle_clock())
        if _WINDOWS
        else _SETTLE_SECONDS
    )
    try:
        async with asyncio.timeout(seconds):
            while True:
                await pilot.pause()
                if predicate():
                    return
    except TimeoutError:
        raise AssertionError(message) from None


@pytest.mark.asyncio
async def test_pilot_settle_waits_for_deferred_refresh_cycles() -> None:
    class DelayedPilot:
        cycles = 0

        async def pause(self) -> None:
            self.cycles += 1

    pilot = DelayedPilot()
    await _settle_pilot_until(
        pilot,
        lambda: pilot.cycles == 21,
        message="deferred Textual work did not settle",
    )
    assert pilot.cycles == 21


@pytest.mark.asyncio
async def test_pilot_settle_reports_a_clear_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class YieldingPilot:
        async def pause(self) -> None:
            await asyncio.sleep(0)

    real_timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda _seconds: real_timeout(0.001))
    with pytest.raises(AssertionError, match="condition did not settle"):
        await _settle_pilot_until(
            YieldingPilot(),
            lambda: False,
            message="condition did not settle",
        )


@pytest.mark.asyncio
async def test_windows_settles_share_one_deadline_per_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK-38206 review: Windows waits draw on one per-test budget.

    A 60 s budget per wait let several waits in one test sum past the Windows
    jobs' 180 s per-node timeout, turning a failed settle's assertion into a
    pytest-timeout kill. Elsewhere each wait keeps its own 10 s.
    """

    class YieldingPilot:
        async def pause(self) -> None:
            await asyncio.sleep(0)

    budgets: list[float] = []
    real_timeout = asyncio.timeout

    def recording_timeout(seconds: float) -> Any:
        budgets.append(seconds)
        return real_timeout(seconds)

    # A fake clock: Windows' monotonic resolution can be coarser than a short
    # real sleep, which made a strict real-time comparison flaky.
    now = [1000.0]
    monkeypatch.setattr(asyncio, "timeout", recording_timeout)
    monkeypatch.setitem(globals(), "_settle_clock", lambda: now[0])
    monkeypatch.setitem(globals(), "_WINDOWS", True)
    monkeypatch.setitem(
        globals(), "_windows_settle_deadline", now[0] + _WINDOWS_TEST_SETTLE_SECONDS
    )
    for elapsed in (0.0, 30.0):
        now[0] += elapsed
        await _settle_pilot_until(YieldingPilot(), lambda: True, message="settled")
    assert budgets == [_WINDOWS_TEST_SETTLE_SECONDS, _WINDOWS_TEST_SETTLE_SECONDS - 30]
    assert _WINDOWS_TEST_SETTLE_SECONDS <= 180 - 60
    now[0] += _WINDOWS_TEST_SETTLE_SECONDS
    with pytest.raises(AssertionError, match="budget spent"):
        await _settle_pilot_until(
            YieldingPilot(), lambda: False, message="budget spent"
        )
    monkeypatch.setitem(globals(), "_WINDOWS", False)
    await _settle_pilot_until(YieldingPilot(), lambda: True, message="settled")
    assert budgets[-1] == _SETTLE_SECONDS


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_source_matrix_and_legacy_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        llama_mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        llamafile_mode = window.query_one("#llamafile-gguf-source-mode", Select)

        assert _select_values(llama_mode) == ("managed", "external")
        assert _select_values(llamafile_mode) == (
            "embedded",
            "managed",
            "external",
        )
        assert llama_mode.value == "external"
        assert llamafile_mode.value == "embedded"
        assert window.gguf_source_snapshot("llamacpp") == GGUFSourceSelection(
            GGUFSourceMode.EXTERNAL
        )
        assert window.gguf_source_snapshot("llamafile") == GGUFSourceSelection(
            GGUFSourceMode.EMBEDDED
        )

        legacy = "/outside/legacy.gguf"
        window.query_one("#llamafile-model-path", Input).value = legacy
        await pilot.pause()
        snapshot = window.gguf_source_snapshot("llamafile")
        assert snapshot.mode is GGUFSourceMode.EXTERNAL
        assert snapshot.external_path == Path(legacy)
        assert window.query_one("#llamafile-model-path", Input).value == legacy
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_external_mode_requires_a_path_before_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        model_path = window.query_one("#llamacpp-model-path", Input)
        start = window.query_one("#llamacpp-start-server-button", Button)
        status = window.query_one("#llamacpp-gguf-source-status", Static)

        assert window.gguf_source_snapshot("llamacpp").mode is GGUFSourceMode.EXTERNAL
        assert start.disabled
        assert str(status.render()) == "Choose an external GGUF file to enable Start."

        model_path.value = "/outside/model.gguf"
        await pilot.pause()
        assert not start.disabled
        assert window.gguf_source_snapshot("llamacpp") == GGUFSourceSelection(
            GGUFSourceMode.EXTERNAL,
            external_path=Path("/outside/model.gguf"),
        )

        model_path.value = ""
        await pilot.pause()
        assert start.disabled
        assert str(status.render()) == "Choose an external GGUF file to enable Start."
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_switching_modes_preserves_inactive_exact_selections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    choices = (
        ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4.0 GiB · Managed"),
        ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8.0 GiB · Managed"),
    )
    _app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
    )
    try:
        path = window.query_one("#llamacpp-model-path", Input)
        path.value = "/outside/preserved.gguf"
        managed = window.query_one("#llamacpp-gguf-managed-select", Select)
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)

        mode.value = "managed"
        managed.value = REF_B
        await pilot.pause()
        mode.value = "external"
        await pilot.pause()
        mode.value = "managed"
        await pilot.pause()

        snapshot = window.gguf_source_snapshot("llamacpp")
        assert snapshot.managed_ref == REF_B
        assert snapshot.external_path == Path("/outside/preserved.gguf")
        assert managed.value == REF_B
    finally:
        await _close_context(context)


def _details_file(path: Path, context: int, *, vision: bool = False) -> Path:
    path.write_bytes(
        make_gguf(
            architecture="llama",
            name="/ignored/private/metadata.gguf",
            extra_metadata=(
                MetadataFixture("llama.context_length", UINT32, context),
                MetadataFixture("general.size_label", STRING, "7B"),
                MetadataFixture("clip.has_vision_encoder", BOOL, vision),
            ),
        )
    )
    return path


async def _wait_for_details(predicate, *, status=None):
    try:
        async with asyncio.timeout(10):
            while not predicate():  # noqa: ASYNC110 - observe mounted model details
                await asyncio.sleep(0.05)
    except TimeoutError:
        if status is not None:
            pytest.fail(
                f"Model details did not settle. Last status: {status.renderable}"
            )
        raise


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_model_details_follow_exact_sources_and_clear_on_same_path_replacement(
    tmp_path, monkeypatch
):
    external = _details_file(tmp_path / "private-external.gguf", 1024, vision=True)
    service = ModelArtifactService(tmp_path / "store")
    first = service.import_local_gguf(_details_file(tmp_path / "first.gguf", 2048))
    second = service.import_local_gguf(_details_file(tmp_path / "second.gguf", 4096))
    service.activate(first.reference)
    service.activate(second.reference)
    _app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        size=(100, 36),
        choices=managed_gguf_choices(service.list_installed()),
        service=service,
        mount_llamafile=False,
    )
    try:
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        managed = window.query_one("#llamacpp-gguf-managed-select", Select)
        path = window.query_one("#llamacpp-model-path", Input)
        panel = window.query_one("#llamacpp-model-details", Collapsible)
        read = panel.query_one(Button)
        status = panel.query_one("#llamacpp-model-details-status", Static)
        assert read.disabled and panel.collapsed
        path.value = str(external)
        panel.collapsed = False
        await _wait_for_details(lambda: not read.disabled)
        read.scroll_visible(animate=False)
        read.focus()
        await _wait_for_details(lambda: read.has_focus)
        await pilot.press("enter")
        await _wait_for_details(
            lambda: "Training context  1,024 tokens" in str(status.renderable),
            status=status,
        )
        assert "Vision encoder hint  Declared" in str(status.renderable)
        assert "projector setup" in str(status.renderable)
        assert "private" not in str(status.renderable)

        replacement = _details_file(tmp_path / "replacement.gguf", 3072)
        replacement.replace(external)
        await _wait_for_details(
            lambda: "changed or is unavailable" in str(status.renderable)
        )
        assert "1,024" not in str(status.renderable)
        read.press()
        await _wait_for_details(
            lambda: "Training context  3,072 tokens" in str(status.renderable)
        )

        mode.value = "managed"
        await _wait_for_details(
            lambda: (
                not managed.disabled
                and not read.disabled
                and "3,072" not in str(status.renderable)
            )
        )
        assert "3,072" not in str(status.renderable)
        managed.value = first.reference
        read.press()
        await _wait_for_details(
            lambda: "Training context  2,048 tokens" in str(status.renderable)
        )
        managed.value = second.reference
        await _wait_for_details(lambda: "2,048" not in str(status.renderable))
        read.press()
        await _wait_for_details(
            lambda: "Training context  4,096 tokens" in str(status.renderable)
        )
        await asyncio.to_thread(service.delete, second.reference)
        await _wait_for_details(
            lambda: "changed or is unavailable" in str(status.renderable)
        )
        assert "4,096" not in str(status.renderable)
        panel.collapsed = True
        await _wait_for_details(lambda: "changed" not in str(status.renderable))
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_model_details_discard_a_late_read_after_source_changes(
    tmp_path, monkeypatch
):
    from tldw_chatbook.UI.LLM_Management import llamacpp_model_details as details_module

    previous = _details_file(tmp_path / "old.gguf", 8192)
    current = _details_file(tmp_path / "new.gguf", 1024)
    started = threading.Event()
    release = threading.Event()
    reader = details_module.inspect_selected_gguf

    def read_held(selection, service):
        result = reader(selection, service)
        if selection.external_path == previous:
            started.set()
            assert release.wait(timeout=10)
        return result

    monkeypatch.setattr(details_module, "inspect_selected_gguf", read_held)
    _app, _pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch, mount_llamafile=False
    )
    try:
        path = window.query_one("#llamacpp-model-path", Input)
        panel = window.query_one("#llamacpp-model-details", Collapsible)
        read = panel.query_one(Button)
        status = panel.query_one("#llamacpp-model-details-status", Static)
        path.value = str(previous)
        panel.collapsed = False
        await _wait_for_details(lambda: not read.disabled)
        read.press()
        assert await asyncio.to_thread(started.wait, 5)
        path.value = str(current)
        await _wait_for_details(lambda: "Reading" not in str(status.renderable))
        release.set()
        await _wait_for_details(lambda: not panel._busy)
        assert "8,192" not in str(status.renderable)
        read.press()
        await _wait_for_details(
            lambda: "Training context  1,024 tokens" in str(status.renderable),
            status=status,
        )
        path.value = ""
        await _wait_for_details(
            lambda: read.disabled and "1,024" not in str(status.renderable)
        )
    finally:
        release.set()
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_model_details_can_retry_after_a_managed_lease_timeout(
    tmp_path, monkeypatch
):
    source = _details_file(tmp_path / "managed.gguf", 4096)
    service = ModelArtifactService(tmp_path / "store", lease_timeout_seconds=0.01)
    descriptor = service.import_local_gguf(source)
    reference = descriptor.reference
    service.activate(reference)
    _app, _pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=managed_gguf_choices(service.list_installed()),
        service=service,
        mount_llamafile=False,
    )
    try:
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        panel = window.query_one("#llamacpp-model-details", Collapsible)
        read = panel.query_one(Button)
        status = panel.query_one("#llamacpp-model-details-status", Static)
        mode.value = "managed"
        panel.collapsed = False
        await _wait_for_details(lambda: not read.disabled)
        with ArtifactOperationLease(
            service.locks_path, reference.lease_key(), LeaseMode.EXCLUSIVE
        ):
            read.press()
            await _wait_for_details(
                lambda: "managed model store is busy" in str(status.renderable),
                status=status,
            )
        read.press()
        await _wait_for_details(
            lambda: "Training context  4,096 tokens" in str(status.renderable),
            status=status,
        )
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.skipif(
    os.environ.get("CHATBOOK_TEST_GGUF_DETAILS_LIVE") != "1",
    reason="opt in with CHATBOOK_TEST_GGUF_DETAILS_LIVE=1",
)
async def test_real_gguf_model_details_in_lab(tmp_path, monkeypatch):
    from tldw_chatbook.Constants import TAB_LLM
    from tldw_chatbook.UI.LLM_Management.llamacpp_model_details import (
        LlamaCppModelDetails,
    )
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

    model_path = os.environ.get("CHATBOOK_TEST_LLAMA_MODEL")
    expected = os.environ.get("CHATBOOK_TEST_LLAMA_MODEL_SHA256")
    assert model_path and expected, "Set the local GGUF path and SHA-256"
    source = await asyncio.to_thread(Path(model_path).resolve, strict=True)

    def digest():
        with source.open("rb") as opened:
            return hashlib.file_digest(opened, "sha256").hexdigest()

    assert await asyncio.to_thread(digest) == expected

    service = ModelArtifactService(tmp_path / "models")
    imported = await asyncio.to_thread(service.import_local_gguf, source)
    await asyncio.to_thread(service.activate, imported.reference)
    monkeypatch.setattr(window_module, "managed_service", lambda: service)
    app = _build_test_app()
    async with app.run_test(size=(110, 40)):
        await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
        await _wait_for_details(
            lambda: (
                app.screen.query("#llamacpp-model-details-status")
                and app.screen.query("#llamacpp-gguf-source-mode")
            )
        )
        window = app.screen.query_one(LLMManagementWindow)
        panel = window.query_one(LlamaCppModelDetails)
        read = panel.query_one(Button)
        status = panel.query_one("#llamacpp-model-details-status", Static)
        path = window.query_one("#llamacpp-model-path", Input)
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        await _wait_for_details(
            lambda: path.is_mounted and read.is_mounted and mode.is_mounted
        )
        mode.value = GGUFSourceMode.EXTERNAL.value
        path.value = str(source)
        panel.collapsed = False
        await _wait_for_details(
            lambda: panel._visible() and not read.disabled, status=status
        )
        read.press()
        await _wait_for_details(
            lambda: "Architecture  llama" in str(status.renderable), status=status
        )
        external = str(status.renderable)
        assert "GGUF file size  1,185,376 bytes" in external
        assert "Tensor elements in this file  292,800" in external
        assert "Training context  2,048 tokens" in external
        assert str(source) not in external

        managed = window.query_one("#llamacpp-gguf-managed-select", Select)
        mode.value = GGUFSourceMode.MANAGED.value
        await _wait_for_details(
            lambda: (
                managed.value == imported.reference
                and not read.disabled
                and "Architecture" not in str(status.renderable)
            )
        )
        assert "Architecture" not in str(status.renderable)
        read.press()
        await _wait_for_details(
            lambda: str(status.renderable) == external, status=status
        )
        print(external, flush=True)

    assert await asyncio.to_thread(digest) == expected


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_managed_selector_uses_exact_refs_and_path_free_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    choices = (
        ManagedGGUFChoice(
            REF_A,
            "Model A · Q4_K_M · 4096.0 MiB · Managed · integrity verified",
        ),
    )
    _app, _pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
    )
    try:
        for provider in ("llamacpp", "llamafile"):
            select = window.query_one(f"#{provider}-gguf-managed-select", Select)
            assert _select_values(select) == (REF_A,)
            assert select.value == REF_A
        text = _rendered_text(window)
        assert "Model A" in text
        assert "Q4_K_M" in text
        assert "4096.0 MiB" in text
        assert "integrity verified" in text
        assert PRIVATE_MANAGED_PATH not in text
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_configure_managed_gguf_opens_runtime_and_preselects_exact_ref(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Remote adoption configures source state without starting or activating."""
    choices = (
        ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed"),
        ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed"),
    )
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
    )
    try:
        accepted = window.configure_managed_gguf("llamafile", REF_B)
        await pilot.pause()

        selection = window.gguf_source_snapshot("llamafile")
        assert accepted is True
        assert window.active_view == "llamafile"
        assert selection.mode is GGUFSourceMode.MANAGED
        assert selection.managed_ref == REF_B
        assert (
            window.query_one("#llamafile-gguf-source-mode", Select).value == "managed"
        )
        assert window.query_one("#llamafile-gguf-managed-select", Select).value == REF_B
        assert current_server_claim(app, "llamafile") is None
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_configure_managed_gguf_waits_for_first_runtime_mount(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """An exact handoff survives the target runtime's first lazy mount."""

    choices = (
        ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed"),
        ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed"),
    )
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
        mount_llamafile=False,
    )
    try:
        assert not list(window.query("#llamafile-gguf-source-mode"))

        assert window.configure_managed_gguf("llamafile", REF_B) is True
        await _settle_pilot_until(
            pilot,
            lambda: (
                len(window.query("#llamafile-gguf-managed-select")) == 1
                and window.gguf_source_snapshot("llamafile").managed_ref == REF_B
            ),
            message="managed GGUF handoff did not survive first mount",
        )

        assert window.active_view == "llamafile"
        assert (
            window.query_one("#llamafile-gguf-source-mode", Select).value == "managed"
        )
        assert window.query_one("#llamafile-gguf-managed-select", Select).value == REF_B
        assert current_server_claim(app, "llamafile") is None
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
@private_profile_test
async def test_inventory_during_lazy_selector_mount_is_replayed_after_leaving_pane(
    monkeypatch: pytest.MonkeyPatch,
    handoff: bool,
    request: pytest.FixtureRequest,
) -> None:
    """A selectable parent is not ready until its nested label has mounted."""
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch, mount_llamafile=False
    )
    started = asyncio.Event()
    release = asyncio.Event()
    original_mount = SelectCurrent.mount_composed_widgets

    async def hold_label_mount(current, widgets):
        if current.parent.id == "llamafile-gguf-managed-select":
            started.set()
            await release.wait()
        await original_mount(current, widgets)

    monkeypatch.setattr(SelectCurrent, "mount_composed_widgets", hold_label_mount)
    try:
        # Settle the actual initial empty read before injecting this test's
        # inventory; a late startup result would otherwise overwrite it.
        await asyncio.gather(
            *(
                worker.wait()
                for worker in app.workers
                if worker.node is app and worker.group == "managed_gguf_inventory"
            )
        )
        window.active_view = "llamafile"
        await asyncio.wait_for(started.wait(), timeout=10)
        managed = window.query_one("#llamafile-gguf-managed-select", Select)
        assert not managed.is_mounted
        assert not list(managed.query("#label"))

        choices = (
            ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed"),
            ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed"),
        )
        window._apply_managed_gguf_inventory(
            window._managed_gguf_inventory_generation, choices, None
        )
        if handoff:
            assert window.configure_managed_gguf("llamafile", REF_B)
        # The inactive pane must still hydrate, without requiring another visit.
        window.active_view = "llama-cpp"
        release.set()
        expected = REF_B if handoff else REF_A
        await _settle_pilot_until(
            pilot,
            lambda: managed.is_mounted and managed.value == expected,
            message="late inventory was not replayed after selector mount",
        )
        assert _select_values(managed) == (REF_A, REF_B)
        assert window.gguf_source_snapshot("llamafile").managed_ref == expected
        assert ("Model B" if handoff else "Model A") in str(
            managed.query_one("#label", Static).render()
        )
        assert window._pending_managed_gguf_handoff is None
        assert current_server_claim(app, "llamafile") is None
        assert window.active_view == "llama-cpp"
    finally:
        release.set()
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_lazy_mount_cached_inventory_preserves_handoff_awaiting_fresh_read(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    choice_a = ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed")
    choice_b = ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed")
    app, pilot, context, _screen, window, service = await _mount_models(
        monkeypatch, choices=(choice_a,), mount_llamafile=False
    )
    release = threading.Event()
    waiting = threading.Event()
    fresh_started = asyncio.Event()
    loop = asyncio.get_running_loop()
    cached_hydration = False

    def wait_for_fresh_inventory():
        waiting.set()
        try:
            loop.call_soon_threadsafe(fresh_started.set)
            assert release.wait(timeout=10), "fresh inventory was never released"
            return ()
        finally:
            waiting.clear()

    try:
        await asyncio.gather(
            *(
                worker.wait()
                for worker in app.workers
                if worker.node is app and worker.group == "managed_gguf_inventory"
            )
        )
        assert window._managed_gguf_choices == (choice_a,)
        # Keep unrelated first-arrival work outside the held fresh inventory read.
        window.active_view = "remote"
        await _settle_pilot_until(
            pilot,
            lambda: bool(
                window.query(
                    "#remote-model-install-progress #model-install-progress-phase"
                )
            ),
            message="Remote body did not finish its initial composition",
        )
        window.active_view = "llama-cpp"
        await pilot.pause()
        assert not window.query("#llamafile-gguf-managed-select")
        original_apply = window._apply_managed_gguf_inventory
        original_ready = window._view_population_ready

        async def ready_after_fresh_entry(view_name):
            if view_name == "llamafile":
                # The cached callback and native worker have independent scheduling.
                async with asyncio.timeout(10):
                    await fresh_started.wait()
            original_ready(view_name)

        monkeypatch.setattr(window, "_view_population_ready", ready_after_fresh_entry)

        def observe_cached_hydration(
            generation, choices, error, *, settle_handoff=True
        ):
            nonlocal cached_hydration
            result = original_apply(
                generation, choices, error, settle_handoff=settle_handoff
            )
            managed = window.query("#llamafile-gguf-managed-select")
            if (
                not settle_handoff
                and generation == window._managed_gguf_inventory_generation
                and choices == (choice_a,)
                and not error
                and window_module.current_llm_destination(app) is window
                and window.is_attached
                and window.active_view == "remote"
                and managed
                and managed.first().is_mounted
                and managed.first().value == REF_A
                and waiting.is_set()
                and not release.is_set()
            ):
                cached_hydration = True
            return result

        monkeypatch.setattr(
            window, "_apply_managed_gguf_inventory", observe_cached_hydration
        )
        monkeypatch.setattr(service, "list_installed", wait_for_fresh_inventory)
        monkeypatch.setattr(
            window_module,
            "managed_gguf_choices",
            lambda _installed: (choice_a, choice_b),
        )
        assert window.configure_managed_gguf("llamafile", REF_B)
        window.active_view = "remote"
        await _settle_pilot_until(
            pilot,
            lambda: (
                cached_hydration
                and len(window.query("#llamafile-gguf-managed-select")) == 1
                and window.query_one("#llamafile-gguf-managed-select").is_mounted
                and "llamafile" not in window._populating_views
            ),
            message="inactive llamafile controls did not finish cached hydration",
        )
        assert waiting.is_set()
        assert window._pending_managed_gguf_handoff == ("llamafile", REF_B)
        release.set()
        managed = window.query_one("#llamafile-gguf-managed-select", Select)
        await _settle_pilot_until(
            pilot,
            lambda: managed.value == REF_B,
            message="fresh exact model handoff was lost during cached hydration",
        )
        assert window.gguf_source_snapshot("llamafile").managed_ref == REF_B
        assert window._pending_managed_gguf_handoff is None
        assert current_server_claim(app, "llamafile") is None
    finally:
        release.set()
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_configure_managed_gguf_waits_for_fresh_exact_inventory(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A just-downloaded ref is selected only after inventory proves it exists."""
    choice_a = ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed")
    choice_b = ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed")
    _app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=(choice_a,),
    )
    try:
        monkeypatch.setattr(
            window_module,
            "managed_gguf_choices",
            lambda _installed: (choice_a, choice_b),
        )
        generation = window._managed_gguf_inventory_generation

        assert window.configure_managed_gguf("llamacpp", REF_B) is True
        await _settle_pilot_until(
            pilot,
            lambda: (
                window._managed_gguf_inventory_generation > generation
                and window.query_one("#llamacpp-gguf-managed-select", Select).value
                == REF_B
            ),
            message="fresh exact managed GGUF was not selected",
        )

        selection = window.gguf_source_snapshot("llamacpp")
        assert selection.mode is GGUFSourceMode.MANAGED
        assert selection.managed_ref == REF_B
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_configure_managed_gguf_rejects_if_server_starts_before_refresh(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """A refresh guard race cannot strand an accepted runtime handoff."""
    choice_a = ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed")
    _app, _pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=(choice_a,),
    )
    try:
        states = iter((False, False, True))
        monkeypatch.setattr(window, "_server_active", lambda _provider: next(states))
        generation = window._managed_gguf_inventory_generation

        assert window.configure_managed_gguf("llamacpp", REF_B) is False
        assert window._pending_managed_gguf_handoff is None
        assert window._managed_gguf_inventory_generation == generation
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_inventory_runs_off_loop_and_stale_results_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    service = _InventoryService((SimpleNamespace(path=PRIVATE_MANAGED_PATH),))
    choices = (ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed"),)
    main_thread = threading.get_ident()
    _app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
        service=service,
    )
    try:
        for _ in range(20):
            if service.thread_ids:
                break
            await pilot.pause(0.02)
        assert service.thread_ids
        assert all(thread_id != main_thread for thread_id in service.thread_ids)

        current = window._managed_gguf_inventory_generation
        stale = ManagedGGUFChoice(REF_B, "Stale · Q8_0 · 8 MiB · Managed")
        window._apply_managed_gguf_inventory(current - 1, (stale,), None)
        assert REF_B not in _select_values(
            window.query_one("#llamacpp-gguf-managed-select", Select)
        )
        assert PRIVATE_MANAGED_PATH not in _rendered_text(window)
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_inventory_completion_cannot_write_through_replaced_window(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    initial = (ManagedGGUFChoice(REF_A, "Current · Q4_K_M · 4 MiB · Managed"),)
    app, pilot, context, screen, window, _service = await _mount_models(
        monkeypatch,
        choices=initial,
    )
    try:
        generation = window._managed_gguf_inventory_generation
        screen.refresh(recompose=True)
        for _ in range(8):
            await pilot.pause()
            if screen.llm_window is not None and screen.llm_window is not window:
                break
        replacement = screen.query_one(LLMManagementWindow)
        assert replacement is not window
        assert not window.is_attached

        stale = (ManagedGGUFChoice(REF_B, "Stale · Q8_0 · 8 MiB · Managed"),)
        window._apply_managed_gguf_inventory(generation, stale, None)

        assert REF_B not in _select_values(
            replacement.query_one("#llamacpp-gguf-managed-select", Select)
        )
        assert current_server_claim(app, "llamacpp") is None
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_inventory_started_before_launch_cannot_overwrite_fenced_state(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    service = _BlockingInventoryService((SimpleNamespace(path=PRIVATE_MANAGED_PATH),))
    choices = (ManagedGGUFChoice(REF_A, "Late · Q4_K_M · 4 MiB · Managed"),)
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=choices,
        service=service,
    )
    try:
        for _ in range(20):
            if service.started.is_set():
                break
            await pilot.pause(0.02)
        assert service.started.is_set()
        assert window.gguf_source_snapshot("llamacpp").managed_ref is None

        claim = reserve_server_launch(app, "llamacpp", authority="External GGUF")
        assert claim is not None
        window._sync_process_controls("llamacpp")
        service.release.set()
        for _ in range(20):
            await pilot.pause(0.02)

        assert window.gguf_source_snapshot("llamacpp").managed_ref is None
        assert REF_A not in _select_values(
            window.query_one("#llamacpp-gguf-managed-select", Select)
        )
        assert "External GGUF" in str(
            window.query_one("#llamacpp-gguf-source-status", Static).render()
        )
    finally:
        service.release.set()
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_refresh_removing_selected_ref_blocks_stale_managed_launch(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    choice_a = ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed")
    choice_b = ManagedGGUFChoice(REF_B, "Model B · Q8_0 · 8 MiB · Managed")
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=(choice_a,),
    )
    try:
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        managed = window.query_one("#llamacpp-gguf-managed-select", Select)
        start = window.query_one("#llamacpp-start-server-button", Button)
        mode.value = "managed"
        await pilot.pause()
        assert managed.value == REF_A
        assert not start.disabled

        monkeypatch.setattr(
            window_module,
            "managed_gguf_choices",
            lambda _installed: (choice_b,),
        )
        generation = window._managed_gguf_inventory_generation
        refresh = window.query_one("#llamacpp-gguf-refresh-button", Button)
        await window.on_button_pressed(Button.Pressed(refresh))
        for _ in range(20):
            await pilot.pause(0.02)
            if (
                window._managed_gguf_inventory_generation > generation
                and _select_values(managed) == (REF_B,)
            ):
                break

        assert _select_values(managed) == (REF_B,)
        assert managed.value is Select.NULL
        with pytest.raises(
            ValueError,
            match="^managed GGUF selection unavailable$",
        ):
            window.gguf_source_snapshot("llamacpp")
        assert start.disabled
        recovery = str(
            window.query_one("#llamacpp-gguf-source-status", Static).render()
        )
        assert recovery == (
            "Selected managed GGUF is unavailable. "
            "Choose another managed model or refresh."
        )
        assert PRIVATE_MANAGED_PATH not in recovery

        executable = tmp_path / "llama-server"
        executable.write_text("#!/bin/sh\n", encoding="utf-8")
        window.query_one("#llamacpp-exec-path", Input).value = str(executable)
        workers: list[object] = []
        monkeypatch.setattr(
            app,
            "run_worker",
            lambda work, **_kwargs: workers.append(work),
        )
        start.scroll_visible(animate=False)
        await pilot.pause()
        await pilot.click(start)
        assert current_server_claim(app, "llamacpp") is None
        assert workers == []

        managed.value = REF_B
        await pilot.pause()
        assert window.gguf_source_snapshot("llamacpp").managed_ref == REF_B
        assert not start.disabled
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_inventory_failure_disables_only_managed_selection(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    service = _InventoryService()
    service.error = RuntimeError(PRIVATE_MANAGED_PATH)
    _app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        service=service,
    )
    try:
        for _ in range(20):
            managed = window.query_one("#llamacpp-gguf-managed-select", Select)
            if managed.disabled:
                break
            await pilot.pause(0.02)
        assert managed.disabled
        assert not window.query_one("#llamacpp-gguf-source-mode", Select).disabled
        assert not window.query_one("#llamacpp-model-path", Input).disabled
        assert not window.query_one("#llamacpp-browse-model-button", Button).disabled
        assert not window.query_one("#llamacpp-gguf-refresh-button", Button).disabled
        assert PRIVATE_MANAGED_PATH not in _rendered_text(window)
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_inventory_failure_after_selection_blocks_stale_managed_launch(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    choice = ManagedGGUFChoice(REF_A, "Model A · Q4_K_M · 4 MiB · Managed")
    service = _InventoryService()
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        choices=(choice,),
        service=service,
    )
    try:
        modes = {
            provider: window.query_one(f"#{provider}-gguf-source-mode", Select)
            for provider in ("llamacpp", "llamafile")
        }
        managed = {
            provider: window.query_one(f"#{provider}-gguf-managed-select", Select)
            for provider in modes
        }
        starts = {
            provider: window.query_one(f"#{provider}-start-server-button", Button)
            for provider in modes
        }
        for provider in modes:
            modes[provider].value = "managed"
        await pilot.pause()
        assert all(select.value == REF_A for select in managed.values())
        assert all(not button.disabled for button in starts.values())

        service.error = RuntimeError(PRIVATE_MANAGED_PATH)
        generation = window._managed_gguf_inventory_generation
        refresh = window.query_one("#llamacpp-gguf-refresh-button", Button)
        await window.on_button_pressed(Button.Pressed(refresh))
        for _ in range(20):
            await pilot.pause(0.02)
            if (
                window._managed_gguf_inventory_generation > generation
                and window._managed_gguf_inventory_error
            ):
                break

        for provider in modes:
            assert managed[provider].value is Select.NULL
            assert managed[provider].disabled
            assert starts[provider].disabled
            with pytest.raises(
                ValueError,
                match="^managed GGUF inventory unavailable$",
            ):
                window.gguf_source_snapshot(provider)
            recovery = str(
                window.query_one(f"#{provider}-gguf-source-status", Static).render()
            )
            assert recovery == (
                "Managed GGUF inventory unavailable. Refresh managed models to retry."
            )
            assert PRIVATE_MANAGED_PATH not in recovery

        workers: list[object] = []
        real_run_worker = app.run_worker
        monkeypatch.setattr(
            app,
            "run_worker",
            lambda work, **_kwargs: workers.append(work),
        )
        for provider in modes:
            await window.on_button_pressed(Button.Pressed(starts[provider]))
            assert current_server_claim(app, provider) is None
        assert workers == []

        window.query_one("#llamacpp-model-path", Input).value = "/outside/model.gguf"
        modes["llamacpp"].value = "external"
        modes["llamafile"].value = "embedded"
        await pilot.pause()
        assert not starts["llamacpp"].disabled
        assert not starts["llamafile"].disabled
        assert window.gguf_source_snapshot("llamacpp").mode is GGUFSourceMode.EXTERNAL
        assert window.gguf_source_snapshot("llamafile").mode is GGUFSourceMode.EMBEDDED

        monkeypatch.setattr(app, "run_worker", real_run_worker)
        for provider in modes:
            modes[provider].value = "managed"
        service.error = None
        generation = window._managed_gguf_inventory_generation
        await window.on_button_pressed(Button.Pressed(refresh))
        for _ in range(20):
            await pilot.pause(0.02)
            if (
                window._managed_gguf_inventory_generation > generation
                and not window._managed_gguf_inventory_error
                and all(select.value == REF_A for select in managed.values())
            ):
                break

        assert all(select.value == REF_A for select in managed.values())
        assert all(not select.disabled for select in managed.values())
        assert all(not button.disabled for button in starts.values())
        assert all(
            window.gguf_source_snapshot(provider).managed_ref == REF_A
            for provider in modes
        )
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_accepted_start_immediately_fences_every_source_control(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    executable = tmp_path / "llama-server"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    model = tmp_path / "outside.gguf"
    model.write_bytes(b"worker-validates-this-off-loop")
    app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        window.query_one("#llamacpp-exec-path", Input).value = str(executable)
        window.query_one("#llamacpp-model-path", Input).value = str(model)
        await pilot.pause()
        workers: list[tuple[object, dict[str, object]]] = []
        monkeypatch.setattr(
            app,
            "run_worker",
            lambda work, **kwargs: workers.append((work, kwargs)),
        )

        start = window.query_one("#llamacpp-start-server-button", Button)
        await window.on_button_pressed(Button.Pressed(start))

        assert len(workers) == 1
        assert current_server_claim(app, "llamacpp") is not None
        assert start.disabled
        assert not window.query_one("#llamacpp-stop-server-button", Button).disabled
        for control_id in (
            "llamacpp-gguf-source-mode",
            "llamacpp-gguf-managed-select",
            "llamacpp-gguf-refresh-button",
            "llamacpp-model-path",
            "llamacpp-browse-model-button",
            "llamacpp-exec-path",
            "llamacpp-browse-exec-button",
            "llamacpp-detect-exec-button",
        ):
            assert window.query_one(f"#{control_id}").disabled, control_id
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_claim_authority_survives_screen_recompose_and_not_window_selection(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    app, pilot, context, screen, window, _service = await _mount_models(monkeypatch)
    try:
        claim = reserve_server_launch(app, "llamacpp", authority="Managed GGUF")
        assert claim is not None
        window.query_one("#llamacpp-gguf-source-mode", Select).value = "external"
        window._sync_process_controls("llamacpp")
        assert "Managed GGUF" in str(
            window.query_one("#llamacpp-gguf-source-status", Static).render()
        )

        deferred_skipped = asyncio.Event()

        async def skip_deferred_finish(_replacement: LLMManagementWindow) -> None:
            deferred_skipped.set()

        monkeypatch.setattr(
            LLMManagementWindow,
            "_finish_deferred_mount",
            skip_deferred_finish,
        )
        screen.refresh(recompose=True)
        await _settle_pilot_until(
            pilot,
            deferred_skipped.is_set,
            message="screen recompose did not reach deferred mount",
        )
        replacement = screen.query_one(LLMManagementWindow)
        assert replacement is not window
        replacement.active_view = "llama-cpp"
        status = replacement.query_one("#llamacpp-gguf-source-status", Static)
        status.scroll_visible(animate=False)
        await pilot.pause()
        assert status in app.screen._compositor.visible_widgets
        assert str(status.render()) == "Pending authority: Managed GGUF"
        first_frame = app.export_screenshot(simplify=True)
        assert "Managed" in first_frame and "GGUF" in first_frame
        for control_id in (
            "llamacpp-start-server-button",
            "llamacpp-gguf-source-mode",
            "llamacpp-gguf-managed-select",
            "llamacpp-gguf-refresh-button",
            "llamacpp-model-path",
            "llamacpp-browse-model-button",
            "llamacpp-exec-path",
            "llamacpp-browse-exec-button",
            "llamacpp-detect-exec-button",
        ):
            assert replacement.query_one(f"#{control_id}").disabled, control_id
        assert not replacement.query_one(
            "#llamacpp-stop-server-button", Button
        ).disabled
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_status_updates_preserve_stop_identity_and_restore_focus_on_death(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        window.query_one("#llamacpp-model-path", Input).value = "/outside/model.gguf"
        await pilot.pause()
        claim = reserve_server_launch(app, "llamacpp", authority="External GGUF")
        assert claim is not None
        window._sync_process_controls("llamacpp")
        stop = window.query_one("#llamacpp-stop-server-button", Button)
        stop.focus()
        await pilot.pause()

        window._handle_server_process_state_change("llamacpp")
        window._handle_server_process_state_change("llamacpp")
        assert window.query_one("#llamacpp-stop-server-button", Button) is stop
        assert stop.has_focus

        assert release_server_claim(app, "llamacpp", claim)
        window._handle_server_process_state_change("llamacpp")
        await pilot.pause()
        assert not window.query_one("#llamacpp-start-server-button", Button).disabled
        assert window.query_one("#llamacpp-start-server-button", Button).has_focus
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    ("provider", "view_name", "focus_id"),
    (("mlx", "mlx-lm", "mlx-model-path"),),
)
async def test_non_gguf_lifecycle_sync_preserves_existing_focus(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    view_name: str,
    focus_id: str,
) -> None:
    app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        window.active_view = view_name
        await pilot.pause()
        focused = window.query_one(f"#{focus_id}", Input)
        focused.value = f"{provider}-value-byte-for-byte"
        input_values = {
            widget.id: widget.value
            for widget in window.query_one(f"#llm-view-{view_name}").query(Input)
        }
        focused.scroll_visible(animate=False)
        focused.focus()
        await pilot.pause()
        assert focused.has_focus

        claim = reserve_server_launch(app, provider, authority="Local process")
        assert claim is not None
        window._sync_process_controls(provider)
        await pilot.pause()
        assert focused.has_focus
        assert {
            widget.id: widget.value
            for widget in window.query_one(f"#llm-view-{view_name}").query(Input)
        } == input_values

        assert release_server_claim(app, provider, claim)
        window._sync_process_controls(provider)
        await pilot.pause()
        assert focused.has_focus
        assert {
            widget.id: widget.value
            for widget in window.query_one(f"#llm-view-{view_name}").query(Input)
        } == input_values
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
async def test_physical_stop_cancels_only_current_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, pilot, context, _screen, window, _service = await _mount_models(monkeypatch)
    try:
        stale = ServerLaunchClaim("llamacpp", authority="stale")
        current = reserve_server_launch(app, "llamacpp", authority="External GGUF")
        assert current is not None
        window._sync_process_controls("llamacpp")
        stop = window.query_one("#llamacpp-stop-server-button", Button)

        stop.focus()
        await pilot.press("enter")
        await pilot.pause()

        assert current.cancel_event.is_set()
        assert not stale.cancel_event.is_set()
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("theme", ("textual-dark", "high_contrast_yellow_black"))
async def test_disabled_gguf_controls_keep_live_compositor_contrast(
    monkeypatch: pytest.MonkeyPatch,
    theme: str,
) -> None:
    choices = (
        ManagedGGUFChoice(
            REF_A,
            "Managed readability model · Q4_K_M · 4.0 GiB · Managed",
        ),
    )
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        size=(80, 24),
        choices=choices,
    )
    try:
        app.theme = theme
        await pilot.pause()
        for provider, view_name in (
            ("llamacpp", "llama-cpp"),
            ("llamafile", "llamafile"),
        ):
            window.active_view = view_name
            await pilot.pause()
            stop = window.query_one(f"#{provider}-stop-server-button", Button)
            stop.scroll_visible(animate=False)
            await pilot.pause()
            idle_stop_ratio, idle_stop_colors = _painted_text_contrast(app, stop)
            assert idle_stop_ratio >= 3.0, (theme, provider, stop.id, idle_stop_ratio)

            for source_mode in ("external", "managed"):
                mode = window.query_one(f"#{provider}-gguf-source-mode", Select)
                mode.value = source_mode
                if source_mode == "external":
                    window.query_one(
                        f"#{provider}-model-path", Input
                    ).value = "/outside/readable-model.gguf"
                    active_source_controls = (
                        window.query_one(f"#{provider}-model-path", Input),
                        window.query_one(f"#{provider}-browse-model-button", Button),
                    )
                else:
                    active_source_controls = (
                        window.query_one(f"#{provider}-gguf-managed-select", Select),
                        window.query_one(f"#{provider}-gguf-refresh-button", Button),
                    )
                controls = (
                    mode,
                    *active_source_controls,
                    window.query_one(f"#{provider}-start-server-button", Button),
                )
                await pilot.pause()
                enabled_colors = {}
                for control in controls:
                    control.scroll_visible(animate=False)
                    await pilot.pause()
                    _ratio, enabled_colors[control.id] = _painted_text_contrast(
                        app, control
                    )

                claim = reserve_server_launch(
                    app,
                    provider,
                    authority=f"{source_mode.title()} GGUF",
                )
                assert claim is not None
                window._sync_process_controls(provider)
                await pilot.pause()
                status = str(
                    window.query_one(f"#{provider}-gguf-source-status", Static).render()
                )
                assert "Pending authority:" in status
                for control in controls:
                    assert control.disabled, control.id
                    control.scroll_visible(animate=False)
                    await pilot.pause()
                    ratio, disabled_colors = _painted_text_contrast(app, control)
                    assert ratio >= 3.0, (theme, provider, control.id, ratio)
                    assert disabled_colors != enabled_colors[control.id], (
                        theme,
                        provider,
                        control.id,
                    )

                stop.scroll_visible(animate=False)
                await pilot.pause()
                running_stop_ratio, running_stop_colors = _painted_text_contrast(
                    app, stop
                )
                assert running_stop_ratio >= 3.0
                assert running_stop_colors != idle_stop_colors
                assert release_server_claim(app, provider, claim)
                window._sync_process_controls(provider)
                await pilot.pause()
    finally:
        await _close_context(context)


@pytest.mark.parametrize("size", [(211, 44), (235, 52)])
@pytest.mark.asyncio
@private_profile_test
async def test_model_source_label_and_value_paint_on_one_row(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    size: tuple[int, int],
) -> None:
    """TASK-33641.2: the label sat one row below the compact Select's value."""
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch, size=size, mount_llamafile=False
    )
    try:
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        label = mode.parent.query_one(".gguf-source-label")
        mode.scroll_visible(animate=False)
        await pilot.pause()
        value = next(
            str(text) for text, option in mode._options if option == mode.value
        )
        strips = app.screen._compositor.render_strips()

        def painted_rows(widget: Any, text: str) -> list[int]:
            region = widget.region
            return [
                y
                for y in range(region.y, region.bottom)
                if text in strips[y].crop(region.x, region.right).text
            ]

        label_rows = painted_rows(label, "Model source:")
        value_rows = painted_rows(mode, value)
        assert len(label_rows) == 1 and label_rows == value_rows, (
            f"@ {size}: 'Model source:' on rows {label_rows}, "
            f"{value!r} on rows {value_rows}"
        )
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@private_profile_test
async def test_external_copy_keyboard_geometry_and_unrelated_views_stay_stable(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    async def load_fixture_profiles(screen: LLMScreen) -> None:
        screen._accept_vllm_profiles(screen._vllm_profiles)

    monkeypatch.setattr(LLMScreen, "_load_vllm_profiles", load_fixture_profiles)
    long_choice = ManagedGGUFChoice(
        REF_A,
        "A very long managed model name that must not push actions out · "
        "Q4_K_M · 16384.0 MiB · Managed · local integrity recorded",
    )
    app, pilot, context, screen, window, _service = await _mount_models(
        monkeypatch,
        size=(80, 24),
        choices=(long_choice,),
    )
    try:
        mode = window.query_one("#llamacpp-gguf-source-mode", Select)
        managed = window.query_one("#llamacpp-gguf-managed-select", Select)
        browse = window.query_one("#llamacpp-browse-model-button", Button)
        start = window.query_one("#llamacpp-start-server-button", Button)
        stop = window.query_one("#llamacpp-stop-server-button", Button)
        view = window.query_one("#llm-view-llama-cpp")

        for control in (mode, browse, start):
            control.scroll_visible(animate=False)
            await pilot.pause()
            assert control.region.width > 0 and control.region.height > 0
            assert control.region.x >= view.content_region.x
            assert control.region.right <= view.content_region.right

        mode.scroll_visible(animate=False)
        mode.focus()
        await _settle_pilot_until(
            pilot,
            lambda: (
                mode.has_focus
                and mode in app.screen._compositor.visible_widgets
                and mode.region.y >= view.content_region.y
                and mode.region.bottom <= view.content_region.bottom
            ),
            message="source mode did not receive visible keyboard focus",
        )
        await pilot.press("enter")
        overlay = mode.query_one(SelectOverlay)
        await _settle_pilot_until(
            pilot,
            lambda: mode.expanded and overlay.has_focus,
            message="source mode overlay did not receive keyboard focus",
        )
        await pilot.press("up")
        await _settle_pilot_until(
            pilot,
            lambda: overlay.highlighted == 0,
            message="managed source option did not receive keyboard highlight",
        )
        await pilot.press("enter")
        await _settle_pilot_until(
            pilot,
            lambda: mode.value == "managed",
            message="managed source selection did not settle",
        )
        managed.scroll_visible(animate=False)
        await pilot.pause()
        assert managed.region.right <= view.content_region.right
        assert (
            window.query_one("#llamacpp-gguf-refresh-button", Button).region.right
            <= view.content_region.right
        )

        mode.value = "external"
        await pilot.pause()
        external_region = window.query_one("#llamacpp-gguf-external-region")
        copy = external_region.query_one(".gguf-source-copy", Static)
        copy.scroll_visible(animate=False)
        await _settle_pilot_until(
            pilot,
            lambda: all(
                token in app.export_screenshot(simplify=True)
                for token in ("Outside", "Chatbook", "This", "used")
            ),
            message="external GGUF copy did not reach the compositor",
        )
        text = _rendered_text(window)
        svg = app.export_screenshot(simplify=True)
        assert EXTERNAL_AUTHORITY in text
        assert EXTERNAL_CONTRACT in text
        assert all(token in svg for token in ("Outside", "Chatbook", "This", "used"))
        assert PRIVATE_MANAGED_PATH not in text + svg
        assert "<svg" in svg and "</svg>" in svg

        window.active_view = "vllm"

        def vllm_hydration_settled() -> bool:
            current_view = screen._vllm_view()
            model_inputs = list(window.query("#vllm-hf-model"))
            return (
                window.active_view == "vllm"
                and screen._vllm_profiles_loaded
                and current_view is not None
                and current_view.is_attached
                and current_view._draft == screen._vllm_draft
                and len(model_inputs) == 1
                and not model_inputs[0].disabled
                and model_inputs[0].value == screen._vllm_draft.model_value
            )

        await _settle_pilot_until(
            pilot,
            vllm_hydration_settled,
            message="vLLM pane did not finish profile hydration",
        )
        vllm = window.query_one("#vllm-hf-model", Input)
        vllm.value = "org/vllm"
        await _settle_pilot_until(
            pilot,
            lambda: (
                screen._vllm_view() is not None
                and screen._vllm_view()._draft.model_value == "org/vllm"
                and screen._vllm_draft.model_value == "org/vllm"
                and window.query_one("#vllm-hf-model", Input).value == "org/vllm"
            ),
            message="vLLM model edit did not reach the launch draft",
        )
        window.active_view = "mlx-lm"
        await _settle_pilot_until(
            pilot,
            lambda: (
                window.active_view == "mlx-lm"
                and len(window.query("#mlx-model-path")) == 1
            ),
            message="MLX pane did not populate on first selection",
        )
        mlx = window.query_one("#mlx-model-path", Input)
        mlx.value = "org/mlx"
        await _settle_pilot_until(
            pilot,
            lambda: mlx.value == "org/mlx",
            message="MLX model edit did not settle before leaving the pane",
        )
        window.active_view = "llama-cpp"
        await pilot.pause()
        mode.value = "managed"
        await pilot.pause()
        assert screen._vllm_draft.model_value == "org/vllm"
        assert (
            window.query_one("#vllm-hf-model", Input).value,
            window.query_one("#mlx-model-path", Input).value,
        ) == ("org/vllm", "org/mlx")
        assert not vllm.disabled and not mlx.disabled

        claim = reserve_server_launch(app, "llamacpp", authority="Managed GGUF")
        assert claim is not None
        window._sync_process_controls("llamacpp")
        stop.scroll_visible(animate=False)
        stop.focus()
        await pilot.pause()
        assert stop.has_focus and stop.region.right <= view.content_region.right
    finally:
        await _close_context(context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "view_name"),
    (("llamacpp", "llama-cpp"), ("llamafile", "llamafile")),
)
@private_profile_test
async def test_supported_width_keyboard_reaches_each_provider_source_and_actions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provider: str,
    view_name: str,
    request: pytest.FixtureRequest,
) -> None:
    choices = (
        ManagedGGUFChoice(
            REF_A,
            "LongInventoryMarker-model-name-that-must-not-push-actions-outside "
            "· Q4_K_M · 16384.0 MiB · Managed · local integrity recorded",
        ),
    )
    app, pilot, context, _screen, window, _service = await _mount_models(
        monkeypatch,
        size=(80, 24),
        choices=choices,
    )
    try:
        if window.active_view != view_name:
            window.active_view = view_name
            await pilot.pause()
        assert window.active_view == view_name
        view = window.query_one(f"#llm-view-{view_name}")
        mode = window.query_one(f"#{provider}-gguf-source-mode", Select)
        managed = window.query_one(f"#{provider}-gguf-managed-select", Select)
        refresh = window.query_one(f"#{provider}-gguf-refresh-button", Button)
        start = window.query_one(f"#{provider}-start-server-button", Button)
        stop = window.query_one(f"#{provider}-stop-server-button", Button)
        executable = tmp_path / f"{provider}-server"
        executable.touch()
        window.query_one(f"#{provider}-exec-path", Input).value = str(executable)
        await _settle_pilot_until(
            pilot,
            lambda: _select_values(managed) == (REF_A,) and not managed.disabled,
            message=f"{provider} managed inventory did not settle",
        )

        mode.scroll_visible(animate=False)
        mode.focus()
        await _settle_pilot_until(
            pilot,
            lambda: (
                mode in app.screen._compositor.visible_widgets
                and mode.region.y >= view.content_region.y
                and mode.region.bottom <= view.content_region.bottom
            ),
            message=f"{provider} source mode did not settle inside its view",
        )
        _assert_painted_inside(app, mode, view)
        await pilot.press("enter")
        await pilot.pause()
        overlay = mode.query_one(SelectOverlay)
        await _settle_pilot_until(
            pilot,
            lambda: overlay in app.screen._compositor.visible_widgets,
            message=f"{provider} source mode overlay did not paint",
        )
        assert mode.expanded and overlay.has_focus
        _assert_overlay_painted_on_screen(app, overlay)
        overlay_svg = app.export_screenshot(simplify=True)
        assert "Managed" in overlay_svg and "GGUF" in overlay_svg
        assert "External" in overlay_svg
        await pilot.press("home")
        if provider == "llamafile":
            await pilot.press("down")
        target_index = 0 if provider == "llamacpp" else 1
        await _settle_pilot_until(
            pilot,
            lambda: overlay.highlighted == target_index,
            message=f"{provider} managed option did not receive keyboard highlight",
        )
        await pilot.press("enter")
        await _settle_pilot_until(
            pilot,
            lambda: (
                mode.value == "managed"
                and managed in app.screen._compositor.visible_widgets
                and not managed.disabled
            ),
            message=f"{provider} managed source controls did not settle",
        )

        await pilot.press("tab")
        await _settle_pilot_until(
            pilot,
            lambda: (
                managed.has_focus
                and managed in app.screen._compositor.visible_widgets
                and managed.region.y >= view.content_region.y
                and managed.region.bottom <= view.content_region.bottom
            ),
            message=f"{provider} managed selector did not settle inside its view",
        )
        assert managed.has_focus
        assert not managed.expanded
        _assert_painted_inside(app, managed, view)
        await pilot.press("enter")
        await pilot.pause()
        managed_overlay = managed.query_one(SelectOverlay)
        await _settle_pilot_until(
            pilot,
            lambda: managed_overlay in app.screen._compositor.visible_widgets,
            message=f"{provider} managed selector overlay did not paint",
        )
        assert managed.expanded and managed_overlay.has_focus
        _assert_overlay_painted_on_screen(app, managed_overlay)
        assert "LongInvent" in app.export_screenshot(simplify=True)
        await pilot.press("enter")
        await pilot.pause()
        assert managed.has_focus and not managed.expanded
        await pilot.press("tab")
        await pilot.pause()
        assert refresh.has_focus
        _assert_painted_inside(app, refresh, view)
        managed_svg = app.export_screenshot(simplify=True)
        assert "LongInvent" in managed_svg
        assert "oryMarker-" in managed_svg
        assert "Refresh" in managed_svg

        await pilot.press("shift+tab")
        await pilot.pause()
        assert managed.has_focus
        await pilot.press("tab")
        await pilot.pause()
        assert refresh.has_focus
        generation = window._managed_gguf_inventory_generation
        await pilot.press("enter")
        for _ in range(10):
            await pilot.pause()
            if window._managed_gguf_inventory_generation > generation:
                break
        assert window._managed_gguf_inventory_generation == generation + 1

        await pilot.press("shift+tab", "shift+tab")
        await pilot.pause()
        assert mode.has_focus
        await pilot.press("enter", "down", "enter")
        await pilot.pause()
        assert mode.value == "external"
        await pilot.press("tab")
        await pilot.pause()
        external_path = window.query_one(f"#{provider}-model-path", Input)
        assert external_path.has_focus
        await pilot.press("tab")
        await pilot.pause()
        browse = window.query_one(f"#{provider}-browse-model-button", Button)
        assert browse.has_focus
        _assert_painted_inside(app, browse, view)
        pushed_screens: list[tuple[Any, Any]] = []

        async def capture_push_screen(screen: Any, callback: Any = None) -> None:
            pushed_screens.append((screen, callback))

        monkeypatch.setattr(app, "push_screen", capture_push_screen)
        await pilot.press("enter")
        await pilot.pause()
        assert len(pushed_screens) == 1
        assert pushed_screens[0][1] is not None
        copy = window.query_one(f"#{provider}-gguf-external-region").query_one(
            ".gguf-source-copy", Static
        )
        copy.scroll_visible(animate=False)
        await _settle_pilot_until(
            pilot,
            lambda: (
                copy in app.screen._compositor.visible_widgets
                and copy.region.y >= view.content_region.y
                and copy.region.bottom <= view.content_region.bottom
            ),
            message=f"{provider} external copy did not settle inside its view",
        )
        _assert_painted_inside(app, copy, view)
        external_svg = app.export_screenshot(simplify=True)
        assert all(
            token in external_svg
            for token in ("Browse", "Outside", "Chatbook", "This", "used")
        )

        await pilot.press("shift+tab", "shift+tab")
        await pilot.pause()
        assert mode.has_focus
        await pilot.press("enter", "up", "enter")
        await pilot.pause()
        assert mode.value == "managed"
        await pilot.press("tab", "tab")
        await pilot.pause()
        assert refresh.has_focus
        traversed = await _press_until_focus(pilot, start)
        assert traversed[-1] == start.id
        await _settle_pilot_until(
            pilot,
            lambda: (
                start in app.screen._compositor.visible_widgets
                and start.region.y >= view.content_region.y
                and start.region.bottom <= view.content_region.bottom
            ),
            message=f"{provider} Start did not settle inside its view",
        )
        _assert_painted_inside(app, start, view)

        gated_workers: list[tuple[Any, dict[str, Any]]] = []

        def hold_worker(worker: Any, **kwargs: Any) -> SimpleNamespace:
            gated_workers.append((worker, kwargs))
            return SimpleNamespace()

        monkeypatch.setattr(app, "run_worker", hold_worker)
        stale = ServerLaunchClaim(provider, authority="stale")
        await pilot.press("enter")
        await pilot.pause()

        claim = current_server_claim(app, provider)
        assert claim is not None and claim is not stale
        assert len(gated_workers) == 1
        assert claim in gated_workers[0][0].args
        assert start.disabled and not stop.disabled
        assert stop.has_focus
        _assert_painted_inside(app, stop, view)
        stop_identity = stop
        stop_svg = app.export_screenshot(simplify=True)
        assert "Stop" in stop_svg
        status = window.query_one(f"#{provider}-gguf-source-status", Static)
        status.scroll_visible(animate=False)
        await _settle_pilot_until(
            pilot,
            lambda: (
                status in app.screen._compositor.visible_widgets
                and status.region.y >= view.content_region.y
                and status.region.bottom <= view.content_region.bottom
            ),
            message=f"{provider} source status did not settle inside its view",
        )
        _assert_painted_inside(app, status, view)
        assert "Pending" in app.export_screenshot(simplify=True)

        window._handle_server_process_state_change(provider)
        window._handle_server_process_state_change(provider)
        await pilot.pause()
        assert (
            window.query_one(f"#{provider}-stop-server-button", Button) is stop_identity
        )
        assert stop_identity.has_focus

        await pilot.press("enter")
        await pilot.pause()
        assert claim.cancel_event.is_set()
        assert not stale.cancel_event.is_set()
        assert current_server_claim(app, provider) is claim

        assert release_server_claim(app, provider, claim)
        window._handle_server_process_state_change(provider)
        await pilot.pause()
        assert start.has_focus and not start.disabled
    finally:
        await _close_context(context)
