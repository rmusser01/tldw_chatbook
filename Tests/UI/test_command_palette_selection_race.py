from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from importlib.util import find_spec
from unittest.mock import MagicMock

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.command import CommandList, CommandPalette, DiscoveryHit, Hit, Provider
from textual.pilot import Pilot
from textual.screen import Screen
from textual.widgets import Input, Static
from textual.widgets.option_list import Option

from Tests.UI.app_factory import _build_test_app
from tldw_chatbook.app import TldwCli
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.UI.stable_command_palette import StableCommandPalette


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float = 1.0) -> None:
        self.now += seconds


class PaletteProbe:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.release_batch = asyncio.Event()
        self.release_late = asyncio.Event()
        self.batch_waiting = asyncio.Event()
        self.late_waiting = asyncio.Event()
        self.cancelled = asyncio.Event()

    def callback(self, name: str) -> Callable[[], None]:
        return lambda: self.calls.append(name)


PROBE: PaletteProbe


async def wait_event(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), timeout=1.0)


async def wait_until(
    pilot: Pilot[None],
    predicate: Callable[[], bool],
    *,
    state: Callable[[], object],
    attempts: int = 50,
) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await pilot.pause()
    pytest.fail(
        f"mounted palette condition was not reached after {attempts} pauses; "
        f"state={state()!r}"
    )


class ControlledProvider(Provider):
    async def search(self, query: str) -> AsyncIterator[Hit]:
        if query != "logs":
            return
        try:
            yield Hit(0.90, "first", PROBE.callback("first"))
            yield Hit(0.80, "second", PROBE.callback("second"))
            PROBE.batch_waiting.set()
            await wait_event(PROBE.release_batch)
            yield Hit(0.70, "batch", PROBE.callback("batch"))
            PROBE.late_waiting.set()
            await wait_event(PROBE.release_late)
            yield Hit(0.60, "late", PROBE.callback("late"))
        except asyncio.CancelledError:
            PROBE.cancelled.set()
            raise


class PaletteHarness(App[None]):
    COMMANDS = {ControlledProvider}

    def __init__(self, palette_type: type[CommandPalette]) -> None:
        super().__init__()
        self.palette_type = palette_type

    def compose(self) -> ComposeResult:
        yield Static("calling screen", id="calling-screen")

    def on_mount(self) -> None:
        self.push_screen(self.palette_type(id="--command-palette"))


def test_stable_palette_api_exists() -> None:
    assert find_spec("tldw_chatbook.UI.stable_command_palette") is not None


def test_tldw_cli_constructs_the_stable_palette(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = MagicMock()
    app.use_command_palette = True
    monkeypatch.setattr(StableCommandPalette, "is_open", lambda _app: False)

    assert "action_command_palette" in TldwCli.__dict__
    TldwCli.action_command_palette(app)

    palette = app.push_screen.call_args.args[0]
    assert type(palette) is StableCommandPalette
    assert palette.id == "--command-palette"


@pytest.mark.parametrize("enabled, already_open", [(False, False), (True, True)])
def test_tldw_cli_does_not_open_a_duplicate_or_disabled_palette(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    already_open: bool,
) -> None:
    app = MagicMock()
    app.use_command_palette = enabled
    monkeypatch.setattr(
        StableCommandPalette,
        "is_open",
        lambda _app: already_open,
    )

    TldwCli.action_command_palette(app)

    app.push_screen.assert_not_called()


@pytest.mark.asyncio
async def test_stock_palette_refresh_resets_a_navigated_highlight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(CommandPalette)
    async with app.run_test() as pilot:
        try:
            await pilot.press("l", "o", "g", "s")
            await wait_event(PROBE.batch_waiting)
            clock.advance()
            PROBE.release_batch.set()

            command_list = app.screen.query_one(CommandList)
            await wait_until(
                pilot,
                lambda: command_list.option_count == 3,
                state=lambda: {
                    "option_count": command_list.option_count,
                    "highlighted": command_list.highlighted,
                    "late_waiting": PROBE.late_waiting.is_set(),
                    "calls": PROBE.calls,
                },
            )
            assert PROBE.late_waiting.is_set()

            await pilot.press("down")
            assert command_list.highlighted == 1
            assert PROBE.calls == []

            clock.advance()
            PROBE.release_late.set()
            await wait_until(
                pilot,
                lambda: command_list.option_count == 4,
                state=lambda: {
                    "option_count": command_list.option_count,
                    "highlighted": command_list.highlighted,
                    "calls": PROBE.calls,
                },
            )
            assert command_list.highlighted == 0

            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: not CommandPalette.is_open(app),
                state=lambda: {
                    "screen": type(app.screen).__name__,
                    "calls": PROBE.calls,
                },
            )
            await wait_until(
                pilot,
                lambda: PROBE.calls == ["first"],
                state=lambda: {"calls": PROBE.calls},
            )
            assert PROBE.calls == ["first"]
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


@pytest.mark.asyncio
async def test_stable_palette_runs_the_navigated_command_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(StableCommandPalette)
    async with app.run_test() as pilot:
        try:
            await pilot.press("l", "o", "g", "s")
            await wait_event(PROBE.batch_waiting)
            clock.advance()
            PROBE.release_batch.set()

            command_list = app.screen.query_one(CommandList)
            await wait_until(
                pilot,
                lambda: command_list.option_count == 3,
                state=lambda: {
                    "option_count": command_list.option_count,
                    "highlighted": command_list.highlighted,
                    "late_waiting": PROBE.late_waiting.is_set(),
                    "calls": PROBE.calls,
                },
            )
            assert PROBE.late_waiting.is_set()

            await pilot.press("down")
            assert command_list.highlighted == 1
            clock.advance()
            PROBE.release_late.set()
            await wait_until(
                pilot,
                lambda: PROBE.cancelled.is_set() or command_list.option_count == 4,
                state=lambda: {
                    "cancelled": PROBE.cancelled.is_set(),
                    "option_count": command_list.option_count,
                    "highlighted": command_list.highlighted,
                    "calls": PROBE.calls,
                },
            )
            assert PROBE.cancelled.is_set()
            assert command_list.option_count == 3
            assert command_list.highlighted == 1

            await pilot.press("enter")
            await wait_until(
                pilot,
                lambda: not CommandPalette.is_open(app),
                state=lambda: {
                    "screen": type(app.screen).__name__,
                    "calls": PROBE.calls,
                },
            )
            await wait_until(
                pilot,
                lambda: PROBE.calls == ["second"],
                state=lambda: {"calls": PROBE.calls},
            )
            assert PROBE.calls == ["second"]

            await pilot.pause()
            assert PROBE.calls == ["second"]
            assert not CommandPalette.is_open(app)
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key", ["down", "up", "pageup", "pagedown", "ctrl+home", "ctrl+end"]
)
async def test_navigation_before_first_result_does_not_cancel_gathering(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(StableCommandPalette)
    async with app.run_test() as pilot:
        try:
            await pilot.press("l", "o", "g", "s")
            await wait_event(PROBE.batch_waiting)
            command_list = app.screen.query_one(CommandList)
            assert command_list.option_count == 0

            await pilot.press(key)
            assert not PROBE.cancelled.is_set()
            clock.advance()
            PROBE.release_batch.set()
            await wait_until(
                pilot,
                lambda: command_list.option_count == 3,
                state=lambda: {
                    "key": key,
                    "option_count": command_list.option_count,
                    "cancelled": PROBE.cancelled.is_set(),
                },
            )
            assert not PROBE.cancelled.is_set()
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


@pytest.mark.asyncio
async def test_navigation_during_stale_no_matches_does_not_cancel_new_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(StableCommandPalette)
    async with app.run_test() as pilot:
        try:
            palette = app.screen
            assert isinstance(palette, StableCommandPalette)
            command_list = palette.query_one(CommandList)
            command_list.clear_options().add_option(
                Option("No matches found", disabled=True, id=palette._NO_MATCHES)
            )
            palette._list_visible = True

            replacement_worker = palette._gather_commands("logs")
            palette._action_command_list("cursor_up")
            assert not replacement_worker.is_cancelled

            await wait_event(PROBE.batch_waiting)
            clock.advance()
            PROBE.release_batch.set()
            await wait_until(
                pilot,
                lambda: command_list.option_count == 3,
                state=lambda: {
                    "option_count": command_list.option_count,
                    "cancelled": PROBE.cancelled.is_set(),
                    "worker_cancelled": replacement_worker.is_cancelled,
                },
            )
            assert not PROBE.cancelled.is_set()
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


@pytest.mark.asyncio
async def test_settled_multi_hit_selection_runs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(StableCommandPalette)
    async with app.run_test() as pilot:
        try:
            await pilot.press("l", "o", "g", "s")
            await wait_event(PROBE.batch_waiting)
            clock.advance()
            PROBE.release_batch.set()
            await wait_event(PROBE.late_waiting)
            clock.advance()
            PROBE.release_late.set()

            command_list = app.screen.query_one(CommandList)
            await wait_until(
                pilot,
                lambda: command_list.option_count == 4,
                state=lambda: {
                    "option_count": command_list.option_count,
                    "calls": PROBE.calls,
                },
            )

            await pilot.press("down", "enter")
            await wait_until(
                pilot,
                lambda: not CommandPalette.is_open(app),
                state=lambda: {
                    "screen": type(app.screen).__name__,
                    "calls": PROBE.calls,
                },
            )
            await wait_until(
                pilot,
                lambda: PROBE.calls == ["second"],
                state=lambda: {"calls": PROBE.calls},
            )
            await pilot.pause()
            assert PROBE.calls == ["second"]
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


@pytest.mark.asyncio
async def test_escape_closes_without_running_a_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    clock = FakeClock()
    monkeypatch.setattr("textual.command.monotonic", clock)

    app = PaletteHarness(StableCommandPalette)
    async with app.run_test() as pilot:
        try:
            await pilot.press("l", "o", "g", "s")
            await wait_event(PROBE.batch_waiting)
            clock.advance()
            PROBE.release_batch.set()
            await wait_until(
                pilot,
                lambda: app.screen.query_one(CommandList).option_count == 3,
                state=lambda: {
                    "option_count": app.screen.query_one(CommandList).option_count,
                    "calls": PROBE.calls,
                },
            )

            await pilot.press("escape")
            await wait_until(
                pilot,
                lambda: not CommandPalette.is_open(app),
                state=lambda: {
                    "screen": type(app.screen).__name__,
                    "calls": PROBE.calls,
                },
            )
            await pilot.pause()
            assert PROBE.calls == []
        finally:
            PROBE.release_batch.set()
            PROBE.release_late.set()


# TASK-43106: closing the palette twice must not close the screen under it.


class ScreenUnderPalette(Screen[None]):
    def compose(self) -> ComposeResult:
        yield Input(id="under-input")


class OpenedByCommand(Screen[None]):
    def compose(self) -> ComposeResult:
        yield Static("opened by a command")


class OpenScreenProvider(Provider):
    async def discover(self) -> AsyncIterator[DiscoveryHit]:
        yield DiscoveryHit("note", PROBE.callback("note"))
        yield DiscoveryHit(
            "open screen", lambda: self.app.push_screen(OpenedByCommand())
        )

    async def search(self, query: str) -> AsyncIterator[Hit]:
        async for hit in self.discover():
            if query in hit.display:
                yield Hit(1.0, hit.display, hit.command)


class PaletteOverScreen(App[None]):
    COMMANDS = {OpenScreenProvider}

    def on_mount(self) -> None:
        self.push_screen(ScreenUnderPalette())


async def open_palette(
    app: PaletteOverScreen, pilot: Pilot[None]
) -> tuple[ScreenUnderPalette, StableCommandPalette]:
    """Open the palette over the mounted screen; return (screen, palette)."""
    await wait_until(
        pilot,
        lambda: isinstance(app.screen, ScreenUnderPalette) and app.screen.is_mounted,
        state=lambda: app.screen_stack,
    )
    under = app.screen
    under.query_one("#under-input", Input).focus()
    app.push_screen(StableCommandPalette(id="--command-palette"))
    await wait_until(
        pilot,
        lambda: CommandPalette.is_open(app) and bool(app.screen.query(CommandList)),
        state=lambda: app.screen_stack,
    )
    return under, app.screen


def gesture(app: App[None], name: str) -> list[events.Event]:
    """The terminal's own events for one click outside the palette, or Escape."""
    if name == "escape":
        return [events.Key("escape", "\x1b")]
    x, y = app.size.width - 2, app.size.height - 2
    return [
        kind(
            None,
            x=x,
            y=y,
            delta_x=0,
            delta_y=0,
            button=1,
            shift=False,
            meta=False,
            ctrl=False,
            screen_x=x,
            screen_y=y,
        )
        for kind in (events.MouseDown, events.MouseUp)
    ]


async def dismiss_twice(
    app: App[None], pilot: Pilot[None], first: str, second: str, *, busy_between: bool
) -> None:
    """Queue both gestures before the palette can act on the first.

    ``busy_between`` holds the app's own pump after the first gesture. Escape
    travels app -> input -> palette -> app before its binding runs, so only an
    app that is briefly busy can hold a click and that binding in one batch.
    """
    release = asyncio.Event()
    for event in gesture(app, first):
        app.post_message(event)
    if busy_between:
        app.call_later(release.wait)
    for event in gesture(app, second):
        app.post_message(event)
    for _ in range(50):
        await asyncio.sleep(0)
    release.set()
    await wait_until(
        pilot,
        lambda: not CommandPalette.is_open(app),
        state=lambda: app.screen_stack,
    )
    await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy_between", [False, True], ids=["idle", "busy"])
@pytest.mark.parametrize(
    "first, second",
    [
        ("click", "click"),
        ("escape", "click"),
        ("click", "escape"),
        ("escape", "escape"),
    ],
)
async def test_dismissing_twice_leaves_the_screen_under_the_palette(
    first: str, second: str, busy_between: bool
) -> None:
    app = PaletteOverScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        under, palette = await open_palette(app, pilot)

        await dismiss_twice(app, pilot, first, second, busy_between=busy_between)

        assert app.screen is under
        assert under.is_mounted
        assert palette not in app.screen_stack

        # Usable: focus came back to the screen and it takes a key ...
        await pilot.press("x")
        assert under.query_one("#under-input", Input).value == "x"
        # ... and the next navigation replaces it, as the app's own does.
        destination = OpenedByCommand()
        await app.switch_screen(destination)
        assert app.screen is destination
        assert under not in app.screen_stack


@pytest.mark.asyncio
async def test_every_second_close_of_the_palette_is_refused() -> None:
    """The guard is on ``dismiss``, so no caller can close a second screen."""
    app = PaletteOverScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        under, palette = await open_palette(app, pilot)

        palette._action_escape()
        palette._action_escape()
        await pilot.pause()
        assert app.screen is under

        palette.dismiss()
        await pilot.pause()
        assert app.screen is under
        assert under.is_mounted


@pytest.mark.asyncio
async def test_a_covered_palette_does_not_close_the_screen_above_it() -> None:
    app = PaletteOverScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        _under, palette = await open_palette(app, pilot)
        above = OpenedByCommand()
        await app.push_screen(above)

        palette.dismiss()
        await pilot.pause()
        assert app.screen is above

        await app.pop_screen()
        assert app.screen is palette
        await pilot.press("escape")
        await pilot.pause()
        assert not CommandPalette.is_open(app)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["click", "escape"])
async def test_one_dismissal_closes_only_the_palette(first: str) -> None:
    app = PaletteOverScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        under, _palette = await open_palette(app, pilot)
        for event in gesture(app, first):
            app.post_message(event)
        await wait_until(
            pilot,
            lambda: app.screen is under,
            state=lambda: app.screen_stack,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["note", "open screen"])
async def test_choosing_a_command_still_closes_the_palette_and_runs_it(
    command: str,
) -> None:
    global PROBE
    PROBE = PaletteProbe()
    app = PaletteOverScreen()
    async with app.run_test(size=(120, 40)) as pilot:
        under, palette = await open_palette(app, pilot)
        command_list = palette.query_one(CommandList)
        await pilot.press(*command.split()[0])
        await wait_until(
            pilot,
            lambda: command_list.option_count == 1,
            state=lambda: command_list.option_count,
        )
        await pilot.press("down", "enter")

        if command == "note":
            await wait_until(
                pilot,
                lambda: PROBE.calls == ["note"],
                state=lambda: (app.screen_stack, PROBE.calls),
            )
            assert app.screen is under
        else:
            await wait_until(
                pilot,
                lambda: isinstance(app.screen, OpenedByCommand),
                state=lambda: app.screen_stack,
            )
            assert app.screen_stack[-2] is under
        assert palette not in app.screen_stack


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize(
    "opener, first",
    [
        ("action_command_palette", "click"),
        ("action_command_palette", "escape"),
        # The palette's own "Theme" command opens Textual's theme search.
        ("action_change_theme", "click"),
    ],
)
async def test_the_real_app_keeps_its_screen_and_still_navigates(
    opener: str, first: str
) -> None:
    """The reported journey: Research, Ctrl+P, two fast dismissals, then a tab."""

    async def until(predicate: Callable[[], bool], what: str) -> None:
        try:
            async with asyncio.timeout(30.0):
                while not predicate():
                    await pilot.pause(0.02)
        except TimeoutError as exc:
            raise AssertionError(f"timed out waiting: {what}") from exc

    app = _build_test_app(configured_default="research")
    async with app.run_test(size=(140, 44)) as pilot:
        await until(
            lambda: type(app.screen).__name__ == "ResearchScreen", "Research opens"
        )
        research = app.screen
        getattr(app, opener)()
        await until(
            lambda: any(
                options.option_count for options in app.screen.query(CommandList)
            ),
            "the palette opens and offers its commands",
        )

        await dismiss_twice(app, pilot, first, "click", busy_between=first == "escape")
        assert app.screen is research
        assert research.is_mounted

        app.post_message(NavigateToScreen("home"))
        await until(lambda: type(app.screen).__name__ == "HomeScreen", "Home opens")
        assert research not in app.screen_stack
