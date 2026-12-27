# test_repaint_click_guard.py
# Description: TASK-49936 -- a click that lands while a list rebuilds its
# controls must reach the control it was aimed at, or nothing.
"""
A Textual recompose removes a widget's children, then mounts new ones. Until
those are laid out, the screen still shows the old ones and Textual still finds
them under the mouse, so a click goes to a removed widget and is lost:

* a press on an input or a text raises in Textual, and
  ``TextSelectionCrashGuard`` drops it;
* a press on a button goes to a closed message queue, without a trace;
* a press just before the rebuild and its release after it are on two
  different widgets, and Textual makes no ``Click`` of that;
* a button that is removed before it has handled its ``Click`` ignores it.

``_Canvas`` below stops its rebuild at a point of the test's choice. The mouse
events go through the driver, as a terminal's do: ``pilot.click`` skips
``App.on_event``, which is where they get lost.

A bare ``textual.app.App`` harness, not the real app (no ``tldw_chatbook.app``
import, no Hypothesis). ``Tests/UI/test_library_notes_clicks_during_repaint.py``
has the real Notes list.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, ListView, Static

from Tests.UI.removal_window import hold_exit, until
from tldw_chatbook.Utils.text_selection_crash_guard import TextualAppGuards
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

pytestmark = pytest.mark.asyncio

DOWN, UP = events.MouseDown, events.MouseUp
CLICK = (DOWN, UP)


class _Canvas(RecomposeCaptureGuard, Vertical):
    """Like the Notes list: a filter, a mode button deep in a toolbar, an action
    on the selected note, and one button per note with its age."""

    RECOMPOSE_KEEPS_CLICKS = True

    mode = "Select"
    busy = False
    selected = "Apple"
    notes: tuple[str, ...] = ("Apple 1m", "Bread 2m", "Cake 3m", "Dates 4m")
    #: The name of the attribute that says which note a row is, or ``""``.
    record = "note_id"
    header = ""
    text = ""
    _hold: tuple[str, asyncio.Event, asyncio.Event] | None = None

    def compose(self) -> ComposeResult:
        if self.header:
            yield Static(self.header, id="header", markup=False)
        yield Input(self.text, id="filter")
        with Vertical(), Vertical(), Vertical():
            yield Button(self.mode, id="mode", compact=True, disabled=self.busy)
        yield Button("Move note", id="move", name=self.selected, compact=True)
        for index, note in enumerate(self.notes):
            row = Button(note, id=f"row-{index}", compact=True)
            row.active_effect_duration = 0
            if self.record:
                setattr(row, self.record, note.split()[0])
            yield row

    async def mount_all(self, *args, **kwargs):
        when, stopped, go_on = self._hold or ("", None, None)
        self._hold = None
        if when != "removed":
            await super().mount_all(*args, **kwargs)
        if when:
            stopped.set()
            await go_on.wait()
        if when == "removed":
            await super().mount_all(*args, **kwargs)

    @asynccontextmanager
    async def rebuilding(self, when: str = "removed", **state):
        """Rebuild with ``state``; for the length of the block the old controls
        are gone (``"removed"``) and the new ones may be in (``"mounted"``), but
        nothing is laid out."""
        stopped, go_on = asyncio.Event(), asyncio.Event()
        self._hold = (when, stopped, go_on)
        for name, value in state.items():
            setattr(self, name, value)
        self.refresh(recompose=True)
        await asyncio.wait_for(stopped.wait(), 5)
        try:
            yield
        finally:
            go_on.set()


class _App(TextualAppGuards, App[None]):
    CSS = """
    Button { height: 1; min-width: 20; }
    Input { height: 3; }
    Vertical { height: auto; }
    """
    BINDINGS = [
        Binding("n", "act('n')"),
        Binding("space", "act('space')", priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.acted: list[str] = []
        self.taken = 0
        #: Of what each press hit: is it being removed, is it in the DOM still?
        self.pressed: list[tuple[bool, bool]] = []

    def compose(self) -> ComposeResult:
        yield _Canvas(id="canvas")
        below = Button("Below", id="below", compact=True)
        below.active_effect_duration = 0  # or it ignores a second click for 0.2 s
        yield below
        yield Input(id="outside")

    def action_act(self, key: str) -> None:
        self.acted.append(key)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.acted.append(str(event.button.label))

    async def on_event(self, event: events.Event) -> None:
        is_input = isinstance(event, events.InputEvent) and not event.is_forwarded
        if is_input and isinstance(event, DOWN):
            hit, _ = self.screen.get_widget_at(event.x, event.y)
            self.pressed.append((hit._pruning, hit.is_attached))
        await super().on_event(event)
        self.taken += is_input

    def input(self, kind: type[events.MouseEvent] | str, at) -> events.Event:
        """A key by its name, or a mouse event at ``at``, as the driver makes it."""
        if isinstance(kind, str):
            event = events.Key(kind, kind if len(kind) == 1 else None)
        else:
            event = kind(None, *at, 0, 0, 1, False, False, False)
        return event.set_sender(self)

    async def send(self, *kinds: type[events.MouseEvent] | str, at=None) -> None:
        """Send real input and wait until the app has taken it."""
        all_taken = self.taken + len(kinds)
        for kind in kinds:
            self._driver.send_message(self.input(kind, at))
        await until(lambda: self.taken >= all_taken, "the input did not come in")


@asynccontextmanager
async def _running(**state):
    """The app, its canvas, and a wait for all input sent so far."""
    app = _App()
    async with app.run_test(size=(60, 20)) as pilot:
        canvas = app.query_one(_Canvas)
        for name, value in state.items():
            setattr(canvas, name, value)
        await canvas.recompose()
        await pilot.pause()

        async def settle() -> None:
            await pilot.pause()
            await until(
                lambda: getattr(app, "_held_input", None) is None, "input was kept"
            )
            await pilot.pause()

        yield app, canvas, settle


def _centre(app: App, selector: str):
    return app.query_one(selector).region.center


@pytest.mark.parametrize("when", ["removed", "mounted"])
@pytest.mark.parametrize(
    ("aimed_at", "acts"),
    [("#row-1", ["Bread 2m"]), ("#mode", ["Select"]), ("#filter", [])],
    ids=["row", "button", "input"],
)
async def test_a_click_during_a_rebuild_reaches_its_control(
    when, aimed_at, acts
) -> None:
    async with _running() as (app, canvas, settle):
        at = _centre(app, aimed_at)
        async with canvas.rebuilding(when):
            await app.send(*CLICK, at=at)
            assert app.pressed == [(True, False)]
            assert app.acted == []
        await settle()
        assert app.acted == acts
        assert app.focused is app.query_one(aimed_at)


async def test_a_press_as_the_rebuild_begins_reaches_its_control() -> None:
    """The old controls are marked for removal then, and still in the DOM. The app
    takes one more message before it waits for them to leave. To hit that moment
    every time, the test hands it the click."""
    async with _running() as (app, canvas, settle):
        row, gone = app.query_one("#row-1"), asyncio.Event()
        at = row.region.center
        hold_exit(row, gone)
        canvas.refresh(recompose=True)
        await until(lambda: row._pruning)
        try:
            for kind in CLICK:
                await app.on_event(app.input(kind, at))
        finally:
            gone.set()
        await settle()
        assert app.pressed == [(True, True)]
        assert app.acted == ["Bread 2m"]
        assert app.focused is app.query_one("#row-1")


async def test_a_press_before_a_rebuild_and_its_release_after_it_are_one_click() -> (
    None
):
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#row-1")
        await app.send(DOWN, at=at)
        await settle()
        async with canvas.rebuilding():
            pass
        await settle()
        await app.send(UP, at=at)
        await settle()
        assert app.acted == ["Bread 2m"]


@pytest.mark.parametrize("last", [DOWN, UP], ids=["the press", "the release"])
async def test_a_click_right_before_a_rebuild_reaches_its_control(last) -> None:
    """``last``: what of the click comes in between the request for the rebuild and
    its begin. The button gets that click, and is removed before it handles it."""
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#row-1")
        take = app.on_event

        async def on_event(event: events.Event) -> None:
            if isinstance(event, last) and not event.is_forwarded:
                canvas.refresh(recompose=True)
            await take(event)

        app.on_event = on_event
        if last is UP:
            await app.send(DOWN, at=at)
            await settle()
        await app.send(*(CLICK if last is DOWN else (UP,)), at=at)
        await settle()
        assert app.acted == ["Bread 2m"]


#: What the rebuild makes of a list on which the user clicks ``Bread``, or the
#: control named here, and what that click may do.
CHANGES = {
    "the note moved down": (
        {"notes": ("New 0m", "Apple 1m", "Bread 2m", "Cake 3m")},
        ["Bread 2m"],
    ),
    "everything moved down": ({"header": "One\nTwo"}, ["Bread 2m"]),
    "only its age changed": ({"notes": ("Apple 9m", "Bread 10m")}, ["Bread 10m"]),
    # Its neighbour is now in its place, with its DOM id.
    "the note is gone": ({"notes": ("Apple 1m", "Cake 3m", "Dates 4m")}, []),
    "the note is there twice": ({"notes": ("Apple 1m", "Bread 2m", "Bread 2m")}, []),
    # Nothing on the button says which note it is: as before, nothing happens.
    "the rows carry no record": ({"record": ""}, []),
    "the list is empty": ({"notes": ()}, []),
}


@pytest.mark.parametrize("during", ["press and release", "the press", "neither"])
@pytest.mark.parametrize(("state", "acts"), CHANGES.values(), ids=CHANGES)
async def test_a_click_only_acts_on_what_it_was_aimed_at(state, acts, during) -> None:
    """Whatever the rebuild puts under the mouse instead. ``during``: what of the
    click falls into it. For ``neither`` it comes between the two."""
    async with _running(record=state.get("record", "note_id")) as (app, canvas, settle):
        app._CLICK_FRAMES = 1_000_000  # none of these may take until the limit
        at = _centre(app, "#row-1")
        if during == "neither":
            await app.send(DOWN, at=at)
            await settle()
        async with canvas.rebuilding(**state):
            if during != "neither":
                await app.send(*CLICK[: 2 if "release" in during else 1], at=at)
        if during != "press and release":
            await until(lambda: app.screen.get_widget_at(*at)[0].is_attached)
            await asyncio.sleep(0.1)  # a finger needs some frames for it
            await app.send(UP, at=at)
        await settle()
        assert app.acted == acts


@pytest.mark.parametrize(
    ("aimed_at", "before", "after"),
    [
        ("#mode", {}, {"mode": "Done"}),
        ("#move", {}, {"selected": "Bread"}),
        ("#mode", {"busy": True}, {"busy": False}),
        (
            "#row-1",
            {"notes": ("Apple", "Note1", "Note2")},
            {"notes": ("Apple", "Note2")},
        ),
    ],
    ids=[
        "it does something else",
        "it acts on something else",
        "it was disabled",
        "it is another note whose title differs in digits only",
    ],
)
async def test_a_control_that_now_means_something_else_is_not_pressed(
    aimed_at, before, after
) -> None:
    """It has the same id and the same place. For one, a double click on Select
    must not press Done."""
    async with _running(**before) as (app, canvas, settle):
        at = _centre(app, aimed_at)
        async with canvas.rebuilding(**after):
            await app.send(*CLICK, at=at)
        await settle()
        assert app.acted == []


async def test_a_dropped_click_does_not_press_what_was_pressed_before() -> None:
    """Textual still knows that button from the click before, and the release
    lands on it: the list above it got shorter."""
    async with _running() as (app, canvas, settle):
        await app.send(*CLICK, at=_centre(app, "#below"))
        await settle()
        at = _centre(app, "#row-0")
        async with canvas.rebuilding(notes=()):
            await app.send(*CLICK, at=at)
        await settle()
        assert app.query_one("#below").region.contains(*at)
        assert app.acted == ["Below"]


async def test_a_click_that_a_handler_suppressed_stays_suppressed() -> None:
    async with _running() as (app, canvas, settle):
        row, at = app.query_one("#row-1"), _centre(app, "#row-1")
        await app.send(DOWN, at=at)
        assert app._held_input is None, "a press outside a repaint is not held up"
        row.suppress_click()
        async with canvas.rebuilding():
            await app.send(UP, at=at)
        await settle()
        assert app.acted == []


async def test_input_behind_a_click_keeps_its_place() -> None:
    """Text typed after a click into the filter goes into the filter, and so does
    Backspace, which Textual looks up a moment later. Later clicks go to what was
    on screen when they were made, and the mouse ends where it is."""
    async with _running() as (app, canvas, settle):
        app.query_one("#outside").focus()
        await settle()
        filter_, cake, mode = (
            _centre(app, control) for control in ("#filter", "#row-2", "#mode")
        )
        async with canvas.rebuilding(
            notes=("New 0m", "Apple 1m", "Bread 2m", "Cake 3m")
        ):
            await app.send(*CLICK, at=filter_)
            await app.send("h", "i", "backspace")
            await app.send(*CLICK, at=mode)
            await app.send(*CLICK, at=cake)
            await app.send(events.MouseMove, at=mode)
        await settle()
        assert app.query_one("#filter", Input).value == "h"
        assert app.query_one("#outside", Input).value == ""
        assert app.acted == ["Select", "Cake 3m"]
        assert app.get_widget_at(*app.mouse_position)[0] is app.query_one("#mode")


async def test_only_a_press_counts_as_a_waiting_click() -> None:
    """A key that waits for a repaint too is dropped if the user has clicked since
    (``key_waits_for_notes_repaint``). One typed between a press and its release
    is for what was pressed, and only the release waits then."""
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#filter")
        await app.send(DOWN, at=at)
        async with canvas.rebuilding():
            await app.send(UP, at=at)
            assert app._held_input and not app.click_waits
            await app.send(DOWN, at=at)
            assert app.click_waits
            await app.send(UP, at=at)
        await settle()
        assert not app.click_waits


async def test_waiting_clicks_act_in_the_order_they_were_made() -> None:
    """``Select`` is deeper in the DOM than a row, so its message has farther to
    go: with both clicks sent at once, the row would act first."""
    async with _running() as (app, canvas, settle):
        mode, cake = _centre(app, "#mode"), _centre(app, "#row-2")
        async with canvas.rebuilding():
            await app.send(*CLICK, at=mode)
            await app.send(*CLICK, at=cake)
        await settle()
        assert app.acted == ["Select", "Cake 3m"]


@pytest.mark.parametrize("key", ["n", "space"])
@pytest.mark.parametrize("aimed_at", ["#mode", "#row-1"])
async def test_a_key_does_not_overtake_the_click_before_it(aimed_at, key) -> None:
    """The button posts ``Pressed`` only once it has handled its click. The app
    looks up a priority key (Space) at once."""
    async with _running() as (app, canvas, settle):
        at, label = _centre(app, aimed_at), app.query_one(aimed_at, Button).label
        async with canvas.rebuilding():
            await app.send(*CLICK, key, at=at)
        await settle()
        assert app.acted == [str(label), key]


async def test_input_that_comes_in_as_the_rest_is_sent_stays_behind_it() -> None:
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#filter")
        async with canvas.rebuilding():
            await app.send(*CLICK, "h", at=at)
        await until(lambda: app.focused in app.query("#filter"))
        await app.send("i")
        await settle()
        assert app.query_one("#filter", Input).value == "hi"


async def test_a_waiting_click_outside_follows_its_control() -> None:
    """The user made it on the old screen. At its place there is a row now."""
    async with _running() as (app, canvas, settle):
        bread, below = _centre(app, "#row-1"), _centre(app, "#below")
        async with canvas.rebuilding(header="One\nTwo"):
            await app.send(*CLICK, at=bread)
            await app.send(*CLICK, at=below)
        await settle()
        assert app.screen.get_widget_at(*below)[0] is app.query_one("#row-2")
        assert app.acted == ["Bread 2m", "Below"]


async def test_a_waiting_click_outside_does_not_press_a_replacement() -> None:
    """That widget did not ask for it, so nothing says what its controls mean:
    here a button that looks the same comes to the same place."""
    async with _running() as (app, canvas, settle):
        bread, below = _centre(app, "#row-1"), _centre(app, "#below")
        async with canvas.rebuilding():
            await app.send(*CLICK, at=bread)
            await app.send(*CLICK, at=below)
            await app.query_one("#below").remove()
            again = Button("Below", id="below", compact=True)
            await app.mount(again, before="#outside")
        await settle()
        assert app.screen.get_widget_at(*below)[0] is again
        assert app.acted == ["Bread 2m"]


async def test_a_waiting_click_on_an_empty_list_is_still_a_click() -> None:
    """An empty ``ListView`` counts as false, as every empty container does."""
    clicked = []

    class _Empty(ListView):
        def on_click(self) -> None:
            clicked.append(self)

    async with _running() as (app, canvas, settle):
        listing = _Empty()
        await app.mount(listing)
        await settle()
        bread = _centre(app, "#row-1")
        async with canvas.rebuilding():
            await app.send(*CLICK, at=bread)
            await app.send(*CLICK, at=listing.region.center)
        await settle()
        assert app.acted == ["Bread 2m"]
        assert clicked == [listing]


async def test_a_drag_during_a_rebuild_selects_and_lets_the_mouse_go() -> None:
    """The input takes the mouse when it handles the press. It then gets the moves
    outside it too, and gives the mouse back on the release, wherever that is."""
    async with _running(text="abcdefghij") as (app, canvas, settle):
        text, below = _centre(app, "#filter"), _centre(app, "#below")
        async with canvas.rebuilding():
            await app.send(DOWN, at=text)
            await app.send(events.MouseMove, UP, at=below)
        await settle()
        assert app.mouse_captured is None
        assert app.query_one("#filter", Input).selected_text
        await app.send(*CLICK, at=below)
        await settle()
        assert app.acted == ["Below"]


async def test_a_click_waits_for_the_last_of_several_rebuilds() -> None:
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#row-1")
        async with canvas.rebuilding():
            await app.send(DOWN, at=at)
            canvas.refresh(recompose=True)
        await settle()
        async with canvas.rebuilding():
            await app.send(UP, at=at)
        await settle()
        assert app.acted == ["Bread 2m"]


async def test_a_release_elsewhere_is_not_a_click() -> None:
    async with _running() as (app, canvas, settle):
        await app.send(DOWN, at=_centre(app, "#row-1"))
        await settle()
        async with canvas.rebuilding():
            pass
        await settle()
        await app.send(UP, at=_centre(app, "#row-2"))
        await settle()
        assert app.acted == []


class _Dialog(ModalScreen):
    AUTO_FOCUS = ""
    CSS = "_Dialog Button { width: 100%; height: 100%; }"

    def compose(self) -> ComposeResult:
        yield Button("Delete")


async def test_a_dialog_gets_no_click_that_was_aimed_at_the_list() -> None:
    """It opened over the list while the click waited. Nor does the list get it,
    then or later."""
    async with _running() as (app, canvas, settle):
        at = _centre(app, "#row-1")
        async with canvas.rebuilding():
            await app.send(*CLICK, at=at)
            await app.push_screen(_Dialog())
            delete = app.screen.query_one(Button)
            await until(lambda: delete.region.contains(*at))
        await settle()
        assert app.focused is None, "a press focuses what it hits"
        app.pop_screen()
        await settle()
        assert app.acted == []


async def test_a_rebuild_that_hangs_does_not_block_input_for_good() -> None:
    """However many clicks wait, they wait as long as one."""
    async with _running() as (app, canvas, settle):
        app._CLICK_FRAMES, looked = 30, []
        look = app._send_held_input

        async def counted() -> None:
            looked.append(1)
            await look()

        app._send_held_input = counted
        app.query_one("#outside").focus()
        await settle()
        rows = [_centre(app, f"#row-{index}") for index in range(3)]
        async with canvas.rebuilding():
            for at in rows:
                await app.send(*CLICK, at=at)
            await app.send("x")
            await until(
                lambda: app.query_one("#outside", Input).value == "x", timeout=20
            )
        await settle()
        assert app.acted == []
        assert 30 < len(looked) < 60


async def test_a_rebuild_that_never_begins_only_delays_a_click() -> None:
    async with _running() as (app, canvas, settle):
        app._CLICK_FRAMES = 5
        canvas._recompose_required = True
        await app.send(*CLICK, at=_centre(app, "#row-1"))
        await settle()
        assert app.acted == ["Bread 2m"]


async def test_an_app_that_quits_drops_a_waiting_click() -> None:
    async with _running() as (app, canvas, _settle):
        at = _centre(app, "#row-1")
        async with canvas.rebuilding():
            await app.send(*CLICK, at=at)
            assert app._held_input
    # Its timer can still fire while the app closes, with no screen left.
    await app._send_held_input()
    assert app.acted == []


async def test_a_widget_that_did_not_ask_for_it_behaves_as_before() -> None:
    """Nothing waits, and the press that crashes Textual is still dropped."""
    async with _running(RECOMPOSE_KEEPS_CLICKS=False) as (app, canvas, settle):
        for aimed_at in ("#row-1", "#filter"):
            at = _centre(app, aimed_at)
            async with canvas.rebuilding():
                await app.send(*CLICK, at=at)
                assert getattr(app, "_held_input", None) is None
            await settle()
        assert app.acted == []
        assert app.is_running
