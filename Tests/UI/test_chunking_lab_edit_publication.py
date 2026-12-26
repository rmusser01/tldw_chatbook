"""The edit consumer must publish after competing same-session status renders."""

import asyncio
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from types import SimpleNamespace

import pytest
from textual.widgets import Input, OptionList, Select, Static, TextArea

from Tests.private_profile import private_profile_test
from Tests.UI.removal_window import until
from Tests.UI.test_chunking_lab_sample_import_drafts import (
    entered_read,
    mounted_lab,
    sample,
)
from Tests.UI.test_chunking_lab_screen import settle_lab


@contextmanager
def held_final_refresh(monkeypatch, screen, ordering=None):
    """Order real off-loop preparation without changing its publication gates."""
    from tldw_chatbook.UI.Screens import chunking_lab_screen as module

    gate = SimpleNamespace(
        entered=threading.Event(),
        release=threading.Event(),
        worker_entered=threading.Event(),
        worker_release=threading.Event(),
        worker_completed=asyncio.Event(),
    )
    owned = ContextVar("lab_owned_refresh", default=False)
    refresh, validate = screen._refresh_session, module._validation

    def validation(draft):
        if owned.get() and not gate.entered.is_set():
            gate.entered.set()
            assert gate.release.wait(10), "final preparation was not released"
        elif (
            not owned.get()
            and gate.entered.is_set()
            and (ordering == "pending-worker" or not gate.release.is_set())
        ):
            # Hold every later status preparation too; none may rescue the echo.
            gate.worker_entered.set()
            if ordering == "pending-worker":
                gate.release.set()
                assert gate.worker_release.wait(
                    10
                ), "status preparation was not released"
        return validate(draft)

    async def ordered_refresh(*, edit_complete=False):
        token = owned.set(edit_complete)
        try:
            await refresh(edit_complete=edit_complete)
            if not edit_complete and gate.worker_entered.is_set():
                gate.worker_completed.set()
                if ordering == "worker-first":
                    gate.release.set()
        finally:
            owned.reset(token)

    with monkeypatch.context() as patch:
        patch.setattr(module, "_validation", validation)
        patch.setattr(screen, "_refresh_session", ordered_refresh)
        try:
            yield gate
        finally:
            gate.release.set()
            gate.worker_release.set()


async def type_initial_sample(screen, pilot):
    editor = screen.query_one("#lab-sample-text", TextArea)
    editor.focus()
    await pilot.press("x")
    await pilot.pause()
    await screen.drain_edits()
    assert editor.text == sample(screen)["text"] == "x"
    assert screen.coordinator.session.undo[-1]["sample"]["text"] == ""
    return editor


@pytest.mark.asyncio
@pytest.mark.parametrize("ordering", ["pending-worker", "worker-first"])
@private_profile_test
async def test_undo_publishes_after_competing_status_preparation(
    request, monkeypatch, ordering
):
    from tldw_chatbook.Chunking import lab_state

    async with mounted_lab() as (host, screen, pilot):
        editor = await type_initial_sample(screen, pilot)
        await settle_lab(host, screen, pilot)
        with held_final_refresh(monkeypatch, screen, ordering) as gate:
            screen.queue_edit(lab_state.undo_edit)
            await entered_read(gate.entered)
            await entered_read(gate.worker_entered)
            await screen.drain_edits()
            # Canonical Undo must remain correct independently of its visible echo.
            assert sample(screen)["text"] == ""
            assert screen.coordinator.session.undo == ()
            assert editor.text == ""
        # The configure fields too: a status render that is ready first skips them.
        name = screen.query_one("#lab-name", Input)
        await changes_applied(screen, 1, partial(setattr, name, "value", "1"))
        await settle_lab(host, screen, pilot)
        with held_final_refresh(monkeypatch, screen, ordering) as gate:
            screen.queue_edit(lab_state.undo_edit)
            await entered_read(gate.entered)
            await entered_read(gate.worker_entered)
            await screen.drain_edits()
            assert name.value == "", "Undo left the field unchanged"


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["held", "delivered"])
@private_profile_test
async def test_final_preparation_preserves_newer_keyboard_input(
    request, monkeypatch, delivery
):
    from tldw_chatbook.Chunking import lab_state

    async with mounted_lab() as (host, screen, pilot):
        editor = await type_initial_sample(screen, pilot)
        parent_entered, parent_release = asyncio.Event(), asyncio.Event()

        async def hold_parent():
            parent_entered.set()
            await asyncio.wait_for(parent_release.wait(), 10)

        with held_final_refresh(monkeypatch, screen) as gate:
            screen.queue_edit(lab_state.undo_edit)
            await entered_read(gate.entered)
            assert sample(screen)["text"] == ""
            await pilot.press("home")
            key = None
            try:
                if delivery == "held":
                    screen.call_next(hold_parent)
                    await asyncio.wait_for(parent_entered.wait(), 3)
                key = asyncio.create_task(pilot.press("y"))
                async with asyncio.timeout(3):
                    while editor.text != "yx":
                        await asyncio.sleep(0.01)
                if delivery == "held":
                    assert editor.revision != screen._sample_input_revision
                else:
                    await key
                    assert screen._edits
                gate.release.set()
                await screen.drain_edits()
                assert editor.text == "yx"
                if delivery == "held":
                    assert sample(screen)["text"] == ""
                parent_release.set()
                await key
                await pilot.pause()
                await screen.drain_edits()
                assert editor.text == sample(screen)["text"] == "yx"
            finally:
                parent_release.set()
                gate.release.set()
                if key is not None:
                    await key


@pytest.mark.asyncio
@private_profile_test
async def test_status_refresh_stays_live_during_final_preparation(request, monkeypatch):
    from tldw_chatbook.Chunking import lab_state
    from tldw_chatbook.UI.Chunking_Lab_Modules.sample_region import SampleRegion

    async with mounted_lab() as (host, screen, pilot):
        await type_initial_sample(screen, pilot)
        entered, release = asyncio.Event(), asyncio.Event()

        async def guarded_operation():
            entered.set()
            await asyncio.wait_for(release.wait(), 10)

        with held_final_refresh(monkeypatch, screen) as gate:
            screen.queue_edit(lab_state.undo_edit)
            await entered_read(gate.entered)
            guarded = asyncio.create_task(screen.coordinator._guard(guarded_operation))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                async with asyncio.timeout(3):
                    while not screen.query_one(SampleRegion).disabled:
                        await asyncio.sleep(0.01)
                assert not screen._edit_task.done()
                # Real autosave also completes while the final authoring echo waits.
                await screen.coordinator._writer.flush()
                async with asyncio.timeout(3):
                    while not str(
                        screen.query_one("#lab-status", Static).content
                    ).startswith("Saved locally"):
                        await asyncio.sleep(0.01)
                assert screen.coordinator.guarded
            finally:
                release.set()
                gate.release.set()
                await guarded
            await screen.drain_edits()
            await settle_lab(host, screen, pilot)
            assert not screen.query_one(SampleRegion).disabled


@pytest.mark.asyncio
@private_profile_test
async def test_final_sample_echo_preserves_queued_configuration_keys(
    request, monkeypatch
):
    from tldw_chatbook.Chunking import lab_state

    async with mounted_lab() as (host, screen, pilot):
        await type_initial_sample(screen, pilot)
        screen.query_one("#lab-show-configure").press()
        await pilot.pause()
        await screen.drain_edits()
        await settle_lab(host, screen, pilot)
        name = screen.query_one("#lab-name", Input)
        name.focus()
        await pilot.press("end")
        await pilot.pause()
        initial = name.value
        parent_entered, parent_release = asyncio.Event(), asyncio.Event()

        async def hold_parent():
            parent_entered.set()
            await asyncio.wait_for(parent_release.wait(), 10)

        with held_final_refresh(monkeypatch, screen) as gate:
            keys = []
            try:
                screen.queue_edit(lab_state.undo_edit)
                await entered_read(gate.entered)
                await asyncio.wait_for(gate.worker_completed.wait(), 5)
                screen.call_next(hold_parent)
                await asyncio.wait_for(parent_entered.wait(), 3)
                inputs = screen._input_generation
                keys.append(asyncio.create_task(pilot.press("y")))
                async with asyncio.timeout(3):
                    while name.value != initial + "y":
                        await asyncio.sleep(0.01)
                assert screen._input_generation == inputs
                assert not screen._edits  # The accepted key's parent delivery is held.
                gate.release.set()
                await screen.drain_edits()
                second_expected = name.value + "z"
                keys.append(asyncio.create_task(pilot.press("z")))
                async with asyncio.timeout(3):
                    while name.value != second_expected:
                        await asyncio.sleep(0.01)
                parent_release.set()
                await asyncio.gather(*keys)
                await pilot.pause()
                await screen.drain_edits()
                await settle_lab(host, screen, pilot)
                canonical = screen.coordinator.session.candidates[screen._b_id()][
                    "draft"
                ]["record_fields"]["name"]
                assert name.value == canonical == initial + "yz"
            finally:
                parent_release.set()
                gate.release.set()
                await asyncio.gather(*keys, return_exceptions=True)


@pytest.mark.asyncio
@private_profile_test
async def test_status_preparation_preserves_unhandled_json_input(request):
    """A render must not replace JSON text whose Changed is not handled yet.

    The editor's Changed handler reads ``text_area.text`` when it runs, so a
    render that reloads the draft first turns the user's newer JSON into the old
    draft: the edit is lost (TASK-47537; #4258's lane, 2026-12-17).
    """
    from tldw_chatbook.UI.Chunking_Lab_Modules.editor_region import EditorRegion

    async with mounted_lab() as (host, screen, pilot):
        await settle_lab(host, screen, pilot)
        region = screen.query_one(EditorRegion)
        editor = region.query_one("#lab-json", TextArea)
        held, release = asyncio.Event(), asyncio.Event()

        async def hold_region():
            held.set()
            await asyncio.wait_for(release.wait(), 10)

        region.call_next(hold_region)
        try:
            await entered_read(held)
            editor.load_text('{"broken":')
            await screen._refresh_session()
            assert editor.text == '{"broken":'
        finally:
            release.set()
        await pilot.pause()
        await screen.drain_edits()
        draft = next(
            c["draft"]
            for c in screen.coordinator.session.candidates.values()
            if c["role"] == "B"
        )
        assert draft["raw_json"] == '{"broken":'
        # Only present() disables the controls on a parse error: a guard that
        # never reopens would leave them enabled (review of #4258).
        assert screen.query_one("#lab-max-size", Input).disabled


#: Every configure Input. The method picker and the JSON editor have their own tests.
TYPED_FIELDS = (
    "name",
    "description",
    "tags",
    "max-size",
    "overlap",
    "language",
    "preserve",
    "min-size",
)


async def show_configure(host, screen, pilot):
    from tldw_chatbook.UI.Chunking_Lab_Modules.editor_region import EditorRegion

    screen.query_one("#lab-show-configure").press()
    await pilot.pause()
    await screen.drain_edits()
    await settle_lab(host, screen, pilot)
    return screen.query_one(EditorRegion)


@contextmanager
def held_changes(monkeypatch, region):
    """Keep each field's Changed from the region, in order, for the test to post."""
    post, held = region.post_message, []

    def hold(message):
        if isinstance(message, (Input.Changed, Select.Changed)):
            held.append(message)
            return True
        return post(message)

    with monkeypatch.context() as patch:
        patch.setattr(region, "post_message", hold)
        yield held


async def changes_applied(screen, count, post):
    """Run ``post``, then wait until its ``count`` changes are in the draft."""
    expected = screen._input_generation + count
    post()
    await until(
        lambda: screen._input_generation >= expected,
        "a change never reached the Lab",
        10,
    )
    await screen.drain_edits()


@pytest.mark.asyncio
@private_profile_test
async def test_render_keeps_field_input_whose_change_is_not_handled_yet(
    request, monkeypatch
):
    """A render must not put the draft's old value over newer field input.

    It did until the change had reached the screen, so the next key built on the
    old value: "1" then "2" left "2" (TASK-47538; #4461's lane 9, 2026-12-25).
    """
    from tldw_chatbook.Chunking import lab_state

    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)

        async def typed_over_renders(name):
            """Type "12" with renders in between; what the field showed each time."""
            field = region.query_one(f"#lab-{name}", Input)
            field.focus()
            await pilot.pause()
            with held_changes(monkeypatch, region) as held:
                await pilot.press("1")
                await until(lambda: len(held) == 1, f"{name} never took a key", 10)
                await screen._refresh_session()
                shown = [field.value]
                await pilot.press("2")
                await until(lambda: len(held) == 2, f"{name} never took a key", 10)
                shown.append(field.value)
            # Handling the first key must not let a render drop the second.
            for change in held:
                await changes_applied(screen, 1, partial(region.post_message, change))
                await screen._refresh_session()
                shown.append(field.value)
            # Undo is a render that is meant to change the field.
            screen.queue_edit(lab_state.undo_edit)
            await until(lambda: field.value == "1", f"Undo never repainted {name}", 10)
            return shown

        shown = {name: await typed_over_renders(name) for name in TYPED_FIELDS}
        assert shown == {name: ["1", "12", "12", "12"] for name in TYPED_FIELDS}


@pytest.mark.asyncio
@private_profile_test
async def test_render_keeps_a_method_choice_that_is_not_handled_yet(
    request, monkeypatch
):
    """A render must not reset the open list's row, nor the method just chosen."""
    from tldw_chatbook.Chunking import lab_state

    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)
        method = region.query_one("#lab-method", Select)
        rows = method.query_one(OptionList)
        method.focus()
        await pilot.pause()
        with held_changes(monkeypatch, region) as held:
            await pilot.press("enter")
            # An arrow key that comes before the open list has focus does nothing.
            await until(lambda: rows.has_focus, "the list never opened", 10)
            await pilot.press("down")
            await until(lambda: rows.highlighted == 1, "the list never moved", 10)
            await screen._refresh_session()
            assert rows.highlighted == 1, "the open list lost its row"
            await pilot.press("enter")
            await until(lambda: held, "the choice was never posted", 10)
            await screen._refresh_session()
            assert method.value == "fixed_size", "the choice was reset"
        (change,) = held
        await changes_applied(screen, 1, partial(region.post_message, change))
        await screen._refresh_session()
        assert method.value == "fixed_size"
        # Undo is a render that is meant to change the method.
        screen.queue_edit(lab_state.undo_edit)
        await until(
            lambda: method.value == "words", "Undo never repainted the method", 10
        )


@pytest.mark.asyncio
@private_profile_test
async def test_restore_and_its_undo_repaint_every_configure_field(request, monkeypatch):
    """Keeping newer input must not stop a render that is meant to replace it."""
    from tldw_chatbook.Chunking.lab_recovery import export_recovery

    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)

        def shown():
            return {
                name: region.query_one(f"#lab-{name}").value
                for name in (*TYPED_FIELDS, "method")
            }

        def enter(values):
            for name, value in values.items():
                region.query_one(f"#lab-{name}").value = value

        saved = {**dict.fromkeys(TYPED_FIELDS, "5"), "method": "words"}
        typed = {**dict.fromkeys(TYPED_FIELDS, "7"), "method": "fixed_size"}
        await changes_applied(
            screen, len(TYPED_FIELDS), lambda: enter(dict.fromkeys(TYPED_FIELDS, "5"))
        )
        payload = export_recovery(screen.coordinator.session)
        await changes_applied(screen, len(typed), lambda: enter(typed))
        await until(lambda: shown() == typed, "the typed values never settled", 10)

        await screen.coordinator.replace_recovery(payload)
        await until(lambda: shown() == saved, "Restore never repainted the fields", 10)
        await screen.coordinator.undo_restore()
        await until(lambda: shown() == typed, "Its undo never repainted the fields", 10)

        # A change still on its way holds the render back only until it is handled.
        with held_changes(monkeypatch, region) as held:
            enter({"name": "late"})
            await until(lambda: held, "the late change was never posted", 10)
            await screen.coordinator.replace_recovery(payload)
            await screen._refresh_session()
            assert shown()["name"] == "late"
        (change,) = held
        await changes_applied(screen, 1, partial(region.post_message, change))
        await until(
            lambda: shown() == {**saved, "name": "late"},
            "the restored fields never followed the late change",
            10,
        )
