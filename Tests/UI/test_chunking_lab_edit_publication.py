"""The edit consumer must publish after competing same-session status renders."""

import asyncio
import json
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from textual import events
from textual.widgets import Button, Input, OptionList, Select, Static, TextArea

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
                await screen._settle_edits()  # The held key would stop drain_edits.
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
                await screen._settle_edits()  # The held key would stop drain_edits.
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
        if isinstance(message, (Input.Changed, Select.Changed, TextArea.Changed)):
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
    await screen._settle_edits()  # A change still held would stop drain_edits.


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


def b_draft(session):
    return next(c["draft"] for c in session.candidates.values() if c["role"] == "B")


def saved_session(screen):
    """The recovery checkpoint, read from disk as the next start would."""
    from tldw_chatbook.DB.Chunking_Lab_DB import CheckpointStore

    profile = screen.coordinator.session.profile_key
    store = CheckpointStore(Path(profile) / "chunking_lab.sqlite3", profile)
    try:
        return store.load()[0]
    finally:
        store.close()


@pytest.mark.asyncio
@private_profile_test
async def test_leaving_saves_an_edit_still_on_its_way(request, monkeypatch):
    """Leaving must wait for a change that has not reached the screen yet.

    It saved the draft without the change, and dropped it when it arrived during
    that save (TASK-47541).
    """
    from tldw_chatbook.UI.Chunking_Lab_Modules.sample_region import SampleRegion

    async with mounted_lab() as (host, screen, pilot):
        configure = await show_configure(host, screen, pilot)
        name = configure.query_one("#lab-name", Input)

        async def saved():
            session = await asyncio.to_thread(saved_session, screen)
            draft = b_draft(session)
            return {
                "name": draft["record_fields"].get("name", ""),
                "method": json.loads(draft["parsed_json"])["chunking"]["method"],
                "sample-text": session.samples[session.view["sample_hash"]]["text"],
                "json": draft["raw_json"],
            }

        async def saved_with_held_change(field_name, value):
            """Leave while this field's change is held; what was saved of it."""
            field = screen.query_one(f"#lab-{field_name}")
            region = (
                screen.query_one(SampleRegion)
                if field_name == "sample-text"
                else configure
            )
            with held_changes(monkeypatch, region) as held:
                if isinstance(field, TextArea):
                    field.load_text(value)
                else:
                    field.value = value
                await until(lambda: held, f"{field_name} never changed", 10)
                leaving = asyncio.create_task(screen.confirm_navigation())
                # Leaving is done well within this if it does not wait. The autosave
                # may still write the change later, which does not count.
                await asyncio.wait({leaving}, timeout=0.5)
                waited = not leaving.done()
            for change in held:
                region.post_message(change)
            assert await asyncio.wait_for(leaving, 10)
            return waited and (await saved())[field_name]

        late = {
            "name": "late",
            "method": "fixed_size",
            "sample-text": "late text",
            "json": '{"broken":',
        }
        assert {
            field_name: await saved_with_held_change(field_name, value)
            for field_name, value in late.items()
        } == late

        # The user has pressed this key, but not even the field has handled it.
        name.post_message(events.Key("!", "!"))
        assert await screen.confirm_navigation()
        assert (await saved())["name"] == "late!"


@pytest.mark.asyncio
@private_profile_test
async def test_run_captures_an_edit_still_on_its_way(request, monkeypatch):
    """Run took its snapshot without a change that was still on its way."""
    async with mounted_lab() as (host, screen, pilot):
        await type_initial_sample(screen, pilot)
        region = await show_configure(host, screen, pilot)
        with held_changes(monkeypatch, region) as held:
            region.query_one("#lab-max-size", Input).value = "3"
            await until(lambda: held, "the change was never posted", 10)
            running = asyncio.create_task(screen.run_candidates())
            # A Run that does not wait has recorded its recipe well within this.
            await asyncio.wait({running}, timeout=0.5)
        (change,) = held
        region.post_message(change)
        await until(lambda: screen.coordinator.session.batch, "Run never started", 10)
        (captured,) = screen.coordinator.session.batch["requests"].values()
        await screen.coordinator.cancel()
        await running
        recipe = json.loads(captured["recipe"]["authored_json"])
        assert recipe["chunking"].get("config", {}).get("max_size") == 3


@pytest.mark.asyncio
@private_profile_test
async def test_an_edit_that_does_not_arrive_is_reported_and_leaving_still_works(
    request, monkeypatch
):
    """The wait has a limit: say why nothing happened, and never trap the user."""
    from tldw_chatbook.UI.Screens import chunking_lab_screen as module

    monkeypatch.setattr(module, "EDIT_WAIT_TURNS", 5, raising=False)
    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)
        name = region.query_one("#lab-name", Input)
        message = screen.query_one("#lab-message", Static)
        with held_changes(monkeypatch, region) as held:
            name.focus()
            await pilot.pause()
            name.value = "late"
            region.query_one("#lab-tags", Input).value = "late"
            await until(lambda: len(held) == 2, "a change was never posted", 10)

            screen.query_one("#lab-run", Button).press()
            await until(
                lambda: "nothing was done" in str(message.content),
                "Run never said why it did not start",
                10,
            )
            assert "(Name, Tags)" in str(message.content)
            assert screen.coordinator.session.batch is None
            # Once the last autosave is reported, nothing else repaints the Lab.
            status = screen.query_one("#lab-status", Static)
            await until(
                lambda: str(status.content) == "Saved locally", "never saved", 10
            )
            await settle_lab(host, screen, pilot)

            drain = screen.drain_edits

            async def drain_after_a_render(*told):
                """An autosave reports while leaving waits, which locks the fields."""
                await screen._refresh_session()
                assert region.disabled
                await drain(*told)

            with monkeypatch.context() as patch:
                patch.setattr(screen, "drain_edits", drain_after_a_render)
                assert not await screen.confirm_navigation()
            assert "leave again" in str(message.content)
            # A second Escape during that wait is queued and comes now, unread.
            assert not await screen.confirm_navigation()
            await until(lambda: not region.disabled, "the fields stayed locked", 10)
            assert name.value == "late"
            # Told to edit the field once more, the user can type on at once.
            await until(lambda: screen.focused is name, "the field lost the focus", 10)
            assert name.selection.is_empty, "the next key would replace the text"

        # Only the tags arrive. Told about both, the user can leave without the
        # name, at once. No other action can.
        late_name, late_tags = held
        await changes_applied(screen, 1, partial(region.post_message, late_tags))
        await asyncio.sleep(module.REFUSAL_READ_SECONDS + 0.1)
        with pytest.raises(TimeoutError):
            await screen.run_candidates()
        with monkeypatch.context() as patch:
            patch.setattr(module, "EDIT_WAIT_TURNS", 10_000)
            assert await asyncio.wait_for(screen.confirm_navigation(), 10)
        # Cancel, Retry and teardown must not wait for it or fail over it.
        await screen._action("lab-cancel")
        await screen._action("lab-retry")
        await screen.on_unmount()

        # A newer change to the same field is not one the user was told about.
        with held_changes(monkeypatch, region) as newer:
            name.value = "later"
            await until(lambda: newer, "the change was never posted", 10)
            assert not await screen.confirm_navigation()
        for change in (late_name, *newer):
            await changes_applied(screen, 1, partial(region.post_message, change))
        assert b_draft(screen.coordinator.session)["record_fields"]["name"] == "later"


@pytest.mark.asyncio
@private_profile_test
async def test_every_action_stops_for_a_late_change_but_recovery_export(
    request, monkeypatch, tmp_path
):
    """Each action waits for itself, so each could lose its wait unnoticed."""
    from Tests.UI.test_chunking_lab_recovery_flow import wait_for_dialog
    from tldw_chatbook.UI.Screens import chunking_lab_screen as module

    monkeypatch.setattr(module, "EDIT_WAIT_TURNS", 5)
    template, recovery = tmp_path / "template.json", tmp_path / "recovery.json"
    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)
        saving = asyncio.create_task(screen._save("B"))
        dialog = await wait_for_dialog(host, pilot)
        with held_changes(monkeypatch, region) as held:
            region.query_one("#lab-name", Input).value = "unsent"
            await until(lambda: held, "the change was never posted", 10)
            actions = {
                "accepted Save dialog": saving,
                "Run B": screen.run_candidates(),
                "Run both": screen.run_candidates(True),
                "Pin": screen._pin(),
                "Save": screen._save("B"),
                "save_candidate": screen.save_candidate("B"),
                "menu": screen._menu_action("undo-restore"),
                "file": screen.file_operation(
                    "export-template", {"path": str(template)}
                ),
            }
            dialog.query_one("#dialog-accept", Button).press()
            outcome = {}
            for name, action in actions.items():
                task = asyncio.ensure_future(action)
                await asyncio.wait({task}, timeout=5)
                if task.done():
                    outcome[name] = type(task.exception()).__name__
                else:
                    outcome[name] = "went on"
                    task.cancel()
            assert outcome == dict.fromkeys(actions, "TimeoutError")
            assert not template.exists()

            # The way out when saving fails too: it says what the file lacks.
            exporting = asyncio.create_task(screen._menu_action("export-recovery"))
            dialog = await wait_for_dialog(host, pilot)
            dialog.query_one("#dialog-path", Input).value = str(recovery)
            dialog.query_one("#dialog-accept", Button).press()
            await asyncio.wait_for(exporting, 10)
            message = str(screen.query_one("#lab-message", Static).content)
            assert "without your last change (Name)" in message
            assert "unsent" not in recovery.read_text(encoding="utf-8")


@pytest.mark.asyncio
@private_profile_test
async def test_the_message_line_follows_a_late_change(request, monkeypatch):
    """It says that the Lab waits, and stops asking for an edit that has arrived."""
    from Tests.UI.test_chunking_lab_recovery_flow import wait_for_dialog
    from tldw_chatbook.UI.Chunking_Lab_Modules.dialogs import LabDialog
    from tldw_chatbook.UI.Screens import chunking_lab_screen as module

    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)
        name = region.query_one("#lab-name", Input)
        message = screen.query_one("#lab-message", Static)
        message.update("Review the restored draft")
        with held_changes(monkeypatch, region) as held:
            name.value = "late"
            await until(lambda: held, "the change was never posted", 10)
            # Nothing seems to happen, so the user presses Save again.
            saving = {asyncio.create_task(screen._save("B")) for _ in range(2)}
            await until(
                lambda: "Waiting for your last change" in str(message.content),
                "the Lab never said that it waits",
                10,
            )
        region.post_message(held[0])
        dialog = await wait_for_dialog(host, pilot)
        await asyncio.wait(saving, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert [type(shown) for shown in host.screen_stack].count(LabDialog) == 1
        assert str(message.content) == "Review the restored draft"
        await screen._menu_action("clear")
        assert "Clear local recovery?" in str(message.content)
        dialog.dismiss(None)
        await asyncio.wait_for(asyncio.gather(*saving), 10)

        async def fail_behind_another_dialog(*_args, **_kwargs):
            await host.push_screen(LabDialog("Another action", ""))
            raise ValueError("the name is taken")

        with monkeypatch.context() as patch:
            patch.setattr(screen, "save_candidate", fail_behind_another_dialog)
            failing = asyncio.create_task(screen._save("B"))
            dialog = await wait_for_dialog(host, pilot)
            dialog.query_one("#dialog-accept", Button).press()
            await asyncio.wait_for(failing, 10)
        assert str(message.content) == "the name is taken"
        await host.pop_screen()

        monkeypatch.setattr(module, "EDIT_WAIT_TURNS", 5)
        monkeypatch.setattr(module, "REFUSAL_READ_SECONDS", 1000)
        with held_changes(monkeypatch, region) as held:
            name.value = "later"
            await until(lambda: held, "the change was never posted", 10)
            assert not await screen.confirm_navigation()
            assert "(Name)" in str(message.content)
        await changes_applied(screen, 1, partial(region.post_message, held[0]))
        assert "has reached the draft now" in str(message.content)
        # There is nothing left to warn about, so leaving works at once.
        assert await screen.confirm_navigation()


@pytest.mark.asyncio
@private_profile_test
async def test_keys_do_nothing_while_the_fields_are_locked_or_hidden(
    request, monkeypatch
):
    """A locked field loses the focus; once hidden, it must not get it back."""
    async with mounted_lab() as (host, screen, pilot):
        editor = await type_initial_sample(screen, pilot)
        await settle_lab(host, screen, pilot)
        assert screen.focused is editor
        screen._leaving = True
        await screen._refresh_session()
        await until(lambda: screen.focused is None, "the lock kept the focus", 10)
        assert not screen.check_action("lab_save", ())
        screen.action_focus_next_workbench_pane()
        await settle_lab(host, screen, pilot)
        assert not editor.parent.display
        screen._leaving = False
        await screen._refresh_session()
        await until(lambda: not screen._locked_focus, "the fields stayed locked", 10)
        await pilot.press("z")
        assert (screen.focused, editor.text) == (None, "x")
        assert screen.check_action("lab_save", ())

        # From here only the test and Run render: an autosave event would, too.
        await screen._settle_edits()
        screen._unsubscribe()
        await settle_lab(host, screen, pilot)

        async def refuse_after_a_locking_render(_ids):
            screen.set_focus(screen.query_one("#lab-show-sample", Button))
            screen._leaving = True
            await screen._refresh_session()
            # Only a field keeps its letters: S after a click on a button still works.
            assert screen._locked_focus and screen.check_action("lab_save", ())
            screen._leaving = False
            raise ValueError("refused")

        monkeypatch.setattr(screen.coordinator, "run", refuse_after_a_locking_render)
        with pytest.raises(ValueError, match="refused"):
            await screen.run_candidates()
        await until(lambda: not screen._locked_focus, "the fields stayed locked", 10)


@pytest.mark.asyncio
@private_profile_test
async def test_an_edit_made_while_leaving_survives_a_refused_leave(
    request, monkeypatch
):
    """The Lab dropped it but called it handled, so the next render wiped it."""
    async with mounted_lab() as (host, screen, pilot):
        region = await show_configure(host, screen, pilot)
        name = region.query_one("#lab-name", Input)

        async def save_fails_after_a_late_key():
            name.value = "late"
            await until(
                lambda: screen._editor_input_revisions.get(name.id) == name.revision,
                "the change never reached the Lab",
                10,
            )
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(screen.coordinator, "cancel", save_fails_after_a_late_key)
            assert not await screen.confirm_navigation()
        await screen.drain_edits()
        await screen._refresh_session()
        drafted = b_draft(screen.coordinator.session)["record_fields"].get("name", "")
        assert (name.value, drafted) == ("late", "late")
