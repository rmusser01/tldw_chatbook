"""Ctrl+Q under a modal that is mid-operation, or holding a generated video.

TASK-33622.15, the residue of TASK-33622.10's review. Ctrl+Q is a priority
binding, so the quit flow runs while any modal is open and asks each modal's
``confirm_quit`` first. Three kinds of modal still lost work that way:

* Modals that REFUSE to close while an operation runs -- the fork dialog while
  it commits, the capture-policy and trace-privacy dialogs while they apply,
  the project-skills offer mid-import. Escape is refused there, but they had
  no ``confirm_quit``, so Ctrl+Q quit straight past the operation. Now Ctrl+Q
  says the dialog is still working and stays; once the operation settles, the
  next Ctrl+Q quits as usual. Pressed again while it still runs, Ctrl+Q asks
  whether to quit anyway, so an operation that never settles (a stuck Watchlists
  bulk-sources batch, driven here) cannot make the app impossible to quit.
* The generated video's Save-to-disk picker and its Replace confirmation.
  The capacity choice that asks "Discard generated video and quit?" is
  already closed by then, so the quit walk found no hook and the video was
  lost without a word. Both now ask the same question.
* The profile interview's Leave > Discard. While the discard ran, Ctrl+Q
  still asked "Discard interview and quit?"; a discard finishing under that
  prompt had its close refused (the interview was covered) and never
  retried, leaving the screen open and busy over a discarded draft.

Every test drives the real ``TldwCli`` and presses the real key. The
irreversible shutdown is replaced by a recorder, as in
``test_app_quit_under_modal.py``.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
import threading

import pytest
from textual.widgets import Button

from Tests.Chat.test_response_rules_runtime import native as _native_fixture
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_app_quit_under_modal import (
    _dialogs_titled,
    _HooklessModal,
    _mounted_console,
    _quit_dialogs,
    _until,
)
from Tests.UI.test_console_native_chat_flow import _configure_native_ready_console
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

pytestmark = [pytest.mark.bootstrap_profile, pytest.mark.asyncio]

# The real response-rule runtime over a temp store (TASK-38747's rule test).
native = _native_fixture

#: What the walk says when a modal is still working (TASK-33622.15).
_STILL_WORKING = "Quit again once it finishes."


def _recording_cleanup(app, monkeypatch) -> list[bool]:
    """Replace the irreversible shutdown with a recorder; return its record."""
    cleanups: list[bool] = []

    async def _record_cleanup() -> None:
        cleanups.append(True)

    monkeypatch.setattr(app, "_run_approved_quit_cleanup", _record_cleanup)
    return cleanups


def _still_working_notices(app) -> list[str]:
    return [
        note.message for note in app._notifications if _STILL_WORKING in note.message
    ]


async def _click_when_shown(app, pilot, selector: str) -> bool:
    """Click ``selector`` on the top screen once it is laid out.

    A just-pushed prompt is on the stack before its buttons are placed, and
    Pilot aims at the widget's region, which is empty until then: a click
    made that early lands on the backdrop and answers nothing.

    Args:
        app: The running app.
        pilot: Its pilot.
        selector: The button to click on the top screen.

    Returns:
        Pilot's answer: whether the click landed on that widget.
    """

    def shown() -> bool:
        found = app.screen.query(selector)
        return bool(found) and found.first().region.area > 0

    await _until(pilot, shown, f"{selector} to be shown", timeout=5.0)
    return await pilot.click(selector)


async def _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, what: str) -> None:
    """Ctrl+Q over ``modal`` mid-operation stays, and says it is still working.

    Args:
        app: The running app.
        pilot: Its pilot.
        modal: The modal whose operation is in flight.
        cleanups: Filled by the stand-in for the irreversible shutdown.
        what: Words the still-working notice must name.
    """
    await pilot.press("ctrl+q")
    await _until(
        pilot,
        lambda: bool(_still_working_notices(app)) or bool(cleanups),
        f"Ctrl+Q over {type(modal).__name__} mid-operation to answer",
        timeout=5.0,
    )
    assert cleanups == [], (
        f"Ctrl+Q quit straight past {type(modal).__name__} while its "
        "operation was still in flight"
    )
    notices = _still_working_notices(app)
    assert len(notices) == 1 and what in notices[0].lower(), notices
    await _until(
        pilot,
        lambda: app._quit_in_progress is False,
        "the quit guard to clear after the still-working answer",
        timeout=5.0,
    )
    assert app.screen is modal
    assert not _quit_dialogs(app)
    assert not [
        screen for screen in app.screen_stack if isinstance(screen, ConfirmationDialog)
    ], "a still-working modal must not raise a quit prompt"
    assert app._shutting_down is False
    assert app.is_running


async def _assert_ctrl_q_quits(app, pilot, cleanups, what: str) -> None:
    await pilot.press("ctrl+q")
    await _until(pilot, lambda: cleanups == [True], what, timeout=5.0)


# --- Modals that refuse to close mid-operation (AC #1) -----------------------


async def test_ctrl_q_waits_for_a_fork_that_is_committing(monkeypatch):
    """Escape is refused while a fork commits; Ctrl+Q must not quit past it."""
    from Tests.UI.test_console_fork_chat_modal import _summary
    from tldw_chatbook.Widgets.Console.console_fork_chat_modal import (
        ConsoleForkChatModal,
    )

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ConsoleForkChatModal(_summary(), on_submit=lambda _result: None)
        await app.push_screen(modal)
        await _until(pilot, lambda: app.screen is modal, "the fork dialog")
        modal.show_validating()
        modal.show_committing()
        await pilot.pause()
        assert modal.state == "committing"

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "fork")

        # The commit lands: the fork exists durably, so quitting loses nothing.
        modal.show_created_not_opened(
            title="Forked chat", identity="conversation-1", detail="Fork created."
        )
        await pilot.pause()
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the fork was created"
        )


async def test_ctrl_q_waits_for_a_capture_policy_change_being_applied(monkeypatch):
    """The capture-policy dialog refuses Escape while it applies."""
    from Tests.UI.test_console_capture_policy_dialog import _PolicyHost, _snapshot
    from tldw_chatbook.Widgets.Console.console_capture_policy_dialog import (
        ConsoleCapturePolicyDialog,
    )

    host = _PolicyHost(_snapshot())
    bindings = host.bindings()
    release = asyncio.Event()
    applying = asyncio.Event()

    async def held_apply(detail, revision):
        applying.set()
        await release.wait()
        return await bindings.apply_conversation(detail, revision)

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        dialog = ConsoleCapturePolicyDialog(
            replace(bindings, apply_conversation=held_apply)
        )
        await app.push_screen(dialog)
        await _until(pilot, lambda: app.screen is dialog, "the capture dialog")
        await pilot.pause(0.2)
        await pilot.click("#capture-policy-apply")
        await _until(pilot, applying.is_set, "the apply to start")
        assert dialog._applying

        await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "capture policy")

        release.set()
        await _until(pilot, lambda: not dialog._applying, "the apply to settle")
        assert dialog.status_text == "Saved and active"
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the change was applied"
        )


async def test_ctrl_q_waits_for_a_trace_privacy_change_being_applied(monkeypatch):
    """The trace-privacy dialog refuses Escape while it applies."""
    from Tests.UI.test_console_capture_policy_dialog import _PolicyHost, _snapshot
    from tldw_chatbook.Chat.console_chat_controller import (
        CapturePolicyMutationResult,
        CapturePolicyMutationStatus,
    )
    from tldw_chatbook.Widgets.Console.console_capture_policy_dialog import (
        ConsoleTracePrivacyDialog,
    )

    snapshot = _snapshot()
    release = asyncio.Event()
    applying = asyncio.Event()

    async def held_privacy(capture, pii, revision):
        applying.set()
        await release.wait()
        return CapturePolicyMutationResult(
            CapturePolicyMutationStatus.APPLIED,
            replace(snapshot, policy_revision=revision + 1),
            False,
            None,
        )

    bindings = replace(
        _PolicyHost(snapshot).bindings(), apply_conversation_privacy=held_privacy
    )
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        dialog = ConsoleTracePrivacyDialog(bindings)
        await app.push_screen(dialog)
        await _until(pilot, lambda: app.screen is dialog, "the trace dialog")
        await pilot.pause(0.2)
        await pilot.click("#trace-privacy-apply")
        await _until(pilot, applying.is_set, "the apply to start")
        assert dialog._applying

        await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "trace privacy")

        release.set()
        await _until(pilot, lambda: not dialog._applying, "the apply to settle")
        assert dialog.status_text == "Saved and active"
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the change was applied"
        )


async def test_ctrl_q_waits_for_a_project_skills_import(monkeypatch, tmp_path):
    """The project-skills offer refuses every close while an import runs.

    Quitting mid-import would leave a half-imported skill with no way for
    the user to know (the modal's own TASK-17964 rationale).
    """
    from Tests.Skills.test_project_skills_import_modal import _discovery
    from tldw_chatbook.Widgets.project_skills_import_modal import (
        ProjectSkillsImportModal,
    )

    release = asyncio.Event()
    importing = asyncio.Event()
    imported: list[str] = []

    async def held_importer(entry) -> None:
        importing.set()
        await release.wait()
        imported.append(entry.name)

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ProjectSkillsImportModal(
            discovery=_discovery(tmp_path),
            installed_names=frozenset(),
            importer=held_importer,
        )
        await app.push_screen(modal)
        await _until(pilot, lambda: app.screen is modal, "the skills offer")
        await pilot.pause(0.2)
        await pilot.click("#project-skills-import")
        await _until(pilot, importing.is_set, "the import to start")
        assert modal._import_in_flight()

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "skills")
        assert imported == []

        release.set()
        await _until(
            pilot, lambda: not modal._import_in_flight(), "the import to settle"
        )
        assert imported == ["alpha-skill", "beta-skill"]
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the import finished"
        )


async def test_ctrl_q_waits_for_a_message_delete_and_its_undo(monkeypatch):
    """A large Console Delete, and its Undo, save off the event loop.

    TASK-33628.5. While either is being saved the receipt refuses Escape and
    Done, so Ctrl+Q must not quit past it either: interrupted, the user
    would not know whether the messages were deleted (or restored). Once
    the save lands, Ctrl+Q quits as usual.
    """
    from tldw_chatbook.Widgets.Console.console_message_delete_receipt import (
        ConsoleMessageDeleteReceiptModal,
    )

    deleting, delete_release = asyncio.Event(), asyncio.Event()
    undoing, undo_release = asyncio.Event(), asyncio.Event()
    results: list[str | None] = []

    async def held_delete() -> None:
        deleting.set()
        await delete_release.wait()

    async def held_undo() -> str:
        undoing.set()
        await undo_release.wait()
        return "restored"

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ConsoleMessageDeleteReceiptModal(
            count=3002, delete=held_delete, undo=held_undo
        )
        await app.push_screen(modal, callback=results.append)
        await _until(pilot, deleting.is_set, "the delete to start saving")
        assert modal._working

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "delete")

        delete_release.set()
        await _until(
            pilot,
            lambda: bool(modal.query("#console-delete-receipt")),
            "the receipt once the delete is saved",
        )
        assert not modal._working
        assert await _click_when_shown(app, pilot, "#console-delete-receipt-undo")
        await _until(pilot, undoing.is_set, "the undo to start saving")
        assert modal._working

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: len(_still_working_notices(app)) == 2 or bool(cleanups),
            "Ctrl+Q over the receipt mid-undo to answer",
            timeout=5.0,
        )
        assert cleanups == [], "Ctrl+Q quit straight past an undo being saved"
        assert "restor" in _still_working_notices(app)[-1].lower()
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after the still-working answer",
            timeout=5.0,
        )
        assert app.screen is modal and results == []

        undo_release.set()
        await _until(pilot, lambda: results == ["undo"], "the receipt to close")
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the undo was saved"
        )


async def test_a_stuck_operation_still_lets_a_repeated_ctrl_q_quit(monkeypatch):
    """A refusal whose flag never clears must not make the app unquittable.

    BulkSourcesModal refuses Cancel and Escape until its owner answers the
    batch, and its owner skips the answer when the modal is covered, so the
    flag can stay set for good. Ctrl+Q was then the only way out; the
    still-working refusal must not close it. Here nothing answers the batch
    at all. The first Ctrl+Q says it is still working; the next asks, Wait
    keeps the dialog, and Quit anyway quits.
    """
    from textual.widgets import TextArea

    from tldw_chatbook.UI.Watchlists_Modules.bulk_sources_modal import (
        BulkSourcesModal,
    )

    title = "Quit while still working?"
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        # No owner: the batch request reaches the app, which never answers.
        modal = BulkSourcesModal()
        await app.push_screen(modal)
        await _until(pilot, lambda: app.screen is modal, "the bulk sources dialog")
        await pilot.pause(0.2)
        modal.query_one(
            "#bulk-sources-draft", TextArea
        ).text = "https://example.com/feed.xml"
        modal.query_one("#bulk-sources-create", Button).press()
        await _until(pilot, lambda: modal._batch_posted, "the batch to be posted")

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "sources")
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert app.screen is modal, "the stuck dialog refuses Escape too"

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, title)) or bool(cleanups),
            "the repeated Ctrl+Q to ask before quitting past the operation",
            timeout=5.0,
        )
        assert cleanups == [], "a repeated Ctrl+Q quit without asking"
        assert app.screen is _dialogs_titled(app, title)[0]
        assert len(_still_working_notices(app)) == 1

        # Wait: back to the dialog, nothing quit.
        await pilot.press("escape")
        await _until(pilot, lambda: app.screen is modal, "Wait to restore the dialog")
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after Wait",
        )
        assert cleanups == []

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, title)),
            "Ctrl+Q to ask again",
            timeout=5.0,
        )
        await _click_when_shown(app, pilot, "#confirm-button")
        await _until(
            pilot,
            lambda: cleanups == [True],
            "Quit anyway to reach the approved shutdown",
            timeout=5.0,
        )


async def test_ctrl_q_waits_for_a_briefing_schedule_being_saved(monkeypatch):
    """The schedule dialog refuses Escape and Back while it saves (TASK-47810).

    Its save is one revision-checked command; quitting past it could leave the
    user not knowing whether the schedule changed. Save sets ``saving`` for the
    command's whole run, which is the state set here.
    """
    from types import SimpleNamespace

    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        BriefingScheduleDialog,
    )

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    row = {
        "watchlist_id": 7,
        "briefing_cadence_seconds": 86_400,
        "briefing_local_time": None,
        "briefing_timezone": None,
    }
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        dialog = BriefingScheduleDialog(
            SimpleNamespace(), None, row, [], "", turn_off=False
        )
        dialog.saving = True
        await app.push_screen(dialog)
        await _until(pilot, lambda: app.screen is dialog, "the schedule dialog")
        await pilot.pause(0.2)

        await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "schedule")
        await pilot.press("escape")
        await pilot.pause(0.2)
        assert app.screen is dialog, "the saving dialog refuses Escape too"

        # The save settles: nothing is in flight, so Ctrl+Q quits as before.
        dialog.saving = False
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the save settled"
        )


async def test_a_fork_that_finishes_under_the_quit_question_closes_after_wait(
    monkeypatch,
):
    """Wait after the fork finished under the question returns to the chat.

    From the second Ctrl+Q on, "Quit while still working?" covers the fork
    dialog. The controller closes the dialog once the fork is open
    (``close_after_success``), but only the top screen may be dismissed
    (ADR-299), so that close was refused while the question was up and never
    tried again: after Wait the dialog sat on "Forking..." with every button
    disabled and Escape refused, and quitting was the only way out.
    """
    from Tests.UI.test_console_fork_chat_modal import _summary
    from tldw_chatbook.Widgets.Console.console_fork_chat_modal import (
        ConsoleForkChatModal,
    )

    title = "Quit while still working?"
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        console = await _mounted_console(app, pilot)
        modal = ConsoleForkChatModal(_summary(), on_submit=lambda _result: None)
        await app.push_screen(modal)
        await _until(pilot, lambda: app.screen is modal, "the fork dialog")
        modal.show_validating()
        modal.show_committing()
        await pilot.pause()

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "fork")
        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, title)),
            "the repeated Ctrl+Q to ask before quitting past the fork",
            timeout=5.0,
        )
        question = _dialogs_titled(app, title)[0]
        assert app.screen is question

        # The fork opens while the question is up: the controller's close.
        modal.close_after_success()
        await pilot.pause(0.2)
        assert app.screen is question, "the dialog's close must not pop the question"
        assert modal in app.screen_stack, "covered, the dialog cannot close yet"

        await _click_when_shown(app, pilot, "#cancel-button")  # Wait
        await _until(
            pilot,
            lambda: modal not in app.screen_stack,
            "the finished fork dialog to close once Wait uncovered it",
        )
        assert app.screen is console
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after Wait",
        )
        assert cleanups == []
        assert app._exception is None


async def test_a_schedule_save_that_finishes_under_the_quit_question_closes_after_wait(
    monkeypatch,
):
    """Wait after a schedule save finished under the question returns to Briefings.

    The schedule dialog closes itself when its save lands, but only the top
    screen may be dismissed (ADR-299). With "Quit while still working?" over
    it, that one-shot close was refused and never retried, so after Wait the
    saved dialog stayed open (TASK-47810). The saved dialog must not show the
    failure line under the question either.
    """
    await _save_lands_under_the_quit_question(monkeypatch, conflict_first=False)


async def test_a_save_after_a_conflict_shows_no_stale_failure_under_the_quit_question(
    monkeypatch,
):
    """A conflicted save's notice does not outlive the next save (TASK-47810).

    The first save conflicts and asks for another review; the second lands
    under "Quit while still working?". Its dialog must not keep reading that
    the schedule did not save.
    """
    await _save_lands_under_the_quit_question(monkeypatch, conflict_first=True)


async def _save_lands_under_the_quit_question(monkeypatch, *, conflict_first: bool):
    """Save a schedule that lands under the quit question; Wait then closes it.

    Args:
        monkeypatch: The test's monkeypatch.
        conflict_first: Make the first save conflict, then save again.
    """
    import json

    from textual.widgets import Select, Static

    from Tests.Watchlists.test_watchlists_artifacts_pane import (
        _open_schedule_draft,
        _seed_watchlist,
        _show_loaded_artifacts,
    )
    from tldw_chatbook.UI.Screens.watchlists_collections_screen import (
        WatchlistsCollectionsScreen,
    )
    from tldw_chatbook.UI.Watchlists_Modules.briefing_schedule_dialog import (
        BriefingScheduleDialog,
    )

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-api-key")
    title = "Quit while still working?"
    app = _build_test_app(configured_default="chat")
    cleanups = _recording_cleanup(app, monkeypatch)
    wid = _seed_watchlist(app)
    db = app.subscriptions_db
    writer = db.set_watchlist_briefing_settings
    entered, release = threading.Event(), threading.Event()

    def held_write(watchlist_id, **kwargs):
        entered.set()
        release.wait(timeout=10)
        return writer(watchlist_id, **kwargs)

    monkeypatch.setattr(db, "set_watchlist_briefing_settings", held_write)

    async def no_ticks() -> None:
        """No scheduler tick, so the saved schedule never starts a briefing."""

    monkeypatch.setattr(app.scheduler_loop, "run", no_ticks)
    try:
        async with app.run_test(size=(180, 50)) as pilot:
            await _mounted_console(app, pilot)
            screen = WatchlistsCollectionsScreen(app)
            await app.push_screen(screen)
            await _until(pilot, lambda: app.screen is screen, "the Watchlists screen")
            # Open it as the Watchlists suite does: once the scoped Artifacts
            # load has settled, so the button pressed is not being replaced.
            await _show_loaded_artifacts(app, app, screen, pilot, wid)
            dialog = await _open_schedule_draft(screen, pilot, app)
            assert isinstance(dialog, BriefingScheduleDialog)
            await _until(
                pilot,
                lambda: bool(dialog.query("#briefing-schedule-kind SelectCurrent #label")),
                "the schedule kind to compose before it is set",
            )
            dialog.query_one("#briefing-schedule-kind", Select).value = "interval"
            save = dialog.query_one("#briefing-schedule-save", Button)
            status = dialog.query_one("#briefing-schedule-status", Static)
            await _until(pilot, lambda: not save.disabled, "a reviewed schedule")
            if conflict_first:
                service = app.watchlists_command_service
                real_set = service.set_briefing_schedule
                calls: list[dict] = []

                def conflict_once(args, **kwargs):
                    calls.append(args)
                    if len(calls) == 1:
                        return json.dumps({"status": "conflict"})
                    return real_set(args, **kwargs)

                monkeypatch.setattr(service, "set_briefing_schedule", conflict_once)
                save.press()
                await _until(
                    pilot,
                    lambda: "Review again" in str(status.content) and not save.disabled,
                    "the conflicted save to ask for another review",
                )
            save.press()
            await _until(pilot, entered.is_set, "the save to reach its write")

            await _assert_ctrl_q_waits_for(app, pilot, dialog, cleanups, "schedule")
            await pilot.press("ctrl+q")
            await _until(
                pilot,
                lambda: bool(_dialogs_titled(app, title)),
                "the repeated Ctrl+Q to ask before quitting past the save",
                timeout=5.0,
            )
            question = _dialogs_titled(app, title)[0]
            assert app.screen is question

            # The save lands while the question is up: the dialog's own close.
            release.set()
            await _until(pilot, lambda: not dialog.saving, "the save to finish")
            await pilot.pause(0.2)
            assert app.screen is question, "the save's close must not pop the question"
            assert dialog in app.screen_stack, "covered, the dialog cannot close yet"
            shown = str(status.content)
            assert "Review again" not in shown, f"a saved schedule reads {shown!r}"

            await _click_when_shown(app, pilot, "#cancel-button")  # Wait
            await _until(
                pilot,
                lambda: dialog not in app.screen_stack,
                "the saved schedule dialog to close once Wait uncovered it",
            )
            assert app.screen is screen
            assert db.get_briefing_schedule(wid)["briefing_cadence_seconds"] == 86_400
            await _until(
                pilot,
                lambda: app._quit_in_progress is False,
                "the quit guard to clear after Wait",
            )
            assert cleanups == []
            assert app._exception is None
    finally:
        release.set()


# --- The generated video's Save-to-disk picker (AC #2) ------------------------


async def _video_waiting_in_the_save_picker(app, pilot, console, artifact):
    """Run the real pending-video resolver up to its Save-to-disk picker."""
    from tldw_chatbook.Widgets.Console.console_video_capacity_modal import (
        ConsoleVideoCapacityModal,
    )
    from tldw_chatbook.Widgets.enhanced_file_picker import EnhancedFileSave

    console.run_worker(
        console._video._resolve_generated_video_outcome(
            artifact, session_id="session", message_id=artifact.message_id
        ),
        exclusive=False,
        exit_on_error=False,
    )
    await _until(
        pilot,
        lambda: isinstance(app.screen, ConsoleVideoCapacityModal),
        "the generated-video choice",
    )
    capacity = app.screen
    await pilot.pause(0.2)
    capacity.query_one("#video-capacity-save", Button).press()
    await _until(
        pilot,
        lambda: isinstance(app.screen, EnhancedFileSave),
        "Save to disk to open the picker",
    )
    picker = app.screen
    await pilot.pause(0.2)
    return picker


async def _assert_ctrl_q_asks_before_discarding_the_video(
    app, pilot, screen, console, artifact, cleanups
) -> None:
    title = "Discard generated video and quit?"
    await pilot.press("ctrl+q")
    await _until(
        pilot,
        lambda: bool(_dialogs_titled(app, title)) or bool(cleanups),
        f"Ctrl+Q over {type(screen).__name__} to ask {title!r}",
        timeout=5.0,
    )
    assert cleanups == [], (
        f"Ctrl+Q quit past {type(screen).__name__} and lost the generated video"
    )
    assert app.screen is _dialogs_titled(app, title)[0]

    # Stay: the picker and the video are both still there.
    await pilot.press("escape")
    await _until(pilot, lambda: app.screen is screen, "Stay to restore the picker")
    await _until(
        pilot,
        lambda: app._quit_in_progress is False,
        "the quit guard to clear after Stay",
    )
    assert console._video._owns_pending_console_video(artifact)
    assert not artifact.stream.closed
    assert cleanups == []

    # The confirm: the user chose to lose it, so the quit runs.
    await pilot.press("ctrl+q")
    await _until(
        pilot,
        lambda: bool(_dialogs_titled(app, title)),
        "the second Ctrl+Q to ask again",
        timeout=5.0,
    )
    await _click_when_shown(app, pilot, "#confirm-button")
    await _until(
        pilot,
        lambda: cleanups == [True],
        "the confirm to reach the approved shutdown",
        timeout=5.0,
    )


async def test_ctrl_q_over_the_video_save_picker_asks_before_discarding_it(
    monkeypatch,
):
    from Tests.Chat.test_console_video_capacity import _artifact

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    artifact = _artifact(message_id="quit-under-picker")
    async with app.run_test(size=(140, 44)) as pilot:
        console = await _mounted_console(app, pilot)
        picker = await _video_waiting_in_the_save_picker(app, pilot, console, artifact)
        await _assert_ctrl_q_asks_before_discarding_the_video(
            app, pilot, picker, console, artifact, cleanups
        )


async def test_ctrl_q_over_the_video_replace_confirmation_asks_first(
    monkeypatch, tmp_path
):
    from Tests.Chat.test_console_video_capacity import _artifact

    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"keep me")
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    artifact = _artifact(message_id="quit-under-replace")
    async with app.run_test(size=(140, 44)) as pilot:
        console = await _mounted_console(app, pilot)
        picker = await _video_waiting_in_the_save_picker(app, pilot, console, artifact)
        picker.dismiss(existing)
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, "Replace existing file?")),
            "an existing destination to ask before replacing it",
        )
        confirmation = _dialogs_titled(app, "Replace existing file?")[0]
        await pilot.pause(0.2)
        await _assert_ctrl_q_asks_before_discarding_the_video(
            app, pilot, confirmation, console, artifact, cleanups
        )
        assert existing.read_bytes() == b"keep me"


# --- The interview discard race (AC #3) ---------------------------------------


@pytest.fixture
def held_discard_coordinator():
    """A memory-only interview whose discard blocks until the test releases it.

    Released at teardown too, so a failing test never strands the thread.
    """
    from Tests.UI.test_profile_interview_screen import _Coordinator, _session_base

    class _HeldDiscardCoordinator(_Coordinator):
        def __init__(self, session) -> None:
            super().__init__(session)
            self.discard_started = threading.Event()
            self.release_discard = threading.Event()
            #: Raised by the held discard once released, when set.
            self.discard_error: Exception | None = None

        def discard(self, session_id):
            self.discard_started.set()
            self.release_discard.wait(10.0)
            if self.discard_error is not None:
                raise self.discard_error
            super().discard(session_id)

    coordinator = _HeldDiscardCoordinator(
        replace(_session_base(), draft_is_memory_only=True)
    )
    yield coordinator
    coordinator.release_discard.set()


async def _interview_discarding(app, pilot, coordinator, results):
    """Open a memory-only interview and choose Leave > Discard, held mid-flight."""
    from tldw_chatbook.UI.Screens.profile_interview_screen import (
        ProfileInterviewCancelModal,
        ProfileInterviewScreen,
    )

    screen = ProfileInterviewScreen(
        coordinator, kind="personal", scope_id="scope-global", mode="fixed"
    )
    await app.push_screen(screen, callback=results.append)
    await _until(
        pilot,
        lambda: (
            app.screen is screen and screen._session is not None and not screen._busy
        ),
        "the interview to load",
    )
    await pilot.click("#profile-interview-cancel")
    await _until(
        pilot,
        lambda: isinstance(app.screen, ProfileInterviewCancelModal),
        "the Leave interview prompt",
    )
    await pilot.pause(0.2)
    await pilot.click("#profile-interview-cancel-discard")
    await _until(
        pilot,
        lambda: coordinator.discard_started.is_set(),
        "the chosen discard to start",
    )
    assert app.screen is screen
    return screen


async def test_ctrl_q_while_the_interview_discard_runs_waits_then_quits(
    monkeypatch, held_discard_coordinator
):
    """One end state: the chosen discard finishes, the screen closes, quit runs.

    Before the fix Ctrl+Q asked "Discard interview and quit?" about an
    interview the user had already chosen to discard.
    """
    from tldw_chatbook.UI.Screens.profile_interview_screen import (
        ProfileInterviewResult,
    )

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    coordinator = held_discard_coordinator
    results: list[object] = []
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        screen = await _interview_discarding(app, pilot, coordinator, results)

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: (
                bool(_still_working_notices(app))
                or bool(_dialogs_titled(app, "Discard interview and quit?"))
                or bool(cleanups)
            ),
            "Ctrl+Q during the discard to answer",
            timeout=5.0,
        )
        assert not _dialogs_titled(app, "Discard interview and quit?"), (
            "Ctrl+Q asked to discard an interview that is already being discarded"
        )
        assert cleanups == []
        notices = _still_working_notices(app)
        assert len(notices) == 1 and "interview" in notices[0], notices
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear",
            timeout=5.0,
        )

        coordinator.release_discard.set()
        await _until(
            pilot,
            lambda: screen not in app.screen_stack and bool(results),
            "the finished discard to close the interview",
        )
        assert results == [ProfileInterviewResult("discarded", (), None)]
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the interview closed"
        )


async def test_a_failed_interview_discard_lets_ctrl_q_ask_again(
    monkeypatch, held_discard_coordinator
):
    """A discard that fails leaves the interview open, so quitting asks again.

    While the discard runs Ctrl+Q waits for it. When it fails the interview
    is back in front of the user with its answers, nothing is running, and
    quitting would lose a memory-only interview -- so Ctrl+Q must ask
    "Discard interview and quit?" again, not keep saying it is still being
    discarded.
    """
    title = "Discard interview and quit?"
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    coordinator = held_discard_coordinator
    coordinator.discard_error = RuntimeError("discard failed")
    results: list[object] = []
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        screen = await _interview_discarding(app, pilot, coordinator, results)
        await _assert_ctrl_q_waits_for(app, pilot, screen, cleanups, "interview")

        coordinator.release_discard.set()
        await _until(
            pilot,
            lambda: not screen._busy,
            "the failed discard to hand the interview back",
        )
        assert app.screen is screen and results == []

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: (
                bool(_dialogs_titled(app, title))
                or bool(_dialogs_titled(app, "Quit while still working?"))
                or len(_still_working_notices(app)) > 1
                or bool(cleanups)
            ),
            "Ctrl+Q after the failed discard to answer",
            timeout=5.0,
        )
        assert _dialogs_titled(app, title), (
            "Ctrl+Q still treats a failed discard as running"
        )
        assert cleanups == []

        # Continue interview: the interview and its answers stay.
        await pilot.press("escape")
        await _until(pilot, lambda: app.screen is screen, "Continue interview")
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after Continue interview",
        )
        assert cleanups == [] and results == []


async def test_an_interview_discard_finishing_while_covered_still_closes_it(
    monkeypatch, held_discard_coordinator
):
    """A refused close is kept and finished once the interview is on top again.

    The discard completes while another screen covers the interview, so its
    close is refused (only the top screen may be dismissed, ADR-299). Before
    the fix that close was never retried: the interview stayed open and busy
    over a discarded draft.
    """
    from tldw_chatbook.UI.Screens.profile_interview_screen import (
        ProfileInterviewResult,
    )

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    _recording_cleanup(app, monkeypatch)
    coordinator = held_discard_coordinator
    results: list[object] = []
    async with app.run_test(size=(140, 44)) as pilot:
        console = await _mounted_console(app, pilot)
        screen = await _interview_discarding(app, pilot, coordinator, results)

        cover = _HooklessModal()
        await app.push_screen(cover)
        await _until(pilot, lambda: app.screen is cover, "the covering modal")
        coordinator.release_discard.set()
        await _until(
            pilot,
            lambda: any(call[0] == "discard" for call in coordinator.calls),
            "the discard to finish under the cover",
        )
        await pilot.pause(0.3)
        assert screen in app.screen_stack, "covered, the interview cannot close yet"
        assert results == []

        cover.dismiss(None)
        await _until(
            pilot,
            lambda: screen not in app.screen_stack and bool(results),
            "the interview to finish its close once uncovered",
        )
        assert results == [ProfileInterviewResult("discarded", (), None)]
        assert app.screen is console
        assert app._exception is None


async def test_an_interview_discard_finishing_under_the_quit_question_closes_after_wait(
    monkeypatch, held_discard_coordinator
):
    """The cover is Ctrl+Q's own "Quit while still working?" this time.

    The interview keeps a close refused while covered (``_close_with``) and
    finishes it on ScreenResume, so Wait returns to the Console, not to an
    interview left open and busy over a discarded draft.
    """
    from tldw_chatbook.UI.Screens.profile_interview_screen import (
        ProfileInterviewResult,
    )

    title = "Quit while still working?"
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    coordinator = held_discard_coordinator
    results: list[object] = []
    async with app.run_test(size=(140, 44)) as pilot:
        console = await _mounted_console(app, pilot)
        screen = await _interview_discarding(app, pilot, coordinator, results)
        await _assert_ctrl_q_waits_for(app, pilot, screen, cleanups, "interview")

        await pilot.press("ctrl+q")
        await _until(
            pilot,
            lambda: bool(_dialogs_titled(app, title)) or bool(cleanups),
            "the repeated Ctrl+Q to ask before quitting past the discard",
            timeout=5.0,
        )
        assert cleanups == []
        assert app.screen is _dialogs_titled(app, title)[0]

        coordinator.release_discard.set()
        await _until(
            pilot,
            lambda: any(call[0] == "discard" for call in coordinator.calls),
            "the discard to finish under the question",
        )
        await pilot.pause(0.3)
        assert screen in app.screen_stack, "covered, the interview cannot close yet"
        assert results == []

        await _click_when_shown(app, pilot, "#cancel-button")  # Wait
        await _until(
            pilot,
            lambda: screen not in app.screen_stack and bool(results),
            "the interview to close once Wait uncovered it",
        )
        assert results == [ProfileInterviewResult("discarded", (), None)]
        assert app.screen is console
        await _until(
            pilot,
            lambda: app._quit_in_progress is False,
            "the quit guard to clear after Wait",
        )
        assert cleanups == []
        assert app._exception is None


# --- The census's later modals (TASK-38747) ------------------------------------
# The guarded-modal census found five more modals that guard their own close.
# These three hold work while they do, so Ctrl+Q answers as Escape does; the
# census records why the other two lose nothing.


async def test_ctrl_q_waits_for_a_goal_that_is_starting(monkeypatch):
    """Escape and Cancel are refused while the goal setup's launch runs."""
    from Tests.Agents.test_goal_models import request
    from tldw_chatbook.Widgets.Console.console_goal_setup_modal import (
        ConsoleGoalSetupModal,
    )

    starting, release = asyncio.Event(), asyncio.Event()
    results: list[object] = []

    async def held_start(_request, _launch_id):
        starting.set()
        await release.wait()
        return "started"

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ConsoleGoalSetupModal(request(), start=held_start)
        await app.push_screen(modal, callback=results.append)
        await _until(pilot, lambda: app.screen is modal, "the goal setup")
        modal.query_one("#goal-start", Button).press()
        await _until(pilot, starting.is_set, "the goal launch to start")
        assert modal._busy

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "goal")

        release.set()
        await _until(pilot, lambda: results == ["started"], "the setup to close")
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the goal started"
        )


async def test_ctrl_q_waits_for_portrait_regions_being_saved(monkeypatch):
    """Escape and Cancel are refused while the region editor saves.

    The editor awaits its save inside the Save button's handler, so the
    modal's message queue is busy for the whole save. Pilot waits for that
    queue on every press and pause, so this test sends Ctrl+Q through the
    app's own key path and polls with plain sleeps until the save ends.
    Ctrl+Q is the app's priority binding: the app's queue handles it.
    """
    from Tests.Character_Chat.test_portrait_compositing import scene
    from tldw_chatbook.Widgets.Persona_Widgets.portrait_region_editor import (
        PortraitRegionEditor,
    )

    base, recipe, _components = scene()
    saving, release = asyncio.Event(), asyncio.Event()
    results: list[object] = []

    async def held_save(_recipe) -> bool:
        saving.set()
        await release.wait()
        return True

    async def until(predicate, what: str) -> None:
        try:
            async with asyncio.timeout(5.0):
                while not predicate():
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise AssertionError(f"timed out waiting for {what}") from exc

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = PortraitRegionEditor(
            base,
            width=recipe.width,
            height=recipe.height,
            pixel_sha256=recipe.base_pixel_sha256,
            recipe=recipe,
            save=held_save,
            is_current=lambda: True,
        )
        await app.push_screen(modal, callback=results.append)
        save = modal.query_one("#portrait-regions-save", Button)
        await _until(pilot, lambda: not save.disabled, "the three regions to validate")
        save.press()
        try:
            await until(saving.is_set, "the regions to start saving")
            assert modal._saving

            await app._press_keys(["ctrl+q"])
            await until(
                lambda: bool(_still_working_notices(app)) or bool(cleanups),
                "Ctrl+Q over the region editor mid-save to answer",
            )
            assert cleanups == [], (
                "Ctrl+Q quit straight past PortraitRegionEditor while its "
                "regions were still being saved"
            )
            notices = _still_working_notices(app)
            assert len(notices) == 1 and "portrait regions" in notices[0].lower()
            await until(
                lambda: app._quit_in_progress is False,
                "the quit guard to clear after the still-working answer",
            )
            assert app.screen is modal
            assert not [
                screen
                for screen in app.screen_stack
                if isinstance(screen, ConfirmationDialog)
            ]
            assert app._shutting_down is False
        finally:
            # Held, the save would keep the app from shutting down after a
            # failure: the modal's queue never finishes the handler.
            release.set()
        await _until(pilot, lambda: results == [True], "the editor to close")
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the regions were saved"
        )


async def test_ctrl_q_waits_for_prefill_save_then_protects_the_other_draft(monkeypatch):
    """The app must protect both the in-flight pin and the unsaved next send."""
    from textual.widgets import TextArea

    from Tests.UI.test_app_quit_under_modal import _ask_stay_then_quit
    from tldw_chatbook.Widgets.Console.console_reasoning_prefill_modal import (
        ConsoleReasoningPrefillModal,
        ReasoningPrefillApplyResult,
    )

    saving, release = asyncio.Event(), asyncio.Event()

    async def apply(edit):
        saving.set()
        await release.wait()
        return ReasoningPrefillApplyResult(True, edit.expected_revision + 1)

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ConsoleReasoningPrefillModal(session_id="chat", revision=0, apply=apply)
        await app.push_screen(modal)
        await pilot.pause()
        next_send = modal.query_one("#reasoning-next_send-text", TextArea)
        next_send.load_text("unsaved draft")
        modal.query_one("#reasoning-pinned-text", TextArea).load_text("save me")
        modal.query_one("#reasoning-pinned-save", Button).press()
        await _until(pilot, saving.is_set, "the pin save to start")
        try:
            await _assert_ctrl_q_waits_for(
                app, pilot, modal, cleanups, "reasoning prefill"
            )
        finally:
            release.set()
        await _until(pilot, lambda: not modal._pending, "the pin save to settle")
        assert not modal.section_dirty("pinned")

        def kept() -> None:
            assert next_send.text == "unsaved draft"
            assert modal.section_dirty("next_send")

        await _ask_stay_then_quit(
            app, pilot, modal, "Discard changes and quit?", cleanups, kept
        )


async def test_ctrl_q_waits_for_a_rule_test_then_asks_before_discarding_edits(
    monkeypatch, native
):
    """Escape stays while a rule test runs and asks before dropping edits."""
    from textual.widgets import Input

    from Tests.Chat.test_response_rules_runtime import seed
    from Tests.UI.test_app_quit_under_modal import _ask_stay_then_quit
    from tldw_chatbook.Widgets.Console.response_rules_modal import ResponseRulesModal

    _owner, rules, _chats, session, gateway, _controller = native
    seed(native)
    gateway.reply = "Evidence: repaired"
    learned = await rules.learn(session.id, "The answer omitted evidence")
    assert learned.state == "active", learned.reason
    testing, release = asyncio.Event(), asyncio.Event()
    validate = rules.builder.validate_edit

    async def held_validate(*args, **kwargs):
        testing.set()
        await release.wait()
        return await validate(*args, **kwargs)

    rules.builder.validate_edit = held_validate
    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ResponseRulesModal(rules.scopes(session.id)[0], rules.store, rules)
        await app.push_screen(modal)
        await _until(pilot, lambda: modal._selected is not None, "the rule to load")
        modal.query_one("#rr-title", Input).value = "Evidence required"
        modal.query_one("#rr-test", Button).press()
        await _until(pilot, testing.is_set, "the rule test to start")
        assert modal._busy

        await _assert_ctrl_q_waits_for(app, pilot, modal, cleanups, "response rule")

        release.set()
        await _until(pilot, lambda: not modal._busy, "the rule test to settle")

        def kept() -> None:
            assert modal.query_one("#rr-title", Input).value == "Evidence required"

        await _ask_stay_then_quit(
            app, pilot, modal, "Discard changes and quit?", cleanups, kept
        )


async def test_ctrl_q_waits_for_a_confirmed_rule_promote_being_written(
    monkeypatch, native
):
    """Ctrl+Q during a confirmed Promote's write says still working (TASK-38980).

    Before, the write ran inside the confirmation dialog's button handler with
    the manager not busy, so the quit walk found nothing in flight and quit
    mid-write. That handler also kept Pilot waiting, so while the write is held
    this test sends Ctrl+Q through the app's own key path (what ``pilot.press``
    calls first) and polls with plain sleeps; once it is released, Pilot again.
    """
    from textual.widgets import Static

    from Tests.Chat.test_response_rules_runtime import activate
    from tldw_chatbook.Widgets.Console.response_rules_modal import ResponseRulesModal

    _owner, rules, _chats, session, _gateway, _controller = native
    activate(native)
    chat, _workspace, global_scope = rules.scopes(session.id)
    writing, release = asyncio.Event(), asyncio.Event()
    original = rules.run_db_call

    async def held(call, *args, **kwargs):
        if call == rules.store.promote:
            writing.set()
            await release.wait()
        return await original(call, *args, **kwargs)

    async def until(predicate, what: str) -> None:
        try:
            async with asyncio.timeout(5.0):
                while not predicate():
                    await asyncio.sleep(0.02)
        except TimeoutError as exc:
            raise AssertionError(f"timed out waiting for {what}") from exc

    app = _build_test_app(configured_default="chat")
    _configure_native_ready_console(app)
    cleanups = _recording_cleanup(app, monkeypatch)
    async with app.run_test(size=(140, 44)) as pilot:
        await _mounted_console(app, pilot)
        modal = ResponseRulesModal(chat, rules.store, rules)
        await app.push_screen(modal)
        await _until(pilot, lambda: modal._selected is not None, "the rule to load")
        modal.query_one("#rr-promote", Button).press()
        await _until(
            pilot,
            lambda: (
                isinstance(app.screen, ConfirmationDialog)
                and bool(app.screen.query("#confirm-button"))
            ),
            "the promote confirmation",
        )
        rules.run_db_call = held
        try:
            app.screen.query_one("#confirm-button", Button).press()
            await until(writing.is_set, "the promote write to start")

            await app._press_keys(["ctrl+q"])
            await until(
                lambda: bool(_still_working_notices(app)) or bool(cleanups),
                "Ctrl+Q during the promote write to answer",
            )
            assert cleanups == [], (
                "Ctrl+Q quit straight past ResponseRulesModal while its "
                "promote was still being written"
            )
            notices = _still_working_notices(app)
            assert len(notices) == 1 and "response rule" in notices[0].lower()
            await until(
                lambda: app._quit_in_progress is False,
                "the quit guard to clear after the still-working answer",
            )
            assert app.screen is modal and app._shutting_down is False
        finally:
            # Held, the write would keep the app from shutting down after a
            # failure (on dev it ran in the dialog's button handler).
            release.set()
            rules.run_db_call = original
        await _until(pilot, lambda: not modal._busy, "the promote to settle")
        assert "promoted" in str(modal.query_one("#rr-status", Static).render())
        assert rules.store.list_bindings(global_scope)[0].revision == 1
        await _assert_ctrl_q_quits(
            app, pilot, cleanups, "Ctrl+Q to quit once the promote was written"
        )
