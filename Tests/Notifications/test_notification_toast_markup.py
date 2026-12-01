# Tests/Notifications/test_notification_toast_markup.py
"""Review of #2921, round 4, C1 (TASK-34803): a notification's title and
message are runtime text -- a watchlist rule's name, a reminder's title, a
research query -- and reach ``App.notify`` through one shared helper. Rich
markup was left on there, so an unmatched closing tag in that text exited
the app, a bracketed word was swallowed, and ``[@click=...]`` became a live
action link.

These run in a real Textual app WITH NOTIFICATIONS ENABLED: ``run_test``
disables them by default, which is why no UI test ever saw this.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from textual.app import App, ComposeResult
from textual.widgets import Static
from textual.widgets._toast import Toast

from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.Notifications import (
    ClientNotificationsDB,
    NotificationDispatchService,
)
from tldw_chatbook.Notifications import notification_dispatch_service
from tldw_chatbook.Scheduling.scheduler.handlers.reminder_handler import (
    ReminderHandler,
)
from tldw_chatbook.Study_Interop.local_quiz_service import LocalQuizService
from tldw_chatbook.Study_Interop.local_study_service import LocalStudyService
from tldw_chatbook.Utils.NotificationHelper import show_notification

_RUNTIME_TEXT = [
    "a [/b] c",                    # unmatched closing tag: MarkupError
    "[PDF] x",                     # a bracketed word: swallowed
    "[@click=app.quit]x[/]",       # became an action link
    "TIL [/s] cheap flights",
    "see [/r/boardgames] meetup",
]


class _Probe(App):
    def compose(self) -> ComposeResult:
        yield Static("probe")


def _toast_text(app: App) -> str:
    (toast,) = app.screen.query(Toast)
    return str(toast.render())


@pytest.fixture()
def service(tmp_path):
    store = ClientNotificationsDB(tmp_path / "notifications.db")
    try:
        yield NotificationDispatchService(store=store)
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _RUNTIME_TEXT)
async def test_a_dispatched_notification_shows_its_text_literally(
        service, text):
    app = _Probe()
    async with app.run_test(size=(100, 30), notifications=True) as pilot:
        service.dispatch(
            app=app, category="watchlists", title=f"Alert: {text}",
            message=f"1 new item for {text}")
        await pilot.pause(0.3)

        shown = _toast_text(app)

    assert f"Alert: {text}: 1 new item for {text}" in shown


@pytest.mark.asyncio
@pytest.mark.parametrize("text", _RUNTIME_TEXT)
async def test_a_fired_reminder_shows_its_title_and_body_literally(
        service, text):
    """The scheduler's real reminder handler: Dreams titles its event
    reminder from the watched query."""
    app = _Probe()
    handler = ReminderHandler(dispatch_service=service, app_getter=lambda: app)
    async with app.run_test(size=(100, 30), notifications=True) as pilot:
        await handler.handle(
            {"id": "r-1", "title": f"Dreams: {text}", "body": f"about {text}"})
        await pilot.pause(0.3)

        shown = _toast_text(app)

    assert f"Dreams: {text}: about {text}" in shown


def test_the_helper_turns_markup_off_on_the_notify_fallback():
    app = SimpleNamespace(notify=Mock())

    show_notification(app, "a [/b] c", severity="warning", timeout=3.0)

    app.notify.assert_called_once_with(
        "a [/b] c", severity="warning", timeout=3.0, markup=False)


def test_the_dispatch_services_own_fallback_turns_markup_off_too(
        service, monkeypatch):
    """When the helper itself raises, the dispatch service calls
    ``app.notify`` directly -- the second sink."""

    def broken(*args, **kwargs):
        raise RuntimeError("helper unavailable")

    monkeypatch.setattr(
        notification_dispatch_service, "show_notification", broken)
    app = SimpleNamespace(notify=Mock())

    service.dispatch(
        app=app, category="watchlists", title="Alert: [PDF] x",
        message="1 new item")

    app.notify.assert_called_once_with(
        "Alert: [PDF] x: 1 new item", severity="information", timeout=None,
        markup=False)


# TASK-43108: a message that opens with its own title was toasted as
# "Local study deck created: Local study deck created: Biology".


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "create, title",
    [
        (
            lambda **kw: LocalStudyService(**kw).create_deck(name="Biology"),
            "Local study deck created",
        ),
        (
            lambda **kw: LocalQuizService(**kw).create_quiz(name="Biology"),
            "Local quiz created",
        ),
    ],
    ids=["deck", "quiz"],
)
async def test_a_created_deck_or_quiz_toasts_its_title_once(
        service, create, title):
    app = _Probe()
    db = CharactersRAGDB(":memory:", "toast-title-test")
    try:
        async with app.run_test(size=(100, 30), notifications=True) as pilot:
            create(
                db=db, notification_dispatch_service=service,
                notification_app=app)
            await pilot.pause(0.3)

            shown = _toast_text(app)
    finally:
        db.close_connection()

    assert shown.strip() == f"{title}: Biology"
    # The inbox lists the title and shows the message alone as the detail, so
    # the stored message still says by itself what happened (AC#2).
    (row,) = service.store.list_notifications(limit=10, category="study")
    assert row["title"] == title
    assert row["message"] == f"{title}: Biology"


@pytest.mark.parametrize(
    "title, message, shown",
    [
        ("Daily brief ready", "News finished.", "Daily brief ready: News finished."),
        ("", "News finished.", "News finished."),
        ("Call home", "Call home before six", "Call home before six"),
        ("Call home", "before six: Call home", "Call home: before six: Call home"),
        # Review M2: a longer word is not the title again (an automation named
        # "Check"; without it the toast does not say which automation it was).
        ("Check", "Checked 4 sources", "Check: Checked 4 sources"),
        # A combining mark continues the word too (Hindi "check", "checked").
        ("जाँच", "जाँचे 4", "जाँच: जाँचे 4"),
        ("Check", "Check: 4 sources", "Check: 4 sources"),
        ("Check", "Check", "Check"),
    ],
    ids=[
        "other-words", "no-title", "opens-with-title", "title-later-on",
        "longer-word", "combining-mark", "title-then-colon", "exact-title",
    ],
)
def test_the_title_goes_in_front_unless_the_message_opens_with_it(
        service, title, message, shown):
    app = SimpleNamespace(notify=Mock())

    service.dispatch(app=app, category="study", title=title, message=message)

    assert app.notify.call_args.args == (shown,)
