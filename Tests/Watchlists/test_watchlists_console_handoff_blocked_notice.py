"""Stage in Console's blocked notice reads ``app.notify`` by attribute (TASK-46540).

#4168 (TASK-46050) added a guard to ``WatchlistsConsoleHandoff.attach_to_console``
that refuses to send while the source counts are unknown, and warns with the
reason. TASK-46540 reads ``app.notify`` there by attribute instead of a by-name
``getattr`` (the app string-lookup census). These tests pin both sides of that
read: an app with ``notify`` gets the reason as a literal warning, and a double
without one is a quiet refusal, as the ``getattr(..., None)`` default made it.
Neither sends anything to Console.
"""

from types import SimpleNamespace

from tldw_chatbook.UI.Watchlists_Modules.watchlists_console_handoff import (
    WatchlistsConsoleHandoff,
)

_REASON = "Source counts are still loading."


def _blocked_screen():
    return SimpleNamespace(
        _has_local_wc_context=lambda: True,
        _wc_attach_state=lambda: (True, _REASON),
    )


def _never_sent(*args, **kwargs):
    raise AssertionError("a blocked Stage must not send to Console")


def test_a_blocked_stage_warns_with_its_reason_and_sends_nothing() -> None:
    notices = []
    app = SimpleNamespace(
        notify=lambda message, **kwargs: notices.append((message, kwargs)),
        open_chat_with_handoff=_never_sent,
    )

    WatchlistsConsoleHandoff(app).attach_to_console(_blocked_screen())

    assert notices == [(_REASON, {"severity": "warning", "markup": False})]


def test_a_blocked_stage_on_an_app_without_notify_refuses_quietly() -> None:
    app = SimpleNamespace(open_chat_with_handoff=_never_sent)

    WatchlistsConsoleHandoff(app).attach_to_console(_blocked_screen())
