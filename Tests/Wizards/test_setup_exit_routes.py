"""Setup's exit-route table and its admission (TASK-34100.20 AC#6).

The wizard dismisses with ``{"completed", "exit_route", "exit_context"}``.
``TldwCli._continue_first_run_wizard_result`` used to admit that payload
inline and return silently on anything it did not know, so a renamed or
malformed route simply did nothing. The routes are a typed table in
``Setup/exit_routes.py`` now, admitted by a pure function, and app.py keeps
only the executor: deferred focus, the same-Console return, navigation and
the catalog refresh. A refused route is logged at warning with its type, its
id when it is a string, and the reason; never the context.

The executor is driven with a plain namespace, the way the older exit-route
tests drive it, so these pin app.py's behaviour as well as the table.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger

from tldw_chatbook.Constants import (
    LIBRARY_NAV_CONTEXT_INGEST,
    LIBRARY_NAV_CONTEXT_NOTES_CREATE,
    TAB_CHAT,
    TAB_HOME,
    TAB_LIBRARY,
    TAB_SETTINGS,
)
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

#: A context value no diagnostic may carry.
_CONTEXT_CANARY = "g08-exit-context-canary"


def _receiver(**overrides) -> SimpleNamespace:
    receiver = SimpleNamespace(
        current_tab=TAB_HOME,
        focus_mode=False,
        _deferred_focus_request=False,
        post_message=MagicMock(),
        run_worker=MagicMock(side_effect=lambda work, **_kwargs: work.close()),
        handle_screen_navigation=AsyncMock(),
        _schedule_startup_model_catalog_refresh=MagicMock(),
        _navigation_outgoing_screen=lambda: None,
    )
    for name, value in overrides.items():
        setattr(receiver, name, value)
    return receiver


def _continue_records(receiver: SimpleNamespace, result: dict) -> list[tuple[str, str]]:
    """Run the executor; return ``(level, message)`` for each record it logged
    at warning or above, so a test pins the level as well as the text."""
    from tldw_chatbook.app import TldwCli

    records: list[tuple[str, str]] = []
    sink = logger.add(
        lambda message: records.append(
            (message.record["level"].name, message.record["message"])
        ),
        level="WARNING",
    )
    try:
        TldwCli._continue_first_run_wizard_result(receiver, result)
    finally:
        logger.remove(sink)
    return records


def _continue(receiver: SimpleNamespace, result: dict) -> list[str]:
    """Run the executor and return the messages it logged at warning or above."""
    return [message for _level, message in _continue_records(receiver, result)]


def _run_completed(receiver: SimpleNamespace, result: dict) -> NavigateToScreen:
    captured: list = []
    receiver.run_worker = MagicMock(side_effect=lambda work, **_kwargs: captured.append(work))
    assert _continue(receiver, result) == []
    assert len(captured) == 1
    asyncio.run(captured[0])
    receiver.handle_screen_navigation.assert_awaited_once()
    message = receiver.handle_screen_navigation.await_args.args[0]
    assert isinstance(message, NavigateToScreen)
    receiver._schedule_startup_model_catalog_refresh.assert_called_once_with(
        after_setup_completion=True
    )
    return message


# --- the table -----------------------------------------------------------------


def test_the_table_holds_todays_five_routes():
    from tldw_chatbook.Setup.exit_routes import EXIT_ROUTE_LIBRARY_NOTES, EXIT_ROUTES

    assert set(EXIT_ROUTES) == {
        None,
        TAB_CHAT,
        TAB_HOME,
        TAB_SETTINGS,
        TAB_LIBRARY,
        EXIT_ROUTE_LIBRARY_NOTES,
    }
    for route_id, route in EXIT_ROUTES.items():
        assert route.route_id == route_id


def test_the_notes_route_id_matches_the_summary_steps():
    """Summary's "Write your first note" sends this id; g38 removes the copy."""
    from tldw_chatbook.Setup.exit_routes import EXIT_ROUTE_LIBRARY_NOTES
    from tldw_chatbook.UI.Wizards import first_run_summary_step

    assert first_run_summary_step.EXIT_ROUTE_LIBRARY_NOTES == EXIT_ROUTE_LIBRARY_NOTES


def test_the_settings_categories_are_the_steps_manual_settings_targets():
    from tldw_chatbook.Setup.exit_routes import REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES
    from tldw_chatbook.UI.Wizards import FirstRunSetupWizard, first_run_setup_widgets

    assert (
        FirstRunSetupWizard.REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES
        is first_run_setup_widgets.REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES
        is REQUIRED_STEP_MANUAL_SETTINGS_CATEGORIES
    )


# --- every route in the table is admitted ---------------------------------------


@pytest.mark.parametrize(
    ("route", "context", "destination", "screen_context"),
    [
        (TAB_CHAT, None, TAB_CHAT, {}),
        (TAB_CHAT, {}, TAB_CHAT, {}),
        (TAB_HOME, None, TAB_HOME, {}),
        (TAB_LIBRARY, None, TAB_LIBRARY, {LIBRARY_NAV_CONTEXT_INGEST: True}),
        ("library_notes", None, TAB_LIBRARY, {LIBRARY_NAV_CONTEXT_NOTES_CREATE: True}),
    ],
)
def test_a_completed_route_navigates_then_refreshes_the_catalog(
    route, context, destination, screen_context
):
    from tldw_chatbook.Setup.exit_routes import ExitNavigate, admit_exit_route

    admission = admit_exit_route(route, completed=True, context=context)
    assert admission == ExitNavigate(destination, screen_context, completed=True)

    result = {"completed": True, "exit_route": route}
    if context is not None:
        result["exit_context"] = context
    message = _run_completed(_receiver(), result)
    assert message.screen_name == destination
    assert message.screen_context == screen_context


@pytest.mark.parametrize("category", ["providers-models", "speech-tts", "diagnostics"])
def test_a_manual_settings_exit_opens_that_category(category):
    from tldw_chatbook.Setup.exit_routes import ExitNavigate, admit_exit_route

    context = {"category": category}
    assert admit_exit_route(TAB_SETTINGS, completed=False, context=context) == (
        ExitNavigate(TAB_SETTINGS, {"category": category}, completed=False)
    )

    receiver = _receiver()
    assert _continue(
        receiver, {"completed": False, "exit_route": TAB_SETTINGS, "exit_context": context}
    ) == []
    message = receiver.post_message.call_args.args[0]
    assert (message.screen_name, message.screen_context) == (
        TAB_SETTINGS,
        {"category": category},
    )
    receiver.run_worker.assert_not_called()


def test_no_route_after_completing_only_refreshes_the_catalog():
    from tldw_chatbook.Setup.exit_routes import (
        ExitCatalogRefresh,
        ExitRefused,
        admit_exit_route,
    )

    assert admit_exit_route(None, completed=True, context=None) == ExitCatalogRefresh()
    # Dev parity (review g08-r1-06): "no route" admits no context at all, not
    # even the empty dict the tab routes accept.
    assert admit_exit_route(None, completed=True, context={}) == ExitRefused(
        "unexpected_context"
    )

    receiver = _receiver()
    assert _continue(receiver, {"completed": True, "exit_route": None}) == []
    receiver._schedule_startup_model_catalog_refresh.assert_called_once_with(
        after_setup_completion=True
    )
    receiver.post_message.assert_not_called()
    receiver.run_worker.assert_not_called()


def test_a_chat_exit_over_the_mounted_console_stays_put():
    receiver = _receiver(current_tab=TAB_CHAT)

    assert _continue(receiver, {"completed": True, "exit_route": TAB_CHAT}) == []

    receiver.post_message.assert_not_called()
    receiver.run_worker.assert_not_called()
    receiver._schedule_startup_model_catalog_refresh.assert_called_once_with(
        after_setup_completion=True
    )


def test_a_cancelled_wizard_still_lands_on_the_console():
    receiver = _receiver()

    assert _continue(receiver, None) == []

    message = receiver.post_message.call_args.args[0]
    assert (message.screen_name, message.screen_context) == (TAB_CHAT, {})


# --- refused routes are logged, never dropped silently ---------------------------


@pytest.mark.parametrize(
    ("result", "route_type", "route_text", "reason"),
    [
        ({"completed": True, "exit_route": 7}, "int", "None", "route_not_a_string"),
        (
            {"completed": True, "exit_route": ["chat"]},
            "list",
            "None",
            "route_not_a_string",
        ),
        (
            {"completed": True, "exit_route": "library_import"},
            "str",
            "'library_import'",
            "unknown_route",
        ),
        (
            {"completed": False, "exit_route": "library_notes"},
            "str",
            "'library_notes'",
            "completed_mismatch",
        ),
        (
            {"completed": True, "exit_route": TAB_SETTINGS, "exit_context": {"category": "x"}},
            "str",
            "'settings'",
            "completed_mismatch",
        ),
        (
            {
                "completed": False,
                "exit_route": TAB_SETTINGS,
                "exit_context": {"category": _CONTEXT_CANARY},
            },
            "str",
            "'settings'",
            "unknown_settings_category",
        ),
        (
            {
                "completed": False,
                "exit_route": TAB_SETTINGS,
                "exit_context": {"category": "appearance", "extra": _CONTEXT_CANARY},
            },
            "str",
            "'settings'",
            "malformed_context",
        ),
        (
            {
                "completed": True,
                "exit_route": TAB_HOME,
                "exit_context": {"focus": _CONTEXT_CANARY},
            },
            "str",
            "'home'",
            "unexpected_context",
        ),
        (
            {"completed": True, "exit_route": None, "exit_context": {"x": _CONTEXT_CANARY}},
            "NoneType",
            "None",
            "unexpected_context",
        ),
        # Review g08-r1-06: dev required exit_context to be absent for "no
        # route" (not merely empty, as the tab routes allow), so an empty dict
        # neither refreshes the catalog nor passes silently.
        (
            {"completed": True, "exit_route": None, "exit_context": {}},
            "NoneType",
            "None",
            "unexpected_context",
        ),
    ],
)
def test_a_refused_route_logs_its_type_id_and_reason_but_not_its_context(
    result, route_type, route_text, reason
):
    receiver = _receiver()

    logged = _continue_records(receiver, result)

    # Exactly one record, at warning: not dropped to info, not raised to error
    # (review g08-r1 F2 pins the level, not only the text).
    assert logged == [
        (
            "WARNING",
            "First-run setup exit refused "
            f"(route_type={route_type}, route={route_text}, reason={reason})",
        )
    ]
    assert _CONTEXT_CANARY not in "".join(message for _level, message in logged)
    receiver.post_message.assert_not_called()
    receiver.run_worker.assert_not_called()
    receiver._schedule_startup_model_catalog_refresh.assert_not_called()


def test_a_long_route_id_is_cut_in_the_diagnostic():
    receiver = _receiver()

    logged = _continue(receiver, {"completed": True, "exit_route": "x" * 500})

    assert len(logged) == 1
    assert "x" * 64 in logged[0]
    assert "x" * 65 not in logged[0]


# --- deferred focus is decided before the payload is judged (task-18812) ---------


@pytest.mark.parametrize(
    ("route", "focus"),
    [(TAB_CHAT, True), (TAB_HOME, False), ("not-a-route", False)],
)
def test_a_string_route_consumes_the_deferred_focus_request(route, focus):
    receiver = _receiver(_deferred_focus_request=True, current_tab=TAB_CHAT)

    _continue(receiver, {"completed": True, "exit_route": route})

    assert receiver._deferred_focus_request is False
    assert receiver.focus_mode is focus


def test_a_non_string_route_leaves_the_deferred_focus_request():
    receiver = _receiver(_deferred_focus_request=True)

    _continue(receiver, {"completed": True, "exit_route": 3})

    assert receiver._deferred_focus_request is True
    assert receiver.focus_mode is False
