"""Focused coverage for Console session-close loss accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleLifecycleImpact,
    ConsoleMessageRole,
)
from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionController

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize(
    ("persisted_message_ids", "expected_unsaved_count"),
    [
        (("saved-1", "saved-2"), 0),
        ((None, None), 2),
        (("saved-1", None, "saved-2"), 1),
    ],
)
def test_session_close_impact_counts_only_unsaved_conversation_tree_nodes(
    persisted_message_ids: tuple[str | None, ...],
    expected_unsaved_count: int,
) -> None:
    messages = [
        ConsoleChatMessage(
            role=ConsoleMessageRole.USER,
            content=f"message-{index}",
            persisted_message_id=persisted_message_id,
        )
        for index, persisted_message_id in enumerate(persisted_message_ids)
    ]
    store = SimpleNamespace(
        all_messages_for_session=lambda _session_id: messages,
        sessions=lambda: (SimpleNamespace(id="session-1", pending_attachments=[]),),
        session_draft=lambda _session_id: "",
    )
    lifecycle = ConsoleLifecycleImpact(
        revision=7,
        live_run_count=0,
        queued_session_count=0,
        unsent_prompt_count=0,
    )
    runtime = SimpleNamespace(
        lifecycle_impact=lambda *, session_id: (
            lifecycle if session_id == "session-1" else None
        ),
        pending_round_kinds=lambda _session_id: frozenset(),
    )
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._chat_store_accessor = lambda: store
    controller._composer_accessor = lambda: None
    controller._ensure_console_chat_controller_fn = lambda: runtime
    controller._console_runtime_accessor = lambda: SimpleNamespace(
        recoveries_for_session=lambda _session_id: ()
    )

    impact = controller._session_close_impact("session-1")

    assert impact is not None
    assert impact.transcript_message_count == expected_unsaved_count
    assert impact.lifecycle is lifecycle
    assert impact.unsent_turn_count == 0


def _idle_lifecycle() -> ConsoleLifecycleImpact:
    return ConsoleLifecycleImpact(
        revision=3, live_run_count=0, queued_session_count=0, unsent_prompt_count=0
    )


_SAVED = "saved-id"
_SYSTEM = ConsoleMessageRole.SYSTEM
_USER = ConsoleMessageRole.USER
_ASSISTANT = ConsoleMessageRole.ASSISTANT


@pytest.mark.parametrize(
    ("rows", "expected_unsaved_count"),
    [
        # A saved chat whose only unsaved row is a /help listing.
        (((_USER, _SAVED), (_ASSISTANT, _SAVED), (_SYSTEM, None)), 0),
        # Command output and notices alone, in a chat with nothing saved.
        (((_SYSTEM, None), (_SYSTEM, None)), 0),
        # Beside real unsaved messages, only the real ones count.
        (((_USER, None), (_ASSISTANT, None), (_SYSTEM, None)), 2),
        (((_SYSTEM, None), (_USER, None)), 1),
    ],
)
def test_session_close_impact_leaves_console_command_and_notice_rows_out(
    rows: tuple[tuple[ConsoleMessageRole, str | None], ...],
    expected_unsaved_count: int,
) -> None:
    """TASK-33628.16, owner decision 2026-10-29: /help, /doctor and error
    notices are Console's own SYSTEM rows; they are never loss."""
    messages = [
        ConsoleChatMessage(
            role=role, content=f"row-{index}", persisted_message_id=persisted_id
        )
        for index, (role, persisted_id) in enumerate(rows)
    ]
    store = SimpleNamespace(
        all_messages_for_session=lambda _session_id: messages,
        sessions=lambda: (SimpleNamespace(id="session-1", pending_attachments=[]),),
        session_draft=lambda _session_id: "",
    )
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._chat_store_accessor = lambda: store
    controller._composer_accessor = lambda: None
    controller._ensure_console_chat_controller_fn = lambda: SimpleNamespace(
        lifecycle_impact=lambda *, session_id: _idle_lifecycle(),
        pending_round_kinds=lambda _session_id: frozenset(),
    )
    controller._console_runtime_accessor = lambda: SimpleNamespace(
        recoveries_for_session=lambda _session_id: ()
    )

    impact = controller._session_close_impact("session-1")

    assert impact is not None
    assert impact.transcript_message_count == expected_unsaved_count
    assert impact.has_loss_risk is bool(expected_unsaved_count)


def test_session_close_impact_counts_parked_unsent_turns_as_loss() -> None:
    """TASK-33628.1 AC#3: a parked recovery alone is a reason to ask."""
    store = SimpleNamespace(
        all_messages_for_session=lambda _session_id: [],
        sessions=lambda: (SimpleNamespace(id="session-1", pending_attachments=[]),),
        session_draft=lambda _session_id: "",
    )
    chat_controller = SimpleNamespace(
        lifecycle_impact=lambda *, session_id: _idle_lifecycle(),
        pending_round_kinds=lambda _session_id: frozenset(),
    )
    parked = {"session-1": ("turn-a", "turn-b"), "session-2": ("turn-c",)}
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._chat_store_accessor = lambda: store
    controller._composer_accessor = lambda: None
    controller._ensure_console_chat_controller_fn = lambda: chat_controller
    controller._console_runtime_accessor = lambda: SimpleNamespace(
        recoveries_for_session=lambda session_id: parked.get(session_id, ())
    )

    impact = controller._session_close_impact("session-1")

    assert impact is not None
    assert impact.unsent_turn_count == 2
    assert impact.has_loss_risk is True


def test_close_dialog_lists_only_non_zero_rows_including_unsent_turns() -> None:
    """The close copy names parked turns and leaves every zero row out."""
    from tldw_chatbook.UI.Console_Modules.loss_inventory import close_dialog_message
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionCloseImpact

    message = close_dialog_message(
        ConsoleSessionCloseImpact(
            session_id="session-1",
            transcript_message_count=0,
            lifecycle=_idle_lifecycle(),
            unsent_turn_count=2,
        )
    )

    # TASK-47884: tabs are named by title, so no numbering note.
    assert message.splitlines() == [
        "Saved history stays in Library.",
        "Closing will discard or cancel:",
        "Unsent turns needing attention: 2",
    ]


def _draft_only_impact(session_id: str) -> object:
    from tldw_chatbook.UI.Console_Modules.session import ConsoleSessionCloseImpact

    return ConsoleSessionCloseImpact(
        session_id=session_id,
        transcript_message_count=0,
        lifecycle=_idle_lifecycle(),
        has_draft=True,
    )


@pytest.mark.parametrize(
    ("tab_count", "expected_names"),
    [
        (5, '"Tab 1", "Tab 2", "Tab 3", "Tab 4", "Tab 5"'),
        (6, '"Tab 1", "Tab 2", "Tab 3", "Tab 4", "Tab 5" and 1 more'),
        (8, '"Tab 1", "Tab 2", "Tab 3", "Tab 4", "Tab 5" and 3 more'),
    ],
)
def test_quit_dialog_names_five_tabs_then_counts_the_rest(
    tab_count: int, expected_names: str
) -> None:
    """Quit names at most five affected tabs, then says how many more."""
    from tldw_chatbook.UI.Console_Modules.loss_inventory import (
        ConsoleQuitImpact,
        quit_dialog_message,
    )

    impact = ConsoleQuitImpact(
        revision=3,
        tabs=tuple(
            (f"Tab {index}", _draft_only_impact(f"session-{index}"))
            for index in range(1, tab_count + 1)
        ),
    )

    lines = quit_dialog_message(impact).splitlines()

    assert f"Unsent drafts: {tab_count}" in lines
    assert f"Affected tabs: {expected_names}" in lines


@pytest.mark.parametrize(
    ("stored_title", "shown"),
    [
        ("", "Untitled chat"),
        ("private case 827", "private case 827"),
        ("[bold]Plan[/bold]", "[bold]Plan[/bold]"),
        ("[b]x[/] two\nlines", "[b]x[/] two lines"),
        ("\x1b[31mred\x07", "?[31mred?"),
        ("x" * 80, "x" * 18 + "…"),
    ],
)
def test_close_and_quit_name_a_tab_by_its_strip_title(
    stored_title: str, shown: str
) -> None:
    """TASK-47884 (ADR-098 amendment): the close dialog, its failure toasts and
    the quit list name a tab by the title its strip shows: one safe line,
    controls neutralised, cut to the strip's width with an ellipsis."""
    from tldw_chatbook.UI.Console_Modules.loss_inventory import (
        ConsoleQuitImpact,
        quit_dialog_message,
    )
    from tldw_chatbook.Widgets.Console.console_session_surface import (
        ConsoleSessionSurface,
    )

    store = SimpleNamespace(
        sessions=lambda: (SimpleNamespace(id="session-1", title=stored_title),)
    )
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._chat_store_accessor = lambda: store

    assert controller._session_close_display_title("session-1") == shown
    if stored_title:
        assert shown == ConsoleSessionSurface._display_title(stored_title)
    impact = ConsoleQuitImpact(
        revision=1, tabs=(("Tab 1", _draft_only_impact("session-1")),)
    )
    lines = quit_dialog_message(impact, store).splitlines()
    assert f'Affected tabs: "{shown}"' in lines
    assert not any("Tab numbers" in line for line in lines)


def test_quit_list_tells_tabs_with_the_same_title_apart_by_position() -> None:
    """TASK-47884 review: every Temporary tab is titled "Temporary", so the
    quit list read '"Temporary", "Temporary"'."""
    from tldw_chatbook.UI.Console_Modules.loss_inventory import (
        ConsoleQuitImpact,
        quit_dialog_message,
    )

    store = SimpleNamespace(
        sessions=lambda: tuple(
            SimpleNamespace(id=f"s{index}", title=title)
            for index, title in enumerate(("Temporary", "Plan", "Temporary"), start=1)
        )
    )
    impact = ConsoleQuitImpact(
        revision=1,
        tabs=tuple(
            (f"Tab {index}", _draft_only_impact(f"s{index}")) for index in (1, 2, 3)
        ),
    )
    assert (
        'Affected tabs: "Temporary" (tab 1), "Plan", "Temporary" (tab 3)'
        in quit_dialog_message(impact, store).splitlines()
    )


def test_loss_projection_stays_content_free_and_titles_are_added_when_rendered() -> None:
    from tldw_chatbook.UI.Console_Modules.loss_inventory import (
        console_quit_impact,
        quit_dialog_message,
    )

    sessions = [
        SimpleNamespace(
            id=str(index), title=f"private title {index}", pending_attachments=[]
        )
        for index in range(3)
    ]
    store = SimpleNamespace(
        sessions=lambda: sessions,
        all_messages_for_session=lambda _id: [],
        session_draft=lambda session_id: "private draft" if session_id == "1" else "",
    )
    runtime = SimpleNamespace(
        chat_controller=SimpleNamespace(
            store=store,
            lifecycle_impact=lambda **_kwargs: _idle_lifecycle(),
            pending_round_kinds=lambda _id: frozenset(),
        ),
        recoveries_for_session=lambda _id: (),
    )
    controller = ConsoleSessionController.__new__(ConsoleSessionController)
    controller._chat_store_accessor = lambda: store
    impact = console_quit_impact(runtime)
    # The projection stays content-free (TASK-33628.17); TASK-47884 adds the
    # title only when the dialog text is rendered.
    assert [(title, loss.session_id) for title, loss in impact.tabs] == [("Tab 2", "1")]
    assert "private" not in repr(impact)
    assert "private" not in quit_dialog_message(impact)
    assert 'Affected tabs: "private title 1"' in quit_dialog_message(impact, store)
    assert controller._session_close_display_title("1") == "private title 1"
    assert controller._session_close_display_title("gone") == "Tab"
