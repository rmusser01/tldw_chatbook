"""Established chat ownership must not trigger unused registry reads."""

from types import SimpleNamespace

import pytest

from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

pytestmark = pytest.mark.bootstrap_profile


@pytest.mark.parametrize("resume_pending", [False, True])
def test_established_store_does_not_read_unused_workspace_context(
    monkeypatch, resume_pending
):
    screen = ChatScreen.__new__(ChatScreen)
    store = SimpleNamespace(active_session_id="established-session")
    screen._console_runtime_ref = SimpleNamespace(
        chat_store=store, canvas_controller=None
    )

    def unused():
        raise AssertionError(
            "Established sessions own their context; registry read is unused"
        )

    screen._workspace = SimpleNamespace(_current_console_workspace_context=unused)
    monkeypatch.setattr(
        ChatScreen, "_console_ordered_resume_pending", lambda self: resume_pending
    )
    assert screen._ensure_console_chat_store() is store


def test_empty_store_still_aligns_with_current_workspace(monkeypatch):
    screen = ChatScreen.__new__(ChatScreen)
    landed = []
    context = object()
    store = SimpleNamespace(active_session_id=None, set_workspace_context=landed.append)
    screen._console_runtime_ref = SimpleNamespace(
        chat_store=store, canvas_controller=None
    )
    screen._workspace = SimpleNamespace(
        _current_console_workspace_context=lambda: context
    )
    monkeypatch.setattr(
        ChatScreen, "_console_ordered_resume_pending", lambda self: False
    )
    assert screen._ensure_console_chat_store() is store
    assert landed == [context]


def test_established_store_checks_canvas_without_revisiting_startup(monkeypatch):
    screen = ChatScreen.__new__(ChatScreen)
    store = SimpleNamespace(active_session_id="existing")
    checked, bound, resume_reads = [], [], []
    screen._console_runtime_ref = SimpleNamespace(
        chat_store=store,
        canvas_controller=object(),
        view=screen,
        canvas_native_view_is_bound=lambda view, **hooks: (
            checked.append((view, hooks)) or False
        ),
        bind_canvas_native_view=lambda **hooks: bound.append(hooks),
    )
    monkeypatch.setattr(
        ChatScreen,
        "_console_ordered_resume_pending",
        lambda self: resume_reads.append(True) or False,
    )

    assert screen._ensure_console_chat_store() is store

    assert not resume_reads
    assert len(checked) == len(bound) == 1
    assert checked[0] == (screen, bound[0])
    assert (
        bound[0]["publication_guard"] == screen._console_canvas_publication_is_current
    )


def test_session_established_during_workspace_read_keeps_its_own_context(monkeypatch):
    screen = ChatScreen.__new__(ChatScreen)
    landed = []
    store = SimpleNamespace(active_session_id=None, set_workspace_context=landed.append)
    screen._console_runtime_ref = SimpleNamespace(
        chat_store=store, canvas_controller=None
    )

    def workspace_context():
        store.active_session_id = "newly-attached"
        return object()

    screen._workspace = SimpleNamespace(
        _current_console_workspace_context=workspace_context
    )
    monkeypatch.setattr(
        ChatScreen, "_console_ordered_resume_pending", lambda self: False
    )

    assert screen._ensure_console_chat_store() is store
    assert store.active_session_id == "newly-attached"
    assert not landed


@pytest.mark.parametrize("create", [False, True])
def test_pending_resume_keeps_global_context_until_hydration(monkeypatch, create):
    screen = ChatScreen.__new__(ChatScreen)
    roots = []
    store = SimpleNamespace(active_session_id=None, set_workspace_context=roots.append)

    def ensure_chat_store(*, workspace_context, on_scope_flushed):
        roots.append(workspace_context)
        return store

    screen._console_runtime_ref = SimpleNamespace(
        chat_store=None if create else store,
        ensure_chat_store=ensure_chat_store,
        canvas_controller=None,
    )
    screen._workspace = SimpleNamespace(
        _current_console_workspace_context=lambda: pytest.fail(
            "resume read the registry"
        )
    )
    monkeypatch.setattr(
        ChatScreen, "_console_ordered_resume_pending", lambda self: True
    )

    assert screen._ensure_console_chat_store() is store
    assert roots == ([None] if create else [])
