"""Controller-level tests for the TASK-31759 More-menu note actions.

Covers ``ConsoleChatController.build_transcript_note`` and
``summarize_span_as_note``: span slicing (inclusive, active-path only,
USER/ASSISTANT rows), note formatting, gates, and the core contract that
the summarize path is STATELESS with respect to compaction -- no attempt
ledger rows, no context-summary boundary move. Reuses the fake-gateway
harness shape from ``test_console_rewind_summarize.py``.
"""

import asyncio
from types import SimpleNamespace

import pytest

from tldw_chatbook.Chat.chat_persistence_service import ChatPersistenceService
from tldw_chatbook.Chat.console_chat_controller import (
    ConsoleChatController,
    ConsoleNoteDraft,
    ConsoleSubmitResult,
)
from tldw_chatbook.Chat.console_chat_models import ConsoleMessageRole
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_provider_gateway import (
    AuxiliaryCompletionResult,
    ConsoleProviderResolution,
)
from tldw_chatbook.Chat.message_metadata import AgentChatStartMetadata, MessageMetadata
from tldw_chatbook.Chat.provider_usage import ProviderUsage
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from Tests.console_provider_doubles import provider_resolution
from Tests.private_profile import private_profile_test


class NoteSummaryGateway:
    """Fake gateway capturing the auxiliary summary call."""

    def __init__(self, summary: str = "NOTE SUMMARY", ready: bool = True) -> None:
        self.summary = summary
        self.ready = ready
        self.captured_auxiliary = None
        self.calls = 0

    async def resolve_for_send(self, selection):
        destination = provider_resolution(
            ready=True,
            provider="llama_cpp",
            model="test-model",
            base_url="http://127.0.0.1:9099",
        ).resolved_destination
        return ConsoleProviderResolution(
            ready=self.ready,
            provider="llama_cpp",
            model="test-model",
            base_url="http://127.0.0.1:9099",
            max_tokens=512,
            visible_copy="" if self.ready else "Provider blocked: no key.",
            resolved_destination=destination if self.ready else None,
        )

    async def complete_auxiliary(self, request):
        self.calls += 1
        self.captured_auxiliary = request
        return AuxiliaryCompletionResult(
            provider=request.resolution.provider,
            model=request.resolution.model or "test-model",
            text=self.summary,
            usage=ProviderUsage(
                uncached_input=20,
                output=5,
                provider=request.resolution.provider,
                model=request.resolution.model or "test-model",
            ),
        )

    async def stream_chat(self, resolution, messages, **kwargs):  # pragma: no cover
        yield ""


def _note_controller(tmp_path, *, gateway=None):
    db = CharactersRAGDB(tmp_path / "note-span.sqlite", "note-span")
    store = ConsoleChatStore(persistence=ChatPersistenceService(db))
    session = store.create_session()
    store.persist_session_if_needed(session.id)
    resolved_gateway = gateway or NoteSummaryGateway()
    controller = ConsoleChatController(
        store=store,
        provider_gateway=resolved_gateway,
    )
    return controller, store, session, resolved_gateway, db


def _seed_rows(store, session_id):
    """U1/A1/U2/A2 then a TOOL row then U3/A3; returns the appended rows."""
    rows = []
    for role, content in (
        (ConsoleMessageRole.USER, "first question"),
        (ConsoleMessageRole.ASSISTANT, "first answer"),
        (ConsoleMessageRole.USER, "second question"),
        (ConsoleMessageRole.ASSISTANT, "second answer"),
        (ConsoleMessageRole.TOOL, "tool noise"),
        (ConsoleMessageRole.USER, "third question"),
        (ConsoleMessageRole.ASSISTANT, "third answer"),
    ):
        rows.append(store.append_message(session_id, role=role, content=content))
    return tuple(rows)


@pytest.mark.asyncio
@private_profile_test
async def test_build_transcript_note_is_inclusive_and_user_assistant_only(
    tmp_path, request
):
    controller, store, session, _gateway, _db = _note_controller(tmp_path)
    rows = _seed_rows(store, session.id)

    draft = controller.build_transcript_note(rows[3].id)

    assert isinstance(draft, ConsoleNoteDraft)
    assert draft.title == "Transcript: first question"
    assert draft.content.startswith("> Generated: ")
    assert "**User:** first question" in draft.content
    assert "**Assistant:** first answer" in draft.content
    assert "**Assistant:** second answer" in draft.content
    # Inclusive boundary: nothing AFTER the selected row, and the TOOL row
    # never appears.
    assert "third" not in draft.content
    assert "tool noise" not in draft.content


@pytest.mark.asyncio
@private_profile_test
async def test_build_transcript_note_accepts_assistant_target(tmp_path, request):
    controller, store, session, _gateway, _db = _note_controller(tmp_path)
    rows = _seed_rows(store, session.id)

    draft = controller.build_transcript_note(rows[6].id)

    assert isinstance(draft, ConsoleNoteDraft)
    assert "**Assistant:** third answer" in draft.content


@pytest.mark.asyncio
@private_profile_test
async def test_note_actions_block_off_path_and_unknown_targets(tmp_path, request):
    controller, store, session, _gateway, _db = _note_controller(tmp_path)
    _rows = _seed_rows(store, session.id)

    blocked_transcript = controller.build_transcript_note("no-such-message")
    assert isinstance(blocked_transcript, ConsoleSubmitResult)
    assert blocked_transcript.accepted is False
    assert blocked_transcript.visible_copy

    blocked_summary = await controller.summarize_span_as_note("no-such-message")
    assert isinstance(blocked_summary, ConsoleSubmitResult)
    assert blocked_summary.accepted is False
    assert blocked_summary.visible_copy


@pytest.mark.asyncio
@private_profile_test
async def test_summarize_span_as_note_returns_draft_without_compaction_writes(
    tmp_path, request
):
    controller, store, session, gateway, db = _note_controller(tmp_path)
    rows = _seed_rows(store, session.id)

    draft = await controller.summarize_span_as_note(rows[3].id)

    assert isinstance(draft, ConsoleNoteDraft)
    assert draft.title == "Summary: first question"
    assert "NOTE SUMMARY" in draft.content
    assert draft.content.startswith("> Generated: ")
    # The auxiliary call carried the note-summarize system prompt and the
    # span text (inclusive, tool-free) as the user message.
    assert gateway.calls == 1
    sent = list(gateway.captured_auxiliary.messages)
    assert sent[0]["role"] == "system"
    assert "saved as a note" in sent[0]["content"]
    user_text = sent[1]["content"]
    assert "User: first question" in user_text
    assert "Assistant: second answer" in user_text
    assert "third" not in user_text
    assert "tool noise" not in user_text
    # Stateless contract: the rewind context summary and boundary are
    # untouched, and no auxiliary attempt ledger rows were written.
    assert store.session_context_summary(session.id) == (None, None)
    with db.get_connection() as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM console_auxiliary_attempts"
        ).fetchone()[0]
    assert count == 0


@pytest.mark.asyncio
@private_profile_test
async def test_summarize_span_as_note_blocks_when_provider_not_ready(tmp_path, request):
    controller, store, session, _gateway, _db = _note_controller(
        tmp_path, gateway=NoteSummaryGateway(ready=False)
    )
    rows = _seed_rows(store, session.id)

    blocked = await controller.summarize_span_as_note(rows[3].id)

    assert isinstance(blocked, ConsoleSubmitResult)
    assert blocked.accepted is False
    assert "Provider blocked" in blocked.visible_copy


@pytest.mark.asyncio
@private_profile_test
async def test_summarize_span_as_note_blocks_oversized_span(
    tmp_path, monkeypatch, request
):
    controller, store, session, gateway, _db = _note_controller(tmp_path)
    rows = _seed_rows(store, session.id)
    # Shrink the span budget so the seeded span blows past it; the action
    # must BLOCK (user-visible copy), never silently trim oldest turns --
    # a note that quietly omits turns is worse than no note.
    monkeypatch.setattr(controller, "_SUMMARY_SPAN_TOKEN_BUDGET", 3)

    blocked = await controller.summarize_span_as_note(rows[3].id)

    assert isinstance(blocked, ConsoleSubmitResult)
    assert blocked.accepted is False
    assert "too large" in blocked.visible_copy
    assert gateway.calls == 0

# --- UI dispatch wiring (TASK-31759) ---------------------------------------


def _build_screen():
    from Tests.UI.app_factory import _build_test_app
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    app = _build_test_app()
    app.app_config["chat_defaults"] = {"provider": "llama_cpp", "model": "test-model"}
    app.app_config["api_settings"] = {
        "llama_cpp": {"api_url": "http://127.0.0.1:9099", "model": "test-model"}
    }
    app.chat_api_provider_value = "llama_cpp"
    app.chat_api_model_value = "test-model"
    return app, ChatScreen(app)


def _dispatch_event(action_id: str, message_id: str):
    """One Button.Pressed shaped as ``ConsoleTranscript.
    dispatch_captured_message_action`` posts it after a More-menu choice:
    the id plus both ``console_*`` attributes the dispatcher reads first.
    (task-32146 fix round 1: the bare-id form only ever reached the
    dispatcher's prefix table, which production never uses for More rows.)
    """
    from types import SimpleNamespace

    return SimpleNamespace(
        button=SimpleNamespace(
            id=f"console-message-action-{action_id}-{message_id}",
            console_action_id=action_id,
            console_message_id=message_id,
        ),
        stop=lambda: None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", ["summarize-note", "save-transcript-note"])
@private_profile_test
async def test_note_actions_dispatch_one_exclusive_note_worker(action_id, request):
    """Each More-menu note action routes to the shared console-note-actions
    worker group (never console-run, so it can never cancel a live stream)."""
    import asyncio
    from types import SimpleNamespace

    app, screen = _build_screen()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    completed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="done."
    )

    spawned = []

    def fake_run_worker(work, **kwargs):
        spawned.append(kwargs)
        if asyncio.iscoroutine(work):
            work.close()
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = fake_run_worker

    handled = await screen.handle_console_message_action(
        _dispatch_event(action_id, completed.id)
    )

    assert handled is True
    assert len(spawned) == 1
    assert spawned[0].get("group") == "console-note-actions"
    assert spawned[0].get("exclusive") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", ["summarize-note", "save-transcript-note"])
@private_profile_test
async def test_note_actions_mid_run_notify_instead_of_summarizing(action_id, request):
    """With a run streaming, the note actions must not reach a provider
    call: the worker resolves to the controller's active-run rejection and
    surfaces it as a notice."""
    import asyncio
    from types import SimpleNamespace

    from tldw_chatbook.Chat.console_chat_models import (
        ConsoleRunState,
        ConsoleRunStatus,
    )

    app, screen = _build_screen()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    completed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="done."
    )
    notices: list[str] = []

    tasks: list[asyncio.Future] = []

    def capture_worker(work, **kwargs):
        notices.append("spawned")
        tasks.append(asyncio.ensure_future(work))
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = capture_worker
    app.notify = lambda message, **kwargs: notices.append(str(message))
    screen._ensure_console_chat_controller()._set_run_state(
        ConsoleRunState(ConsoleRunStatus.STREAMING, "Streaming response.")
    )

    handled = await screen.handle_console_message_action(
        _dispatch_event(action_id, completed.id)
    )

    assert handled is True
    for task in tasks:
        await task
    # The worker ran to completion and the controller's run gate produced
    # the user-visible rejection.
    assert any("run" in note.lower() for note in notices), notices


# --- Review follow-ups (Qodo on PR #2467) -----------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("action_id", ["summarize-note", "save-transcript-note"])
@pytest.mark.parametrize(
    ("origin", "speaker"),
    [
        ("", "User"),
        ("agent_chat_start", "Agent handoff"),
        ("untrusted", "Unverified handoff"),
    ],
)
@private_profile_test
async def test_note_actions_persist_through_notes_service(
    action_id, origin, speaker, request
):
    """End-to-end (review follow-up): driving each action's worker against
    a stubbed notes service persists the draft with the expected title,
    content, scope, keywords, and the app's configured notes identity."""
    app, screen = _build_screen()
    app.notes_user_id = "notes-owner-1"
    saved: list[dict] = []

    class StubNotesService:
        async def save_note(self, **kwargs):
            saved.append(kwargs)
            return {"note_id": "n1"}

    app.notes_scope_service = StubNotesService()
    screen._ensure_console_chat_controller()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    store.append_message(
        session.id,
        role=ConsoleMessageRole.USER,
        content="the question",
        metadata=MessageMetadata(
            origin=origin,
            agent_chat_start=(
                AgentChatStartMetadata("attempt-1", "run-1", "source-1")
                if origin == "agent_chat_start"
                else None
            ),
        ),
    )
    completed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="the answer"
    )
    store._message_or_raise(completed.id).persisted_message_id = "saved-9"
    # The save tail runs through run_worker (it needs a live Textual app
    # context); capture the coroutine instead so the save can be awaited
    # and asserted here.
    work: list = []
    scheduled: list = []

    def capture_worker(coroutine, **kwargs):
        scheduled.append(kwargs)
        work.append(coroutine)
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = capture_worker
    if action_id == "summarize-note":
        # No live provider under the pytest app fixture (the stateless
        # summary seam's contract is covered by the controller-level tests
        # above); stub the controller boundary so this test exercises the
        # save path end-to-end.
        async def fake_summarize(message_id):
            return ConsoleNoteDraft(
                title="Summary: the question",
                content="> Generated: test\n\nSTUB SUMMARY",
            )

        screen._ensure_console_chat_controller().summarize_span_as_note = (
            fake_summarize
        )

    worker = (
        screen._message._summarize_console_span_as_note(completed.id)
        if action_id == "summarize-note"
        else screen._message._save_console_transcript_as_note(completed.id)
    )
    await worker
    assert len(scheduled) == 1
    assert scheduled[0].get("group") == "console-note-actions"
    for coroutine in work:
        await coroutine

    assert len(saved) == 1
    call = saved[0]
    assert call["scope"] == "local_note"
    assert call["keywords"] == ["console", "message:saved-9"]
    assert call["user_id"] == "notes-owner-1"
    assert call["title"].startswith(
        "Summary: " if action_id == "summarize-note" else "Transcript: "
    )
    if action_id == "summarize-note":
        assert call["content"].startswith("> Generated: ")
        assert "STUB SUMMARY" in call["content"]
    else:
        assert f"**{speaker}:** the question" in call["content"]
        assert call["content"].startswith("> Generated: ")
        assert "> Up to message: saved-9\n" in call["content"]
        assert "**Assistant:** the answer" in call["content"]


@pytest.mark.asyncio
@private_profile_test
async def test_oversized_span_blocks_at_the_real_budget(tmp_path, request):
    """Review follow-up (bug fix): the budget check must see the UNTRIMMED
    span. _build_summary_span_text silently drops oldest turns, so checking
    after it could never fire; a >12k-token span must now block outright."""
    controller, store, session, gateway, _db = _note_controller(tmp_path)
    big = "word " * 13_000
    store.append_message(
        session.id, role=ConsoleMessageRole.USER, content=big, persist=True
    )
    target = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="short", persist=True
    )

    blocked = await controller.summarize_span_as_note(target.id)

    assert isinstance(blocked, ConsoleSubmitResult)
    assert blocked.accepted is False
    assert "too large" in blocked.visible_copy
    assert gateway.calls == 0


# --- task-32146: capture one answer as a Library note -----------------------


@pytest.mark.asyncio
@private_profile_test
async def test_capture_note_dispatches_one_exclusive_note_worker(request):
    """The new per-message capture rides the same note worker group as the
    TASK-31759 span actions (never console-run, so it cannot cancel a
    live stream)."""
    app, screen = _build_screen()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    completed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="the answer"
    )

    spawned = []

    def fake_run_worker(work, **kwargs):
        spawned.append(kwargs)
        if asyncio.iscoroutine(work):
            work.close()
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = fake_run_worker

    handled = await screen.handle_console_message_action(
        _dispatch_event("capture-note", completed.id)
    )

    assert handled is True
    assert len(spawned) == 1
    assert spawned[0].get("group") == "console-note-actions"
    assert spawned[0].get("exclusive") is True


@pytest.mark.asyncio
@private_profile_test
async def test_capture_note_records_the_conversation_and_message_it_came_from(request):
    """task-32146 AC#2: the captured note is titled by the answer's own
    first line, carries the answer verbatim, and records its provenance as
    keywords; the created note id is handed to the receipt."""
    app, screen = _build_screen()
    app.notes_user_id = "notes-owner-1"
    saved: list[dict] = []

    class StubNotesService:
        async def save_note(self, **kwargs):
            saved.append(kwargs)
            return {"id": "note-42", "version": 1}

    app.notes_scope_service = StubNotesService()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    session.persisted_conversation_id = "conv-7"
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    completed = store.append_message(
        session.id,
        role=ConsoleMessageRole.ASSISTANT,
        content="Use a worker for slow work.\n\nThen stream the result.",
    )
    store._message_or_raise(completed.id).persisted_message_id = "saved-9"

    offered: list[str] = []

    async def fake_receipt(note_id: str) -> None:
        offered.append(note_id)

    screen._message._offer_captured_note_handoff = fake_receipt

    await screen._message._capture_console_answer_as_note(completed.id)

    assert len(saved) == 1
    call = saved[0]
    assert call["scope"] == "local_note"
    assert call["title"] == "Use a worker for slow work."
    assert call["content"] == (
        "Use a worker for slow work.\n\nThen stream the result."
    )
    assert call["keywords"] == [
        "console",
        "conversation:conv-7",
        "message:saved-9",
    ]
    assert call["user_id"] == "notes-owner-1"
    assert offered == ["note-42"]


@pytest.mark.asyncio
@private_profile_test
async def test_console_note_writes_use_the_configured_notes_identity(request):
    """Regression (task-32146): Save as... > Note wrote under a `current_user`
    attribute that nothing in the tree ever sets, so every note it saved
    carried the literal "default_user" as its author id (the client_id sync
    attribution and optimistic locking read) and opened a second cached DB
    connection. Not a visibility bug -- notes have no owner column and the
    list has no owner filter -- so this pins only the identity recorded
    (fix round 1 corrected the docstring; the assertion is unchanged)."""
    app, screen = _build_screen()
    app.notes_user_id = "notes-owner-1"
    saved: list[dict] = []

    class StubNotesService:
        async def save_note(self, **kwargs):
            saved.append(kwargs)
            return {"id": "note-9"}

    app.notes_scope_service = StubNotesService()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    message = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="the answer"
    )

    await screen._message._save_console_message_as_note(message.id)

    assert saved and saved[0]["user_id"] == "notes-owner-1"


@pytest.mark.asyncio
@private_profile_test
async def test_capture_note_dispatch_refuses_a_temporary_chat_before_any_worker(
    request,
):
    """task-32146 fix round 1 (review finding 3): the ephemeral registry is
    consulted again at dispatch -- the same defence the regenerate
    image/video branches carry -- so a temporary chat gets the registry's
    reason and no note worker is started, whatever built the button."""
    from tldw_chatbook.Chat.console_ephemeral import EPHEMERAL_BLOCKED_ACTIONS

    app, screen = _build_screen()
    store = screen._ensure_console_chat_store()
    session = store.ensure_session()
    session.ephemeral = True
    store.append_message(session.id, role=ConsoleMessageRole.USER, content="q")
    completed = store.append_message(
        session.id, role=ConsoleMessageRole.ASSISTANT, content="the answer"
    )
    assert screen._message._console_active_session_is_ephemeral() is True

    spawned = []

    def fake_run_worker(work, **kwargs):
        spawned.append(kwargs)
        if asyncio.iscoroutine(work):
            work.close()
        return SimpleNamespace(cancel=lambda: None)

    screen.run_worker = fake_run_worker
    notices: list[tuple[str, str | None]] = []
    app.notify = lambda message, **kwargs: notices.append(
        (message, kwargs.get("severity"))
    )

    handled = await screen.handle_console_message_action(
        _dispatch_event("capture-note", completed.id)
    )

    assert handled is True
    assert spawned == []
    assert notices == [(EPHEMERAL_BLOCKED_ACTIONS["capture-note"], "warning")]


@pytest.mark.asyncio
@private_profile_test
async def test_a_note_summary_is_refused_during_the_emergency_stop(tmp_path, request):
    """TASK-33620.1.1: summarize-to-note is a model call, refused like a send."""
    from tldw_chatbook import emergency_stop

    controller, store, session, gateway, _db = _note_controller(tmp_path)
    rows = _seed_rows(store, session.id)
    stop = emergency_stop.default_emergency_stop_path()
    emergency_stop.set_emergency_stop(stop, reason="summaries held")

    held = await controller.summarize_span_as_note(rows[3].id)

    assert isinstance(held, ConsoleSubmitResult) and held.accepted is False
    assert "(summaries held)" in held.visible_copy
    assert gateway.calls == 0, "the note summary reached the model during the stop"

    emergency_stop.clear_emergency_stop(stop)
    draft = await controller.summarize_span_as_note(rows[3].id)
    assert isinstance(draft, ConsoleNoteDraft) and gateway.calls == 1
