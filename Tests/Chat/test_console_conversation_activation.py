from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from textual.css.query import NoMatches

from tldw_chatbook.Character_Chat.character_conversation_navigation import (
    LocalCharacterConversationTarget,
    ResolvedLocalCharacterKey,
)
from tldw_chatbook.Chat.console_chat_store import (
    ConsoleChatStore,
    ConsoleSavedSessionCleanup,
)
from tldw_chatbook.Chat.console_conversation_activation import (
    CharacterConversationActivationRequest,
    ConsoleActivationCommit,
    ConsoleActivationResultKind,
    ConsoleConversationActivationCoordinator,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.UI.Console_Modules.workspace import ConsoleWorkspaceController

TARGET = LocalCharacterConversationTarget(
    ResolvedLocalCharacterKey("authority-A", 7), "conversation-X"
)
OTHER_TARGET = LocalCharacterConversationTarget(
    ResolvedLocalCharacterKey("authority-A", 7), "conversation-Y"
)


def test_activation_request_binds_target_authority_and_query_revision() -> None:
    """The Console receives the immutable authority/revision selected by Roleplay."""

    request = CharacterConversationActivationRequest(
        target=TARGET,
        data_authority_id="authority-A",
        data_revision=12,
    )

    assert request.target == TARGET
    assert request.data_authority_id == "authority-A"
    assert request.data_revision == 12
    with pytest.raises(ValueError, match="authority"):
        CharacterConversationActivationRequest(
            target=TARGET,
            data_authority_id="authority-B",
            data_revision=12,
        )


@dataclass
class _ConsoleState:
    active: str = "prior"
    sessions: tuple[str, ...] = ("prior",)
    visible: bool = False
    focused: bool = False


class _Harness:
    def __init__(self) -> None:
        self.state = _ConsoleState()
        self.commit_gate = asyncio.Event()
        self.finish_gate = asyncio.Event()
        self.open_calls = 0
        self.revalidation: ConsoleActivationResultKind | None = None
        self.fail = False
        self.force_invisible = False
        self.rolled_back_tokens: list[object] = []
        self.open_token = object()

    def capture(self) -> _ConsoleState:
        return _ConsoleState(**vars(self.state))

    async def revalidate(self, target: LocalCharacterConversationTarget):
        assert target in {TARGET, OTHER_TARGET}
        await self.commit_gate.wait()
        return self.revalidation

    async def open(self, target: LocalCharacterConversationTarget) -> object:
        assert target in {TARGET, OTHER_TARGET}
        self.open_calls += 1
        self.state.active = "target"
        self.state.sessions += ("target",)
        await self.finish_gate.wait()
        if self.fail:
            return ConsoleActivationCommit(False, self.open_token)
        self.state.visible = True
        self.state.focused = True
        return ConsoleActivationCommit(True, self.open_token)

    async def restore(self, prior: _ConsoleState) -> None:
        self.state.active = prior.active
        self.state.visible = prior.visible
        self.state.focused = prior.focused

    async def rollback_opened_target(self, token: object) -> None:
        self.rolled_back_tokens.append(token)
        self.state.sessions = tuple(
            session for session in self.state.sessions if session != "target"
        )

    def exact_visible(self, target: LocalCharacterConversationTarget) -> bool:
        return (
            target == TARGET
            and self.state.active == "target"
            and self.state.visible
            and self.state.focused
            and not self.force_invisible
        )

    def coordinator(self) -> ConsoleConversationActivationCoordinator[_ConsoleState]:
        return ConsoleConversationActivationCoordinator(
            capture_state=self.capture,
            revalidate=self.revalidate,
            open_target=self.open,
            rollback_opened_target=self.rollback_opened_target,
            restore_state=self.restore,
            exact_target_visible=self.exact_visible,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "open",
        "presentation",
        "rollback",
        "restore",
        "rollback-report",
        "restore-report",
    ],
)
async def test_presentation_refusal_is_identified_only_after_clean_rollback(fault):
    """A caller may explain a refusal, but must not disguise a real cleanup failure."""
    harness = _Harness()
    harness.commit_gate.set()
    harness.finish_gate.set()
    harness.fail = fault == "open"

    async def broken(_value):
        raise RuntimeError("installed boundary failed")

    async def refused(_value):
        return False

    def complete(_result):
        if fault == "presentation":
            raise RuntimeError("presentation failed")
        return False

    if fault == "rollback":
        harness.rollback_opened_target = broken
    elif fault == "restore":
        harness.restore = broken
    elif fault == "rollback-report":
        harness.rollback_opened_target = refused
    elif fault == "restore-report":
        harness.restore = refused
    result = await harness.coordinator().activate(
        TARGET, complete_presentation=complete
    )
    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.commit_started
    assert getattr(result, "presentation_refused", False) is (fault is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [None, "repaint", "focus"])
async def test_production_prior_restore_reports_swallowed_errors_to_coordinator(fault):
    """Best-effort production recovery must not claim a clean refusal after errors."""
    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._screen = SimpleNamespace()
    controller._chat_store_accessor = lambda: store
    controller._bind_composer_after_switch_fn = lambda: None
    controller._set_active_workspace_for_console_session = lambda _id: None
    controller._sync_chat_core_state_fn = lambda: None
    controller._sync_temporary_chip_fn = lambda: None

    def repaint():
        if fault == "repaint":
            raise RuntimeError("installed repaint failed")

    def focus(**_kwargs):
        if fault == "focus":
            raise RuntimeError("installed focus failed")

    controller._sync_native_console_chat_ui_fn = repaint
    controller._focus_composer_if_needed_fn = focus
    coordinator = ConsoleConversationActivationCoordinator(
        capture_state=lambda: prior.id,
        revalidate=lambda _target: None,
        open_target=lambda _target: ConsoleActivationCommit(True),
        rollback_opened_target=lambda _token: None,
        restore_state=controller._restore_character_conversation_prior_session,
        exact_target_visible=lambda _target: False,
    )
    result = await coordinator.activate(TARGET, complete_presentation=lambda _r: False)
    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.presentation_refused is (fault is None)


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_commit_waiter_can_start_before_its_exact_owner(owned, cancel):
    harness = _Harness()
    coordinator = harness.coordinator()
    completion = (lambda result: True) if owned else None
    cancellation = asyncio.Event()
    waiter = asyncio.create_task(
        coordinator.wait_until_commit_started(TARGET, complete_presentation=completion)
    )
    activation = None
    try:
        await asyncio.sleep(0)
        assert not waiter.done()
        activation = asyncio.create_task(
            coordinator.activate(TARGET, cancellation, complete_presentation=completion)
        )
        await asyncio.sleep(0)
        assert not waiter.done()
        if cancel:
            cancellation.set()
        harness.commit_gate.set()
        if cancel:
            with pytest.raises(RuntimeError, match="settled before commit"):
                await asyncio.wait_for(waiter, 2)
            assert harness.open_calls == 0
        else:
            await asyncio.wait_for(waiter, 2)
            assert harness.open_calls == 1
    finally:
        harness.commit_gate.set()
        harness.finish_gate.set()
        if activation is not None:
            await asyncio.wait_for(activation, 2)
        if not waiter.done():
            waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
    assert coordinator._active_presentation is None


@pytest.mark.asyncio
async def test_equal_target_different_presentation_does_not_join_owned_completion():
    harness = _Harness()
    coordinator = harness.coordinator()
    harness.commit_gate.set()
    completions = []

    def complete(result):
        completions.append(result.target)
        return True

    owned = asyncio.create_task(
        coordinator.activate(TARGET, complete_presentation=complete)
    )
    await asyncio.wait_for(
        coordinator.wait_until_commit_started(TARGET, complete_presentation=complete), 2
    )
    ordinary = asyncio.create_task(coordinator.activate(TARGET))
    try:
        await asyncio.sleep(0)
        assert not ordinary.done()
    finally:
        harness.finish_gate.set()
    outcomes = await asyncio.wait_for(asyncio.gather(owned, ordinary), 2)
    assert [outcome.kind for outcome in outcomes] == [
        ConsoleActivationResultKind.OPENED
    ] * 2
    assert completions == [TARGET]
    assert harness.open_calls == 2


@pytest.mark.asyncio
async def test_cancel_before_commit_changes_no_console_state() -> None:
    harness = _Harness()
    coordinator = harness.coordinator()
    cancellation = asyncio.Event()
    task = asyncio.create_task(coordinator.activate(TARGET, cancellation))
    cancellation.set()
    harness.commit_gate.set()

    result = await task

    assert result.kind is ConsoleActivationResultKind.CANCELLED_PRECOMMIT
    assert not result.commit_started
    assert harness.state == _ConsoleState()
    assert harness.open_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", (False, True))
async def test_precommit_cancelled_error_preserves_domain_target(wrapped) -> None:
    """An interrupted revalidation must not leak its request wrapper as target."""
    harness = _Harness()

    async def interrupted(_target):
        raise asyncio.CancelledError

    coordinator = ConsoleConversationActivationCoordinator(
        capture_state=harness.capture,
        revalidate=interrupted,
        open_target=harness.open,
        rollback_opened_target=harness.rollback_opened_target,
        restore_state=harness.restore,
        exact_target_visible=harness.exact_visible,
    )
    request = (
        CharacterConversationActivationRequest(TARGET, "authority-A", 12)
        if wrapped
        else TARGET
    )
    result = await coordinator.activate(request)
    assert result.target is TARGET
    assert result.kind is ConsoleActivationResultKind.CANCELLED_PRECOMMIT
    assert not result.commit_started
    assert harness.state == _ConsoleState()
    assert harness.open_calls == 0


@pytest.mark.asyncio
async def test_escape_after_commit_started_is_ignored() -> None:
    harness = _Harness()
    coordinator = harness.coordinator()
    cancellation = asyncio.Event()
    task = asyncio.create_task(coordinator.activate(TARGET, cancellation))
    harness.commit_gate.set()
    await coordinator.wait_until_commit_started(TARGET)
    cancellation.set()
    harness.finish_gate.set()

    result = await task

    assert result.kind is ConsoleActivationResultKind.OPENED
    assert result.commit_started


@pytest.mark.asyncio
async def test_failed_postcommit_open_rolls_back_to_exact_prior_session() -> None:
    harness = _Harness()
    harness.fail = True
    coordinator = harness.coordinator()
    harness.commit_gate.set()
    harness.finish_gate.set()

    result = await coordinator.activate(TARGET)

    assert result.kind is ConsoleActivationResultKind.FAILED
    assert result.commit_started
    assert harness.state == _ConsoleState()
    assert harness.rolled_back_tokens == [harness.open_token]


@pytest.mark.asyncio
async def test_double_activate_shares_one_attempt_and_one_runtime_session() -> None:
    harness = _Harness()
    coordinator = harness.coordinator()
    first = asyncio.create_task(coordinator.activate(TARGET))
    second = asyncio.create_task(coordinator.activate(TARGET))
    harness.commit_gate.set()
    await coordinator.wait_until_commit_started(TARGET)
    harness.finish_gate.set()

    first_result, second_result = await asyncio.gather(first, second)

    assert first_result == second_result
    assert harness.open_calls == 1
    assert harness.state.sessions == ("prior", "target")


@pytest.mark.asyncio
async def test_success_requires_exact_target_current_and_visible() -> None:
    harness = _Harness()
    harness.commit_gate.set()
    harness.finish_gate.set()
    harness.force_invisible = True
    coordinator = harness.coordinator()

    result = await coordinator.activate(TARGET)

    assert result.kind is ConsoleActivationResultKind.FAILED
    assert harness.state == _ConsoleState()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        ConsoleActivationResultKind.DATA_PROFILE_CHANGED,
        ConsoleActivationResultKind.CHARACTER_UNAVAILABLE,
        ConsoleActivationResultKind.NOT_FOUND,
    ],
)
async def test_profile_or_character_change_never_substitutes_a_target(
    failure: ConsoleActivationResultKind,
) -> None:
    harness = _Harness()
    harness.revalidation = failure
    harness.commit_gate.set()
    coordinator = harness.coordinator()

    result = await coordinator.activate(TARGET)

    assert result.kind is failure
    assert not result.commit_started
    assert harness.open_calls == 0
    assert harness.state == _ConsoleState()


@pytest.mark.asyncio
async def test_different_targets_are_globally_serialized() -> None:
    """A second target cannot enter revalidation while the first mutates Console."""

    first_revalidated = asyncio.Event()
    release_first = asyncio.Event()
    second_revalidated = asyncio.Event()
    calls: list[str] = []

    async def revalidate(target: LocalCharacterConversationTarget):
        calls.append(f"validate:{target.conversation_id}")
        if target == TARGET:
            first_revalidated.set()
            await release_first.wait()
        else:
            second_revalidated.set()

    async def open_target(target: LocalCharacterConversationTarget):
        calls.append(f"open:{target.conversation_id}")
        return target.conversation_id

    coordinator = ConsoleConversationActivationCoordinator(
        capture_state=lambda: None,
        revalidate=revalidate,
        open_target=open_target,
        rollback_opened_target=lambda _token: None,
        restore_state=lambda _prior: None,
        exact_target_visible=lambda _target: True,
    )
    first = asyncio.create_task(coordinator.activate(TARGET))
    await first_revalidated.wait()
    second = asyncio.create_task(coordinator.activate(OTHER_TARGET))
    await asyncio.sleep(0)

    assert not second_revalidated.is_set()
    release_first.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert first_result.kind is ConsoleActivationResultKind.OPENED
    assert second_result.kind is ConsoleActivationResultKind.OPENED
    assert calls == [
        "validate:conversation-X",
        "open:conversation-X",
        "validate:conversation-Y",
        "open:conversation-Y",
    ]


@pytest.mark.asyncio
async def test_disposable_console_workspaces_share_one_runtime_mutation_lane() -> None:
    """Two screen-owned coordinators cannot interleave through one app runtime."""

    runtime_lock = asyncio.Lock()
    first_entered = asyncio.Event()
    release_first = asyncio.Event()
    second_entered = asyncio.Event()

    async def first_open(_target):
        first_entered.set()
        await release_first.wait()
        return "runtime-X"

    async def second_open(_target):
        second_entered.set()
        return "runtime-Y"

    def coordinator(open_target):
        return ConsoleConversationActivationCoordinator(
            capture_state=lambda: None,
            revalidate=lambda _target: None,
            open_target=open_target,
            rollback_opened_target=lambda _token: None,
            restore_state=lambda _prior: None,
            exact_target_visible=lambda _target: True,
            mutation_lock=runtime_lock,
        )

    first = asyncio.create_task(coordinator(first_open).activate(TARGET))
    await first_entered.wait()
    second = asyncio.create_task(coordinator(second_open).activate(OTHER_TARGET))
    await asyncio.sleep(0)
    assert not second_entered.is_set()

    release_first.set()
    first_result, second_result = await asyncio.gather(first, second)
    assert first_result.kind is ConsoleActivationResultKind.OPENED
    assert second_result.kind is ConsoleActivationResultKind.OPENED
    assert second_entered.is_set()


@pytest.mark.asyncio
async def test_same_target_with_new_revision_waits_for_fresh_revalidation() -> None:
    """Only exact target+revision duplicates may join one activation attempt."""

    first_request = CharacterConversationActivationRequest(TARGET, "authority-A", 12)
    changed_request = CharacterConversationActivationRequest(TARGET, "authority-A", 13)
    first_gate = asyncio.Event()
    validated: list[int] = []

    async def revalidate(request):
        validated.append(request.data_revision)
        if request.data_revision == 12:
            await first_gate.wait()

    coordinator = ConsoleConversationActivationCoordinator(
        capture_state=lambda: None,
        revalidate=revalidate,
        open_target=lambda request: f"runtime-{request.data_revision}",
        rollback_opened_target=lambda _token: None,
        restore_state=lambda _prior: None,
        exact_target_visible=lambda _request: True,
    )
    first = asyncio.create_task(coordinator.activate(first_request))
    await asyncio.sleep(0)
    second = asyncio.create_task(coordinator.activate(changed_request))
    await asyncio.sleep(0)
    assert validated == [12]

    first_gate.set()
    await asyncio.gather(first, second)

    assert validated == [12, 13]


@pytest.mark.asyncio
async def test_production_workspace_reports_global_revision_staleness_as_failed(
    tmp_path,
) -> None:
    """An unrelated mutation requests refresh without blaming the valid card."""

    db = CharactersRAGDB(tmp_path / "activation.sqlite", client_id="activation")
    try:
        character_id = db.add_character_card({"name": "Ada"})
        authority = db.get_local_authority_id()
        assert character_id
        assert db.add_conversation(
            {
                "id": "conversation-X",
                "character_id": character_id,
                "assistant_kind": "character",
                "assistant_id": str(character_id),
                "assistant_authority_id": authority,
                "title": "Before mutation",
            }
        )
        assert db.add_conversation(
            {
                "id": "conversation-Y",
                "character_id": character_id,
                "assistant_kind": "character",
                "assistant_id": str(character_id),
                "assistant_authority_id": authority,
                "title": "Unrelated",
            }
        )
        captured_revision = db.get_character_conversation_search_revision()
        request = CharacterConversationActivationRequest(
            LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey(authority, character_id),
                "conversation-X",
            ),
            authority,
            captured_revision,
        )
        record = db.get_conversation_by_id("conversation-Y")
        assert record
        assert db.update_conversation(
            "conversation-Y", {"title": "After mutation"}, record["version"]
        )
        controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
        controller.app_instance = SimpleNamespace(chachanotes_db=db)

        result = await controller._revalidate_character_conversation_target(request)

        assert result is ConsoleActivationResultKind.FAILED

        fresh_request = CharacterConversationActivationRequest(
            request.target,
            authority,
            db.get_character_conversation_search_revision(),
        )
        assert fresh_request.data_revision != request.data_revision
        assert (
            await controller._revalidate_character_conversation_target(fresh_request)
            is None
        )
    finally:
        from Tests.conftest import _close_database_instance

        # All revalidation workers have returned; this test owns the entire file.
        _close_database_instance(db)
        assert db.registered_connection_count() == 0


def test_production_workspace_visibility_requires_settled_transcript_owner() -> None:
    """Store selection and composer focus cannot mask a stale transcript widget."""

    store = ConsoleChatStore()
    session = store.restore_persisted_session(
        title="Target",
        workspace_id=None,
        persisted_conversation_id="conversation-X",
        all_nodes=[],
    )
    composer = SimpleNamespace(ancestors=())
    stale_transcript = SimpleNamespace(
        _session_identity="different-session", display=True
    )

    class _Screen:
        is_mounted = True
        focused = composer
        _last_native_transcript_refresh_key = (1, ())
        _last_native_transcript_session_id = "different-session"

        @property
        def app(self):
            return SimpleNamespace(screen=self)

        def query_one(self, selector, _expect_type=None):
            if selector == "#console-native-composer":
                return composer
            if selector == "#console-native-transcript":
                return stale_transcript
            if selector == "#console-transcript-surface":
                raise NoMatches(selector)
            raise AssertionError(selector)

    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._screen = _Screen()
    controller._chat_store_accessor = lambda: store
    request = CharacterConversationActivationRequest(TARGET, "authority-A", 12)
    assert session.persisted_conversation_id == "conversation-X"

    assert controller._character_conversation_target_visible(request) is False

    def missing_widget(_selector):
        raise NoMatches("transcript not mounted")

    controller._screen.query_one = missing_widget
    assert controller._character_conversation_target_visible(request) is False

    def broken_widget(_selector):
        raise RuntimeError("unexpected renderer failure")

    controller._screen.query_one = broken_widget
    with pytest.raises(RuntimeError, match="unexpected renderer failure"):
        controller._character_conversation_target_visible(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "focus_failure", ["", "missing_composer", "broken_focus", "app_shutdown"]
)
async def test_production_workspace_predicate_failure_rolls_back_exact_owned_session(
    focus_failure,
) -> None:
    """Production open/capture/predicate/rollback compose around the real store."""

    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    composer = object()
    transcript = SimpleNamespace(_session_identity="stale-session")
    screen = SimpleNamespace(is_mounted=True, focused=composer)
    screen.app = SimpleNamespace(screen=screen)
    screen._last_native_transcript_refresh_key = ("stale-session", 1)
    screen._sync_native_console_transcript = AsyncMock(return_value=None)
    presentation_steps = []

    def query(selector, _expect_type=None):
        presentation_steps.append(selector)
        if selector == "#console-native-composer":
            if focus_failure == "missing_composer":
                raise NoMatches("composer unmounted")
            return composer
        return transcript

    def focus(widget):
        presentation_steps.append("focus")
        if focus_failure == "broken_focus":
            raise RuntimeError("focus presentation failed")
        screen.focused = widget

    screen.query_one = query
    screen.set_focus = focus
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._screen = screen
    controller._chat_store_accessor = lambda: store
    # The post-projection fence reads the controller's injected liveness seam.
    controller._screen_running_accessor = lambda: True
    if focus_failure == "app_shutdown":
        # App quit began during the post-projection yield; the pump still runs.
        screen.app_instance = SimpleNamespace(
            _console_runtime_shutdown_task=asyncio.create_task(asyncio.sleep(0))
        )

    async def hydrate(_conversation_id, *, resume_if, restore_cleanup_owner=None):
        store.restore_persisted_session(
            cleanup_owner=restore_cleanup_owner,
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        return True

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    async def revalidate(_request):
        return None

    controller.open_console_workspace_conversation = hydrate
    controller._revalidate_character_conversation_target = revalidate
    controller._restore_character_conversation_prior_session = restore
    request = CharacterConversationActivationRequest(TARGET, "authority-A", 1)

    result = await controller.activate_character_conversation_after_commit(request)

    screen._sync_native_console_transcript.assert_awaited_once()
    assert ("#console-native-composer" in presentation_steps) == (
        focus_failure != "app_shutdown"
    )
    assert ("focus" in presentation_steps) == (
        focus_failure not in {"missing_composer", "app_shutdown"}
    )
    assert result.kind is ConsoleActivationResultKind.FAILED
    assert store.active_session_id == prior.id
    assert all(
        session.persisted_conversation_id != "conversation-X"
        for session in store.sessions()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("warm", [False, True])
async def test_cancelled_transcript_publication_removes_only_owned_cold_runtime(
    warm: bool,
) -> None:
    """Cancellation before receipt must not strand a hydrated session.

    Args:
        warm: Whether the target runtime predates this activation attempt.
    """
    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    unrelated = store.create_session(title="Unrelated")
    target_runtime = None
    if warm:
        target_runtime = store.restore_persisted_session(
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
    store.switch_session(prior.id)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def suspend_transcript():
        entered.set()
        await release.wait()

    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._screen = SimpleNamespace(
        _sync_native_console_transcript=suspend_transcript,
        _console_sync_in_progress=True,
    )
    controller._chat_store_accessor = lambda: store

    async def hydrate(conversation_id, *, resume_if, restore_cleanup_owner=None):
        nonlocal target_runtime
        assert conversation_id == "conversation-X"
        if target_runtime is None:
            target_runtime = store.restore_persisted_session(
                title="Target",
                workspace_id=None,
                persisted_conversation_id=conversation_id,
                cleanup_owner=restore_cleanup_owner,
                all_nodes=[],
            )
        else:
            store.switch_session(target_runtime.id)
        return True

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    controller.open_console_workspace_conversation = hydrate
    controller._restore_character_conversation_prior_session = restore
    request = CharacterConversationActivationRequest(TARGET, "authority-A", 1)
    task = asyncio.create_task(
        controller.activate_character_conversation_after_commit(request)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert store.active_session_id == prior.id
        remaining = {session.id: session for session in store.sessions()}
        assert remaining[prior.id] is prior
        assert remaining[unrelated.id] is unrelated
        assert target_runtime is not None
        if warm:
            assert remaining[target_runtime.id] is target_runtime
        else:
            assert target_runtime.id not in remaining
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("own_leaf", ConsoleActivationResultKind.OPENED),
        ("unrelated_chat", ConsoleActivationResultKind.OPENED),
        ("target_deleted", ConsoleActivationResultKind.NOT_FOUND),
        ("card_deleted", ConsoleActivationResultKind.CHARACTER_UNAVAILABLE),
    ],
)
async def test_recheck_after_opening_judges_the_exact_chat_not_the_revision(
    tmp_path, change, expected
) -> None:
    """Losing the opened chat or its character undoes the open; other writes do not."""

    db = CharactersRAGDB(tmp_path / "post-open.sqlite", client_id="activation")
    try:
        character_id = db.add_character_card({"name": "Actor"})
        authority = db.get_local_authority_id()
        for conversation_id in ("conversation-X", "conversation-Y"):
            assert db.add_conversation(
                {
                    "id": conversation_id,
                    "character_id": character_id,
                    "assistant_kind": "character",
                    "assistant_id": str(character_id),
                    "assistant_authority_id": authority,
                    "title": conversation_id,
                }
            )
        leaf = db.add_message(
            {"conversation_id": "conversation-X", "sender": "user", "content": "hi"}
        )
        request = CharacterConversationActivationRequest(
            LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey(authority, character_id), "conversation-X"
            ),
            authority,
            db.get_character_conversation_search_revision(),
        )

        async def open_target(_request):
            if change == "own_leaf":
                db.set_conversation_active_leaf("conversation-X", leaf)
            elif change == "card_deleted":
                card = db.get_character_card_by_id(character_id)
                assert db.soft_delete_character_card(character_id, card["version"])
            else:
                name = "X" if change == "target_deleted" else "Y"
                row = db.get_conversation_by_id(f"conversation-{name}")
                assert db.soft_delete_conversation(row["id"], row["version"])
            return ConsoleActivationCommit(True, None)

        controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
        controller.app_instance = SimpleNamespace(chachanotes_db=db)
        controller._chat_store_accessor = ConsoleChatStore
        controller._open_character_conversation_activation = open_target
        restore = AsyncMock()
        controller._restore_character_conversation_prior_session = restore
        controller._character_conversation_target_visible = lambda _request: True

        result = await controller.activate_character_conversation_after_commit(request)

        assert db.get_character_conversation_search_revision() > request.data_revision
        assert result.kind is expected
        undone = expected is not ConsoleActivationResultKind.OPENED
        assert restore.await_count == undone
    finally:
        from Tests.conftest import _close_database_instance

        _close_database_instance(db)


@pytest.mark.asyncio
async def test_workspace_final_screen_transfer_failure_rolls_back_exact_owned_session() -> (
    None
):
    """A failed final content-slot transfer remains inside runtime rollback."""

    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._chat_store_accessor = lambda: store

    async def open_target(_request):
        cleanup_owner = object()
        owned = store.restore_persisted_session(
            cleanup_owner=cleanup_owner,
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        return ConsoleActivationCommit(
            True, ConsoleSavedSessionCleanup(owned, cleanup_owner)
        )

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    async def fail_transfer():
        raise RuntimeError("content transfer failed")

    controller._open_character_conversation_activation = open_target
    controller._revalidate_character_conversation_target = AsyncMock(return_value=None)
    controller._restore_character_conversation_prior_session = restore
    controller._character_conversation_target_visible = lambda _request: True
    request = CharacterConversationActivationRequest(TARGET, "authority-A", 1)

    result = await controller.activate_character_conversation_after_commit(
        request, finalize_visible=fail_transfer
    )

    assert result.kind is ConsoleActivationResultKind.FAILED
    assert store.active_session_id == prior.id
    assert all(
        session.persisted_conversation_id != "conversation-X"
        for session in store.sessions()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutation",
    (
        "UPDATE conversations SET deleted = 1 WHERE id = 'conversation-X'",
        (
            "UPDATE conversations SET runtime_backend = 'server' "
            "WHERE id = 'conversation-X'"
        ),
        "UPDATE conversations SET character_id = 1 WHERE id = 'conversation-X'",
    ),
)
async def test_committed_workspace_revalidates_after_hydration_and_rolls_back_owned(
    tmp_path, mutation
) -> None:
    """Deletion, source, or link mutation after load cannot survive or open."""

    db = CharactersRAGDB(tmp_path / "post-hydration.sqlite", client_id="activation")
    try:
        character_id = db.add_character_card({"name": "Ada"})
        authority = db.get_local_authority_id()
        db.add_conversation(
            {
                "id": "conversation-X",
                "character_id": character_id,
                "assistant_kind": "character",
                "assistant_id": str(character_id),
                "assistant_authority_id": authority,
                "title": "Target",
            }
        )
        revision = db.get_character_conversation_search_revision()
        request = CharacterConversationActivationRequest(
            LocalCharacterConversationTarget(
                ResolvedLocalCharacterKey(authority, character_id),
                "conversation-X",
            ),
            authority,
            revision,
        )
        store = ConsoleChatStore()
        prior = store.create_session(title="Prior")
        controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
        controller.app_instance = SimpleNamespace(chachanotes_db=db)
        controller._chat_store_accessor = lambda: store

        async def open_then_mutate(_request):
            cleanup_owner = object()
            owned = store.restore_persisted_session(
                cleanup_owner=cleanup_owner,
                title="Target",
                workspace_id=None,
                persisted_conversation_id="conversation-X",
                all_nodes=[],
            )
            with db.transaction(immediate=True) as connection:
                connection.execute(mutation)
            return ConsoleActivationCommit(
                True, ConsoleSavedSessionCleanup(owned, cleanup_owner)
            )

        async def restore(prior_session_id):
            store.switch_session(prior_session_id)

        controller._open_character_conversation_activation = open_then_mutate
        controller._restore_character_conversation_prior_session = restore
        controller._character_conversation_target_visible = lambda _request: True

        result = await controller.activate_character_conversation_after_commit(request)

        assert result.kind in {
            ConsoleActivationResultKind.NOT_FOUND,
            ConsoleActivationResultKind.CHARACTER_UNAVAILABLE,
        }
        assert store.active_session_id == prior.id
        assert all(
            session.persisted_conversation_id != "conversation-X"
            for session in store.sessions()
        )
    finally:
        from Tests.conftest import _close_database_instance

        # The committed owner and its off-loop revalidation have both settled.
        _close_database_instance(db)
        assert db.registered_connection_count() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending",
    [
        "opened",
        "closed_tab",
        "other_screen",
        "failed_recheck",
        "failed",
        "cancelled",
        "own_rollback",
        "closed_start",
    ],
)
async def test_only_a_user_switch_outranks_an_activation_in_progress(
    monkeypatch, ending
) -> None:
    """TASK-51217: what each way out of an activation does to the chat in front."""
    from tldw_chatbook.UI.Console_Modules import workspace_activation

    repaints = []
    monkeypatch.setattr(
        workspace_activation, "request_console_repaint", repaints.append
    )

    store = ConsoleChatStore()
    prior = store.create_session(title="Prior")
    elsewhere = store.create_session(title="Elsewhere")
    store.switch_session(prior.id)
    switched, release = asyncio.Event(), asyncio.Event()
    handles = []

    async def open_target(_request):
        owner = object()
        opened = store.restore_persisted_session(
            cleanup_owner=owner,
            title="Target",
            workspace_id=None,
            persisted_conversation_id="conversation-X",
            all_nodes=[],
        )
        handles.append(ConsoleSavedSessionCleanup(opened, owner))
        if ending == "own_rollback":
            # The opener failed and went back by itself, as the real one records.
            store.switch_session(prior.id)
            store.failed_open_left = (opened.id, store.active_session_epoch())
            return ConsoleActivationCommit(False, handles[0])
        if ending == "closed_start":
            # Closing a tab shows its neighbour; the user chose no other chat.
            store.close_session(prior.id)
            assert store.active_session_id == opened.id
            return ConsoleActivationCommit(True, handles[0])
        store.switch_session(elsewhere.id)
        if ending == "closed_tab":
            store.close_session(opened.id)
        elif ending == "failed":
            raise RuntimeError("presentation failed")
        elif ending == "cancelled":
            switched.set()
            await release.wait()
        return ConsoleActivationCommit(True, handles[0])

    async def restore(prior_session_id):
        store.switch_session(prior_session_id)

    notices = []
    screen = SimpleNamespace()
    screen.app = SimpleNamespace(
        screen=object() if ending == "other_screen" else screen
    )
    controller = ConsoleWorkspaceController.__new__(ConsoleWorkspaceController)
    controller._screen = screen
    controller.app_instance = SimpleNamespace(notify=lambda *a, **k: notices.append(a))
    controller._chat_store_accessor = lambda: store
    controller._open_character_conversation_activation = open_target
    controller._revalidate_character_conversation_target = AsyncMock(
        return_value=ConsoleActivationResultKind.NOT_FOUND
        if ending == "failed_recheck"
        else None
    )
    controller._restore_character_conversation_prior_session = restore
    controller._character_conversation_target_visible = lambda _request: (
        ending == "closed_start"
    )
    promote = AsyncMock()
    task = asyncio.create_task(
        controller.activate_character_conversation_after_commit(
            CharacterConversationActivationRequest(TARGET, "authority-A", 1),
            finalize_visible=promote,
        )
    )
    kind = None
    if ending == "cancelled":
        await asyncio.wait_for(switched.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        kind = (await task).kind

    front = {"own_rollback": prior.id, "closed_start": handles[0].session.id}
    assert store.active_session_id == front.get(ending, elsewhere.id)
    assert kind is {
        "own_rollback": ConsoleActivationResultKind.FAILED,
        "closed_start": ConsoleActivationResultKind.OPENED,
        "cancelled": None,
    }.get(ending, ConsoleActivationResultKind.SUPERSEDED)
    # The user stays in this Console, unless they have already left it.
    assert promote.await_count == (
        ending not in ("other_screen", "cancelled", "own_rollback")
    )
    # Only a real failure is reported, and only a chat that opened is kept.
    assert bool(notices) is (ending in ("failed", "failed_recheck"))
    kept = [s for s in store.sessions() if s.persisted_conversation_id]
    if ending in ("opened", "other_screen", "closed_start"):
        assert kept == [handles[0].session]
        assert store._saved_operation("conversation-X").published
    elif ending not in ("failed", "cancelled"):  # Raised before giving a handle.
        assert kept == []
        # A removed chat takes its tab along; the user closed one of them.
        assert bool(repaints) is (ending != "closed_tab")


@pytest.mark.asyncio
async def test_a_chat_the_starting_console_made_for_itself_is_not_a_user_switch():
    """A Console with no chat yet makes a blank one while the target loads."""
    from tldw_chatbook.UI.Console_Modules.workspace_activation import (
        character_activation_start,
        user_left_character_activation,
    )

    store = ConsoleChatStore()
    controller = SimpleNamespace(_ensure_console_chat_store=lambda: store)
    start = character_activation_start(controller)
    store.create_session(title="Blank")
    assert start == (None, 0)
    assert not user_left_character_activation(controller, TARGET, start)

    start = character_activation_start(controller)
    picked = store.create_session(title="Picked")
    assert user_left_character_activation(controller, TARGET, start)
    # Another saved chat then fails to open and goes back to the picked one.
    store.switch_session(picked.id)
    store.failed_open_left = ("gone", store.active_session_epoch())
    assert user_left_character_activation(controller, TARGET, start)
    # Closing the chat they came from does not undo their choice.
    store.close_session(start[0])
    assert user_left_character_activation(controller, TARGET, start)

    # A failed open that puts the starting chat back is not a move.
    start = character_activation_start(controller)
    other = store.create_session(title="Other")
    store.switch_session(picked.id)
    store.failed_open_left = (other.id, store.active_session_epoch())
    assert not user_left_character_activation(controller, TARGET, start)


@pytest.mark.asyncio
async def test_coordinator_does_not_open_over_a_user_who_left_during_the_check():
    """A chat picked while the target is still being checked is left in front."""

    front = ["prior"]

    async def revalidate(_target):
        front[0] = "elsewhere"

    opened = AsyncMock()
    restored = AsyncMock()
    coordinator = ConsoleConversationActivationCoordinator(
        capture_state=lambda: front[0],
        revalidate=revalidate,
        open_target=opened,
        rollback_opened_target=AsyncMock(),
        restore_state=restored,
        exact_target_visible=lambda _target: False,
        user_left=lambda _target, prior: front[0] != prior,
    )
    result = await coordinator.activate(TARGET)

    assert result.kind is ConsoleActivationResultKind.SUPERSEDED
    assert not result.commit_started
    opened.assert_not_awaited()
    restored.assert_not_awaited()
