"""Exercise typed folder decisions through the live Console interrupt queue."""

import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from Tests.Chat.console_controller_factory import bind_app
from Tests.Chat.test_console_reference_custody import until
from Tests.UI.test_console_mcp_approval import _FakeApp
from tldw_chatbook.Agents.run_context import use_run_id
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController
from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_external_file_access import (
    ExternalFolderAccess,
    FolderAccessDecision,
    FolderAccessRequest,
    ProviderRoute,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


@pytest.fixture
def external_approval(tmp_path):
    store = ConsoleChatStore()
    session = store.create_session(workspace_id="external-workspace")
    store.switch_session(session.id)
    controller = ConsoleChatController(store=store, provider_gateway=object())
    bind_app(controller, _FakeApp())
    controller.set_pending_approval = lambda _payload: None
    controller.mcp_approval_timeout_seconds = lambda: 10.0
    route = ProviderRoute.capture(
        "openai", "test-model", "https://review.example/api/v1?fixture-token=hidden"
    )
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    return SimpleNamespace(
        controller=controller,
        host=controller._interrupt_host,
        session=session,
        route=route,
        first=first.resolve(),
        second=second.resolve(),
    )


def access_for(case, attempt_id, cancelled, current_route=None):
    return ExternalFolderAccess(
        session_id=case.session.id,
        workspace_id=case.session.workspace_id,
        workspace_name="Reading workspace",
        attempt_id=attempt_id,
        route=case.route,
        current=lambda: not cancelled.is_set(),
        current_route=current_route or (lambda: case.route),
    )


@asynccontextmanager
async def request_review(case, scope, cancelled, *, pin=None):
    session_id = case.session.id
    case.controller._active_cancel_events[session_id] = cancelled

    def wait_for_user():
        with use_run_id(scope.attempt_id):
            return case.host.request_folder_access(
                FolderAccessRequest(
                    scope, "Find the supplier's notes", **({"pin": pin} if pin else {})
                )
            )

    task = asyncio.create_task(asyncio.to_thread(wait_for_user))
    try:
        await until(
            lambda: case.host.head_round_payload("approval", session_id) or task.done()
        )
        payload = case.host.head_round_payload("approval", session_id)
        assert payload is not None, task.result()
        yield payload["round_id"], task
    finally:
        if not task.done():
            cancelled.set()
        await asyncio.wait_for(task, 12)


def _decision(review, action="allow_search"):
    return FolderAccessDecision(
        review.request_id, review.attempt_id, review.revision, action
    )


async def test_only_the_current_folder_review_can_authorize_search(external_approval):
    case = external_approval
    cancelled = threading.Event()
    scope = access_for(case, "attempt-one", cancelled)
    host = case.host
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        assert review.paths == ()
        assert not host.resolve_folder_access(
            _decision(review), presentation_token=token
        )
        review = host.stage_folder_selection(
            request_id, token, (case.first,), expected_revision=review.revision
        )
        stale = _decision(review)
        review = host.stage_folder_selection(
            request_id,
            token,
            (case.first, case.second),
            expected_revision=review.revision,
        )
        current = _decision(review)
        assert not host.resolve_folder_access(stale, presentation_token=token)
        assert not host.resolve_folder_access(current, presentation_token=object())
        case.controller.resolve_pending_approval(
            {"search_external_files": "always_allow"}, round_id=request_id
        )
        assert not task.done()
        assert scope.approved_paths == ()
        assert host.resolve_folder_access(current, presentation_token=token)
        assert await task == current
        assert not host.resolve_folder_access(current, presentation_token=token)
    assert scope.approved_paths == (case.first, case.second)

    retry_cancelled = threading.Event()
    retry = access_for(case, "attempt-two", retry_cancelled)
    async with request_review(case, retry, retry_cancelled) as (request_id, task):
        retry_token, review = host.claim_folder_access_presentation(request_id)
        assert not host.resolve_folder_access(current, presentation_token=retry_token)
        assert retry.approved_paths == ()
        assert host.resolve_folder_access(
            _decision(review, "deny"), presentation_token=retry_token
        )
        assert (await task).action == "deny"


async def test_denied_expansion_preserves_approved_folders(external_approval):
    case = external_approval
    cancelled = threading.Event()
    scope = access_for(case, "original", cancelled)
    host = case.host
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        review = host.stage_folder_selection(
            request_id, token, (case.first,), expected_revision=review.revision
        )
        assert host.resolve_folder_access(_decision(review), presentation_token=token)
        assert (await task).action == "allow_search"
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        assert review.paths == ()
        assert review.approved_paths == (case.first,)
        review = host.stage_folder_selection(
            request_id, token, (case.second,), expected_revision=review.revision
        )
        assert host.resolve_folder_access(
            _decision(review, "deny"), presentation_token=token
        )
        assert (await task).action == "deny"
    assert scope.approved_paths == (case.first,)
    assert not scope.can_request_search
    assert host.request_folder_access(FolderAccessRequest(scope, "Try again")) is None


async def test_review_rechecks_selected_directory_identity_and_route(external_approval):
    case = external_approval
    cancelled = threading.Event()
    active_route = [case.route]
    scope = access_for(case, "review-recheck", cancelled, lambda: active_route[0])
    host = case.host
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        assert "hidden" not in review.destination
        assert "https://review.example/api/v1" in review.destination
        review = host.stage_folder_selection(
            request_id,
            token,
            (case.first, case.second),
            expected_revision=review.revision,
        )
        case.first.rename(case.first.with_name("previous-first"))
        case.first.mkdir()
        assert not host.resolve_folder_access(
            _decision(review), presentation_token=token
        )
        review = host.folder_access_review(request_id, token)
        assert review.paths == (case.second,)
        assert str(case.first) in review.error
        active_route[0] = ProviderRoute.capture(
            "openai", "test-model", "https://review.example/other/v1"
        )
        assert not host.resolve_folder_access(
            _decision(review), presentation_token=token
        )
        assert scope.approved_paths == ()
        cancelled.set()
        assert await task is None


async def test_denied_expansion_and_skipped_pin_keep_only_the_original_search(
    external_approval,
):
    from tldw_chatbook.Chat.console_external_file_access import FolderPinProposal
    from tldw_chatbook.Utils.filesystem_identity import capture_directory_chain
    from tldw_chatbook.Workspaces.change_review_consent import (
        ChangeReviewConsent,
        ChangeReviewState,
    )
    from tldw_chatbook.Workspaces.models import WorkspaceRecord

    case = external_approval
    cancelled = threading.Event()
    scope = access_for(case, "denied-then-pin", cancelled)
    host = case.host
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        review = host.stage_folder_selection(
            request_id, token, (case.first,), expected_revision=review.revision
        )
        assert host.resolve_folder_access(_decision(review), presentation_token=token)
        assert (await task).action == "allow_search"
    async with request_review(case, scope, cancelled) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        assert host.resolve_folder_access(
            _decision(review, "deny"), presentation_token=token
        )
        assert (await task).action == "deny"
    assert not scope.can_propose_pin(case.second)
    workspace = WorkspaceRecord(case.session.workspace_id, "Reading workspace")
    pin = FolderPinProposal(
        workspace,
        case.first,
        capture_directory_chain(case.first),
        ChangeReviewConsent(ChangeReviewState.DISABLED, "fixture"),
    )
    async with request_review(case, scope, cancelled, pin=pin) as (request_id, task):
        token, review = host.claim_folder_access_presentation(request_id)
        assert not host.resolve_folder_access(
            _decision(review), presentation_token=token
        )
        assert host.resolve_folder_access(
            _decision(review, "skip"), presentation_token=token
        )
        assert (await task).action == "skip"
    assert not scope.can_propose_pin(case.first)
    assert scope.approved_paths == (case.first,)
