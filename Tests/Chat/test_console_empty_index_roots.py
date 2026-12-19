"""Console provider composition only needs an index for admitted roots."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from Tests.Chat.console_controller_factory import bind_app
from tldw_chatbook.Chat.console_chat_controller import ConsoleChatController


@pytest.mark.asyncio
@pytest.mark.parametrize("roots", [None, ()])
async def test_empty_roots_skip_index_worker_but_keep_local_composition(roots):
    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(unified_mcp_service=None))
    controller.store = SimpleNamespace(sessions=lambda: [])
    controller._compose_mcp_provider = AsyncMock(return_value=None)
    controller._compose_local_provider = Mock(return_value=(None, None))
    controller._prepare_project_index_scopes = Mock(return_value=(None, {}))

    await controller._compose_agent_request_providers(
        session_id="fresh",
        project_selection=None,
        project_authority_guard=None,
        admitted_roots=roots,
    )

    controller._prepare_project_index_scopes.assert_not_called()
    controller._compose_mcp_provider.assert_awaited_once()
    controller._compose_local_provider.assert_called_once()
    kwargs = controller._compose_local_provider.call_args.kwargs
    assert kwargs["admitted_roots"] == ()
    assert "project_index_service" not in kwargs
    assert "project_index_scopes" not in kwargs


@pytest.mark.asyncio
async def test_empty_roots_keep_cancellation_before_local_composition():
    controller = object.__new__(ConsoleChatController)
    bind_app(controller, SimpleNamespace(unified_mcp_service=None))

    async def cancel_after_mcp(*args, **kwargs):
        asyncio.get_running_loop().call_soon(asyncio.current_task().cancel)

    controller._compose_mcp_provider = cancel_after_mcp
    controller._compose_local_provider = Mock(return_value=(None, None))
    controller._prepare_project_index_scopes = Mock(return_value=(None, {}))
    task = asyncio.create_task(
        controller._compose_agent_request_providers(
            session_id="fresh",
            project_selection=None,
            project_authority_guard=None,
            admitted_roots=(),
        )
    )
    with pytest.raises(asyncio.CancelledError):
        await task
    controller._compose_local_provider.assert_not_called()
