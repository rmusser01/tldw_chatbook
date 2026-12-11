"""Manual definition exchange over the real client's authenticated transport."""

import json
from types import SimpleNamespace

import httpx
import pytest

from tldw_chatbook.runtime_policy.enforcement import ServicePolicyEnforcer
from tldw_chatbook.runtime_policy.types import RuntimeSourceState
from tldw_chatbook.tldw_api.client import TLDWAPIClient


SOURCE = (
    '{"name":"One","steps":[{"id":"a","type":"prompt","config":{"template":"Hi"}}]}'
)
STORED = {
    "name": "One",
    "version": 1,
    "description": None,
    "tags": [],
    "inputs": {},
    "on_completion_webhook": None,
    "metadata": {},
    "visibility": "private",
    "steps": [
        {
            "id": "a",
            "name": None,
            "type": "prompt",
            "config": {"template": "Hi"},
            "retry": 0,
            "timeout_seconds": 300,
            "on_success": None,
            "on_failure": None,
            "on_timeout": None,
        }
    ],
}


@pytest.mark.parametrize(
    "field",
    ['"unknown":7,', '"version":true,', '"metadata":{"precise":0.10000000000000001},'],
)
def test_publish_refuses_values_the_server_would_change(field):
    from tldw_chatbook.Workflows import server_exchange

    with pytest.raises(server_exchange.ExchangeError):
        server_exchange.prepare_publication("{" + field + SOURCE[1:])


def test_publish_discloses_server_defaults_and_preserves_opaque_values():
    from tldw_chatbook.Workflows import server_exchange

    raw = SOURCE.replace('"steps"', '"metadata":{"x":[0.1,true]},"steps"')
    payload = json.loads(server_exchange.prepare_publication(raw))
    assert payload == {**STORED, "metadata": {"x": [0.1, True]}}


def server_reply(request, *, outcome="verified"):
    path = request.url.path
    assert request.headers["X-API-Key"] == "test-key"
    if path == "/api/v1/workflows/auth/check":
        return httpx.Response(
            200, json={"ok": True, "user_id": "7", "username": "reader"}
        )
    assert request.headers["X-TLDW-Expected-User-ID"] == "7"
    if request.method == "POST":
        assert path == "/api/v1/workflows"
        assert json.loads(request.content) == STORED
        if outcome == "collision":
            return httpx.Response(
                422,
                json={"detail": "Workflow with same name and version already exists"},
            )
        if outcome == "uncertain":
            raise httpx.ReadTimeout("result unknown", request=request)
        if outcome == "accepted":
            return httpx.Response(202, json={"id": 43, "name": "One", "version": 1})
        if outcome == "backend-conflict":
            return httpx.Response(500)
        if outcome == "auth-changed":
            return httpx.Response(
                412, json={"detail": {"code": "request_config_scope_changed"}}
            )
        return httpx.Response(201, json={"id": 43, "name": "One", "version": 1})
    if path == "/api/v1/workflows":
        return httpx.Response(
            200, json=[{"id": 43, "name": "One", "version": 1, "is_active": True}]
        )
    assert path == "/api/v1/workflows/43"
    if outcome == "mismatch":
        definition = {**STORED, "metadata": {"server_only": True}}
    else:
        definition = STORED
    return httpx.Response(
        200,
        json={
            "id": 43,
            "name": "One",
            "version": 1,
            "is_active": True,
            "definition": definition,
        },
    )


def server_provider(client):
    state = RuntimeSourceState(active_source="server", server_configured=True)
    provider = SimpleNamespace(
        runtime_context=SimpleNamespace(snapshot=lambda: (state, 0)),
        get_active_context=lambda: SimpleNamespace(
            active_server_id="development", base_url=client.base_url, target=object()
        ),
        build_client=lambda: client,
    )
    return provider, ServicePolicyEnforcer(state_provider=lambda: state)


@pytest.mark.parametrize(
    "outcome",
    [
        "verified",
        "collision",
        "mismatch",
        "uncertain",
        "stale",
        "auth-changed",
        "accepted",
        "backend-conflict",
    ],
)
async def test_create_once_and_report_verification_or_refusal(outcome):
    from tldw_chatbook.Workflows import server_exchange

    requests = []

    def handle(request):
        requests.append(request.method)
        return server_reply(request, outcome=outcome)

    client = TLDWAPIClient("https://example.test", token="test-key")
    async with httpx.AsyncClient(
        base_url=client.base_url,
        headers={"X-API-Key": "test-key"},
        transport=httpx.MockTransport(handle),
    ) as transport:
        client._client = transport
        provider, enforcer = server_provider(client)
        exchange = await server_exchange.WorkflowExchange.connect(
            provider, enforcer, "create"
        )
        reviewed = server_exchange.prepare_publication(SOURCE)
        if outcome == "stale":
            state, _ = provider.runtime_context.snapshot()
            provider.runtime_context.snapshot = lambda: (state, 1)
        if outcome == "verified":
            assert await exchange.publish(reviewed) == 43
            assert requests == ["GET", "POST", "GET"]
        else:
            with pytest.raises(server_exchange.ExchangeError) as failure:
                await exchange.publish(reviewed)
            expected = {
                "collision": "name and version",
                "mismatch": "43",
                "uncertain": "may have",
                "stale": "changed",
                "auth-changed": "changed",
                "accepted": "may have",
                "backend-conflict": "may have",
            }
            assert expected[outcome] in str(failure.value)
            assert requests.count("POST") == (outcome != "stale")


@pytest.mark.parametrize(
    "credential_field", ['"api_key":"test-only"', '"signing":{"secret":"test-only"}']
)
def test_inline_credentials_are_refused_before_review(credential_field):
    from tldw_chatbook.Workflows import server_exchange

    raw = SOURCE.replace(
        '"steps"', f'"metadata":{{"vendor":[{{{credential_field}}}]}},"steps"'
    )
    with pytest.raises(
        server_exchange.ExchangeError, match="secret references"
    ) as failure:
        server_exchange.prepare_publication(raw)
    assert "test-only" not in str(failure.value)
