"""Focused contract tests for the Settings provider endpoint probe."""

from __future__ import annotations

import asyncio
import errno
from types import SimpleNamespace

import httpx
import pytest

import tldw_chatbook.UI.Screens.settings_endpoint_probe as settings_probe_module
from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
    SettingsEndpointProbeOutcome,
    probe_settings_endpoint,
    provider_probe_result_from_settings_outcome,
)
from tldw_chatbook.UI.Speech.speech_settings_contracts import (
    SpeechTTSConnectionState,
    SpeechTTSTestOperation,
)

# bootstrap_profile (TASK-36381): Tests/UI/conftest.py imports the app for
# every node, and app.py's module-level load_settings() refuses a per-test
# profile once config is bound to the session one (ADR-126). These tests
# write no config, so the shared bootstrap profile is safe.
pytestmark = [pytest.mark.local_server_probe, pytest.mark.bootstrap_profile]
_EXPECTED_MODEL_PROBE_RESPONSE_MAX_BYTES = 8 * 1024 * 1024  # TASK-32925


@pytest.fixture(autouse=True)
def _public_dns(monkeypatch):
    """Resolve every host to one public address, as Tests/Image_Generation does.

    ``https://example.test`` has no DNS, so the probe's egress check
    (TASK-32894) reported "blocked by network policy" before any request.
    """
    from tldw_chatbook.Utils import egress

    async def _resolve_async(_host):
        return ["93.184.216.34"]

    monkeypatch.setattr(egress, "_resolve", lambda _host: ["93.184.216.34"])
    monkeypatch.setattr(egress, "_resolve_async", _resolve_async)


def _client(handler, *, follow_redirects: bool = False) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=follow_redirects,
    )


@pytest.mark.asyncio
async def test_probe_client_construction_failure_returns_bounded_outcome(
    monkeypatch,
) -> None:
    def fail_client(*_args, **_kwargs):
        raise RuntimeError("secret-client-construction-detail")

    monkeypatch.setattr(settings_probe_module.httpx, "AsyncClient", fail_client)

    outcome = await probe_settings_endpoint("https://example.test/v1")

    assert outcome.state == "unreachable"
    assert outcome.category == "connection_error"
    assert outcome.summary == "unreachable: connection error"
    assert "secret-client-construction-detail" not in outcome.summary


@pytest.mark.asyncio
async def test_probe_client_shutdown_failure_returns_bounded_outcome(
    monkeypatch,
) -> None:
    class FailingCloseClient:
        async def aclose(self) -> None:
            raise RuntimeError("secret-client-shutdown-detail")

    async def reachable(*_args, **_kwargs):
        return SettingsEndpointProbeOutcome(
            state="reachable",
            summary="reachable (1 model)",
            model_ids=("model-a",),
        )

    monkeypatch.setattr(
        settings_probe_module.httpx,
        "AsyncClient",
        lambda *_args, **_kwargs: FailingCloseClient(),
    )
    monkeypatch.setattr(settings_probe_module, "_request_models", reachable)

    outcome = await probe_settings_endpoint("https://example.test/v1")

    assert outcome.state == "unreachable"
    assert outcome.category == "connection_error"
    assert outcome.summary == "unreachable: connection error"
    assert "secret-client-shutdown-detail" not in outcome.summary


class _TrackingAsyncStream(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes) -> None:
        self.chunks = chunks
        self.iterated_chunks = 0
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            self.iterated_chunks += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def test_outcome_keeps_legacy_constructor_and_properties() -> None:
    outcome = SettingsEndpointProbeOutcome(
        reachable=True,
        summary="reachable (3 models)",
        model_count=3,
    )

    assert outcome.state == "reachable"
    assert outcome.reachable is True
    assert outcome.model_count == 3
    assert outcome.model_ids == ()


def test_outcome_legacy_model_count_participates_in_equality() -> None:
    one_model = SettingsEndpointProbeOutcome(
        reachable=True,
        summary="reachable",
        model_count=1,
    )
    two_models = SettingsEndpointProbeOutcome(
        reachable=True,
        summary="reachable",
        model_count=2,
    )

    assert one_model != two_models
    assert one_model == SettingsEndpointProbeOutcome(
        reachable=True,
        summary="reachable",
        model_count=1,
    )


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    (
        (
            {"state": "reachable", "reachable": False},
            "Endpoint probe state conflicts with reachable.",
        ),
        (
            {"state": "unreachable", "reachable": True},
            "Endpoint probe state conflicts with reachable.",
        ),
        (
            {"state": "reachable", "category": "timeout"},
            "Reachable probe cannot include a failure category.",
        ),
        (
            {"state": "reachable", "model_count": -1},
            "Model count must be a non-negative integer.",
        ),
        (
            {"state": "reachable", "model_count": True},
            "Model count must be a non-negative integer.",
        ),
        (
            {
                "state": "reachable",
                "model_ids": ("model-a",),
                "model_count": 2,
            },
            "Reachable probe model data is inconsistent.",
        ),
        (
            {"state": "reachable", "model_ids": (), "model_count": 3},
            "Reachable probe model data is inconsistent.",
        ),
        (
            {"state": "unreachable", "model_ids": ("model-a",)},
            "Unreachable probe data must be empty.",
        ),
        (
            {"state": "unreachable", "model_count": 0},
            "Unreachable probe data must be empty.",
        ),
        (
            {"state": "model_listing_unavailable", "model_count": 0},
            "Model listing probe data must be empty.",
        ),
        (
            {"state": "model_listing_unavailable", "model_ids": ("model-a",)},
            "Model listing probe data must be empty.",
        ),
        (
            {"state": "model_listing_unavailable", "category": "timeout"},
            "Model listing probe category is invalid.",
        ),
        (
            {"state": "unreachable", "category": "not-bounded"},
            "Endpoint probe category is invalid.",
        ),
    ),
)
def test_outcome_rejects_impossible_state_category_and_model_data(
    kwargs: dict[str, object],
    expected_message: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        SettingsEndpointProbeOutcome(summary="bounded", **kwargs)

    assert str(exc_info.value) == expected_message
    assert "model-a" not in str(exc_info.value)


def test_outcome_accepts_consistent_structured_and_legacy_data() -> None:
    structured = SettingsEndpointProbeOutcome(
        state="reachable",
        summary="reachable",
        model_ids=("model-a", "model-b"),
        model_count=2,
    )
    unavailable = SettingsEndpointProbeOutcome(
        state="model_listing_unavailable",
        category="http_status",
        summary="unavailable",
    )

    assert structured.model_count == 2
    assert unavailable.category == "http_status"


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    (
        ({}, "Provide endpoint probe state or reachable."),
        (
            {"reachable": "yes", "summary": "bounded"},
            "Reachable must be a boolean.",
        ),
        (
            {"reachable": 1, "summary": "bounded"},
            "Reachable must be a boolean.",
        ),
        (
            {"state": "reachable", "summary": 123},
            "Endpoint probe summary must be text.",
        ),
        (
            {
                "state": "reachable",
                "summary": "bounded",
                "model_ids": "model-a",
            },
            "Model IDs are invalid.",
        ),
        (
            {
                "state": "reachable",
                "summary": "bounded",
                "model_ids": b"model-a",
            },
            "Model IDs are invalid.",
        ),
        (
            {
                "state": "reachable",
                "summary": "bounded",
                "model_ids": ("model-a", 1),
            },
            "Model IDs are invalid.",
        ),
    ),
)
def test_outcome_rejects_invalid_constructor_types(
    kwargs: dict[str, object],
    expected_message: str,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        SettingsEndpointProbeOutcome(**kwargs)

    assert str(exc_info.value) == expected_message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entered", "expected"),
    (
        (
            "https://example.test/v1/chat/completions",
            "https://example.test/v1/models",
        ),
        ("https://example.test/v1", "https://example.test/v1/models"),
        (
            "https://example.test/proxy/v1/chat/completions",
            "https://example.test/proxy/v1/models",
        ),
        (
            "https://example.test/proxy/v1/models",
            "https://example.test/proxy/v1/models",
        ),
    ),
)
async def test_probe_derives_models_route_exactly_once(
    entered: str, expected: str
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(404)

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            entered,
            provider="custom",
            http_client=client,
        )

    assert seen == [expected]
    assert outcome.state == "model_listing_unavailable"
    assert outcome.category == "http_status"
    assert outcome.summary == "Model listing unavailable; chat endpoint not tested"
    assert outcome.reachable is False


@pytest.mark.asyncio
async def test_probe_parses_and_sanitizes_bounded_openai_model_ids() -> None:
    hostile = " bad\x1b[31m\nmodel " + "x" * 300
    payload = {
        "data": [
            {"id": hostile},
            {"id": "model-b"},
            {"id": "model-b"},
        ]
    }

    async with _client(lambda request: httpx.Response(200, json=payload)) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099/v1",
            http_client=client,
        )

    assert outcome.state == "reachable"
    assert outcome.category is None
    assert outcome.model_count == 2
    assert outcome.model_ids[1] == "model-b"
    assert len(outcome.model_ids[0]) <= 120
    assert all(character.isprintable() for character in outcome.model_ids[0])


@pytest.mark.asyncio
async def test_probe_accepts_valid_empty_model_listing() -> None:
    async with _client(
        lambda request: httpx.Response(200, json={"object": "list", "data": []})
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )

    assert outcome.state == "reachable"
    assert outcome.model_ids == ()
    assert outcome.model_count == 0
    assert outcome.summary == "reachable (0 models)"


@pytest.mark.asyncio
async def test_probe_accepts_bare_list_string_model_entry() -> None:
    async with _client(lambda request: httpx.Response(200, json=["model-a"])) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )

    assert outcome.state == "reachable"
    assert outcome.model_ids == ("model-a",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id",
    ("", " \t ", "\x00\x1f"),
)
async def test_settings_probe_rejects_listing_with_only_unusable_identifiers(
    model_id: str,
) -> None:
    async with _client(
        lambda request: httpx.Response(
            200,
            json={"data": [{"id": model_id}]},
        )
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == "invalid_payload"
    assert outcome.model_ids == ()
    assert outcome.summary == "unreachable: invalid models response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("entry", "expected"),
    (
        ({"id": "", "name": "fallback-name"}, "fallback-name"),
        (
            {"id": "", "name": "\t", "model": "fallback-model"},
            "fallback-model",
        ),
    ),
)
async def test_settings_probe_falls_back_to_next_usable_identifier_field(
    entry: dict[str, str],
    expected: str,
) -> None:
    async with _client(
        lambda request: httpx.Response(200, json={"data": [entry]})
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:9099",
            http_client=client,
        )

    assert outcome.state == "reachable"
    assert outcome.model_ids == (expected,)


@pytest.mark.asyncio
async def test_settings_probe_accepts_json_body_at_exact_byte_limit() -> None:
    prefix = b'{"data":[]}'
    body = prefix + b" " * (_EXPECTED_MODEL_PROBE_RESPONSE_MAX_BYTES - len(prefix))

    async with _client(lambda request: httpx.Response(200, content=body)) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "reachable"
    assert outcome.model_count == 0


@pytest.mark.asyncio
async def test_settings_probe_rejects_oversized_content_length_without_reading() -> (
    None
):
    stream = _TrackingAsyncStream(b"secret oversized response body")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={
                "content-length": str(_EXPECTED_MODEL_PROBE_RESPONSE_MAX_BYTES + 1)
            },
            stream=stream,
        )

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == "invalid_payload"
    assert outcome.summary == "unreachable: models response too large"
    assert "secret" not in outcome.summary
    assert stream.iterated_chunks == 0
    assert stream.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "category", "summary"),
    (
        (401, "unauthorized", "unreachable: unauthorized"),
        (403, "forbidden", "unreachable: forbidden"),
        (500, "http_status", "unreachable: HTTP 500"),
    ),
)
async def test_probe_classifies_bounded_http_failures(
    status: int, category: str, summary: str
) -> None:
    async with _client(
        lambda request: httpx.Response(status, text="secret response body")
    ) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == category
    assert outcome.summary == summary
    assert "secret response body" not in outcome.summary


@pytest.mark.asyncio
async def test_probe_does_not_follow_redirects_even_with_redirecting_client() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "https://secret.test/models"})

    async with _client(handler, follow_redirects=True) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert seen == ["https://example.test/v1/models"]
    assert outcome.state == "unreachable"
    assert outcome.category == "http_status"
    assert outcome.summary == "unreachable: HTTP 302"
    assert "secret.test" not in outcome.summary


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "category", "summary"),
    (
        (httpx.ReadTimeout("secret timeout URL"), "timeout", "unreachable: timeout"),
        (
            httpx.ConnectError("secret refused URL"),
            "connection_error",
            "unreachable: connection error",
        ),
        (
            httpx.RemoteProtocolError("secret protocol body"),
            "connection_error",
            "unreachable: connection error",
        ),
    ),
)
async def test_probe_classifies_transport_failures_without_leaking_details(
    failure: Exception, category: str, summary: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise failure

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == category
    assert "secret" not in outcome.summary
    assert "example.test" not in outcome.summary
    assert outcome.summary == summary


@pytest.mark.asyncio
async def test_probe_classifies_only_errno_refused_connect_errors_as_refused() -> None:
    async def refused_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret refused URL") from OSError(
            errno.ECONNREFUSED,
            "secret refused detail",
        )

    async def routing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("secret routing URL") from OSError(
            errno.EHOSTUNREACH,
            "secret routing detail",
        )

    async with _client(refused_handler) as client:
        refused = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )
    async with _client(routing_handler) as client:
        routing = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert refused.category == "connection_refused"
    assert refused.summary == "unreachable: connection refused"
    assert routing.category == "connection_error"
    assert routing.summary == "unreachable: connection error"
    assert "secret" not in repr((refused, routing))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    (
        "not json",
        {"status": "ok", "body": "secret body"},
        {"data": [{"foo": "bar"}]},
        [[]],
        [123],
        {"models": [{"foo": "bar"}]},
    ),
)
async def test_probe_rejects_malformed_or_unrecognized_payload(payload: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(payload, str):
            return httpx.Response(200, text=payload)
        return httpx.Response(200, json=payload)

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == "invalid_payload"
    assert outcome.summary == "unreachable: invalid models response"
    assert "secret" not in outcome.summary


@pytest.mark.asyncio
async def test_probe_classifies_recursive_json_as_invalid_payload(monkeypatch) -> None:
    def recursive_loads(body: bytes) -> object:
        raise RecursionError("secret recursive decoder detail")

    # Replace only this module's json, not the process-wide json.loads.
    monkeypatch.setattr(
        settings_probe_module, "json", SimpleNamespace(loads=recursive_loads)
    )

    async with _client(
        lambda request: httpx.Response(200, content=b'{"data": []}')
    ) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1",
            http_client=client,
        )

    assert outcome.state == "unreachable"
    assert outcome.category == "invalid_payload"
    assert outcome.summary == "unreachable: invalid models response"
    assert "secret" not in repr(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider",
    ("ollama", "Ollama", "local_ollama", "Local Ollama"),
)
async def test_probe_ollama_uses_contract_root_for_api_tags_fallback(
    provider: str,
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(404)
        return httpx.Response(200, json={"models": [{"name": "llama3:latest"}]})

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/proxy/v1/chat/completions",
            provider=provider,
            http_client=client,
        )

    assert seen == [
        "https://example.test/proxy/v1/models",
        "https://example.test/proxy/api/tags",
    ]
    assert outcome.state == "reachable"
    assert outcome.model_ids == ("llama3:latest",)


@pytest.mark.asyncio
async def test_invalid_input_never_makes_a_request_or_echoes_input() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("invalid input must not be requested")

    entered = "https://user:password@example.test/v1?token=secret"
    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(entered, http_client=client)

    assert outcome.state == "unreachable"
    assert outcome.category is None
    assert outcome.summary == "unreachable: invalid endpoint URL"
    assert not any(part in outcome.summary for part in ("password", "token", "secret"))


@pytest.mark.asyncio
async def test_openai_probe_defaults_to_chat_catalog_contract() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "gpt-4o"}]}, request=request)

    async with _client(respond) as client:
        outcome = await probe_settings_endpoint(
            "https://example.test/v1/chat/completions",
            provider="openai",
            http_client=client,
        )

    assert type(outcome.state) is str
    assert outcome.state == "reachable"
    assert [str(request.url) for request in requests] == [
        "https://example.test/v1/models"
    ]


@pytest.mark.loopback_network
@pytest.mark.asyncio
async def test_console_connection_seam_reaches_real_models_endpoint() -> None:
    """The lazy Console seam reaches /v1/models and preserves returned IDs."""
    import http.server
    import json
    import threading

    from tldw_chatbook.Provider_Contract.provider_endpoint_contract import (
        canonical_connection_identity,
    )
    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderDraftIdentity,
        ProviderProbeResult,
    )
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    requested_paths: list[str] = []
    payload = json.dumps(
        {"data": [{"id": "served-alpha"}, {"id": "served-beta"}]}
    ).encode("utf-8")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested_paths.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        identity = ProviderDraftIdentity(
            provider_key="llama_cpp",
            connection_identity=canonical_connection_identity(
                "llama_cpp",
                endpoint,
            ),
            credential_source="none",
            credential_revision=0,  # Keyless: what every surface stamps (TASK-33005.2 review I-1).
            draft_generation=7,
        )

        result = await ChatScreen._test_console_connection(identity)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert result == ProviderProbeResult(
        "reachable",
        ("served-alpha", "served-beta"),
    )
    assert requested_paths == ["/v1/models"]


@pytest.mark.asyncio
async def test_openai_probe_uses_tts_contract_only_when_explicit() -> None:
    requests: list[httpx.Request] = []

    def unexpected(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    async with _client(unexpected) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:8765/custom/speech",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.NOT_TESTED
    assert requests == []


@pytest.mark.asyncio
async def test_tts_unknown_speech_path_is_not_extended_or_requested() -> None:
    requests: list[httpx.Request] = []

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(unexpected_request)
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:8765/custom/speech",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.NOT_TESTED
    assert outcome.operation is SpeechTTSTestOperation.CATALOG
    assert outcome.model_count is None
    assert requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location",
    (
        "http://127.0.0.1:8765/other/models",
        "http://127.0.0.2:9876/v1/models",
    ),
)
async def test_tts_catalog_redirect_is_never_followed(location: str) -> None:
    requests: list[httpx.Request] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(302, headers={"Location": location}, request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(redirect),
        follow_redirects=True,
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:8765",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.UNREACHABLE
    assert outcome.operation is SpeechTTSTestOperation.CATALOG
    assert [str(request.url) for request in requests] == [
        "http://127.0.0.1:8765/v1/models"
    ]


@pytest.mark.asyncio
async def test_tts_catalog_uses_only_normalized_declared_url_and_origin() -> None:
    requests: list[httpx.Request] = []

    def models(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"data": [{"id": "model-a"}]},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(models)) as client:
        outcome = await probe_settings_endpoint(
            "HTTP://127.0.0.1:8765/v1/audio/speech/",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.REACHABLE
    assert outcome.operation is SpeechTTSTestOperation.CATALOG
    assert outcome.model_count == 1
    assert [str(request.url) for request in requests] == [
        "http://127.0.0.1:8765/v1/models"
    ]


@pytest.mark.asyncio
async def test_tts_catalog_accepts_models_explicitly_labeled_for_speech() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "pocket-tts", "task": "tts"},
                        {"id": "narrator", "model_type": "speech"},
                    ]
                },
                request=request,
            )
        )
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:8765",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.REACHABLE
    assert outcome.model_ids == ("pocket-tts", "narrator")


@pytest.mark.asyncio
async def test_tts_catalog_rejects_response_bound_to_another_origin() -> None:
    response = httpx.Response(
        200,
        json={"data": [{"id": "model-a"}]},
        request=httpx.Request(
            "GET",
            "http://127.0.0.2:9876/v1/models",
        ),
    )

    class ResponseContext:
        async def __aenter__(self) -> httpx.Response:
            return response

        async def __aexit__(self, *_args: object) -> None:
            await response.aclose()

    class MismatchedClient:
        def stream(self, *_args: object, **_kwargs: object) -> ResponseContext:
            return ResponseContext()

    outcome = await probe_settings_endpoint(
        "http://127.0.0.1:8765",
        provider="openai",
        purpose="tts_catalog",
        http_client=MismatchedClient(),  # type: ignore[arg-type]
    )

    assert outcome.state is SpeechTTSConnectionState.UNREACHABLE
    assert outcome.category == "connection_error"


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (404, 405, 501))
async def test_tts_missing_catalog_is_unsupported_not_unreachable(
    status_code: int,
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(status_code, request=request)
        )
    ) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:8765/v1/audio/speech",
            provider="openai",
            purpose="tts_catalog",
            http_client=client,
        )

    assert outcome.state is SpeechTTSConnectionState.UNSUPPORTED
    assert outcome.operation is SpeechTTSTestOperation.CATALOG
    assert outcome.model_count is None
    assert outcome.reachable is False


@pytest.mark.asyncio
async def test_tts_malformed_endpoint_is_not_reported_as_offline() -> None:
    outcome = await probe_settings_endpoint(
        "http://127.0.0.1:8765/v1//audio/speech",
        provider="openai",
        purpose="tts_catalog",
    )

    assert outcome.state is SpeechTTSConnectionState.NOT_TESTED
    assert outcome.operation is SpeechTTSTestOperation.CATALOG
    assert outcome.category is None


@pytest.mark.asyncio
async def test_owned_tts_probe_client_closes_when_cancelled(monkeypatch) -> None:
    class CancelContext:
        async def __aenter__(self) -> httpx.Response:
            raise asyncio.CancelledError

        async def __aexit__(self, *_args: object) -> None:
            return None

    class OwnedClient:
        closed = False

        def stream(self, *_args: object, **_kwargs: object) -> CancelContext:
            return CancelContext()

        async def aclose(self) -> None:
            self.closed = True

    client = OwnedClient()
    monkeypatch.setattr(
        settings_probe_module.httpx,
        "AsyncClient",
        lambda **_kwargs: client,
    )

    with pytest.raises(asyncio.CancelledError):
        await probe_settings_endpoint(
            "http://127.0.0.1:8765",
            provider="openai",
            purpose="tts_catalog",
        )

    assert client.closed is True


@pytest.mark.asyncio
async def test_probe_requests_identity_encoding_so_real_gzip_peers_stay_reachable() -> (
    None
):
    """A content-negotiating peer must not read as a connection failure.

    Live incident: `read_bounded_model_response` streams raw bytes and
    rejects any non-identity `Content-Encoding`, but this probe never asked
    for identity -- so httpx advertised `gzip, deflate`, api.openai.com
    honored it, and a *valid* key came back "unreachable: connection error"
    with zero models. Mocked peers never compress, so no existing test saw
    it. The two other `read_bounded_model_response` call sites already send
    this header; this one did not.
    """

    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        accept_encoding = request.headers.get("accept-encoding")
        seen.append(accept_encoding)
        # Behave like a real server: compress only when the client offers it.
        if accept_encoding and "gzip" in accept_encoding.casefold():
            import gzip as _gzip

            return httpx.Response(
                200,
                headers={"Content-Encoding": "gzip"},
                content=_gzip.compress(b'{"data": [{"id": "gpt-4.1-nano"}]}'),
            )
        return httpx.Response(200, json={"data": [{"id": "gpt-4.1-nano"}]})

    outcome = await probe_settings_endpoint(
        "https://api.openai.com/v1",
        provider="openai",
        http_client=_client(handler),
    )

    assert seen == ["identity"]
    assert outcome.state == "reachable"
    assert outcome.category is None
    assert outcome.model_ids == ("gpt-4.1-nano",)


@pytest.mark.asyncio
async def test_tts_catalog_probe_also_requests_identity_encoding() -> None:
    """The TTS catalog probe shares the same bounded reader and hazard."""

    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("accept-encoding"))
        return httpx.Response(200, json={"data": [{"id": "tts-1"}]})

    outcome = await probe_settings_endpoint(
        "http://127.0.0.1:8765/v1",
        provider="openai",
        purpose="tts_catalog",
        http_client=_client(handler),
    )

    assert seen == ["identity"]
    assert outcome.state is not SpeechTTSConnectionState.UNREACHABLE


@pytest.mark.asyncio
async def test_entry_credential_authenticates_models_and_ollama_fallback():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(404)
        assert request.url.path == "/api/tags"
        if request.headers.get("Authorization") != "Bearer fixture-entry-key":
            return httpx.Response(401)
        return httpx.Response(200, json={"models": [{"name": "fixture-model"}]})

    async with _client(handler) as client:
        outcome = await probe_settings_endpoint(
            "http://127.0.0.1:12345",
            provider="ollama",
            api_key="fixture-entry-key",
            http_client=client,
        )
    assert outcome.state == "reachable"
    assert outcome.model_ids == ("fixture-model",)
    assert len(requests) == 2
    assert all(
        request.headers["Authorization"] == "Bearer fixture-entry-key"
        for request in requests
    )
    assert "fixture-entry-key" not in repr(outcome)


@pytest.mark.asyncio
@pytest.mark.parametrize("credential", ["environment", "stored", "none"])
async def test_console_entry_probe_uses_only_selected_entry_credentials(
    monkeypatch, credential
):
    from tldw_chatbook.Chat.provider_test_evidence import ProviderDraftIdentity
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    expected_key = {
        "environment": "fixture-env-key",
        "stored": "fixture-stored-key",
        "none": None,
    }[credential]
    monkeypatch.setenv("ENTRY_TEST_SECRET", "fixture-env-key")
    config = {
        "api_settings": {"llama_cpp": {"api_key": "wrong-family-key"}},
        "custom_endpoints": {
            "entry": {
                "display_name": "Entry",
                "family": "llama_cpp",
                "base_url": "http://127.0.0.1:9099",
                "api_key_env": "ENTRY_TEST_SECRET"
                if credential == "environment"
                else None,
                "api_key": "fixture-stored-key" if credential != "none" else None,
            }
        },
    }
    identity = ProviderDraftIdentity(
        "llama_cpp",
        ("llama_cpp", "http://127.0.0.1:9099"),
        credential,
        1,
        1,
        custom_endpoint_id="custom-ep:entry",
    )
    original_probe = probe_settings_endpoint

    def handler(request):
        assert request.url == "http://127.0.0.1:9099/v1/models"
        expected_auth = f"Bearer {expected_key}" if expected_key else None
        if request.headers.get("Authorization") != expected_auth:
            return httpx.Response(401)
        return httpx.Response(200, json={"data": [{"id": "entry-model"}]})

    async with _client(handler) as client:

        async def probe(*args, **kwargs):
            return await original_probe(*args, http_client=client, **kwargs)

        monkeypatch.setattr(settings_probe_module, "probe_settings_endpoint", probe)
        outcome = await ChatScreen._test_console_connection(identity, app_config=config)
    assert outcome.endpoint == "reachable"
    assert outcome.model_ids == ("entry-model",)
    assert "fixture-" not in repr(outcome)


def _discovery(status, *, kind=None, category=None, models=()):
    from tldw_chatbook.LLM_Provider_Catalog.model_discovery_contracts import (
        DiscoveredModel,
        ModelDiscoveryError,
        ModelDiscoveryResult,
    )

    return ModelDiscoveryResult(
        provider="openai",
        provider_list_key="OpenAI",
        endpoint_fingerprint="https://api.openai.com/v1",
        status=status,
        models=tuple(
            DiscoveredModel(
                provider="openai",
                provider_list_key="OpenAI",
                model_id=model_id,
                display_name=model_id,
                source="runtime_discovered",
                endpoint_fingerprint="https://api.openai.com/v1",
                discovered_at="2026-10-01T00:00:00Z",
            )
            for model_id in models
        ),
        error=(
            None
            if kind is None
            else ModelDiscoveryError(kind, "message", "hint", category=category)
        ),
    )


@pytest.mark.parametrize(
    ("result", "key_sent", "expected"),
    [
        (_discovery("success", models=("a", "b")), True, ("reachable", 2, None, True)),
        # A listing that answered without a key proves nothing about one.
        (_discovery("success", models=("a",)), False, ("reachable", 1, None, False)),
        (
            _discovery("error", kind="missing_credentials", category="unauthorized"),
            True,
            ("unreachable", 0, "unauthorized", False),
        ),
        # Qodo #2958 finding 5 (owner ruling, rewritten on purpose): a 403
        # means this key may not LIST models, not that it cannot chat. It
        # checked nothing and blocks nothing; only a 401 rejects the key. It
        # keeps "forbidden" (owner decision 2026-10-17, PR #3144 D2).
        (
            _discovery("error", kind="missing_credentials", category="forbidden"),
            True,
            ("model_listing_unavailable", 0, "forbidden", False),
        ),
        # Qodo #2958 finding 4: an answer with no usable model id lists
        # nothing, so it is no key acceptance either.
        (
            _discovery("success", models=()),
            True,
            ("model_listing_unavailable", 0, None, False),
        ),
        # No key was sent, so a 401 rejected no key: the listing needs one.
        (
            _discovery("error", kind="missing_credentials", category="unauthorized"),
            False,
            ("model_listing_unavailable", 0, None, False),
        ),
        (
            _discovery("error", kind="request_failed", category="timeout"),
            True,
            ("unreachable", 0, "timeout", False),
        ),
        (
            _discovery("error", kind="request_failed", category="connection_refused"),
            True,
            ("unreachable", 0, "connection_refused", False),
        ),
        (
            _discovery("error", kind="request_failed", category="connection_error"),
            True,
            ("unreachable", 0, "connection_error", False),
        ),
        # The server answered 404 (or 429, 5xx: rewritten on purpose, TASK-33005
        # final review I-4), or answered something that is not a list: the
        # key was not checked, and nothing blocks a send.
        (
            _discovery("error", kind="request_failed", category="http_status"),
            True,
            ("model_listing_unavailable", 0, "http_status", False),
        ),
        (
            _discovery("unsupported", kind="unsupported_endpoint", category="http_status"),
            True,
            ("model_listing_unavailable", 0, "http_status", False),
        ),
        (
            _discovery("error", kind="invalid_response"),
            True,
            ("model_listing_unavailable", 0, None, False),
        ),
    ],
)
def test_key_check_listing_maps_to_bounded_evidence(result, key_sent, expected):
    """TASK-33005.4: one explicit key-check listing becomes the evidence the
    shared owner keeps, in the probe's own facets and categories."""
    from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
        key_check_probe_result,
    )

    probe = key_check_probe_result(result, key_sent=key_sent)

    assert (
        probe.endpoint,
        len(probe.model_ids),
        probe.category,
        probe.key_accepted,
    ) == expected


def _cloud_key_check(category: str):
    """What Settings 't' records for a cloud key check answered 401/403."""
    from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
        key_check_probe_result,
    )

    return key_check_probe_result(
        _discovery("error", kind="missing_credentials", category=category),
        key_sent=True,
    )


def _local_listing_probe(category: str):
    """What a local listing probe records for a 401/403: the transport's
    outcome (pinned by test_probe_classifies_bounded_http_failures) through
    the shared mapping Settings 't', Chat settings' Test connection and the
    Switch model probe all use."""
    return provider_probe_result_from_settings_outcome(
        SettingsEndpointProbeOutcome(
            state="unreachable", summary=f"unreachable: {category}", category=category
        )
    )


@pytest.mark.parametrize(
    ("provider", "table", "endpoint", "probe"),
    [
        ("openai", {}, "", _cloud_key_check),
        # Qodo #2958 follow-up: the ruling holds for every listing probe.
        (
            "vllm",
            {"api_url": "http://127.0.0.1:8000"},
            "http://127.0.0.1:8000",
            _local_listing_probe,
        ),
    ],
    ids=["cloud-key-check", "local-listing"],
)
@pytest.mark.parametrize(
    ("category", "word", "blocked"),
    [
        ("unauthorized", "Not ready · key rejected", True),
        ("forbidden", "Ready · not tested", False),
    ],
    ids=["401", "403"],
)
def test_only_a_401_from_a_listing_probe_blocks_sending(
    provider, table, endpoint, probe, category, word, blocked
):
    """Qodo #2958 finding 5 (owner ruling): a credential that may chat but
    not list models must not read "key rejected" or block the Console; a 401
    still does. Driven through the real mapping, shared owner, Console
    readiness and Settings rows, which must all agree."""
    from tldw_chatbook.Chat.console_session_settings import (
        build_console_settings_readiness,
        build_target_default_console_session_settings,
        console_send_connection,
        readiness_words,
    )
    from tldw_chatbook.Chat.provider_readiness import get_provider_readiness
    from tldw_chatbook.Chat.provider_test_evidence import (
        ProviderTestEvidenceStore,
        provider_connection_evidence,
    )
    from tldw_chatbook.UI.Screens.settings_screen import SettingsScreen

    config = {
        "api_settings": {provider: {**table, "api_key": "sk-test-403-0123456789"}}
    }
    settings = build_target_default_console_session_settings(config, provider, "m-1")
    app = type("App", (), {})()
    identity = console_send_connection(settings, app_config=config, environ={})
    store = ProviderTestEvidenceStore(lambda: app)
    store.settle(store.begin(identity), probe(category))

    console = build_console_settings_readiness(
        settings,
        app_config=config,
        environ={},
        connection_evidence=provider_connection_evidence(app),
    )
    rows = dict(
        SettingsScreen._provider_test_rows(
            get_provider_readiness(provider, config, environ={}),
            display_name=provider,
            model="m-1",
            endpoint=endpoint,
            evidence=store.evidence_for(identity),
        )
    )

    assert console.connection == identity  # The Console read this result.
    assert readiness_words(console) == rows["Readiness"] == word
    assert (console.operability != "ready_to_send") is blocked
    assert rows["Key"].endswith("key rejected" if blocked else "present, not verified")
    assert "verified" not in rows["Readiness"]


@pytest.mark.parametrize(
    "result",
    [
        _discovery("unsupported", kind="unsupported_endpoint"),
        _discovery("unsupported", kind="malformed_endpoint"),
        _discovery("error", kind="missing_endpoint"),
        _discovery("error", kind="ambiguous_provider_key"),
        _discovery("error", kind="invalid_provider_settings"),
    ],
    ids=["unsupported", "malformed", "no-listing", "ambiguous", "invalid"],
)
def test_key_check_that_sent_nothing_records_no_evidence(result):
    """AC#8 and the [providers] ruling: nothing was requested, so nothing was
    learned -- never 'accepted', never a failure that blocks a send."""
    from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
        key_check_probe_result,
    )

    assert key_check_probe_result(result, key_sent=True) is None


def test_key_check_keeps_the_chosen_model_inside_the_evidence_bound():
    """OpenAI lists over 100 models; evidence holds 100, so the chosen model
    is kept first and the Model row never calls it unlisted."""
    from tldw_chatbook.UI.Screens.settings_endpoint_probe import (
        key_check_probe_result,
    )

    models = tuple(f"model-{index:03d}" for index in range(150))
    probe = key_check_probe_result(
        _discovery("success", models=models), key_sent=True, model="model-149"
    )

    assert len(probe.model_ids) == 100
    assert probe.model_ids[0] == "model-149"
    assert probe.key_accepted is True
