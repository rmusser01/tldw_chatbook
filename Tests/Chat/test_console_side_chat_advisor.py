"""One-shot advisor consultations through the real Console gateway on loopback."""

from __future__ import annotations

from functools import partial

import pytest

from Tests.Chat.test_console_refused_stream_retry import (
    _MODEL,
    _REPLY,
    _gateway_config,
    _server,
)
from tldw_chatbook.Chat.console_chat_models import (
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleProviderSelection,
)
from tldw_chatbook.Chat.console_provider_gateway import ConsoleProviderGateway
from tldw_chatbook.Chat.console_side_chat import (
    AdvisorChoice,
    ConsoleSideChatService,
    SideChatOutcome,
    capture_side_chat_snapshot,
)
from tldw_chatbook.LLM_Calls import pricing_catalog

pytestmark = [
    pytest.mark.bootstrap_profile,
    pytest.mark.loopback_network,
    pytest.mark.asyncio,
]


@pytest.mark.parametrize(
    ("rate", "expected_price"),
    [
        (None, "pricing unknown"),
        ({"input_per_mtok": 1}, "pricing unavailable"),
        ({"input_per_mtok": 1, "output_per_mtok": float("nan")}, "pricing unavailable"),
        ({"input_per_mtok": -1, "output_per_mtok": 0}, "pricing unavailable"),
    ],
    ids=["unknown-price", "incomplete-price", "nonfinite-price", "negative-price"],
)
async def test_advisor_reviews_the_windowed_request_and_accounts_separately(
    monkeypatch,
    rate,
    expected_price,
):
    models = {"custom:local-model": rate} if rate is not None else {}
    catalog = pricing_catalog.PricingCatalog({"models": models})
    monkeypatch.setattr(pricing_catalog, "get_pricing_catalog", lambda: catalog)
    with _server(ignore_stream=True) as server:
        config = _gateway_config("custom", server.base_url)
        config["providers"] = {"custom": ["primary", _MODEL]}
        gateway = ConsoleProviderGateway(config_provider=lambda: config, environ={})
        primary = ConsoleProviderSelection(provider="custom", explicit_model="primary")
        resolved = await gateway.resolve_for_send(primary)
        assert resolved.ready, resolved.visible_copy
        response = [
            chunk
            async for chunk in gateway.stream_chat(
                resolved, [{"role": "user", "content": "First question"}]
            )
            if isinstance(chunk, str)
        ]
        assert "".join(response) == _REPLY
        snapshot = capture_side_chat_snapshot(
            [
                ConsoleChatMessage(ConsoleMessageRole.ASSISTANT, _REPLY),
                ConsoleChatMessage(ConsoleMessageRole.USER, "First question"),
            ],
            workspace_id=primary.workspace_context.active_workspace_id,
            parent_selection=primary,
            parent_destination=resolved.resolved_destination,
        )
        service = ConsoleSideChatService(gateway, advisor_config=lambda: config)
        advisor = next(
            item for item in service.advisor_choices() if item.model == _MODEL
        )
        reviews = []

        async def review(summary, history):
            assert len(server.payloads) == 1
            reviews.append((summary, history))
            return True

        async def consult(prompt="Any concerns?", confirm=review):
            items = [
                item
                async for item in service.run(
                    selection_quote="specific detail",
                    prompt=prompt,
                    provider_selection=primary,
                    sidechat_model="other/ignored",
                    snapshot=snapshot,
                    advisor=advisor,
                    review_advisor=confirm,
                )
            ]
            assert isinstance(items[-1], SideChatOutcome)
            return items[-1]

        monkeypatch.setattr(
            gateway,
            "prepare_chat_request",
            partial(gateway.prepare_chat_request, context_window_override_tokens=4096),
        )
        overflow = await consult("too much " * 10000)
        assert overflow.status == "provider_error" and "limit" in overflow.error
        assert not reviews
        blocked = await consult(confirm=None)
        assert blocked.status == "provider_error"

        async def revoke(summary, history):
            config["providers"]["custom"].remove(_MODEL)
            return True

        revoked = await consult(confirm=revoke)
        assert revoked.status == "provider_error"
        assert (await consult()).status == "provider_error"
        config["providers"]["custom"].append(_MODEL)
        outcome = await consult()
        assert outcome.status == "complete", outcome.error
        assert outcome.text == _REPLY
        assert (outcome.provider, outcome.model) == ("custom", _MODEL)
        assert "21 input" in outcome.accounting and "5 output" in outcome.accounting
        assert expected_price in outcome.accounting.lower()
        assert len(reviews) == 1
        assert _MODEL in reviews[0][0]
        assert reviews[0][1] == snapshot.messages
        assert [payload["model"] for payload in server.payloads] == ["primary", _MODEL]
        payload = server.payloads[1]
        assert not payload.get("tools")
        assert [m["content"] for m in payload["messages"] if m["role"] != "system"] == [
            "First question",
            _REPLY,
            "Any concerns?\n\nSelected text:\nspecific detail",
        ]
        assert (primary.provider, primary.explicit_model) == ("custom", "primary")


async def test_custom_advisor_omits_other_tenant_history_and_bills_reported_tokens(
    monkeypatch,
):
    with _server(ignore_stream=True) as server:
        config = _gateway_config("custom-ep:box", server.base_url)
        entry = config["custom_endpoints"]["box"]
        entry["models"] = [_MODEL]
        config["providers"] = {"custom-ep:gone": ["stale"]}
        primary = ConsoleProviderSelection(
            provider="custom-ep:box",
            explicit_model="primary",
            base_url=server.base_url + "/tenant",
            base_url_is_pinned=True,
        )
        snapshot = capture_side_chat_snapshot(
            [ConsoleChatMessage(ConsoleMessageRole.USER, "private history")],
            workspace_id=primary.workspace_context.active_workspace_id,
            parent_selection=primary,
            app_config=config,
        )
        gateway = ConsoleProviderGateway(config_provider=lambda: config, environ={})
        service = ConsoleSideChatService(gateway, advisor_config=lambda: config)
        advisor = AdvisorChoice("custom-ep:box", _MODEL)
        assert service.advisor_choices() == (advisor,)
        prices = pricing_catalog.PricingCatalog(
            {
                "models": {
                    "custom-ep:box:local-model": {
                        "input_per_mtok": 1,
                        "output_per_mtok": 2,
                    }
                }
            }
        )
        monkeypatch.setattr(pricing_catalog, "get_pricing_catalog", lambda: prices)

        async def consult(change_endpoint, *, streaming=True):
            async def review(summary, history):
                assert "omitted for this destination" in summary
                assert not history
                if change_endpoint:
                    entry["base_url"] += "/changed"
                return True

            items = [
                item
                async for item in service.run(
                    selection_quote="",
                    prompt="Explicit question",
                    provider_selection=primary,
                    snapshot=snapshot,
                    advisor=advisor,
                    review_advisor=review,
                    advisor_streaming=streaming,
                )
            ]
            return items[-1]

        assert (await consult(True)).status == "provider_error"
        assert not server.payloads
        entry["base_url"] = server.base_url
        # This endpoint ignores the stream flag. A whole response is unreadable
        # to the hosted stream decoder. It must not silently request another.
        refused = await consult(False)
        assert refused.status == "provider_error"
        assert refused.retry_without_streaming
        assert server.stream_flags == [True]
        outcome = await consult(False, streaming=False)
        assert outcome.status == "complete", outcome.error
        assert outcome.provider == "custom-ep:box"
        assert "estimated $0.000031" in outcome.accounting
        assert server.stream_flags == [True, False]
        assert "private history" not in str(server.payloads)
        assert "Explicit question" in str(server.payloads)
