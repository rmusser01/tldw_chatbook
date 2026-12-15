"""The tldw server row's one presenter (TASK-34100.18, TASK-34100.21).

Settings ▸ Overview and the setup Summary both paint
``runtime_policy.server_row.present_server_row``; these tests pin its four
values (spec D3), the template screen (ADR-033: the runtime-source owner
decides, and the shipped ``[tldw_api]`` template is never a server), the
"checking…" state that stands until the capability refresh answers, and the
Provider row's "via tldw server <host>" suffix (TASK-34100.21 AC#3, option A).

The last test pins the capability refresh the row relies on: a server its
last check found unreachable is probed again (RED on dev, where the server
client's own gate refused to build and the refresh recorded "reachable"
without sending a request).
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from tldw_chatbook.config import CONFIG_TOML_CONTENT, TLDW_API_PLACEHOLDER_AUTH_TOKEN
from tldw_chatbook.runtime_policy.bootstrap import (
    RuntimePolicyContext,
    synchronize_runtime_source_state_with_app_config,
)
from tldw_chatbook.runtime_policy.server_row import (
    CONNECT_BUTTON_LABEL,
    NO_SERVER_ROW,
    NO_SERVER_VALUE,
    SERVER_ROW_CHECKING,
    SERVER_ROW_NOTICE,
    SERVER_ROW_OK,
    SWITCH_BUTTON_LABEL,
    chat_route_suffix,
    is_template_binding,
    present_server_row,
)
from tldw_chatbook.runtime_policy.types import RuntimeSourceState

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
SERVER = "http://127.0.0.1:18110"
HOST = "127.0.0.1:18110"


def _config(base_url: str = SERVER, token: str = "real-key") -> dict:
    return {"tldw_api": {"base_url": base_url, "auth_token": token}}


def _state(
    config: dict,
    *,
    source: str = "server",
    reachability: str = "unknown",
    checked_at: datetime | None = None,
) -> RuntimeSourceState:
    """The state the app commits for ``config`` (boot synchronization)."""
    state = synchronize_runtime_source_state_with_app_config(
        RuntimeSourceState(active_source=source), config
    )
    return replace(
        state,
        server_reachability=reachability,
        server_reachability_checked_at=checked_at,
    )


def test_the_shipped_template_config_is_no_server():
    """AC#2 (both tasks): the real template binding never counts as a server.

    The runtime state calls it configured (``derive_configured_server_binding``
    counts any base_url), so a fresh profile read "127.0.0.1:8000 is set up";
    a change to the template's address or token fails here.
    """
    template = tomllib.loads(CONFIG_TOML_CONTENT)
    state = _state(template, source="local")
    assert state.server_configured  # the trap the presenter screens
    assert is_template_binding(template)
    assert present_server_row(state, template, now=NOW) == NO_SERVER_ROW
    # Even after someone switches the source to it, it is never "connected".
    in_server = _state(template, reachability="reachable", checked_at=NOW)
    assert present_server_row(in_server, template, now=NOW) == NO_SERVER_ROW


def test_the_template_screen_reuses_the_token_rule_not_a_copy():
    """The placeholder, a blank token and ciphertext are screened by
    ``resolve_tldw_api_auth_token``; a real token at the template address is a
    server someone set up."""
    for token in (TLDW_API_PLACEHOLDER_AUTH_TOKEN, "", "   ", "enc:abc"):
        assert is_template_binding(_config("http://127.0.0.1:8000/", token)), token
    assert not is_template_binding(_config("http://127.0.0.1:8000", "my-key"))
    assert not is_template_binding(
        {"tldw_api": {"base_url": "http://127.0.0.1:8000", "api_key": "my-key"}}
    )
    assert not is_template_binding(_config(SERVER, TLDW_API_PLACEHOLDER_AUTH_TOKEN))
    # The app's normalized shape keeps the raw config nested.
    nested = {"COMPREHENSIVE_CONFIG_RAW": _config("http://127.0.0.1:8000", "")}
    assert is_template_binding(nested)


def test_no_state_or_no_binding_reads_none():
    assert present_server_row(None, _config(), now=NOW) == NO_SERVER_ROW
    assert present_server_row(object(), _config(), now=NOW) == NO_SERVER_ROW
    local = RuntimeSourceState()
    assert present_server_row(local, {}, now=NOW) == NO_SERVER_ROW
    row = NO_SERVER_ROW
    assert (row.value, row.glyph, row.button_label, row.in_use, row.check_due) == (
        NO_SERVER_VALUE,
        "✓",
        CONNECT_BUTTON_LABEL,
        False,
        False,
    )
    assert row.value == "none — Library and notes stay on this computer"


def test_a_server_set_up_but_off_names_its_host():
    config = _config()
    row = present_server_row(_state(config, source="local"), config, now=NOW)
    assert row.value == f"none in use — {HOST} is set up but off"
    assert (row.state, row.glyph, row.button_label) == (
        SERVER_ROW_OK,
        "✓",
        CONNECT_BUTTON_LABEL,
    )
    assert not row.in_use and not row.check_due


def test_a_server_in_use_reads_checking_until_its_check_answers():
    config = _config()
    row = present_server_row(_state(config), config, now=NOW)
    assert row.value == f"{HOST} — checking…"
    assert (row.state, row.glyph, row.button_label) == (
        SERVER_ROW_CHECKING,
        "–",
        SWITCH_BUTTON_LABEL,
    )
    assert row.in_use and row.check_due
    assert "connected" not in row.value


def test_a_fresh_answer_says_connected_or_not_reachable_now():
    config = _config()
    reached = present_server_row(
        _state(config, reachability="reachable", checked_at=NOW - timedelta(minutes=4)),
        config,
        now=NOW,
    )
    assert reached.value == f"{HOST} — connected"
    assert (reached.glyph, reached.button_label, reached.check_due) == (
        "✓",
        SWITCH_BUTTON_LABEL,
        False,
    )
    missed = present_server_row(
        _state(config, reachability="unreachable", checked_at=NOW), config, now=NOW
    )
    assert missed.value == f"{HOST} — not reachable now"
    assert (missed.state, missed.glyph, missed.check_due) == (
        SERVER_ROW_NOTICE,
        "!",
        False,
    )


def test_an_answer_older_than_the_policy_window_is_checked_again():
    """The 5-minute ``POLICY_FRESHNESS_WINDOW``: a stale "connected" or "not
    reachable now" goes back to checking, so the surface runs the refresh."""
    config = _config()
    for reachability in ("reachable", "unreachable"):
        stale = _state(
            config,
            reachability=reachability,
            checked_at=NOW - timedelta(minutes=5, seconds=1),
        )
        row = present_server_row(stale, config, now=NOW)
        assert row.value == f"{HOST} — checking…", reachability
        assert row.check_due


def test_an_https_server_is_named_by_its_host_alone():
    config = _config("https://lab.example.org/")
    row = present_server_row(
        _state(config, reachability="reachable", checked_at=NOW), config, now=NOW
    )
    assert row.value == "lab.example.org — connected"


@pytest.mark.parametrize(
    ("endpoint", "via"),
    (
        (f"{SERVER}/api/v1", True),
        (f"{SERVER}/api/v1/chat/completions", True),
        (f"{SERVER}/", True),
        (f"{HOST}/api/v1", True),  # no scheme: read as http, as endpoints are
        ("http://127.0.0.1:18111/api/v1", False),
        ("https://127.0.0.1:18110/api/v1", False),
        ("http://localhost:18110/api/v1", False),
        ("http://127.0.0.1:8080/v1", False),
        ("", False),
        (None, False),
        ("http://[::1", False),
    ),
)
def test_chat_through_the_server_says_so(endpoint, via):
    """TASK-34100.21 AC#3 (option A): only an endpoint with the configured
    server's scheme, host and port says "via tldw server <host>"."""
    config = _config()
    row = present_server_row(
        _state(config, reachability="reachable", checked_at=NOW), config, now=NOW
    )
    assert chat_route_suffix(row, endpoint) == (f"via tldw server {HOST}" if via else "")


def test_the_route_matches_the_base_path_segment_by_segment():
    config = _config("http://lab.example.org:8000/tldw")
    row = present_server_row(_state(config, source="local"), config, now=NOW)
    assert chat_route_suffix(row, "http://lab.example.org:8000/tldw/api/v1")
    assert not chat_route_suffix(row, "http://lab.example.org:8000/tldwx/api/v1")
    assert not chat_route_suffix(row, "http://lab.example.org:8000/api/v1")


def test_no_route_without_a_real_server():
    """The template address and an unset binding never route chat."""
    template = tomllib.loads(CONFIG_TOML_CONTENT)
    row = present_server_row(_state(template), template, now=NOW)
    assert chat_route_suffix(row, "http://127.0.0.1:8000/api/v1") == ""
    assert chat_route_suffix(NO_SERVER_ROW, f"{SERVER}/api/v1") == ""


class _SavingStore:
    def save(self, state: RuntimeSourceState) -> None:
        self.saved = state


@pytest.mark.asyncio
async def test_the_refresh_probes_a_server_its_last_check_found_unreachable(
    tmp_path, monkeypatch
):
    """The row's recheck must reach the server (RED on dev).

    The server client's gate (``_ensure_client_context_usable``) refuses to
    build a client while the stored state says "unreachable", and the refresh
    reads any refusal it cannot classify as "reachable". On dev the second
    check after an outage therefore recorded "reachable" without sending a
    request, and the row would have said "connected" over a stopped server.
    The client's probe methods are replaced here; the gate, the context
    provider and both runtime services are the real ones.
    """
    from tldw_chatbook.MCP.server_target_store import ConfiguredServerTargetStore
    from tldw_chatbook.MCP.unified_control_models import ConfiguredServerTarget
    from tldw_chatbook.runtime_policy.server_capabilities import (
        ActiveServerCapabilityService,
    )
    from tldw_chatbook.runtime_policy.server_context import RuntimeServerContextProvider
    from tldw_chatbook.runtime_policy.server_credentials import (
        SERVER_CREDENTIAL_API_KEY,
        InMemoryServerCredentialStore,
    )
    from tldw_chatbook.Server_Runtime_Interop.server_runtime_scope_service import (
        ServerRuntimeScopeService,
    )
    from tldw_chatbook.Server_Runtime_Interop.server_runtime_service import (
        ServerRuntimeService,
    )
    from tldw_chatbook.tldw_api.client import TLDWAPIClient

    requests: list[str] = []

    def _answer(name):
        async def probe(self):
            requests.append(name)
            return {"status": "ok"}

        return probe

    for name in ("get_server_health", "get_server_readiness", "get_server_docs_info"):
        monkeypatch.setattr(TLDWAPIClient, name, _answer(name))

    context = RuntimePolicyContext(
        state=RuntimeSourceState(
            active_source="server",
            active_server_id=SERVER,
            server_configured=True,
            last_known_server_label=HOST,
            server_reachability="unreachable",
            server_reachability_checked_at=NOW - timedelta(minutes=6),
            server_auth_state="unknown",
        ),
        store=_SavingStore(),
    )
    credentials = InMemoryServerCredentialStore()
    credentials.set_secret(SERVER, SERVER_CREDENTIAL_API_KEY, "stored-api-key")
    target_store = ConfiguredServerTargetStore(tmp_path / "targets.json")
    target_store.save_targets(
        [
            ConfiguredServerTarget(
                server_id=SERVER,
                label=HOST,
                base_url=SERVER,
                auth_mode="api_key",
                is_default=True,
            )
        ]
    )
    provider = RuntimeServerContextProvider(
        runtime_context=context,
        target_store=target_store,
        credential_store=credentials,
        app_config={},
    )
    service = ActiveServerCapabilityService(
        runtime_context=context,
        server_runtime_scope_service=ServerRuntimeScopeService(
            server_service=ServerRuntimeService.from_server_context_provider(provider)
        ),
    )
    try:
        snapshot = await service.refresh()
    finally:
        await provider.close_cached_client()

    assert requests == [
        "get_server_health",
        "get_server_readiness",
        "get_server_docs_info",
    ], snapshot["errors"]
    assert context.state.server_reachability == "reachable"
    assert context.state.server_auth_state == "authenticated"
    row = present_server_row(context.state, _config(), now=datetime.now(timezone.utc))
    assert row.value == f"{HOST} — connected"
