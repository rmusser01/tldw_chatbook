"""The "tldw server" value, computed once for Settings and the setup Summary.

TASK-34100.18 (Settings ▸ Overview's row) and TASK-34100.21 (the setup
Summary's row) show the same fact: whether chatbook uses a tldw server, and
whether that server answered. Spec D3 (parts 1 and 5) names the four values;
ADR-033 makes ``RuntimePolicyContext`` their only owner. Both surfaces call
:func:`present_server_row` with the context's state at render time, so the
two readings cannot drift.

Two facts on dev decide how the value is read:

* **The template is not a server.** Every fresh profile ships ``[tldw_api]``
  with ``TLDW_API_PLACEHOLDER_BASE_URL`` and the placeholder token, and
  ``derive_configured_server_binding`` counts any ``base_url`` as configured,
  so the runtime state says ``server_configured`` on a profile nobody set
  up. A binding at the template address whose token
  ``resolve_tldw_api_auth_token`` rejects is screened here, with the names
  ``config`` owns (Library's ingest hint screens the same pair).
* **Reachability is measured by the capability service.** Nothing else
  writes ``server_reachability``, so a server in use with no fresh check
  (never checked, or older than ``POLICY_FRESHNESS_WINDOW``) reads
  ``<host> — checking…`` and :attr:`ServerRow.check_due` asks the surface to
  run :func:`refresh_server_reachability`. "connected" is shown only after
  that check answered.

This module is pure apart from :func:`refresh_server_reachability`, the one
awaitable both surfaces share. Surfaces import it inside functions, never at
module level, so no boot import budget moves (ADR-097).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from tldw_chatbook.config import (
    TLDW_API_PLACEHOLDER_BASE_URL,
    resolve_tldw_api_auth_token,
    resolve_tldw_api_config,
)

from .source_state import POLICY_FRESHNESS_WINDOW
from .types import RuntimeSourceState

#: The row's label on both surfaces (spec §3.0's area name).
SERVER_ROW_LABEL = "tldw server"

#: The value when no server is set up (the template counts as none).
NO_SERVER_VALUE = "none — Library and notes stay on this computer"

#: Settings' button while no server is in use, and while one is (spec D3.2, D3.5).
CONNECT_BUTTON_LABEL = "Connect a tldw server…"
SWITCH_BUTTON_LABEL = "Switch source…"

#: ``ServerRow.state``: ✓ (a settled, good answer), ! (the server in use did
#: not answer its last check) and "checking" (a check is due or running;
#: never a claim either way).
SERVER_ROW_OK = "ok"
SERVER_ROW_NOTICE = "notice"
SERVER_ROW_CHECKING = "checking"

_GLYPHS = {SERVER_ROW_OK: "✓", SERVER_ROW_NOTICE: "!", SERVER_ROW_CHECKING: "–"}
_DEFAULT_PORTS = {"http": 80, "https": 443}
_TOKEN_KEYS = ("auth_token", "api_key", "bearer_token")


@dataclass(frozen=True, slots=True)
class ServerRow:
    """What both surfaces show for the tldw server.

    Attributes:
        value: The row's words, without its label (spec D3's four values,
            or ``<host> — checking…`` until the server in use has answered).
        state: ``SERVER_ROW_OK``, ``SERVER_ROW_NOTICE`` or
            ``SERVER_ROW_CHECKING``.
        button_label: Settings' button: "Connect a tldw server…" while no
            server is in use, "Switch source…" while one is.
        in_use: Whether the runtime source is a (non-template) server.
        check_due: Whether the server in use has no fresh reachability
            answer, so the surface should run the capability refresh.
        host: The server's label (``host[:port]``), "" when none is set up.
        base_url: The configured, non-template ``[tldw_api]`` base URL, ""
            when none is set up; :func:`chat_route_suffix` matches against it.
    """

    value: str
    state: str
    button_label: str
    in_use: bool = False
    check_due: bool = False
    host: str = ""
    base_url: str = ""

    @property
    def glyph(self) -> str:
        """The read-back glyph: ✓, ! or – (checking)."""
        return _GLYPHS.get(self.state, "–")


#: The row on a profile with no server set up (also the Summary's default).
NO_SERVER_ROW = ServerRow(
    value=NO_SERVER_VALUE,
    state=SERVER_ROW_OK,
    button_label=CONNECT_BUTTON_LABEL,
)


def _configured_base_url(api_config: Mapping[str, Any]) -> str:
    # The same keys, in the same order, as derive_configured_server_binding.
    return str(
        api_config.get("base_url")
        or api_config.get("api_url")
        or api_config.get("url")
        or ""
    ).strip()


def is_template_binding(app_config: Mapping[str, Any] | None) -> bool:
    """Whether ``[tldw_api]`` still holds the shipped template binding.

    The template address with no token ``resolve_tldw_api_auth_token``
    accepts (the placeholder, blank, or still-encrypted ciphertext) is the
    template, not a server someone set up.

    Args:
        app_config: Either config shape ``resolve_tldw_api_config`` reads.

    Returns:
        True for the template binding (or no binding at the template address).
    """
    api_config = resolve_tldw_api_config(app_config)
    if _configured_base_url(api_config).rstrip("/") != TLDW_API_PLACEHOLDER_BASE_URL:
        return False
    return not any(
        resolve_tldw_api_auth_token(api_config.get(key)) for key in _TOKEN_KEYS
    )


def present_server_row(
    state: object,
    app_config: Mapping[str, Any] | None,
    *,
    now: datetime,
) -> ServerRow:
    """The tldw server row for ``state``, normalized at ``now``.

    Args:
        state: ``RuntimePolicyContext.state`` (anything else, including
            None, reads as the default local state with no server).
        app_config: The config whose ``[tldw_api]`` table may still be the
            template (either shape ``resolve_tldw_api_config`` reads).
        now: The render time; a reachability answer older than
            ``POLICY_FRESHNESS_WINDOW`` reads as no answer.

    Returns:
        The frozen row both surfaces paint.
    """
    if not isinstance(state, RuntimeSourceState):
        return NO_SERVER_ROW
    normalized = state.normalized_for_policy(
        now=now, freshness_window=POLICY_FRESHNESS_WINDOW
    )
    if (
        not normalized.server_configured
        or not normalized.active_server_id
        or is_template_binding(app_config)
    ):
        return NO_SERVER_ROW
    host = normalized.last_known_server_label or normalized.active_server_id
    base_url = _configured_base_url(resolve_tldw_api_config(app_config))
    if normalized.active_source != "server":
        return ServerRow(
            value=f"none in use — {host} is set up but off",
            state=SERVER_ROW_OK,
            button_label=CONNECT_BUTTON_LABEL,
            host=host,
            base_url=base_url,
        )
    reachability = normalized.server_reachability
    if reachability == "reachable":
        value, row_state = f"{host} — connected", SERVER_ROW_OK
    elif reachability == "unreachable":
        value, row_state = f"{host} — not reachable now", SERVER_ROW_NOTICE
    else:
        value, row_state = f"{host} — checking…", SERVER_ROW_CHECKING
    return ServerRow(
        value=value,
        state=row_state,
        button_label=SWITCH_BUTTON_LABEL,
        in_use=True,
        check_due=row_state == SERVER_ROW_CHECKING,
        host=host,
        base_url=base_url,
    )


def _url_parts(url: object) -> tuple[str, str, int | None, tuple[str, ...]] | None:
    text = str(url or "").strip()
    if not text:
        return None
    if "://" not in text:
        text = f"http://{text}"
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if not parsed.hostname or scheme not in _DEFAULT_PORTS:
        return None
    segments = tuple(part for part in parsed.path.split("/") if part)
    return scheme, parsed.hostname.lower(), port or _DEFAULT_PORTS[scheme], segments


def chat_route_suffix(row: ServerRow, chat_endpoint: object) -> str:
    """"via tldw server <host>" when chat is sent through the configured server.

    TASK-34100.21 AC#3, owner-question default (option A, 2026-12-11): on dev
    no Console route goes through the server, so the one route that exists is
    a chat provider whose endpoint points at it, such as a Custom
    OpenAI-compatible endpoint at ``http://host:port/api/v1``. The endpoint
    counts when it has the configured, non-template ``[tldw_api]`` base URL's
    scheme, host and port, and its path starts with the base URL's path,
    segment by segment.

    Args:
        row: The presenter's row (its ``base_url`` is "" when no server is
            set up, which never matches).
        chat_endpoint: The saved chat provider's endpoint URL, or None.

    Returns:
        The suffix, or "" when chat does not go through the server.
    """
    base = _url_parts(row.base_url)
    endpoint = _url_parts(chat_endpoint)
    if base is None or endpoint is None:
        return ""
    if base[:3] != endpoint[:3] or endpoint[3][: len(base[3])] != base[3]:
        return ""
    return f"via tldw server {row.host}"


async def refresh_server_reachability(capability_service: Any) -> None:
    """Run the existing capability refresh, the server row's only check.

    Awaited on the event loop (``RuntimePolicyContext.commit_state`` asserts
    its owner thread). The refresh builds the server client, whose module
    costs ~450 ms on its first import (task-285), so that import runs on a
    thread first and the loop never pays it.

    Args:
        capability_service: ``app.active_server_capability_service``.
    """
    import asyncio
    from importlib import import_module

    await asyncio.to_thread(import_module, "tldw_chatbook.tldw_api")
    await capability_service.refresh()


__all__ = [
    "CONNECT_BUTTON_LABEL",
    "NO_SERVER_ROW",
    "NO_SERVER_VALUE",
    "SERVER_ROW_CHECKING",
    "SERVER_ROW_LABEL",
    "SERVER_ROW_NOTICE",
    "SERVER_ROW_OK",
    "SWITCH_BUTTON_LABEL",
    "ServerRow",
    "chat_route_suffix",
    "is_template_binding",
    "present_server_row",
    "refresh_server_reachability",
]
