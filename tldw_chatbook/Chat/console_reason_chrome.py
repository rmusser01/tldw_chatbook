"""Pure Console reason-chrome constants and ASCII/glyph formatting helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_session_settings import ConsoleSettingsReadiness

QUEUE_REASON_FULL = "Queue full — manage it to make room"
CONSOLE_EMERGENCY_STOP_SEND_REASON = "Send held — emergency stop is on"

#: The Send strip per blocker code. Chosen from the code the reason was
#: built for, never from its words: "model" in "Providers & Models" and in
#: "<model> can't accept images" both read "choose a model" before. A code
#: absent here (``provider_setup``, or none) reads as generic setup.
_SETUP_STRIP_COPY: Mapping[str, str] = {
    "subscription_pending": "Checking Claude subscription credential",
    "subscription_login": "Send blocked — log in with Claude Code",
    "credential_rejected": "Send blocked — key rejected; update the API key",
    "credential_missing": "Send blocked — add an API key to continue",
    "endpoint_not_saved": "Send blocked — save the endpoint to continue",
    "model_missing": "Send blocked — choose a model to continue",
    "provider_missing": "Send blocked — choose a provider to continue",
    "endpoint_unreachable": "Send blocked — retry the connection to continue",
}
_SETUP_STRIP_FALLBACK = "Send blocked — finish provider setup to continue"
_FIXED_EM_DASH_REASON_CHROME = frozenset(
    {
        "Send blocked — resolve response recovery first",
        "Send blocked — delivering a sub-agent result",
        "Send blocked — wait for the active run to finish",
    }
)


def format_console_reason_chrome(text: str, *, dash: str = "—") -> str:
    """Apply ``dash`` to fixed Console blocker/queue chrome while preserving dynamic tails."""
    if not text or dash == "—":
        return text
    if (
        text in {QUEUE_REASON_FULL, CONSOLE_EMERGENCY_STOP_SEND_REASON, _SETUP_STRIP_FALLBACK}
        or text in _SETUP_STRIP_COPY.values()
        or text in _FIXED_EM_DASH_REASON_CHROME
    ):
        return text.replace("—", dash)
    if text.startswith("Send blocked — "):
        return f"Send blocked {dash} {text.removeprefix('Send blocked — ')}"
    return text


def console_send_gate_setup_copy(readiness: ConsoleSettingsReadiness) -> str:
    """Return the send gate's refusal for a provider-setup gap, or ``""``.

    Active-run admission belongs to the prompt queue: it refuses while the
    turn is preparing and admits Queue after acceptance; only actual
    provider setup gaps belong in this gate.
    """
    action = readiness.recovery_action
    if readiness.operability != "not_ready" or action == "wait_for_active_run":
        return ""
    if action == "configure_credential":
        if readiness.subscription_status == "pending":
            return "Checking Claude subscription credential. Your draft is preserved."
        if readiness.subscription_status in {"missing", "expired"}:
            return "Console send blocked: Log in with Claude Code to refresh the subscription credential."
        provider = readiness.provider_display_name or "this provider"
        return f"Console send blocked: Add an API key for {provider} before sending."
    return {
        "select_model": "Console send blocked: Select a model before sending.",
        "save_endpoint": "Console send blocked: Save the provider endpoint before sending.",
        "configure_endpoint": "Console send blocked: Enter a valid provider endpoint before sending.",
        "retry_connection": "Console send blocked: Retry the provider connection before sending.",
    }.get(action or "", "Console send blocked: Finish provider setup before sending.")
