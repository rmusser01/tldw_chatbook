"""Read-only inspection and session-override handoff modal for a Console tool."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any, Literal

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import HorizontalGroup, Vertical, VerticalGroup, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Collapsible, Label, Static

from tldw_chatbook.Chat.console_tool_inventory import (
    ConsoleToolItem,
    ToolLockReason,
    estimate_tool_schema_tokens,
)
from tldw_chatbook.Utils.input_validation import escape_markup
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


MAX_SCHEMA_JSON_BYTES = 16384
ORTHOGONAL_OVERRIDE_NOTICE = (
    "Also disabled in this chat's overrides (stays off if unlocked)"
)

_LOCK_REASON_FALLBACK_COPY: dict[ToolLockReason, str] = {
    ToolLockReason.EPHEMERAL_SESSION: "Unavailable in a temporary chat.",
    ToolLockReason.KILL_SWITCH: "Global MCP tool kill switch is active.",
    ToolLockReason.AGENT_TOOLS_DISABLED: "Agent tools are turned off for this mode.",
    ToolLockReason.CONFIG_GATE_OFF: "Disabled by a tool gate in Settings ▸ Tools & MCP.",
    ToolLockReason.NO_ADMITTED_ROOTS: "Requires an admitted workspace folder.",
    ToolLockReason.READ_ONLY_BINDING: "Workspace folder is read-only.",
    ToolLockReason.SHELL_NOT_ARMED: "Host shell is disarmed.",
    ToolLockReason.LIGHT_SURFACE: (
        "Requires Full agent tools "
        "(Settings ▸ Tools & MCP ▸ Servers ▸ built-in ▸ Tool gates)."
    ),
    ToolLockReason.MCP_DISCONNECTED: "MCP server is not connected.",
    ToolLockReason.SHADOWED_BY_PROVIDER: "Shadowed by another tool provider.",
    ToolLockReason.PERMISSION_DENY: "Denied in Settings ▸ Tools & MCP permissions.",
    ToolLockReason.PERSONA_POLICY_DENY: "Disallowed by this workspace's persona policy.",
}


def _format_lock_notice(item: ConsoleToolItem) -> str:
    """Format a user-facing lock reason without leaking raw enum values."""
    detail = (item.lock_detail or "").strip()
    if not detail and item.lock_reason is not None:
        detail = _LOCK_REASON_FALLBACK_COPY.get(
            item.lock_reason,
            item.lock_reason.value.replace("_", " ").capitalize() + ".",
        )
    return f"Locked: {detail}" if detail else "Locked"


_AVAILABILITY_BADGE: dict[str, tuple[str, str]] = {
    "enabled": ("Enabled", "ds-text-ready"),
    "disabled_by_session": ("Disabled for this chat", "ds-text-muted"),
    "locked": ("Locked", "ds-text-error"),
    "plumbing": ("Internal", "ctd-plumb"),
}


@dataclass(frozen=True, slots=True)
class ToolDetailsModalResult:
    """Typed dismiss result returned by :class:`ConsoleToolDetailsModal`."""

    action: Literal["toggle", "clear_override", "open_settings"] | None
    canonical_id: str


def format_bounded_schema_json(schema: Mapping[str, Any] | None) -> str:
    """Serialize ``schema`` to pretty JSON capped at :data:`MAX_SCHEMA_JSON_BYTES`."""
    payload: Mapping[str, Any] = schema if isinstance(schema, Mapping) else {}
    rendered = json.dumps(
        dict(payload),
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    raw_bytes = rendered.encode("utf-8")
    total_bytes = len(raw_bytes)
    if total_bytes <= MAX_SCHEMA_JSON_BYTES:
        return rendered

    suffix = f"\n… truncated ({total_bytes} bytes total)"
    suffix_bytes = len(suffix.encode("utf-8"))
    budget = max(0, MAX_SCHEMA_JSON_BYTES - suffix_bytes)
    cut = min(budget, total_bytes)
    while cut > 0 and (raw_bytes[cut] & 0xC0) == 0x80:
        cut -= 1
    prefix = raw_bytes[:cut].decode("utf-8", errors="ignore").rstrip()
    return f"{prefix}{suffix}"


def _format_type_label(prop_schema: Mapping[str, Any]) -> str:
    raw_type = prop_schema.get("type")
    if isinstance(raw_type, str) and raw_type.strip():
        return raw_type.strip()
    if isinstance(raw_type, Sequence) and not isinstance(raw_type, (str, bytes)):
        parts = [str(part).strip() for part in raw_type if str(part).strip()]
        if parts:
            return " | ".join(parts)
    if isinstance(prop_schema.get("enum"), Sequence) and not isinstance(
        prop_schema.get("enum"), (str, bytes)
    ):
        return "enum"
    return "any"


def _summarize_schema_parameters(schema: Mapping[str, Any] | None) -> list[str]:
    """Build a human-readable line summary of schema properties."""
    if not isinstance(schema, Mapping):
        return ["No input parameters."]
    props = schema.get("properties")
    if not isinstance(props, Mapping) or not props:
        return ["No input parameters."]

    raw_required = schema.get("required")
    required_names: set[str] = (
        {str(name) for name in raw_required}
        if isinstance(raw_required, Sequence)
        and not isinstance(raw_required, (str, bytes))
        else set()
    )

    lines: list[str] = []
    for raw_name, raw_spec in props.items():
        name = str(raw_name)
        spec = raw_spec if isinstance(raw_spec, Mapping) else {}
        type_label = _format_type_label(spec)
        req_tag = " [required]" if name in required_names else ""
        desc = str(spec.get("description") or "").strip()
        line = f"• {name} ({type_label}){req_tag}"
        if desc:
            collapsed = " ".join(desc.splitlines())
            line = f"{line}: {collapsed}"
        lines.append(line)
    return lines or ["No input parameters."]


class ConsoleToolDetailsModal(
    SafeModalDismissMixin, ModalScreen[ToolDetailsModalResult | None]
):
    """Inspect a Console tool's availability, permission metadata, and schema."""

    SAFE_MODAL_CONTENT = "#console-tool-details-modal"
    BINDINGS = [
        Binding("escape", "request_safe_cancel", "Close", show=False),
    ]

    def __init__(
        self,
        item: ConsoleToolItem,
        *,
        active_subagents_warning: str | None = None,
        tokenizer_fn: Callable[[str], int] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.add_class("ctd-scr")
        self.item = item
        self._active_subagents_warning = (
            active_subagents_warning.strip()
            if isinstance(active_subagents_warning, str)
            and active_subagents_warning.strip()
            else None
        )
        self._tokenizer_fn = tokenizer_fn

    def compose(self) -> ComposeResult:
        item = self.item
        badge_label, badge_variant = _AVAILABILITY_BADGE.get(
            item.availability,
            ("Unknown", "ds-text-error"),
        )
        tokens, is_estimated = estimate_tool_schema_tokens(
            item,
            tokenizer_fn=self._tokenizer_fn,
        )
        cost_line = (
            f"Schema size: ~{tokens} est. tokens"
            if is_estimated
            else f"Schema size: {tokens} tokens"
        )
        verdict_line = f"Permission: {item.permission_verdict}"
        if item.permission_origin:
            verdict_line = f"{verdict_line} ({item.permission_origin})"
        risk_line = "Risk tags: " + (", ".join(item.risk_tags) if item.risk_tags else "none")
        roots_line = "Admitted roots: " + (
            ", ".join(item.admitted_roots) if item.admitted_roots else "N/A"
        )
        desc_text = item.description.strip() or "(No description provided.)"
        params_text = "\n".join(_summarize_schema_parameters(item.input_schema))
        bounded_schema = format_bounded_schema_json(item.input_schema)

        with Vertical(id="console-tool-details-modal", classes="ds-panel m-0"):
            yield Static(
                escape_markup(item.display_name),
                id="console-tool-details-title",
                classes="dialog-title",
            )
            with HorizontalGroup(
                id="console-tool-details-header",
                classes="ctd-mb w-full h-auto",
            ):
                yield Label(
                    escape_markup(item.canonical_id),
                    id="console-tool-details-canonical-id",
                    classes="ctd-meta w-fill",
                )
                yield Label(
                    escape_markup(item.source_label),
                    id="console-tool-details-source",
                    classes="ctd-meta w-auto",
                )
                badge = Label(
                    escape_markup(badge_label),
                    id="console-tool-details-badge",
                    classes="ds-status-badge ctd-badge",
                )
                badge.add_class(badge_variant)
                yield badge

            with VerticalScroll(
                id="console-tool-details-body",
                classes="w-full",
            ):
                if item.is_plumbing:
                    yield Static(
                        escape_markup(
                            "Internal runtime plumbing tool; always active for this loop."
                        ),
                        id="console-tool-details-plumbing-notice",
                        classes="ds-info-callout ctd-mb w-full h-auto",
                    )
                if item.lock_reason is not None:
                    with VerticalGroup(
                        id="console-tool-details-lock-box",
                        classes="ds-recovery-callout ctd-mb w-full h-auto",
                    ):
                        yield Static(
                            escape_markup(_format_lock_notice(item)),
                            id="console-tool-details-lock-detail",
                            classes="w-full h-auto ds-text-primary",
                        )
                        if item.session_disabled:
                            yield Static(
                                escape_markup(ORTHOGONAL_OVERRIDE_NOTICE),
                                id="console-tool-details-orthogonal-notice",
                                classes="ctd-ortho w-full h-auto mt-1",
                            )
                elif item.session_disabled:
                    yield Static(
                        escape_markup(
                            "Disabled for this conversation via session tool overrides."
                        ),
                        id="console-tool-details-disabled-notice",
                        classes="ds-info-callout ctd-mb w-full h-auto",
                    )

                if self._active_subagents_warning is not None:
                    yield Static(
                        escape_markup(self._active_subagents_warning),
                        id="console-tool-details-subagents-warning",
                        classes="ds-recovery-callout ctd-mb w-full h-auto",
                    )

                yield Static(
                    escape_markup(verdict_line),
                    id="console-tool-details-permission",
                    classes="w-full h-auto ds-text-primary",
                )
                yield Static(
                    escape_markup(risk_line),
                    id="console-tool-details-risk-tags",
                    classes="w-full h-auto ds-text-primary",
                )
                yield Static(
                    escape_markup(roots_line),
                    id="console-tool-details-roots",
                    classes="w-full h-auto ds-text-primary",
                )
                yield Static(
                    escape_markup(cost_line),
                    id="console-tool-details-cost",
                    classes="w-full h-auto ds-text-primary",
                )

                yield Static(
                    "Description",
                    classes="ctd-head w-full h-auto mt-1",
                )
                yield Static(
                    escape_markup(desc_text),
                    id="console-tool-details-description",
                    classes="w-full h-auto ds-text-primary",
                )

                yield Static(
                    "Parameters",
                    classes="ctd-head w-full h-auto mt-1",
                )
                yield Static(
                    escape_markup(params_text),
                    id="console-tool-details-params",
                    classes="w-full h-auto ds-text-primary",
                )

                with Collapsible(
                    title="Raw JSON Schema",
                    collapsed=True,
                    id="console-tool-details-schema-collapsible",
                    classes="w-full h-auto mt-1",
                ):
                    yield Static(
                        bounded_schema,
                        id="console-tool-details-schema-json",
                        classes="w-full h-auto ds-text-primary",
                        markup=False,
                    )

            with HorizontalGroup(
                id="console-tool-details-actions",
                classes="dialog-buttons button-group button-group-right w-full",
            ):
                if not item.is_plumbing and item.lock_reason is None:
                    toggle_label = (
                        "Enable for this chat"
                        if item.session_disabled
                        else "Disable for this chat"
                    )
                    yield Button(
                        toggle_label,
                        id="console-tool-details-toggle",
                        classes="action-button ctd-act",
                        variant="primary" if item.session_disabled else "warning",
                    )
                elif (
                    not item.is_plumbing
                    and item.lock_reason is not None
                    and item.session_disabled
                ):
                    yield Button(
                        "Clear chat override",
                        id="console-tool-details-clear-override",
                        classes="action-button ctd-act",
                    )

                yield Button(
                    "Settings → Tools & MCP",
                    id="console-tool-details-settings",
                    classes="action-button ctd-act",
                )
                yield Button(
                    "Close",
                    id="console-tool-details-close",
                    classes="action-button ctd-act",
                )

    @on(Button.Pressed)
    async def _handle_action(self, event: Button.Pressed) -> None:
        event.stop()
        btn_id = event.button.id
        if btn_id == "console-tool-details-toggle":
            self.dismiss_safe_once(
                ToolDetailsModalResult(
                    action="toggle",
                    canonical_id=self.item.canonical_id,
                )
            )
        elif btn_id == "console-tool-details-clear-override":
            self.dismiss_safe_once(
                ToolDetailsModalResult(
                    action="clear_override",
                    canonical_id=self.item.canonical_id,
                )
            )
        elif btn_id == "console-tool-details-settings":
            self.dismiss_safe_once(
                ToolDetailsModalResult(
                    action="open_settings",
                    canonical_id=self.item.canonical_id,
                )
            )
        elif btn_id == "console-tool-details-close":
            await self.request_safe_cancel(source="button")


__all__ = [
    "ConsoleToolDetailsModal",
    "MAX_SCHEMA_JSON_BYTES",
    "ORTHOGONAL_OVERRIDE_NOTICE",
    "ToolDetailsModalResult",
    "format_bounded_schema_json",
]
