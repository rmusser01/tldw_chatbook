"""Console-native settings summary widget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import Button, Static

from tldw_chatbook.Chat.console_session_settings import (
    ConsoleSettingsReadiness,
    ConsoleSettingsSummaryState,
    readiness_words,
)
from tldw_chatbook.Widgets.Console.console_bounded_section import (
    ConsoleBoundedSection,
)
from tldw_chatbook.Widgets.Console.console_inspector_section import (
    hidden_by_console_rail,
    set_display_under_console_rail,
)
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

CONSOLE_SETTINGS_BUTTON_HORIZONTAL_PADDING = 2
CONSOLE_SETTINGS_BUTTON_MIN_WIDTH = 9
CONSOLE_SETTINGS_BUTTON_MAX_WIDTH = 14
CONSOLE_SETTINGS_ROW_HEIGHT = 1


@dataclass(frozen=True, slots=True)
class ConsoleReadinessPresentation:
    """Safe fixed copy projected only from typed Console readiness fields."""

    primary_label: str
    detail: str
    action_label: str
    action_target: str
    action_tooltip: str
    provider_row: str
    credential_row: str
    endpoint_row: str
    model_row: str
    generation_row: str


_BLOCKER_COPY = {
    "provider_missing": "choose a provider",
    "provider_unsupported": "provider is not supported",
    "provider_configuration_invalid": "review provider settings",
    "endpoint_invalid": "invalid base URL",
    "endpoint_not_saved": "save the endpoint in Chat settings",
    "credential_missing": "missing API key",
    "credential_rejected": "credential was rejected",
    "model_missing": "choose a model",
    "endpoint_unreachable": "endpoint unreachable",
    "active_run": "current run is active",
    "readiness_unknown": "review provider settings",
    # TASK-34100.2 AC#2: model-level blockers.
    "capacity_exhausted": "replies fill this model's whole context window",
    "key_rejected_on_send": "the API key was rejected on the last message",
    "model_unavailable": "the provider could not find this model",
    # TASK-34100.5 AC#5: the last first reply never started.
    "no_reply_on_send": "the model sent no reply to the last message",
}
_RECOVERY_COPY = {
    "select_provider": (
        "Choose provider",
        "console",
        "Choose a provider for this Console session",
    ),
    "select_supported_provider": (
        "Choose provider",
        "console",
        "Choose a supported provider for this Console session",
    ),
    "review_provider_settings": (
        "Review settings",
        "console",
        "Review this Console session's settings",
    ),
    "configure_endpoint": (
        "Configure endpoint",
        "console",
        "Configure the provider endpoint before sending",
    ),
    "save_endpoint": (
        "Configure endpoint",
        "console",
        "Save the provider endpoint in Chat settings",
    ),
    "configure_credential": (
        "Configure API key",
        "settings",
        "Configure the provider API and API key in Settings",
    ),
    "select_model": (
        "Choose model",
        "console",
        "Choose a model for this Console session",
    ),
    "retry_connection": (
        "Retry connection",
        "retry",
        "Test the provider connection again",
    ),
    "wait_for_active_run": (
        "Run active",
        "hidden",
        "Wait for the current run to finish",
    ),
    # TASK-34100.2 AC#2: Conversation settings hold the model and the
    # response maximum, the two inputs that size the reply reservation.
    "adjust_model_limits": (
        "Fix model limits",
        "console",
        "Lower the response maximum or choose another model",
    ),
    # TASK-34100.5 code review item 3: 'no reply' (a slow first reply, often a
    # cold local load) needs no fix: the button reads as when Ready, and the
    # "none" target opens Chat settings on tuning, not the model. It is no
    # setup gap either (re-review), so the empty chat offers no fix button.
    # The detail lists the options (send again, wait longer, another model).
    "send_again": ("Configure", "none", "Configure Console settings"),
}
_ENDPOINT_COPY = {
    "not_tested": "Not tested",
    "testing": "Testing…",
    "reachable": "Reachable",
    "model_listing_unavailable": "Reachable — model listing unavailable",
    "changed_since_test": "Changed since test",
}
_ENDPOINT_FAILURE_COPY = {
    "timeout": "timed out",
    "connection_refused": "connection refused",
    "unauthorized": "authentication required",
    "forbidden": "access forbidden",
    "http_status": "provider returned an error",
    "invalid_payload": "invalid response",
    "connection_error": "connection error",
}
_GENERATION_COPY = {
    "not_tested": "Not tested",
    "testing": "Testing…",
    "succeeded": "Succeeded",
    "changed_since_test": "Changed since test",
}
_GENERATION_FAILURE_COPY = {
    "authentication": "authentication failed",
    "rate_limit": "rate limited",
    "bad_request": "request rejected",
    "timeout": "timed out",
    "connection_error": "connection error",
    "provider_error": "provider error",
}


def build_console_readiness_presentation(
    readiness: ConsoleSettingsReadiness,
) -> ConsoleReadinessPresentation:
    """Map validated readiness codes to safe UI-owned copy.

    Args:
        readiness: Validated readiness facets for the current Console draft.

    Returns:
        Fixed-copy presentation values safe to render in the settings summary.
    """
    provider = readiness.provider_display_name or "Provider"
    subscription_copy = {
        "pending": "Checking Claude subscription credential",
        "expired": "Claude subscription credential expired — log in with Claude Code",
        "missing": "Claude subscription credential missing — log in with Claude Code",
    }.get(readiness.subscription_status)
    # TASK-33005.3 (spec §5): the one readiness word, as on every surface.
    primary = readiness_words(readiness)
    if readiness.operability == "ready_to_send":
        detail = "A send attempt is permitted with these settings."
        action = ("Configure", "hidden", "Configure Console settings")
    else:
        blocker_copy = _BLOCKER_COPY.get(readiness.blocker, "review provider settings")
        if readiness.blocker == "credential_missing":
            blocker_copy = subscription_copy or f"API key missing for {provider}"
        elif readiness.blocker == "credential_rejected":
            blocker_copy = f"{provider} {blocker_copy}"
        # TASK-33620.4: an active run (the settings modal's mutation gate) is
        # a run-state fact, never "Provider setup needed".
        detail = (
            "Settings changes wait for the current run to finish."
            if readiness.blocker == "active_run"
            else f"Model not ready: {blocker_copy}"
            if readiness.blocker
            in {"capacity_exhausted", "model_unavailable", "no_reply_on_send"}
            else f"Provider setup needed: {blocker_copy}"
        )
        action = _RECOVERY_COPY.get(
            readiness.recovery_action,
            ("Review settings", "console", "Review this Console session's settings"),
        )
        if readiness.recovery_action == "configure_credential":
            if readiness.subscription_status == "pending":
                action = (
                    "Checking credential",
                    "hidden",
                    "Credential check in progress",
                )
            elif subscription_copy:
                action = (
                    "Review credentials",
                    "settings",
                    "Review Claude subscription authentication in Settings",
                )
            else:
                action = (
                    "Configure API key",
                    "settings",
                    f"Configure {provider} API and API key in Settings",
                )
        elif readiness.recovery_action == "save_endpoint":
            action = (
                "Configure endpoint",
                "console",
                f"Save the {provider} endpoint in Chat settings",
            )

    credential_value = {
        "missing": "Missing",
        "not_required": "Not required",
        "authenticated": "Authenticated",
        # The listing accepted the key; generation is its own row.
        "listing_accepted": "Accepted by model listing",
        "present_unverified": "Present — not verified",
    }[readiness.credential]
    if readiness.subscription_status == "pending":
        credential_value = "Checking…"
    elif readiness.subscription_status == "ready":
        credential_value = "Claude subscription — not verified"
    if readiness.credential == "present_unverified":
        source = {
            "stored": "local config",
            "environment": "environment variable",
            "draft": "unsaved draft",
        }.get(readiness.credential_source)
        if source and readiness.subscription_status is None:
            credential_value += f" ({source})"

    if readiness.endpoint == "unreachable":
        category = _ENDPOINT_FAILURE_COPY.get(
            readiness.endpoint_category, "connection failed"
        )
        endpoint_value = f"Unreachable — {category}"
    else:
        endpoint_value = _ENDPOINT_COPY[readiness.endpoint]

    if readiness.endpoint == "changed_since_test":
        model_value = "Changed since test"
    elif readiness.endpoint == "model_listing_unavailable":
        model_value = "Listing unavailable"
    else:
        model_value = {
            "missing": "Missing",
            "confirmed": "Confirmed",
            "unconfirmed": "Selected — not verified at this endpoint",
        }[readiness.model]

    if readiness.generation == "failed":
        category = _GENERATION_FAILURE_COPY.get(
            readiness.generation_category, "provider error"
        )
        generation_value = f"Failed — {category}"
    else:
        generation_value = _GENERATION_COPY[readiness.generation]

    return ConsoleReadinessPresentation(
        primary_label=primary,
        detail=detail,
        action_label=action[0],
        action_target=action[1],
        action_tooltip=action[2],
        provider_row=f"Provider: {provider}",
        credential_row=f"Credential · {credential_value}",
        endpoint_row=f"Endpoint · {endpoint_value}",
        model_row=f"Model · {model_value}",
        generation_row=f"Generation · {generation_value}",
    )


class ConsoleSettingsSummary(RecomposeCaptureGuard, Vertical):
    """Render compact Console session settings rows."""

    _BODY_ROWS = (
        ("console-settings-provider-row", "provider_row"),
        ("console-settings-model-row", "model_row"),
        ("console-settings-context-row", "context_row"),
        ("console-settings-endpoint-row", "endpoint_row"),
        ("console-settings-credential-row", "credential_row"),
        ("console-settings-transport-row", "transport_row"),
        ("console-settings-sampling-row", "sampling_row"),
        ("console-settings-identity-row", "identity_row"),
    )

    def __init__(
        self,
        state: ConsoleSettingsSummaryState,
        *,
        on_reconcile: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.state = state
        self._on_reconcile = on_reconcile
        #: Rows a collapsed rail is holding for its opening (TASK-46537).
        self._rail_rows_deferred = False
        self.add_class("console-settings-summary")
        self.remove_class(*(name for name in self.classes if name.startswith("h-")))
        self.set_styles(height=None)
        self.add_class("h-auto")
        self.styles.min_height = 0

    def sync_state(self, state: ConsoleSettingsSummaryState) -> None:
        """Refresh the summary from a new state snapshot.

        No-ops when ``state`` equals the currently-applied snapshot
        (task-280: the Console 0.2s tick calls this unconditionally).

        TASK-36012: a send's start and end change one or two facts, and every
        row used to be re-written (each ``Static.update`` a whole-screen
        layout) and the action button re-sized, whose ``height=None`` reset
        lays out even when nothing changes. Unchanged rows keep their copy; a
        changed row repaints without a layout, because ``.console-settings-row``
        fixes its box (one row, fill width, nowrap with an ellipsis); and the
        button is re-sized only when its label, the one input its size reads,
        changes. A row shown or hidden still lays out through ``display``.

        TASK-46537: inside a collapsed Console rail, ``state`` updates at
        once and a row's text is kept current for readers; which rows show,
        the action button and the section's reconcile wait for the rail's
        opening (``rebuild_if_deferred``). The Inspector rail is collapsed by
        default and the context estimate changes about 0.8 times a second
        while a reply streams. Each change used to show the rows again inside
        the hidden rail (``row.display``, against the rail's collapse
        cascade) and repaint one, and Textual rebuilds its whole widget map
        when a widget it is not showing asks for a repaint.

        Args:
            state: Latest settings-summary display state.

        Returns:
            None.
        """
        if state == self.state:
            return
        self.state = state
        if self.is_mounted and hidden_by_console_rail(self):
            self._rail_rows_deferred = True
            self._write_hidden_row_text()
            return
        self._rail_rows_deferred = False
        self._apply_state()

    def _write_hidden_row_text(self) -> None:
        """Keep hidden rows' text current, at no cost to the screen.

        The rail's collapse cascade has turned each row's own ``display``
        off, and Textual posts no repaint for such a widget, so the write
        reaches neither a layout nor the compositor. A row that is missing,
        or that something has shown again, waits for the rail's opening.
        """
        for widget_id, value in self._body_row_values():
            row = next(iter(self.query(f"#{widget_id}").results(Static)), None)
            if row is None or row.display:
                continue
            if type(row.content) is not str or row.content != value:
                row.update(value, layout=False)

    def rebuild_if_deferred(self) -> bool:
        """Apply the state a collapsed rail held back (TASK-46537).

        The rail's opening cascade calls this once it has shown the summary
        again and before the opening's layout, so the first paint of the
        opened rail has the current rows.

        Returns:
            True when a rebuild was queued on this widget's message pump
            (the row set changed while hidden), so the caller holds paints
            until it has run. False when the rows were written in place or
            nothing was held.
        """
        if not self._rail_rows_deferred:
            return False
        self._rail_rows_deferred = False
        if not self.is_mounted:
            return False
        return self._apply_state()

    def _apply_state(self) -> bool:
        """Write ``state`` to the mounted rows and the action button.

        Returns:
            True when the row set no longer matches and a recompose was
            queued instead.
        """
        try:
            for widget_id, value in self._body_row_values():
                row = self.query_one(f"#{widget_id}", Static)
                if type(row.content) is not str or row.content != value:
                    row.update(value, layout=False)
                # During the rail's opening the cascade has not reached the
                # rows yet and would restore the display recorded at the
                # collapse; the preference goes to that record instead.
                set_display_under_console_rail(row, bool(value))
            button = self.query_one("#console-settings-open", Button)
        except NoMatches:
            self.refresh(recompose=True)
            self.call_after_refresh(self._request_section_reconcile)
            return True

        label = self._action_label()
        label_changed = button.label.plain != label
        if label_changed:
            button.label = label
        if label_changed or button.styles.inline.has_rule("height") or any(
            name.startswith("h-") and name != "h-1" for name in button.classes
        ):
            self._apply_button_sizing(button)
        button.tooltip = self._action_tooltip()
        self.call_after_refresh(self._request_section_reconcile)
        return False

    def _apply_button_sizing(self, button: Button) -> None:
        button_width = min(
            max(
                len(self._action_label()) + CONSOLE_SETTINGS_BUTTON_HORIZONTAL_PADDING,
                CONSOLE_SETTINGS_BUTTON_MIN_WIDTH,
            ),
            CONSOLE_SETTINGS_BUTTON_MAX_WIDTH,
        )
        button.set_classes(
            {name for name in button.classes if not name.startswith(("w-", "h-"))}
            | {"h-1", "m-0"}
        )
        # ds-runtime: Action-label text length determines the bounded button width.
        button.set_styles(width=button_width)
        button.styles.min_width = button_width
        button.styles.max_width = button_width
        if button.styles.inline.has_rule("height"):
            button.set_styles(height=None)
        button.styles.min_height = CONSOLE_SETTINGS_ROW_HEIGHT
        button.styles.max_height = CONSOLE_SETTINGS_ROW_HEIGHT

    @staticmethod
    def _row_text(value: str | None) -> str:
        """Return a Textual-safe settings row label."""
        return value or ""

    @staticmethod
    def _context_row_text(value: str | None) -> str:
        """Name an absent context estimate without implying a failed estimate."""
        text = str(value or "").strip()
        if text.casefold() in {
            "context: unavailable",
            "context: unknown",
            "unavailable",
            "unknown",
            "",
        }:
            return "Context: Not estimated"
        return text

    @staticmethod
    def _endpoint_row_text(value: str | None) -> str:
        """Capitalize the explicit provider-inheritance label consistently."""
        text = str(value or "").strip()
        if text.casefold() == "endpoint: provider default":
            return "Endpoint: Provider default"
        return text

    def _presentation(self) -> ConsoleReadinessPresentation | None:
        readiness = self.state.readiness
        if readiness is None:
            return None
        return build_console_readiness_presentation(readiness)

    def _body_row_values(self) -> tuple[tuple[str, str], ...]:
        """Return ordered body rows for the current bounded presentation."""

        presentation = self._presentation()
        values: list[tuple[str, str]] = []
        if presentation is not None:
            values.append(
                ("console-settings-readiness-row", presentation.primary_label)
            )
        values.extend(
            (
                (
                    "console-settings-provider-row",
                    presentation.provider_row
                    if presentation is not None
                    else self._row_text(self.state.provider_row),
                ),
                ("console-settings-model-row", self._row_text(self.state.model_row)),
                (
                    "console-settings-context-row",
                    self._context_row_text(self.state.context_row),
                ),
                (
                    "console-settings-endpoint-row",
                    presentation.endpoint_row
                    if presentation is not None
                    else self._endpoint_row_text(self.state.endpoint_row),
                ),
                (
                    "console-settings-credential-row",
                    presentation.credential_row
                    if presentation is not None
                    else self._row_text(self.state.credential_row),
                ),
            )
        )
        if presentation is not None:
            values.extend(
                (
                    ("console-settings-model-evidence-row", presentation.model_row),
                    ("console-settings-generation-row", presentation.generation_row),
                )
            )
        values.extend(
            (
                (
                    "console-settings-transport-row",
                    self._row_text(self.state.transport_row),
                ),
                (
                    "console-settings-sampling-row",
                    self._row_text(self.state.sampling_row),
                ),
                (
                    "console-settings-identity-row",
                    self._row_text(self.state.identity_row),
                ),
            )
        )
        return tuple(values)

    def _action_label(self) -> str:
        presentation = self._presentation()
        return presentation.action_label if presentation else self.state.action_label

    def _action_tooltip(self) -> str:
        presentation = self._presentation()
        return (
            presentation.action_tooltip if presentation else self.state.action_tooltip
        )

    def compose(self) -> ComposeResult:
        header = Horizontal(
            id="console-settings-header", classes="console-settings-header"
        )
        header.remove_class(*(name for name in header.classes if name.startswith("h-")))
        header.set_styles(height=None)
        header.add_class("h-1")
        header.styles.min_height = CONSOLE_SETTINGS_ROW_HEIGHT
        header.styles.max_height = CONSOLE_SETTINGS_ROW_HEIGHT
        with header:
            title = Static(
                "Chat settings",
                id="console-settings-title",
                classes="destination-section console-settings-title",
            )
            title.remove_class(*(name for name in title.classes if name.startswith("w-")))
            title.set_styles(width=None)
            title.add_class("w-fill")
            title.styles.min_width = 0
            title.remove_class(*(name for name in title.classes if name.startswith("h-")))
            title.set_styles(height=None)
            title.add_class("h-1")
            title.styles.min_height = CONSOLE_SETTINGS_ROW_HEIGHT
            title.styles.max_height = CONSOLE_SETTINGS_ROW_HEIGHT
            yield title

            button = Button(
                self._action_label(),
                id="console-settings-open",
                # `console-rail-focus-carrier` keys the focus-edge rule
                # (TASK-31663); see `console_inspector_section.py`'s toggle.
                classes="console-rail-focus-carrier",
                tooltip=self._action_tooltip(),
                compact=True,
            )
            self._apply_button_sizing(button)
            yield button
        rows = []
        for widget_id, value in self._body_row_values():
            row = Static(
                value,
                id=widget_id,
                classes="console-settings-row",
                markup=False,
            )
            row.display = bool(value)
            rows.append(row)
        yield ConsoleBoundedSection(*rows, section_id="session-settings")

    def _request_section_reconcile(self) -> None:
        """Settle local demand before invalidating the Inspector owner."""

        sections = list(self.query(ConsoleBoundedSection))
        if sections:
            sections[0].request_reconcile()
        if self._on_reconcile is not None:
            self._on_reconcile()
