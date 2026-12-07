"""Try-it injection preview for the Roleplay Lore/world-book mode."""

from __future__ import annotations

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Static, TextArea

_POSITION_ORDER = ("at_start", "before_char", "after_char", "at_end")
_POSITION_LABELS = {
    "before_char": "Before message (inner)",
    "after_char": "After message (inner)",
    "at_start": "Message top (outer)",
    "at_end": "Message bottom (outer)",
}

LORE_TRYIT_TOGGLE_LABEL = "Try it — injection preview"
_LORE_TRYIT_COLLAPSED_LABEL = "▸ Try it — injection preview"
_LORE_TRYIT_EXPANDED_LABEL = "▾ Try it — injection preview"


class LoreTryItRunRequested(Message):
    def __init__(self, text: str, pull_history: bool = False) -> None:
        super().__init__()
        self.text = text
        self.pull_history = pull_history


class PersonasLoreTryItWidget(Vertical):
    """Sample text in, injection-by-position preview + diagnostics out.

    Owns no I/O — the screen runs the scan and calls ``render_result``.
    """

    BINDINGS = [
        Binding("ctrl+enter", "run_preview", "Run preview", show=False, priority=True),
    ]

    BUNDLED_CSS = """
    PersonasLoreTryItWidget {
        height: auto;
        max-height: 45%;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-toggle {
        width: 100%;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-body {
        height: auto;
        max-height: 1fr;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-world-info-disabled,
    PersonasLoreTryItWidget #personas-lore-tryit-unsaved,
    PersonasLoreTryItWidget #personas-lore-tryit-book-disabled {
        height: auto;
        color: $ds-status-warning-readable;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-sample {
        height: 3;
    }
    PersonasLoreTryItWidget .personas-lore-tryit-section-label {
        height: 1;
        color: $ds-text-muted;
        text-style: bold;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-status {
        height: auto;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-injections {
        height: auto;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-summary {
        height: auto;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-details {
        height: auto;
    }
    PersonasLoreTryItWidget #personas-lore-tryit-fired,
    PersonasLoreTryItWidget #personas-lore-tryit-nearmiss {
        height: auto;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._collapsed: bool = True

    def _toggle_label(self) -> str:
        return (
            _LORE_TRYIT_COLLAPSED_LABEL
            if self._collapsed
            else _LORE_TRYIT_EXPANDED_LABEL
        )

    def compose(self) -> ComposeResult:
        yield Button(
            self._toggle_label(),
            id="personas-lore-tryit-toggle",
            classes="console-action-subdued",
            tooltip="Expand or collapse the world book injection preview.",
        )
        with VerticalScroll(id="personas-lore-tryit-body"):
            global_disabled = Static(
                "World info is disabled in config ([character_chat] enable_world_info = false). Lore books will not inject in Console.",
                id="personas-lore-tryit-world-info-disabled",
                markup=False,
            )
            global_disabled.display = False
            yield global_disabled
            book_disabled = Static(
                "This lore book is currently disabled — enable it to inject in chats.",
                id="personas-lore-tryit-book-disabled",
                markup=False,
            )
            book_disabled.display = False
            yield book_disabled
            unsaved = Static(
                "Previewing last saved state — save settings to include changes",
                id="personas-lore-tryit-unsaved",
                markup=False,
            )
            unsaved.display = False
            yield unsaved
            yield TextArea(id="personas-lore-tryit-sample")
            yield Button(
                "Run preview",
                id="personas-lore-tryit-run",
                classes="console-action-secondary",
                disabled=True,
                tooltip="Select a lore book first.",
            )
            yield Static("", id="personas-lore-tryit-status", markup=False)
            yield Static("", id="personas-lore-tryit-injections")
            yield Static("", id="personas-lore-tryit-summary", markup=False)
            with Vertical(id="personas-lore-tryit-details"):
                fired_label = Static(
                    "Fired",
                    id="personas-lore-tryit-fired-label",
                    markup=False,
                    classes="personas-lore-tryit-section-label",
                )
                fired_label.display = False
                yield fired_label
                yield Static("", id="personas-lore-tryit-fired")
                nearmiss_label = Static(
                    "Near-misses (not applied)",
                    id="personas-lore-tryit-nearmiss-label",
                    markup=False,
                    classes="personas-lore-tryit-section-label",
                )
                nearmiss_label.display = False
                yield nearmiss_label
                yield Static("", id="personas-lore-tryit-nearmiss")

    def on_mount(self) -> None:
        body = self.query_one("#personas-lore-tryit-body", VerticalScroll)
        body.add_class("h-auto")
        body.styles.max_height = "1fr"
        body.display = not self._collapsed
        self.refresh_world_info_config_banner()

    def expand(self) -> None:
        """Show the collapsible preview body."""
        self._collapsed = False
        self.query_one("#personas-lore-tryit-body").display = True
        self.query_one(
            "#personas-lore-tryit-toggle", Button
        ).label = self._toggle_label()

    def collapse(self) -> None:
        """Hide the collapsible preview body, handing focus back to the toggle if needed."""
        self._collapsed = True
        body = self.query_one("#personas-lore-tryit-body")
        focused = self.app.focused if self.is_attached else None
        had_focus = focused is not None and (
            focused is body or body in focused.ancestors
        )
        body.display = False
        toggle = self.query_one("#personas-lore-tryit-toggle", Button)
        toggle.label = self._toggle_label()
        if had_focus:
            toggle.focus()

    def refresh_world_info_config_banner(self) -> None:
        """Show a warning banner when world info is globally disabled in config."""
        try:
            from tldw_chatbook.config import get_cli_setting

            enabled = bool(get_cli_setting("character_chat", "enable_world_info", True))
        except Exception:
            enabled = True
        self.query_one("#personas-lore-tryit-world-info-disabled", Static).display = (
            not enabled
        )

    def set_ready(self, ready: bool, hint: str = "") -> None:
        run_btn = self.query_one("#personas-lore-tryit-run", Button)
        run_btn.disabled = not ready
        run_btn.tooltip = (
            "Run the world book scan against the sample text (Ctrl+Enter)."
            if ready
            else "Select a lore book first."
        )
        if hint:
            self.query_one("#personas-lore-tryit-status", Static).update(hint)
        self.refresh_world_info_config_banner()

    def set_unsaved_warning(self, dirty: bool) -> None:
        """Show a notice when previewing last-saved settings over an unsaved draft."""
        self.query_one("#personas-lore-tryit-unsaved", Static).display = bool(dirty)

    def set_book_disabled_warning(self, disabled: bool) -> None:
        """Show a notice when the selected lore book is currently disabled."""
        self.query_one("#personas-lore-tryit-book-disabled", Static).display = bool(
            disabled
        )

    def sample_text(self) -> str:
        return self.query_one("#personas-lore-tryit-sample", TextArea).text

    def pull_history(self) -> bool:
        return False

    def render_result(self, injections: dict, diagnostics: dict | None = None) -> None:
        """Renders the injection-by-position preview and, when available, the
        diagnostics story.

        Args:
            injections: Mapping of position -> list of injected content
                strings, as produced by ``world_info_processor``.
            diagnostics: The scan service's diagnostics dict, or None to
                degrade to an "unavailable" note in the diagnostics story.
        """
        injections = injections if isinstance(injections, dict) else {}
        preview = Text()
        any_content = False
        for position in _POSITION_ORDER:
            lines = injections.get(position) or []
            if not lines:
                continue
            any_content = True
            preview.append(f"{_POSITION_LABELS[position]}:\n", style="bold")
            for line in lines:
                preview.append(f"  {line}\n")
        status = self.query_one("#personas-lore-tryit-status", Static)
        if any_content:
            status.update("Injected content shown below, grouped by position.")
        else:
            status.update("No entries fired — nothing was injected.")
        self.query_one("#personas-lore-tryit-injections", Static).update(preview)
        self._render_diagnostics(diagnostics)

    def _render_diagnostics(self, diagnostics: dict | None) -> None:
        summary = self.query_one("#personas-lore-tryit-summary", Static)
        fired_label = self.query_one("#personas-lore-tryit-fired-label", Static)
        fired_area = self.query_one("#personas-lore-tryit-fired", Static)
        nearmiss_label = self.query_one("#personas-lore-tryit-nearmiss-label", Static)
        nearmiss_area = self.query_one("#personas-lore-tryit-nearmiss", Static)
        if not isinstance(diagnostics, dict):
            summary.update(Text("diagnostics unavailable", style="dim"))
            fired_label.display = False
            fired_area.update("")
            nearmiss_label.display = False
            nearmiss_area.update("")
            return
        # Each section guards independently: render what parses, skip what doesn't.
        try:
            line = (
                f"{int(diagnostics.get('fired') or 0)} fired · "
                f"{int(diagnostics.get('skipped') or 0)} near-miss · "
                f"{int(diagnostics.get('tokens_used') or 0)}"
                f"/{int(diagnostics.get('token_budget') or 0)} tokens"
            )
            text = Text(line)
            if diagnostics.get("budget_exceeded"):
                text.append(" · over budget", style="bold")
            summary.update(text)
        except Exception:
            summary.update(Text("diagnostics unavailable", style="dim"))
        records = diagnostics.get("entries")
        records = records if isinstance(records, list) else []
        try:
            fired = sorted(
                (r for r in records if r.get("status") == "fired"),
                key=lambda r: (
                    r.get("injection_order") is None,
                    r.get("injection_order") or 0,
                ),
            )
            fired_text = Text()
            for record in fired:
                keys_str = ", ".join(str(k) for k in (record.get("keys") or []))
                fired_text.append(
                    f"{keys_str} → {record.get('content_preview')}"
                    f" · pri {int(record.get('priority', 0) or 0)}"
                    f" · {int(record.get('token_cost') or 0)} tok\n"
                )
            fired_label.display = bool(fired)
            fired_area.update(fired_text)
        except Exception:
            fired_label.display = False
            fired_area.update("")
        try:
            misses = [r for r in records if r.get("status") != "fired"]
            miss_text = Text()
            for record in misses:
                keys_str = ", ".join(str(k) for k in (record.get("keys") or []))
                miss_text.append(
                    f"{keys_str} — {record.get('activation_reason')}\n", style="dim"
                )
            nearmiss_label.display = bool(misses)
            nearmiss_area.update(miss_text)
        except Exception:
            nearmiss_label.display = False
            nearmiss_area.update("")

    def show_error(self, message: str) -> None:
        self.query_one("#personas-lore-tryit-status", Static).update(message)

    def _post_run(self) -> None:
        text = self.sample_text()
        if not text.strip():
            self.show_error("Type some sample text first.")
            return
        self.post_message(LoreTryItRunRequested(text, self.pull_history()))

    def action_run_preview(self) -> None:
        if not self.query_one("#personas-lore-tryit-run", Button).disabled:
            self._post_run()

    @on(Button.Pressed, "#personas-lore-tryit-toggle")
    def _toggle_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self.query_one("#personas-lore-tryit-body").display:
            self.collapse()
        else:
            self.expand()

    @on(Button.Pressed, "#personas-lore-tryit-run")
    def _run_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_run()


__all__ = [
    "LoreTryItRunRequested",
    "PersonasLoreTryItWidget",
]
