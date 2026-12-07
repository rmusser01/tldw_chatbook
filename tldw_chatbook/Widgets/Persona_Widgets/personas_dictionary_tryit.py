"""Try-it substitution preview for the Roleplay Dictionaries mode."""

from __future__ import annotations

import difflib
import re

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Button, Static, TextArea

_TOKEN_RE = re.compile(r"(\s+)")

_SKIP_REASON_COPY = {
    "skipped:group_scoring": "skipped: lost group scoring",
    "skipped:probability": "skipped: probability roll — re-running may differ",
    "skipped:timed_effects": "skipped: cooldown or delay",
    "skipped:token_budget": "skipped: token budget",
    "skipped:disabled": "skipped: disabled",
    "error:replacement": "replacement failed — see logs",
    "no_replacement": "no replacement — text changed by an earlier entry",
}


def word_diff(original: str, processed: str) -> tuple[Text, Text]:
    """Word-level diff: removals styled 'strike dim' in the original, additions
    'bold underline' in the processed text. Theme-safe (no colors).

    Args:
        original: The sample text before dictionary substitution.
        processed: The sample text after dictionary substitution.

    Returns:
        A ``(original, processed)`` pair of Rich ``Text`` objects with the
        changed spans styled for display; unchanged spans carry no style.
    """
    left = Text()
    right = Text()
    a = _TOKEN_RE.split(original)
    b = _TOKEN_RE.split(processed)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        a_chunk = "".join(a[a0:a1])
        b_chunk = "".join(b[b0:b1])
        if op == "equal":
            left.append(a_chunk)
            right.append(b_chunk)
        elif op == "delete":
            left.append(a_chunk, style="strike dim")
        elif op == "insert":
            right.append(b_chunk, style="bold underline")
        else:  # replace
            left.append(a_chunk, style="strike dim")
            right.append(b_chunk, style="bold underline")
    return left, right


DICT_TRYIT_TOGGLE_LABEL = "Try it — substitution preview"
_DICT_TRYIT_COLLAPSED_LABEL = "▸ Try it — substitution preview"
_DICT_TRYIT_EXPANDED_LABEL = "▾ Try it — substitution preview"


class DictionaryTryItRunRequested(Message):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text


class PersonasDictionaryTryItWidget(Vertical):
    """Sample text in, highlighted before/after diff out. Owns no I/O."""

    BINDINGS = [
        Binding("ctrl+enter", "run_preview", "Run preview", show=False, priority=True),
    ]

    BUNDLED_CSS = """
    PersonasDictionaryTryItWidget {
        height: auto;
        max-height: 45%;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-toggle {
        width: 100%;
        min-width: 0;
        height: 1;
        min-height: 1;
        padding: 0 1;
        border: none;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-body {
        height: auto;
        max-height: 1fr;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-unsaved {
        height: auto;
        color: $ds-status-warning-readable;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-sample {
        height: 3;
    }
    PersonasDictionaryTryItWidget .personas-dict-tryit-section-label {
        height: 1;
        color: $ds-text-muted;
        text-style: bold;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-original,
    PersonasDictionaryTryItWidget #personas-dict-tryit-processed {
        height: auto;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-status {
        height: auto;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-summary {
        height: auto;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-details {
        height: auto;
    }
    PersonasDictionaryTryItWidget #personas-dict-tryit-fired,
    PersonasDictionaryTryItWidget #personas-dict-tryit-nearmiss {
        height: auto;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._collapsed: bool = True

    def _toggle_label(self) -> str:
        return (
            _DICT_TRYIT_COLLAPSED_LABEL
            if self._collapsed
            else _DICT_TRYIT_EXPANDED_LABEL
        )

    def compose(self) -> ComposeResult:
        yield Button(
            self._toggle_label(),
            id="personas-dict-tryit-toggle",
            classes="console-action-subdued",
            tooltip="Expand or collapse the dictionary substitution preview.",
        )
        with VerticalScroll(id="personas-dict-tryit-body"):
            unsaved = Static(
                "Previewing last saved state — save settings to include changes",
                id="personas-dict-tryit-unsaved",
                markup=False,
            )
            unsaved.display = False
            yield unsaved
            yield TextArea(id="personas-dict-tryit-sample")
            yield Button(
                "Run preview",
                id="personas-dict-tryit-run",
                classes="console-action-secondary",
                disabled=True,
                tooltip="Select a dictionary first.",
            )
            yield Static("", id="personas-dict-tryit-status", markup=False)
            before_label = Static(
                "Before:",
                id="personas-dict-tryit-original-label",
                markup=False,
                classes="personas-dict-tryit-section-label",
            )
            before_label.display = False
            yield before_label
            yield Static("", id="personas-dict-tryit-original")
            after_label = Static(
                "After:",
                id="personas-dict-tryit-processed-label",
                markup=False,
                classes="personas-dict-tryit-section-label",
            )
            after_label.display = False
            yield after_label
            yield Static("", id="personas-dict-tryit-processed")
            yield Static("", id="personas-dict-tryit-summary", markup=False)
            with Vertical(id="personas-dict-tryit-details"):
                fired_label = Static(
                    "Fired",
                    id="personas-dict-tryit-fired-label",
                    markup=False,
                    classes="personas-dict-tryit-section-label",
                )
                fired_label.display = False
                yield fired_label
                yield Static("", id="personas-dict-tryit-fired")
                nearmiss_label = Static(
                    "Near-misses (not applied)",
                    id="personas-dict-tryit-nearmiss-label",
                    markup=False,
                    classes="personas-dict-tryit-section-label",
                )
                nearmiss_label.display = False
                yield nearmiss_label
                yield Static("", id="personas-dict-tryit-nearmiss")

    def on_mount(self) -> None:
        body = self.query_one("#personas-dict-tryit-body", VerticalScroll)
        body.add_class("h-auto")
        body.styles.max_height = "1fr"
        body.display = not self._collapsed

    def expand(self) -> None:
        """Show the collapsible preview body."""
        self._collapsed = False
        self.query_one("#personas-dict-tryit-body").display = True
        self.query_one(
            "#personas-dict-tryit-toggle", Button
        ).label = self._toggle_label()

    def collapse(self) -> None:
        """Hide the collapsible preview body, handing focus back to the toggle if needed."""
        self._collapsed = True
        body = self.query_one("#personas-dict-tryit-body")
        focused = self.app.focused if self.is_attached else None
        had_focus = focused is not None and (
            focused is body or body in focused.ancestors
        )
        body.display = False
        toggle = self.query_one("#personas-dict-tryit-toggle", Button)
        toggle.label = self._toggle_label()
        if had_focus:
            toggle.focus()

    def set_ready(self, ready: bool, hint: str = "") -> None:
        run_btn = self.query_one("#personas-dict-tryit-run", Button)
        run_btn.disabled = not ready
        run_btn.tooltip = (
            "Run the selected dictionary against the sample text (Ctrl+Enter)."
            if ready
            else "Select a dictionary first."
        )
        if hint:
            self.query_one("#personas-dict-tryit-status", Static).update(hint)

    def set_unsaved_warning(self, dirty: bool) -> None:
        """Show a notice when previewing last-saved settings over an unsaved draft."""
        self.query_one("#personas-dict-tryit-unsaved", Static).display = bool(dirty)

    def sample_text(self) -> str:
        return self.query_one("#personas-dict-tryit-sample", TextArea).text

    def render_result(
        self, original: str, processed: str, diagnostics: dict | None = None
    ) -> None:
        """Renders the word-diff and, when available, the diagnostics story.

        Args:
            original: The sample text before substitution.
            processed: The sample text after substitution.
            diagnostics: The service's diagnostics dict, or None to degrade
                to the diff-only view with an "unavailable" note.
        """
        left, right = word_diff(original, processed)
        status = self.query_one("#personas-dict-tryit-status", Static)
        if original == processed:
            status.update("No differences — no entry changed the sample.")
        else:
            status.update("Changed spans highlighted below.")
        self.query_one("#personas-dict-tryit-original-label", Static).display = True
        self.query_one("#personas-dict-tryit-processed-label", Static).display = True
        self.query_one("#personas-dict-tryit-original", Static).update(left)
        self.query_one("#personas-dict-tryit-processed", Static).update(right)
        self._render_diagnostics(diagnostics)

    def _render_diagnostics(self, diagnostics: dict | None) -> None:
        summary = self.query_one("#personas-dict-tryit-summary", Static)
        fired_label = self.query_one("#personas-dict-tryit-fired-label", Static)
        fired_area = self.query_one("#personas-dict-tryit-fired", Static)
        nearmiss_label = self.query_one("#personas-dict-tryit-nearmiss-label", Static)
        nearmiss_area = self.query_one("#personas-dict-tryit-nearmiss", Static)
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
                f"{int(diagnostics.get('skipped') or 0)} skipped · "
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
                    r.get("applied_order") is None,
                    r.get("applied_order") or 0,
                ),
            )
            fired_text = Text()
            for record in fired:
                fired_text.append(
                    f"{record.get('pattern')} → {record.get('content_preview')}"
                    f" · ×{int(record.get('replacements') or 0)}"
                    f" · {int(record.get('token_cost') or 0)} tok\n"
                )
            fired_label.display = bool(fired)
            fired_area.update(fired_text)
        except Exception:
            fired_label.display = False
            fired_area.update("")
        try:
            misses = sorted(
                (r for r in records if r.get("status") != "fired"),
                key=lambda r: int(r.get("input_index") or 0),
            )
            miss_text = Text()
            for record in misses:
                reason = _SKIP_REASON_COPY.get(
                    str(record.get("status")), str(record.get("status"))
                )
                miss_text.append(f"{record.get('pattern')} — {reason}\n", style="dim")
            nearmiss_label.display = bool(misses)
            nearmiss_area.update(miss_text)
        except Exception:
            nearmiss_label.display = False
            nearmiss_area.update("")

    def show_error(self, message: str) -> None:
        self.query_one("#personas-dict-tryit-status", Static).update(message)

    def _post_run(self) -> None:
        text = self.sample_text()
        if not text.strip():
            self.show_error("Type some sample text first.")
            return
        self.post_message(DictionaryTryItRunRequested(text))

    def action_run_preview(self) -> None:
        if not self.query_one("#personas-dict-tryit-run", Button).disabled:
            self._post_run()

    @on(Button.Pressed, "#personas-dict-tryit-toggle")
    def _toggle_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self.query_one("#personas-dict-tryit-body").display:
            self.collapse()
        else:
            self.expand()

    @on(Button.Pressed, "#personas-dict-tryit-run")
    def _run_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        self._post_run()


__all__ = [
    "DictionaryTryItRunRequested",
    "PersonasDictionaryTryItWidget",
    "word_diff",
]
