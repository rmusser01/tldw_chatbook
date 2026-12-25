"""Pick who gets a queued Console prompt: Main or one named agent (ADR-137)."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static

from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

MAIN_AGENT = (None, "Main agent")
_HINT = "A named agent sees only the prompt, not this conversation. Esc keeps the choice."
_GONE = "The chosen agent is turned off or deleted. "
_NO_AGENTS = "No agents are turned on. Add one in Settings, under Agents."


class ConsoleQueueAgentModal(
    SafeModalDismissMixin, ModalScreen["tuple[str | None, str] | None"]
):
    """Dismisses with ``(definition_id, name)``, or None when cancelled."""

    SAFE_MODAL_CONTENT = "#console-queue-agent"
    BINDINGS = [("escape", "request_safe_cancel", "Cancel")]

    BUNDLED_CSS = """
    ConsoleQueueAgentModal {
        align: center middle;
    }

    #console-queue-agent {
        width: 60;
        max-width: 96%;
        height: auto;
        max-height: 80%;
        border: tall $tldw-boundary;
        background: $panel;
        color: $text;
        padding: 1 2;
    }

    #console-queue-agent OptionList {
        height: auto;
        max-height: 12;
        margin: 1 0;
    }

    .console-queue-agent-hint {
        color: $text-muted;
    }
    """

    def __init__(
        self, agents: tuple[tuple[str, str], ...], *, current: str | None
    ) -> None:
        super().__init__()
        self._agents = agents
        self._choices = (MAIN_AGENT, *agents)
        self._current = current
        self._gone = current not in [definition_id for definition_id, _ in self._choices]

    def compose(self) -> ComposeResult:
        with Vertical(id="console-queue-agent"):
            yield Static("Who gets this prompt?", classes="console-modal-header")
            yield OptionList(*(name for _id, name in self._choices), markup=False)
            yield Static(
                (_GONE if self._gone else "") + (_HINT if self._agents else _NO_AGENTS),
                classes="console-queue-agent-hint",
                markup=False,
            )

    def on_mount(self) -> None:
        super().on_mount()
        options = self.query_one(OptionList)
        ids = [definition_id for definition_id, _name in self._choices]
        # A missing agent is not Main: Enter must not quietly pick Main instead.
        options.highlighted = None if self._gone else ids.index(self._current)
        options.focus()

    @on(OptionList.OptionSelected)
    def _chosen(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        self.dismiss(self._choices[event.option_index])


__all__ = ["ConsoleQueueAgentModal"]
