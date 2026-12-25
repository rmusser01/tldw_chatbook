"""Setup shortcuts above the Models workbench (ADR-403).

Kept out of ``llm_screen.py``, which is under a size ratchet. The explicit
metaclass is required: Textual only registers ``@on`` handlers on classes it
creates itself, so a plain mixin's handlers would silently never fire
(task-251).
"""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.message_pump import _MessagePumpMeta
from textual.widgets import Button

from ...Constants import TAB_CHAT, TAB_SETTINGS
from ..Navigation.main_navigation import NavigateToScreen

#: (section title, ((view key, label), ...)) in rail order. The view keys are
#: exactly LLMManagementWindow.view_mapping's keys.
MODELS_RAIL_SECTIONS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Local servers",
        (
            ("llama-cpp", "Llama.cpp"),
            ("llamafile", "Llamafile"),
            ("ollama", "Ollama"),
            ("vllm", "vLLM"),
            ("onnx", "ONNX"),
            ("transformers", "Transformers"),
            ("mlx-lm", "MLX-LM"),
        ),
    ),
    (
        "Models",
        (
            ("curated", "Speech models"),
            ("installed", "Installed"),
            ("external", "Parakeet folders"),
            ("remote", "GGUF downloads"),
        ),
    ),
)


class ModelActionsMixin(metaclass=_MessagePumpMeta):
    """Open connection and install tasks without starting either."""

    #: A task requested before the deferred management window mounted.
    _pending_lab_action: str | None = None

    def compose_lab_actions(self) -> ComposeResult:
        """Expose setup paths without requiring a server or a launch profile."""
        with Horizontal(id="lab-model-actions"):
            yield Button("API key → Settings", id="lab-api-key", compact=True)
            yield Button("Connect llama.cpp", id="lab-connect", compact=True)
            yield Button(
                self._install_action_label(),
                id="lab-install",
                compact=True,
            )
            yield Button(
                "Back to Console",
                id="lab-return-chat",
                compact=True,
                tooltip="Return to Console. Use Alt+M there to select a model for this chat.",
            )

    def _focus_lab_entry(self) -> None:
        if (
            self.is_mounted
            and self.app.screen is self
            and (self.focused is None or self.focused.id == "nav-home")
        ):
            self.query_one("#lab-api-key").focus()

    @on(Button.Pressed, "#lab-model-actions Button")
    def _handle_lab_action(self, event: Button.Pressed) -> None:
        """Open the responsible surface without adopting a model or sending."""
        event.stop()
        if event.button.id == "lab-api-key":
            self.post_message(
                NavigateToScreen(TAB_SETTINGS, {"category": "providers-models"})
            )
            return
        if event.button.id == "lab-return-chat":
            self.post_message(NavigateToScreen(TAB_CHAT))
            return
        self._open_model_task(
            "connect" if event.button.id == "lab-connect" else "install"
        )

    def apply_navigation_context(self, context: dict[str, object]) -> None:
        """Accept only a palette task, never an endpoint or credentials."""
        action = context.get("lab_action")
        if (
            set(context) == {"lab_action"}
            and isinstance(action, str)
            and action in ("connect", "install")
        ):
            self._open_model_task(action)

    def _open_model_task(self, action: str) -> None:
        window = self.llm_window
        if window is None:
            self._pending_lab_action = action
            return
        self._reveal_model_task()
        if action == "connect":
            window.open_existing_connection()
        elif self._model_install_active and self._model_install_kind in (
            "curated",
            "remote",
        ):
            window.active_view = self._model_install_kind
        else:
            # The chat-model picks; "curated" lists only speech models.
            window.open_model_search()

    def _open_pending_model_task(self) -> None:
        """Resume a task that arrived before the management window existed."""
        if self._pending_lab_action is not None:
            self.call_after_refresh(self._open_model_task, self._pending_lab_action)
            self._pending_lab_action = None

    def _reveal_model_task(self) -> None:
        """Show the selected task and drop focus remembered for the old one."""
        self._lab_focus.pop("lab-body", None)
        self.show_lab_task()

    def _install_action_label(self) -> str:
        return "View download" if self._model_install_active else "Install local"

    def _sync_install_action(self) -> None:
        """Point the shortcut at the active transfer while one is running."""
        for button in self.query("#lab-install").results(Button):
            button.label = self._install_action_label()
