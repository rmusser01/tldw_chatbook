"""Focused user decisions for local character-card TTS portability."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

from tldw_chatbook.TTS.profile_service import PortableProfileImportPlan
from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin

PortableCollisionChoice = Literal["reuse", "copy"]


def _extract_profile_fields(profile: Any) -> tuple[str, str, str, str] | None:
    """Extract (name, provider, model, voice) from a TTS profile, draft, or dict."""
    if profile is None:
        return None
    source = getattr(profile, "draft", profile)
    if isinstance(source, Mapping):
        name = source.get("display_name") or source.get("name")
        provider = source.get("provider_id") or source.get("provider")
        model = source.get("model_id") or source.get("model")
        voice = source.get("voice_id") or source.get("voice")
    else:
        name = getattr(source, "display_name", None) or getattr(source, "name", None)
        provider = getattr(source, "provider_id", None) or getattr(
            source, "provider", None
        )
        model = getattr(source, "model_id", None) or getattr(source, "model", None)
        voice = getattr(source, "voice_id", None) or getattr(source, "voice", None)
    if not any((name, provider, model, voice)):
        return None
    return (
        str(name or "Unnamed"),
        str(provider or "—"),
        str(model or "—"),
        str(voice or "default"),
    )


def _format_profile_comparison(
    current_profile: Any | None,
    imported_profile: Any | None,
    *,
    copy_name: str | None = None,
) -> str:
    """Format concise current-vs-imported voice profile lines for review."""
    lines: list[str] = []
    current = _extract_profile_fields(current_profile)
    if current is not None:
        name, provider, model, voice = current
        lines.append(
            f"Current: {name} · provider: {provider} · model: {model} · voice: {voice}"
        )
    imported = _extract_profile_fields(imported_profile)
    if imported is not None:
        name, provider, model, voice = imported
        lines.append(
            f"Imported: {name} · provider: {provider} · model: {model} · voice: {voice}"
        )
    if copy_name and (imported is None or copy_name != imported[0]):
        lines.append(f"Copy name: {copy_name}")
    return "\n".join(lines)


class CharacterTTSProfileCollisionDialog(
    SafeModalDismissMixin, ModalScreen[PortableCollisionChoice | None]
):
    """Require an explicit reuse/copy decision for an imported collision."""

    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#character-tts-collision-dialog"

    DEFAULT_CSS = """
    $ds-surface-panel: $panel;
    $ds-status-info: $accent;
    $ds-text-muted: $text-muted;

    CharacterTTSProfileCollisionDialog {
        align: center middle;
        background: $background 75%;
    }

    #character-tts-collision-dialog {
        width: 70;
        max-width: 90%;
        height: auto;
        background: $ds-surface-panel;
        border: round $ds-status-info;
        padding: 1 2;
    }

    #character-tts-collision-title {
        text-style: bold;
    }

    #character-tts-collision-copy {
        height: auto;
        margin: 1 0;
    }

    #character-tts-collision-details {
        height: auto;
        margin: 0 0 1 0;
        color: $ds-text-muted;
    }

    #character-tts-collision-actions {
        height: 3;
        align-horizontal: right;
    }

    #character-tts-collision-actions Button {
        width: auto;
        min-width: 12;
        height: 3;
        margin-left: 1;
        border: none;
    }
    """

    def __init__(
        self,
        plan: PortableProfileImportPlan,
        *,
        current_profile: Any | None = None,
    ) -> None:
        super().__init__()
        if type(plan) is not PortableProfileImportPlan or "create" in (
            plan.allowed_choices
        ):
            raise ValueError("collision_plan")
        self.plan = plan
        self._current_profile = (
            current_profile if current_profile is not None else plan.reuse_profile
        )

    def compose(self) -> ComposeResult:
        can_reuse = "reuse" in self.plan.allowed_choices
        copy = (
            "A local voice profile already uses this imported identity or "
            "name. Reuse the identical local profile or create a separate copy."
            if can_reuse
            else (
                "A local voice profile already uses this imported identity or "
                "name with different generation values. Create a separate copy "
                "to preserve the existing profile."
            )
        )
        details = _format_profile_comparison(
            self._current_profile,
            self.plan.observation.profile,
            copy_name=self.plan.copy_candidate.draft.display_name,
        )
        with Vertical(id="character-tts-collision-dialog"):
            yield Static(
                "Imported voice profile conflict",
                id="character-tts-collision-title",
            )
            yield Static(copy, id="character-tts-collision-copy")
            if details:
                yield Static(
                    details,
                    id="character-tts-collision-details",
                    markup=False,
                )
            with Horizontal(id="character-tts-collision-actions"):
                yield Button("Cancel", id="character-tts-collision-cancel")
                if can_reuse:
                    yield Button("Reuse", id="character-tts-collision-reuse")
                yield Button(
                    "Create copy",
                    id="character-tts-collision-copy-profile",
                    variant="primary",
                )

    @on(Button.Pressed, "#character-tts-collision-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(None)

    @on(Button.Pressed, "#character-tts-collision-reuse")
    def _reuse(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once("reuse")

    @on(Button.Pressed, "#character-tts-collision-copy-profile")
    def _copy(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once("copy")


class CharacterTTSExistingAssignmentDialog(SafeModalDismissMixin, ModalScreen[bool]):
    """Confirm that a reused character may receive the imported voice."""

    BINDINGS = [Binding("escape", "request_safe_cancel", "Cancel", show=False)]
    SAFE_MODAL_CONTENT = "#character-tts-existing-dialog"

    DEFAULT_CSS = """
    $ds-surface-panel: $panel;
    $ds-status-warning: $warning;
    $ds-text-muted: $text-muted;

    CharacterTTSExistingAssignmentDialog {
        align: center middle;
        background: $background 75%;
    }

    #character-tts-existing-dialog {
        width: 70;
        max-width: 90%;
        height: auto;
        background: $ds-surface-panel;
        border: round $ds-status-warning;
        padding: 1 2;
    }

    #character-tts-existing-title {
        text-style: bold;
    }

    #character-tts-existing-copy {
        height: auto;
        margin: 1 0;
    }

    #character-tts-existing-details {
        height: auto;
        margin: 0 0 1 0;
        color: $ds-text-muted;
    }

    #character-tts-existing-actions {
        height: 3;
        align-horizontal: right;
    }

    #character-tts-existing-actions Button {
        width: auto;
        min-width: 12;
        height: 3;
        margin-left: 1;
        border: none;
    }
    """

    def __init__(
        self,
        *,
        current_profile: Any | None = None,
        imported_profile: Any | None = None,
    ) -> None:
        super().__init__()
        self._current_profile = current_profile
        self._imported_profile = imported_profile

    async def _perform_safe_cancel(self, *, source: str) -> None:
        """Dismiss with False (never None) on Escape or backdrop cancel."""
        del source
        self.dismiss_safe_once(False)

    def compose(self) -> ComposeResult:
        details = _format_profile_comparison(
            self._current_profile,
            self._imported_profile,
        )
        with Vertical(id="character-tts-existing-dialog"):
            yield Static(
                "Apply imported voice?",
                id="character-tts-existing-title",
            )
            yield Static(
                "This card matched an existing character. The character card "
                "was not replaced. Apply the imported voice profile to that "
                "existing character?",
                id="character-tts-existing-copy",
            )
            if details:
                yield Static(
                    details,
                    id="character-tts-existing-details",
                    markup=False,
                )
            with Horizontal(id="character-tts-existing-actions"):
                yield Button("Keep current", id="character-tts-existing-cancel")
                yield Button(
                    "Apply voice",
                    id="character-tts-existing-confirm",
                    variant="warning",
                )

    @on(Button.Pressed, "#character-tts-existing-cancel")
    def _cancel(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(False)

    @on(Button.Pressed, "#character-tts-existing-confirm")
    def _confirm(self, event: Button.Pressed) -> None:
        event.stop()
        self.dismiss_safe_once(True)
