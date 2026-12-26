"""Extracted helpers for LLMScreen (handoffs and narrow-rail adaptation)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...Constants import TAB_CHAT, TAB_SETTINGS
from ..Navigation.main_navigation import NavigateToScreen
from .lab_rail_layout import LAB_RAIL_INSPECTOR, LAB_RAIL_LEFT
from .lab_workbench import LAB_HANDLE_WIDTH, LAB_INSPECTOR_MIN_WIDTH

_VLLM_INSPECTOR_COLLAPSE_WIDTH = 70
_VLLM_INSPECTOR_RESTORE_WIDTH = _VLLM_INSPECTOR_COLLAPSE_WIDTH + (
    LAB_INSPECTOR_MIN_WIDTH - LAB_HANDLE_WIDTH
)

if TYPE_CHECKING:
    from ..LLM_Management import lab_messages
    from ..Screens.llm_screen import LLMScreen


def handle_local_provider_handoff(
    screen: "LLMScreen",
    event: "lab_messages.LocalProviderHandoffRequested",
) -> None:
    """Handle Console or Settings default handoff for Ollama / MLX-LM."""
    event.stop()
    if not screen.is_attached:
        return
    provider_label = {
        "ollama": "Ollama",
        "mlx_lm": "MLX-LM",
    }.get(event.provider, event.provider)
    detail = f"{event.endpoint}" + (f" · {event.model}" if event.model else "")
    if event.target == "settings":
        context: dict[str, object] = {
            "category": "providers-models",
            "provider": event.provider,
        }
        if event.model:
            context["model"] = event.model
        screen.post_message(NavigateToScreen(TAB_SETTINGS, context))
        screen.app_instance.notify(
            f"Opened Settings for {provider_label} ({detail}) — "
            "verify the server URL and click Save.",
            severity="information",
            markup=False,
        )
        return
    screen.post_message(NavigateToScreen(TAB_CHAT, None))
    screen.app_instance.notify(
        f"Opened Console — pick {provider_label} ({detail}) "
        "from the model switcher if not already active.",
        severity="information",
        markup=False,
    )


def adapt_narrow_rails(screen: "LLMScreen", narrow_width: int) -> None:
    """Ephemerally collapse constrained rails without mutating persisted config."""
    if not screen.is_attached:
        return
    screen_width = screen.size.width
    if 0 < screen_width <= narrow_width:
        screen.set_ephemeral_rail_collapsed(LAB_RAIL_LEFT, True)
    elif screen_width > narrow_width:
        screen.set_ephemeral_rail_collapsed(LAB_RAIL_LEFT, False)
    if screen.llm_window is not None and screen.llm_window.active_view == "vllm":
        adapt_vllm_rails(screen)
    else:
        screen.set_ephemeral_rail_collapsed(LAB_RAIL_INSPECTOR, False)


def adapt_vllm_rails(screen: "LLMScreen") -> None:
    """Ephemerally collapse constrained vLLM rails without saving config."""
    view = screen._vllm_view()
    if view is None or not view.is_attached:
        return
    width = view.size.width
    if width <= 0:
        return
    if width <= _VLLM_INSPECTOR_COLLAPSE_WIDTH and not screen._effective_rail_layout().is_collapsed(
        LAB_RAIL_INSPECTOR
    ):
        if screen.set_ephemeral_rail_collapsed(LAB_RAIL_INSPECTOR, True):
            screen.call_after_refresh(screen._adapt_vllm_rails)
    elif (
        width > _VLLM_INSPECTOR_RESTORE_WIDTH
        and LAB_RAIL_INSPECTOR in screen._ephemeral_collapsed_rails
    ):
        screen.set_ephemeral_rail_collapsed(LAB_RAIL_INSPECTOR, False)
    if width <= 55 and not screen._effective_rail_layout().is_collapsed(LAB_RAIL_LEFT):
        screen.set_ephemeral_rail_collapsed(LAB_RAIL_LEFT, True)
