"""
Base class and utilities for splash screen animation effects.

This module provides the foundation for all splash screen effects,
including the base class, common utilities, and registration system.
"""

import time
from itertools import groupby
from operator import itemgetter
from typing import List, Optional, Any, Dict
from dataclasses import dataclass
from rich.style import Style

from loguru import logger


# Constants for escaping Rich markup
ESCAPED_OPEN_BRACKET = r"\["
ESCAPED_CLOSE_BRACKET = r"\]"


@dataclass
class AnimationFrame:
    """Represents a single frame of animation."""

    content: str
    style: Optional[Style] = None
    duration: float = 0.1


class BaseEffect:
    """Base class for animation effects."""

    # Effects that treat BaseEffect.start_time as a per-frame delta anchor
    # (reading AND resetting it inside update()) set this True. The splash
    # driver frame-locks absolute-elapsed effects by re-anchoring start_time
    # to the virtual frame clock; for delta-clocked effects that anchor must
    # instead yield a constant one-interval delta per rendered frame, or
    # their computed deltas would compound and accelerate the effect
    # (Qodo review of PR #2329).
    FRAME_DELTA_CLOCK: bool = False

    def __init__(self, parent_widget: Any, **kwargs):
        self.parent = parent_widget
        self.frame_count = 0
        self.start_time = time.time()

    def update(self) -> Optional[str]:
        """Update and return the next frame of animation."""
        self.frame_count += 1
        return None

    def reset(self) -> None:
        """Reset the animation to its initial state."""
        self.frame_count = 0
        self.start_time = time.time()

    def _grid_to_string(
        self, grid: List[List[str]], style_grid: List[List[Optional[str]]]
    ) -> str:
        """Encode literal grid cells with Textual markup around each style run."""
        lines = []
        for row, styles in zip(grid, style_grid, strict=True):
            parts = []
            backslashes = ""
            for style, cells in groupby(
                zip(row, styles, strict=True), key=itemgetter(1)
            ):
                text = backslashes + "".join(char for char, _ in cells)
                # A literal backslash immediately before a markup tag escapes the
                # tag in Textual. Emit trailing backslashes with the next text run
                # (or at end of line) so the frame keeps the original characters.
                visible = text.rstrip("\\")
                backslashes = text[len(visible) :]
                if visible:
                    escaped = visible.replace("[", ESCAPED_OPEN_BRACKET)
                    parts.append(f"[{style}]{escaped}[/]" if style else escaped)
            lines.append("".join(parts) + backslashes)
        return "\n".join(lines)

    def _add_centered_text(
        self,
        grid: List[List[str]],
        style_grid: List[List[Optional[str]]],
        text: str,
        y: int,
        style: str,
    ) -> None:
        """Add centered text to a grid at the specified y position."""
        if 0 <= y < len(grid):
            x_start = (len(grid[0]) - len(text)) // 2
            for i, char in enumerate(text):
                x = x_start + i
                if 0 <= x < len(grid[0]):
                    grid[y][x] = char
                    style_grid[y][x] = style


# Effect registration system
EFFECTS_REGISTRY: Dict[str, type] = {}


def register_effect(name: str):
    """
    Decorator to register an effect class.

    Usage:
        @register_effect("matrix_rain")
        class MatrixRainEffect(BaseEffect):
            ...
    """

    def decorator(cls):
        if name in EFFECTS_REGISTRY:
            logger.warning(f"Effect '{name}' is already registered, overwriting...")
        EFFECTS_REGISTRY[name] = cls
        cls._effect_name = name  # Store the registration name on the class
        logger.debug(f"Registered effect: {name} -> {cls.__name__}")
        return cls

    return decorator


def get_effect_class(name: str) -> Optional[type]:
    """Get an effect class by its registered name."""
    return EFFECTS_REGISTRY.get(name)


def list_available_effects() -> List[str]:
    """Get a list of all registered effect names."""
    return sorted(EFFECTS_REGISTRY.keys())
