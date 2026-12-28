"""
Base class and utilities for splash screen animation effects.

This module provides the foundation for all splash screen effects,
including the base class, common utilities, and registration system.
"""

import time
from itertools import groupby, islice
from operator import itemgetter
from typing import List, Optional, Any, Dict
from dataclasses import dataclass
from rich.cells import cell_len
from rich.control import strip_control_codes
from rich.segment import Segment
from rich.style import Style
from textual.content import Content, Span
from textual.strip import Strip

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


class SplashFrame(Content):
    """One animation frame, already parsed, that is cheap to paint.

    ``Content`` stamps a unique ``(x, y)`` offset into the style of every
    segment so text can be selected. Textual caches its colour filter and its
    ANSI codes per style, so on a dense frame every segment missed those caches
    and painting cost more than the animation interval. A rectangular frame that
    fills its box, or is centred in it, is painted with shared styles instead.
    """

    def __eq__(self, other: object) -> bool:
        """Compare text and styles; ``Content`` compares text only."""
        return isinstance(other, Content) and self.is_same(other)

    __hash__ = Content.__hash__

    def render_strips(self, width, height, style, options) -> List[Strip]:
        """Render the frame. Part of Textual's ``Visual`` protocol."""
        rows = self.plain.split("\n")
        frame_width = len(rows[0])
        if (
            any(len(row) != frame_width for row in rows)
            # Per character: in a row total, a wide one hides a tab or a joiner.
            or any(cell_len(char) != 1 for char in {*self.plain} - {"\n"})
            or not 0 < frame_width <= width
            or (frame_width < width and options.rules.get("text_align") != "center")
            or options.rules.get("line_pad")
            or options.selection is not None
            or options.post_style is not None
        ):
            # Anything but equal rows of one-cell characters, and wrapping,
            # padding, selection or another alignment, is Content's job.
            return super().render_strips(width, height, style, options)
        segments = [
            Segment(text, (style + text_style).rich_style)
            for text, text_style in self.render(
                style, end="", parse_style=options.get_style
            )
        ]
        lines = Segment.split_and_crop_lines(
            segments, frame_width, pad=False, include_new_lines=False
        )
        blank = style.background_style.rich_style
        left = (width - frame_width) // 2
        right = width - frame_width - left
        before = [Segment(" " * left, blank)] if left else []
        after = [Segment(" " * right, blank)] if right else []
        return [
            Strip([*before, *line, *after], width) for line in islice(lines, height)
        ]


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

    def update(self) -> Optional[str | Content]:
        """Update and return the next frame of animation."""
        self.frame_count += 1
        return None

    def reset(self) -> None:
        """Reset the animation to its initial state."""
        self.frame_count = 0
        self.start_time = time.time()

    def _grid_to_string(
        self, grid: List[List[str]], style_grid: List[List[Optional[str]]]
    ) -> SplashFrame:
        """Encode literal grid cells as a frame with one span per style run.

        Returns parsed content rather than markup: a dense grid needs thousands
        of tags, and parsing them cost as much as painting them (TASK-50171).
        """
        text = []
        spans = []
        position = 0
        for row, styles in zip(grid, style_grid, strict=True):
            for style, cells in groupby(
                zip(row, styles, strict=True), key=itemgetter(1)
            ):
                # Content drops control codes; spans must be measured without them.
                run = strip_control_codes("".join(char for char, _ in cells))
                end = position + len(run)
                if style:
                    spans.append(Span(position, end, style))
                text.append(run)
                position = end
            text.append("\n")
            position += 1
        return SplashFrame("".join(text[:-1]), spans=spans)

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
