"""Pure stdlib session state model for the Writing harness screen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

WritingMode = Literal["quiet", "workbench"]
ProseMeasure = Literal["focused", "wide", "full"]
WritingSource = Literal["local", "server"]

NARROW_WORKBENCH_WIDTH = 100

_VALID_MODES: tuple[WritingMode, ...] = ("quiet", "workbench")
_MEASURE_ORDER: tuple[ProseMeasure, ...] = ("focused", "wide", "full")
_VALID_SOURCES: tuple[WritingSource, ...] = ("local", "server")


def count_words(text: str) -> int:
    """Return the whitespace-delimited word count for ``text``."""
    return len(str(text or "").split())


def _normalize_optional_id(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass
class WritingSessionState:
    """In-memory UI and document session state for ``WritingScreen``.

    Attributes:
        mode: Active layout mode (``"quiet"`` or ``"workbench"``).
        source: Active storage backend (``"local"`` or ``"server"``).
        project_id: Currently selected writing project ID, if any.
        scene_id: Currently open scene ID, if any.
        scene_title: Display title of the active scene.
        chapter_title: Display title of the active scene's chapter, if any.
        expected_version: Optimistic-locking version token for the active scene.
        dirty: Whether the prose buffer has unsaved edits.
        save_status: Concise status indicator text (e.g. ``"Saved"``).
        prose_measure: Active reading/editing column width preset.
        outline_visible: User-preferred visibility of the left outline rail.
        agent_visible: User-preferred visibility of the right agent panel.
        explicit_rail_override: Whether the user explicitly opened rails below
            ``NARROW_WORKBENCH_WIDTH``.
        word_count: Current word count of the active scene buffer.
        target_word_count: Optional target word count for the active project.
        fidelity_warning: Non-blocking Markdown fidelity notice, if present.
    """

    mode: WritingMode = "quiet"
    source: WritingSource = "local"
    project_id: str | None = None
    scene_id: str | None = None
    scene_title: str = ""
    chapter_title: str = ""
    expected_version: int | None = None
    dirty: bool = False
    save_status: str = "Saved"
    prose_measure: ProseMeasure = "focused"
    outline_visible: bool = True
    agent_visible: bool = True
    explicit_rail_override: bool = False
    word_count: int = 0
    target_word_count: int | None = None
    fidelity_warning: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"Unsupported writing mode: {self.mode!r}")
        if self.source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported writing source: {self.source!r}")
        if self.prose_measure not in _MEASURE_ORDER:
            raise ValueError(f"Unsupported prose_measure: {self.prose_measure!r}")

    def toggle_mode(self) -> WritingMode:
        """Toggle between ``"quiet"`` and ``"workbench"`` and return the new mode."""
        self.mode = "workbench" if self.mode == "quiet" else "quiet"
        return self.mode

    def cycle_measure(self) -> ProseMeasure:
        """Cycle ``prose_measure`` through focused -> wide -> full and return it."""
        idx = _MEASURE_ORDER.index(self.prose_measure)
        self.prose_measure = _MEASURE_ORDER[(idx + 1) % len(_MEASURE_ORDER)]
        return self.prose_measure

    def effective_rails(self, terminal_width: int) -> tuple[bool, bool]:
        """Return ``(outline_shown, agent_shown)`` for the active mode and width."""
        if self.mode != "workbench":
            return (False, False)
        if terminal_width < NARROW_WORKBENCH_WIDTH and not self.explicit_rail_override:
            return (False, False)
        return (self.outline_visible, self.agent_visible)

    def landing_mode(self, has_restorable_scene: bool) -> WritingMode:
        """Return initial landing mode based on whether a scene can be restored."""
        return "quiet" if has_restorable_scene else "workbench"

    def to_dict(self) -> dict[str, Any]:
        """Serialize navigation and layout preferences for route persistence."""
        return {
            "mode": self.mode,
            "source": self.source,
            "project_id": self.project_id,
            "scene_id": self.scene_id,
            "prose_measure": self.prose_measure,
            "outline_visible": self.outline_visible,
            "agent_visible": self.agent_visible,
            "explicit_rail_override": self.explicit_rail_override,
        }

    def restore_from_dict(self, data: Mapping[str, Any] | None) -> None:
        """Restore persisted navigation/layout state, ignoring invalid values."""
        if not data:
            return

        mode = data.get("mode")
        if mode in _VALID_MODES:
            self.mode = mode

        source = data.get("source")
        if source in _VALID_SOURCES:
            self.source = source

        measure = data.get("prose_measure")
        if measure in _MEASURE_ORDER:
            self.prose_measure = measure

        if "project_id" in data:
            self.project_id = _normalize_optional_id(data["project_id"])
        if "scene_id" in data:
            self.scene_id = _normalize_optional_id(data["scene_id"])
        if "outline_visible" in data:
            self.outline_visible = bool(data["outline_visible"])
        if "agent_visible" in data:
            self.agent_visible = bool(data["agent_visible"])
        if "explicit_rail_override" in data:
            self.explicit_rail_override = bool(data["explicit_rail_override"])


__all__ = [
    "NARROW_WORKBENCH_WIDTH",
    "ProseMeasure",
    "WritingMode",
    "WritingSessionState",
    "WritingSource",
    "count_words",
]
