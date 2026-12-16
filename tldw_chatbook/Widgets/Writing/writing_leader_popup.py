"""Compact bottom-docked which-key leader popup for the Writing harness screen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.events import Key
from textual.message import Message
from textual.widgets import Static


@dataclass(frozen=True)
class LeaderEntry:
    """Single key-triggered item in the Writing leader menu."""

    key: str
    label: str
    action_id: str | None = None
    submenu: str | None = None
    capability_key: str | None = None
    requires_active_scene: bool = False


_ROOT_ENTRIES: tuple[LeaderEntry, ...] = (
    LeaderEntry("w", "Workbench", action_id="toggle_workbench"),
    LeaderEntry("o", "Outline", action_id="toggle_outline"),
    LeaderEntry("a", "Agent", action_id="toggle_agent"),
    LeaderEntry("p", "Switch", action_id="quick_jump"),
    LeaderEntry("n", "New…", submenu="new"),
    LeaderEntry(
        "v",
        "Versions…",
        submenu="versions",
        capability_key="versions",
        requires_active_scene=True,
    ),
    LeaderEntry("t", "Trash", action_id="open_trash", capability_key="trash"),
    LeaderEntry("h", "Helpers…", submenu="helpers", capability_key="helpers"),
    LeaderEntry("i", "Inbox", action_id="open_helper_inbox", capability_key="helpers"),
    LeaderEntry("m", "Measure", action_id="cycle_measure"),
    LeaderEntry("r", "Reload", action_id="reload_scene", requires_active_scene=True),
    LeaderEntry("s", "Source", action_id="switch_source"),
)

_SUBMENUS: dict[str, tuple[str, tuple[LeaderEntry, ...]]] = {
    "new": (
        "Leader › New",
        (
            LeaderEntry(
                "s", "Scene", action_id="new_scene", capability_key="new_scene"
            ),
            LeaderEntry(
                "c", "Chapter", action_id="new_chapter", capability_key="new_chapter"
            ),
            LeaderEntry(
                "m",
                "Manuscript",
                action_id="new_manuscript",
                capability_key="new_manuscript",
            ),
            LeaderEntry(
                "p", "Project", action_id="new_project", capability_key="new_project"
            ),
        ),
    ),
    "versions": (
        "Leader › Versions",
        (
            LeaderEntry(
                "c",
                "Create snapshot",
                action_id="version_create",
                capability_key="versions",
                requires_active_scene=True,
            ),
            LeaderEntry(
                "h",
                "History & restore",
                action_id="version_history",
                capability_key="versions",
                requires_active_scene=True,
            ),
        ),
    ),
    "helpers": (
        "Leader › Helpers",
        (
            LeaderEntry(
                "r",
                "Research",
                action_id="helper_research",
                capability_key="helpers",
            ),
            LeaderEntry(
                "c",
                "Character",
                action_id="helper_character",
                capability_key="helpers",
            ),
            LeaderEntry(
                "l",
                "Lore / World",
                action_id="helper_world_info",
                capability_key="helpers",
            ),
            LeaderEntry(
                "t",
                "Custom task",
                action_id="helper_custom",
                capability_key="helpers",
            ),
            LeaderEntry(
                "i",
                "Inbox",
                action_id="open_helper_inbox",
                capability_key="helpers",
            ),
        ),
    ),
}


class WritingLeaderPopup(Vertical):
    """Bottom-docked which-key popup with 1-level sub-menus and capability gates.

    Opens above the status strip without leaving or dimming the prose buffer.
    Unsupported actions (per active source capabilities or missing active scene)
    are omitted from the rendered strip and refused if pressed (ADR-299).
    """

    can_focus = True

    class LeaderActionSelected(Message):
        """Emitted when an enabled leader action key is pressed."""

        def __init__(self, action_id: str) -> None:
            super().__init__()
            self.action_id = action_id

    class LeaderDismissed(Message):
        """Emitted when the leader popup is dismissed via ``Esc``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._is_open: bool = False
        self._submenu: str | None = None
        self._capabilities: dict[str, bool] = {}
        self._has_active_scene: bool = False
        self.display = False

    @property
    def is_open(self) -> bool:
        """Whether the leader popup is currently visible and accepting keys."""
        return self._is_open

    def compose(self) -> ComposeResult:
        yield Static("", id="writing-leader-header", classes="writing-leader-header")
        yield Static("", id="writing-leader-items", classes="writing-leader-items")

    def on_mount(self) -> None:
        self.display = self._is_open
        if self._is_open:
            self._render_menu()

    def open_root(
        self,
        capabilities: Mapping[str, bool],
        *,
        has_active_scene: bool,
    ) -> None:
        """Open the leader popup at the root menu and take keyboard focus.

        Args:
            capabilities: Feature capability flags for the active writing source.
            has_active_scene: Whether a scene is currently open in the editor.
        """
        self._capabilities = {
            str(key): bool(value) for key, value in (capabilities or {}).items()
        }
        self._has_active_scene = bool(has_active_scene)
        self._submenu = None
        self._is_open = True
        self.display = True
        self.add_class("-open")
        self._render_menu()
        if self.is_mounted:
            self.focus()

    def close(self) -> None:
        """Close the leader popup and reset submenu state."""
        if not self._is_open and not self.display:
            return
        self._is_open = False
        self._submenu = None
        self.display = False
        self.remove_class("-open")

    def _entry_enabled(self, entry: LeaderEntry) -> bool:
        if entry.requires_active_scene and not self._has_active_scene:
            return False
        if entry.capability_key is not None and not self._capabilities.get(
            entry.capability_key, True
        ):
            return False
        if entry.submenu is not None:
            _, sub_entries = _SUBMENUS[entry.submenu]
            return any(self._entry_enabled(sub) for sub in sub_entries)
        return True

    def _active_entries(self) -> list[LeaderEntry]:
        if self._submenu is None:
            source_entries = _ROOT_ENTRIES
        else:
            _, source_entries = _SUBMENUS[self._submenu]
        return [entry for entry in source_entries if self._entry_enabled(entry)]

    def available_keys(self) -> tuple[str, ...]:
        """Return the enabled shortcut keys currently active in the popup."""
        return tuple(entry.key for entry in self._active_entries())

    def _render_menu(self) -> None:
        if not self.is_mounted:
            return
        if self._submenu is None:
            header_text = "Leader  (Esc Close)"
        else:
            submenu_title, _ = _SUBMENUS[self._submenu]
            header_text = f"{submenu_title}  (Backspace Back · Esc Close)"

        entries = self._active_entries()
        items_line = Text()
        for idx, entry in enumerate(entries):
            if idx:
                items_line.append("   ")
            items_line.append(f"[{entry.key}]", style="bold")
            items_line.append(f" {entry.label}")
        if entries:
            items_line.append("   ")
        items_line.append("[Esc]", style="bold")
        items_line.append(" Close")

        try:
            self.query_one("#writing-leader-header", Static).update(Text(header_text))
            self.query_one("#writing-leader-items", Static).update(items_line)
        except NoMatches:
            pass

    def on_key(self, event: Key) -> None:
        """Route single-key menu presses while leaving app-global keys untouched."""
        if not self._is_open:
            return

        key_name = event.key.lower()
        if key_name == "escape":
            event.stop()
            event.prevent_default()
            self.close()
            self.post_message(self.LeaderDismissed())
            return

        if key_name == "backspace" and self._submenu is not None:
            event.stop()
            event.prevent_default()
            self._submenu = None
            self._render_menu()
            return

        # Only consume plain single-character keys so app globals (f1..f12,
        # ctrl+q, ctrl+p, etc.) always pass through per ADR-299.
        if len(key_name) == 1 and key_name.isascii():
            event.stop()
            event.prevent_default()
            by_key = {entry.key: entry for entry in self._active_entries()}
            selected = by_key.get(key_name)
            if selected is None:
                return
            if selected.submenu is not None:
                self._submenu = selected.submenu
                self._render_menu()
                return
            if selected.action_id is not None:
                action_id = selected.action_id
                self.close()
                self.post_message(self.LeaderActionSelected(action_id))

    def on_blur(self, _event: Any) -> None:
        """Close the popup automatically if focus moves elsewhere."""
        if self._is_open:
            self.close()


__all__ = ["LeaderEntry", "WritingLeaderPopup"]
