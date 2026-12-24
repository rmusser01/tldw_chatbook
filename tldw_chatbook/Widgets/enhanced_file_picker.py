# enhanced_file_picker.py
# Enhanced file picker with keyboard shortcuts, recent files, breadcrumbs, bookmarks, and search

import os
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from loguru import logger
from rich.console import Console, ConsoleOptions, RenderableType, RenderResult
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.timer import Timer
from textual.widgets import Button, Input, Label, ListItem, ListView, OptionList, Static
from textual.widgets.option_list import Option

from ..Third_Party.textual_fspicker import Filters
from ..Third_Party.textual_fspicker.base_dialog import (
    FileSystemPickerScreen,
    PathInput,
    resolve_typed_directory,
)
from ..Third_Party.textual_fspicker.file_dialog import BaseFileDialog
from ..Third_Party.textual_fspicker.parts import DirectoryNavigation
from ..Third_Party.textual_fspicker.parts.directory_navigation import (
    DirectoryEntry,
    DirectoryEntryStyling,
)
from ..Third_Party.textual_fspicker.parts.progressive_directory_navigation import (
    FileRecord,
)
from ..Third_Party.textual_fspicker.path_maker import MakePath
from ..Third_Party.textual_fspicker.safe_tests import is_dir
from ..Utils.input_validation import escape_markup
from ..Utils.path_validation import validate_path_simple
from ..config import (
    get_cli_setting,
    save_setting_to_cli_config,
    save_settings_to_cli_config,
)
from tldw_chatbook.Utils.timestamps import utc_now_iso


class RecentLocations:
    """Manages recently accessed file locations with persistent storage"""

    def __init__(self, max_items: int = 20, context: str = "default"):
        self.max_items = max_items
        self.context = context  # Context for different file picker uses
        # TASK-32804.12: lazy, like the sibling BookmarksManager (task-261).
        # Loading in __init__ read config synchronously on every picker
        # construction (~5.5 ms) on the click handler; defer to first use.
        self._recent: Optional[List[Dict[str, Any]]] = None

    def _ensure_loaded(self) -> None:
        """Load recent locations from config on first actual use."""
        if self._recent is None:
            self.load_from_config()

    def load_from_config(self):
        """Load recent locations from config"""
        try:
            recent_data = get_cli_setting("filepicker", f"recent_{self.context}", [])
            if isinstance(recent_data, list):
                self._recent = recent_data[: self.max_items]
            else:
                self._recent = []
        except Exception as e:
            logger.error(f"Failed to load recent locations: {e}")
            self._recent = []

    def save_to_config(self):
        """Save recent locations to config"""
        if self._recent is None:
            return
        try:
            save_setting_to_cli_config(
                "filepicker", f"recent_{self.context}", self._recent
            )
        except Exception as e:
            logger.error(f"Failed to save recent locations: {e}")

    def add(self, path: Path, file_type: str = "file", *, persist: bool = True):
        """Add a path to recent locations.

        Args:
            persist: When True (default), also writes to disk immediately
                (synchronously, on whatever thread calls this). task-15470
                review round: ``EnhancedFileDialog`` passes ``persist=False``
                and coalesces the actual disk write with its last-directory
                write into one deferred, off-event-loop mutation instead --
                calling this with the default from a click handler
                reproduces the exact bug that round found (a config
                rewrite still firing on the click path).
        """
        self._ensure_loaded()
        path_str = str(path.resolve())

        # Remove if already exists
        self._recent = [item for item in self._recent if item.get("path") != path_str]

        # Add to front
        self._recent.insert(
            0,
            {
                "path": path_str,
                "name": path.name,
                "type": file_type,
                "timestamp": utc_now_iso(),
            },
        )

        # Trim to max
        self._recent = self._recent[: self.max_items]
        if persist:
            self.save_to_config()

    def get_recent(self) -> List[Dict[str, Any]]:
        """Get recent locations"""
        self._ensure_loaded()
        return self._recent

    def clear(self):
        """Clear all recent locations"""
        self._recent = []
        self.save_to_config()


class BookmarksManager:
    """Manages bookmarked directories for quick access.

    task-261: the constructor is I/O-free. It used to run five synchronous
    ``Path.exists()`` probes (a stall hazard when $HOME dirs live on a cloud
    mount) plus, on first run, a full TOML config write — on EVERY picker
    construction. Default computation and the config load (including the
    first-run defaults write) are now deferred to the first call that
    actually needs bookmark data.
    """

    def __init__(self, context: str = "default"):
        """Initialize the manager without touching the filesystem or config.

        Args:
            context: Names the ``[filepicker] bookmarks_<context>`` config key
                so different picker surfaces keep separate bookmark lists.
        """
        self.context = context
        # None = not loaded yet; load_from_config() always leaves a list.
        self._bookmarks: Optional[List[Dict[str, Any]]] = None
        self._default_bookmarks_cache: Optional[List[Dict[str, Any]]] = None

    @property
    def _default_bookmarks(self) -> List[Dict[str, Any]]:
        """Platform default bookmarks, computed (with I/O) at most once."""
        if self._default_bookmarks_cache is None:
            self._default_bookmarks_cache = self._get_default_bookmarks()
        return self._default_bookmarks_cache

    def _get_default_bookmarks(self) -> List[Dict[str, Any]]:
        """Get platform-specific default bookmarks"""
        home = Path.home()
        bookmarks = [
            {"name": "Home", "path": str(home), "icon": "🏠"},
            {"name": "Desktop", "path": str(home / "Desktop"), "icon": "🖥️"},
            {"name": "Documents", "path": str(home / "Documents"), "icon": "📄"},
            {"name": "Downloads", "path": str(home / "Downloads"), "icon": "⬇️"},
        ]

        # Add platform-specific paths
        if os.name == "posix":  # Unix/Linux/Mac
            if (home / "Pictures").exists():
                bookmarks.append(
                    {"name": "Pictures", "path": str(home / "Pictures"), "icon": "🖼️"}
                )

        # Filter out non-existent directories
        return [b for b in bookmarks if Path(b["path"]).exists()]

    def _ensure_loaded(self) -> None:
        """Load bookmarks from config on first actual use (task-261)."""
        if self._bookmarks is None:
            self.load_from_config()

    def load_from_config(self):
        """Load bookmarks from config"""
        try:
            saved_bookmarks = get_cli_setting(
                "filepicker", f"bookmarks_{self.context}", None
            )
            if saved_bookmarks is None:
                # First time - use defaults
                self._bookmarks = self._default_bookmarks.copy()
                self.save_to_config()
            elif isinstance(saved_bookmarks, list):
                self._bookmarks = saved_bookmarks
            else:
                self._bookmarks = self._default_bookmarks.copy()
        except Exception as e:
            logger.error(f"Failed to load bookmarks: {e}")
            self._bookmarks = self._default_bookmarks.copy()

    def save_to_config(self):
        """Save bookmarks to config"""
        if self._bookmarks is None:
            # Never loaded, so there is nothing to persist -- and saving here
            # would break the constructor's I/O-free guarantee (task-261).
            return
        try:
            save_setting_to_cli_config(
                "filepicker", f"bookmarks_{self.context}", self._bookmarks
            )
        except Exception as e:
            logger.error(f"Failed to save bookmarks: {e}")

    def add(self, path: Path, name: Optional[str] = None, icon: str = "📁"):
        """Add a bookmark.

        Args:
            path: Directory to bookmark.
            name: Display name; defaults to the path's basename.
            icon: Emoji shown next to the bookmark.

        Returns:
            True if the bookmark was added, False if it already existed.
        """
        self._ensure_loaded()
        path_str = str(path.resolve())

        # Check if already bookmarked
        if any(b.get("path") == path_str for b in self._bookmarks):
            return False

        bookmark = {
            "name": name or path.name,
            "path": path_str,
            "icon": icon,
            "custom": True,  # Mark as user-added
        }

        self._bookmarks.append(bookmark)
        self.save_to_config()
        return True

    def remove(self, path: Path):
        """Remove a bookmark.

        Args:
            path: Bookmarked directory to remove.
        """
        self._ensure_loaded()
        path_str = str(path.resolve())
        self._bookmarks = [b for b in self._bookmarks if b.get("path") != path_str]
        self.save_to_config()

    def is_bookmarked(self, path: Path) -> bool:
        """Check if a path is bookmarked.

        Args:
            path: Directory to look up.

        Returns:
            True if the path is currently bookmarked.
        """
        self._ensure_loaded()
        path_str = str(path.resolve())
        return any(b.get("path") == path_str for b in self._bookmarks)

    def get_bookmarks(self) -> List[Dict[str, Any]]:
        """Get all bookmarks.

        Returns:
            A copy of the current bookmark records.
        """
        self._ensure_loaded()
        return self._bookmarks.copy()

    def reset_to_defaults(self):
        """Reset bookmarks to defaults"""
        self._bookmarks = self._default_bookmarks.copy()
        self.save_to_config()


class PathBreadcrumbs(Horizontal):
    """Clickable breadcrumb navigation for paths.

    NOTE: ``EnhancedFileDialog`` now uses the base ``#path-breadcrumbs``
    container directly. This widget is kept for compatibility and may be used
    by other consumers.
    """

    DEFAULT_CSS = """

    PathBreadcrumbs {
        height: 3;
        padding: 0 1;
        background: $surface;
        border-bottom: tall $primary-lighten-1;
        overflow: hidden;
    }

    PathBreadcrumbs .breadcrumb-button {
        min-width: 0;
        padding: 0 1;
        margin: 0;
        height: 1;
        background: transparent;
        border: none;
        color: $text;
        text-style: none;
    }

    PathBreadcrumbs .breadcrumb-button:hover {
        background: $primary 20%;
        text-style: underline;
    }

    /* .breadcrumb-button:focus styling lives in css/components/_widgets.tcss
       (needs the bundle's $ds-focus-* tokens; TASK-16811). */

    PathBreadcrumbs .breadcrumb-separator {
        margin: 0;
        padding: 0 1;
        color: $text-muted;
    }
    """

    from textual.message import Message

    class PathChanged(Message):
        """Emitted when a breadcrumb is clicked"""

        def __init__(self, path: Path) -> None:
            self.path = path
            super().__init__()

    def __init__(self, initial_path: Optional[Path] = None):
        super().__init__()
        self.current_path = initial_path or Path.cwd()

    def update_path(self, path: Path):
        """Update the breadcrumb display with a new path"""
        self.current_path = path
        self.refresh_breadcrumbs()

    def refresh_breadcrumbs(self):
        """Refresh the breadcrumb display synchronously.

        This previously ran inside a worker and awaited ``mount()``, which
        raised ``MountError`` when called before the widget was attached.
        """
        if not self.is_attached:
            return

        self.remove_children()

        parts = self.current_path.parts
        for i, part in enumerate(parts):
            partial_path = Path(*parts[: i + 1])

            # Create button for each part
            btn = Button(
                escape_markup(part), variant="default", classes="breadcrumb-button"
            )
            btn.data = partial_path  # Store the path in the button
            self.mount(btn)

            # Add separator if not last
            if i < len(parts) - 1:
                self.mount(Label("/", classes="breadcrumb-separator"))

    @on(Button.Pressed)
    def handle_breadcrumb_click(self, event: Button.Pressed):
        """Handle clicks on breadcrumb buttons"""
        if hasattr(event.button, "data"):
            self.post_message(self.PathChanged(event.button.data))


class DirectorySearch(Horizontal):
    """Search widget for filtering directory contents.

    NOTE: ``EnhancedFileDialog`` uses the base ``#search-container`` input
    and a subclassed ``DirectoryNavigation`` for live filtering. This widget
    is kept for compatibility and may be used by other consumers.
    """

    DEFAULT_CSS = """
    DirectorySearch {
        height: 3;
        padding: 0 1;
        background: $surface;
        border-bottom: tall $primary-lighten-1;
    }

    DirectorySearch Input {
        width: 1fr;
        margin-right: 1;
    }

    DirectorySearch Button {
        min-width: 7;
    }
    """

    from textual.message import Message

    class SearchChanged(Message):
        """Emitted when search text changes"""

        def __init__(self, query: str) -> None:
            self.query = query
            super().__init__()

    def compose(self) -> ComposeResult:
        yield Input(placeholder="Search files...", id="search-input")
        yield Button("Clear", id="clear-search", variant="default")

    @on(Input.Changed, "#search-input")
    def handle_search_change(self, event: Input.Changed):
        """Handle search input changes"""
        self.post_message(self.SearchChanged(event.value))

    @on(Button.Pressed, "#clear-search")
    def handle_clear(self):
        """Clear the search"""
        search_input = self.query_one("#search-input", Input)
        search_input.value = ""
        self.post_message(self.SearchChanged(""))


def _make_glob_filter(
    patterns: Union[str, List[str], Tuple[str, ...]],
) -> Callable[[Path], bool]:
    """Build a case-insensitive path filter from glob patterns.

    Args:
        patterns: One or more glob patterns. A semicolon-separated string or an
            iterable of strings is accepted.

    Returns:
        A callable that returns ``True`` when a path matches any pattern.
    """
    if isinstance(patterns, str):
        pattern_list = [p.strip().lower() for p in patterns.split(";") if p.strip()]
    else:
        pattern_list = [p.strip().lower() for p in patterns if p and isinstance(p, str)]

    def filter_func(path: Path) -> bool:
        name = path.name.lower()
        return any(fnmatch(name, pattern) for pattern in pattern_list)

    return filter_func


def _human_readable_size(size: int) -> str:
    """Return a concise, human-readable byte size."""
    if size < 1024:
        return f"{size} B"
    units = ["KB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB"]
    value = size
    unit = units[-1]
    for u in units:
        value /= 1024
        if value < 1024:
            unit = u
            break
    formatted = f"{value:.1f}"
    # Drop trailing zeros and the decimal point when not needed.
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"{formatted} {unit}"


def resolve_file_picker_start(
    context: str,
    remembered: Path | None,
    *,
    home: Path,
) -> Path:
    """Resolve a default picker location without overriding explicit callers.

    Character imports start from their own remembered directory, then the
    user's Documents directory, then home. Other contexts retain the legacy
    ``.`` fallback; their remembered directories continue to be independent.
    """
    if remembered is not None:
        try:
            if remembered.is_dir():
                return remembered
        except OSError:
            pass
    if context == "character_import":
        documents = home / "Documents"
        try:
            return documents if documents.is_dir() else home
        except OSError:
            return home
    return Path(".")


class FormattedDirectoryEntry(DirectoryEntry):
    """Directory entry with human-readable sizes and no size for directories."""

    show_selection_marker = False
    selected = False

    def __init__(
        self,
        location: Path,
        styles: DirectoryEntryStyling,
        *,
        record: FileRecord | None = None,
    ) -> None:
        self.record = record
        if record is None:
            super().__init__(location, styles)
        else:
            self.location = location
            self._styles = styles
            Option.__init__(self, self._as_renderable(location))

    @staticmethod
    def _size(location: Path) -> str:
        if is_dir(location):
            return ""
        try:
            entry_size = location.stat().st_size
        except (FileNotFoundError, OSError):
            entry_size = 0
        return _human_readable_size(entry_size)

    def _as_renderable(self, location: Path) -> RenderableType:
        marker = None
        if self.show_selection_marker:
            marker = "✓" if self.selected else " "
        return _ResponsiveDirectoryRow(
            marker=marker,
            selected=self.selected,
            icon=self.FOLDER_ICON
            if (self.record.is_directory if self.record else is_dir(location))
            else self.FILE_ICON,
            name=(
                Text.assemble(
                    self.record.display_name,
                    " ",
                    self.LINK_ICON if self.record.is_symlink else "",
                )
                if self.record
                else self._name(location)
            ),
            size=self.record.size_text if self.record else self._size(location),
            modified=self.record.modified_text
            if self.record
            else self._mtime(location),
            name_style=self._style(self._styles.name, location),
            size_style=self._style(self._styles.size, location),
            time_style=self._style(self._styles.time, location),
        )

    def row_renderable(self) -> RenderableType:
        """Build the current prompt for public OptionList prompt replacement."""
        return self._as_renderable(self.location)


class _ResponsiveDirectoryRow:
    """Rich renderable that removes secondary metadata before the name."""

    SHOW_SIZE_AT = 35
    SHOW_TIMESTAMP_AT = 56

    def __init__(
        self,
        *,
        marker: Optional[str],
        selected: bool,
        icon: RenderableType,
        name: RenderableType,
        size: RenderableType,
        modified: RenderableType,
        name_style: Any = None,
        size_style: Any = None,
        time_style: Any = None,
    ) -> None:
        self.marker = marker
        self.selected = selected
        self.icon = icon
        self.name = name
        self.size = size
        self.modified = modified
        self.name_style = name_style
        self.size_style = size_style
        self.time_style = time_style

    def __rich_console__(
        self,
        _console: Console,
        options: ConsoleOptions,
    ) -> RenderResult:
        show_size = options.max_width >= self.SHOW_SIZE_AT
        show_timestamp = options.max_width >= self.SHOW_TIMESTAMP_AT
        name_style = self.name_style or Style()
        if self.selected:
            name_style += Style(bold=True)
        grid = Table.grid(expand=True)
        grid.add_column(no_wrap=True, width=1)
        cells: list[RenderableType] = [""]
        if self.marker is not None:
            grid.add_column(no_wrap=True, width=1, style=name_style)
            cells.append(self.marker)
        grid.add_column(no_wrap=True, width=3)
        grid.add_column(
            no_wrap=True,
            overflow="ellipsis",
            ratio=1,
            style=name_style,
        )
        cells.extend((self.icon, self.name))
        if show_size:
            grid.add_column(
                no_wrap=True,
                justify="right",
                width=10,
                style=self.size_style,
            )
            cells.append(self.size)
        if show_timestamp:
            grid.add_column(
                no_wrap=True,
                justify="right",
                width=20,
                style=self.time_style,
            )
            cells.append(self.modified)
        grid.add_column(no_wrap=True, width=1)
        cells.append("")
        grid.add_row(*cells)
        yield grid


class SelectableDirectoryEntry(FormattedDirectoryEntry):
    """A directory entry with a fixed-width textual selection marker."""

    show_selection_marker = True

    def __init__(
        self,
        location: Path,
        styles: DirectoryEntryStyling,
        selected: bool = False,
        *,
        record: FileRecord | None = None,
    ) -> None:
        self.selected = selected
        super().__init__(location, styles, record=record)


# Compatibility for callers and tests that imported the former name.
MultiSelectDirectoryEntry = SelectableDirectoryEntry


class EnhancedDirectoryNavigation(DirectoryNavigation):
    """Directory navigation that also filters by a free-text search term.

    The base ``DirectoryNavigation`` references ``search_filter`` in its watch
    method but does not declare the reactive variable, and its
    ``_repopulate_display`` does not apply the term. This subclass adds the
    missing reactive and applies it without editing third-party code.

    Additional enhancements:
    - Type-ahead jumping to the next entry whose name starts with the typed
      prefix.
    - Persistent selection markers for character import and multi-select.
    - Uniform activation model (task-430 AC#2): a single-click / OptionList
      ``Selected`` event only highlights (and, for a file, fills the
      filename input) -- it never auto-navigates a directory. Opening
      (descending a directory, or confirming a file) is a separate action,
      ``action_open_highlighted``, triggered by Enter, a double-click, or
      the dialog's Go/Select button.
    """

    BINDINGS = [
        # Overrides OptionList's default Enter -> action_select binding so
        # Enter opens the highlighted entry instead of merely selecting it.
        Binding("enter", "open_highlighted", "Open", show=False),
    ]

    search_filter = reactive("")
    """Free-text filter applied to entry names."""

    class SearchCountChanged(Message):
        """Posted when the number of visible options changes."""

        def __init__(
            self, navigation: DirectoryNavigation, count: int, query: str
        ) -> None:
            self.navigation = navigation
            self.count = count
            self.query = query
            super().__init__()

    class FilterHiddenCountChanged(Message):
        """Posted when the number of entries excluded by the active
        ``file_filter`` (task-431 AC#2) changes. This is distinct from
        entries hidden by the dotfile/show-hidden rule -- see the counting
        logic in ``_repopulate_display``.
        """

        def __init__(self, navigation: DirectoryNavigation, count: int) -> None:
            self.navigation = navigation
            self.count = count
            super().__init__()

    class ToggleSelection(Message):
        """Posted when the user asks to toggle the highlighted entry."""

        def __init__(self, navigation: DirectoryNavigation) -> None:
            self.navigation = navigation
            super().__init__()

    class OpenFile(DirectoryNavigation._PathMessage):
        """Posted when a file is opened (Enter / double-click / Go)."""

    # The vendored ``DirectoryNavigation._on_option_list_option_selected``
    # navigates directories and posts ``Selected`` for files on every
    # OptionSelected event. Textual's naming-convention dispatch walks the
    # *entire* MRO and invokes a same-named handler defined on every class
    # that defines it -- unlike normal Python method resolution, overriding
    # the method here does NOT stop the base implementation from also
    # firing. It must be explicitly suppressed the same way
    # ``EnhancedFileDialog`` suppresses its own base handlers below.
    _SUPPRESSED_BASE_HANDLERS = {
        DirectoryNavigation._on_option_list_option_selected,
    }

    def _get_dispatch_methods(self, method_name: str, message: Message):
        """Yield dispatch methods, skipping base handlers we replace."""
        for cls, method in super()._get_dispatch_methods(method_name, message):
            if method.__func__ in self._SUPPRESSED_BASE_HANDLERS:
                continue
            yield cls, method

    #: Debounce interval for search keystrokes -- matches the Console rail
    #: conversation-search debounce (task-15454's 0.2 s reference).
    SEARCH_DEBOUNCE_SECONDS = 0.2

    def __init__(self, location: Path | str = ".") -> None:
        super().__init__(location)
        self._type_ahead_buffer = ""
        self._type_ahead_timer: Optional[Timer] = None
        self._search_debounce_timer: Optional[Timer] = None

    def _watch_search_filter(self) -> None:
        """Debounce repopulation while the user is typing a search query.

        task-15471: the vendored base watcher repopulated synchronously per
        keystroke -- a full rebuild (one stat per entry plus the option-list
        rebuild, ~120 ms measured on a 1000-file directory) on the event
        loop for every character typed. A keystroke now only (re)arms one
        widget-owned timer; the rebuild runs once, after typing pauses.
        `_repopulate_display` reads `self.search_filter` at fire time, so a
        superseded fragment is never applied.
        """
        if self._search_debounce_timer is not None:
            self._search_debounce_timer.stop()
            self._search_debounce_timer = None
        if not self.search_filter:
            # Fix round (review minor 4): an emptied filter is a RESTORE --
            # Esc / the Clear button / a programmatic reset -- and must
            # repopulate immediately, not 200 ms later. Only live typing
            # debounces.
            self._repopulate_display()
            return
        self._search_debounce_timer = self.set_timer(
            self.SEARCH_DEBOUNCE_SECONDS, self._apply_search_filter_after_debounce
        )

    def _apply_search_filter_after_debounce(self) -> None:
        """Debounce timer callback: run the deferred repopulation."""
        self._search_debounce_timer = None
        self._repopulate_display()

    def refresh_selection_markers(self) -> None:
        """Refresh selection prompts through OptionList's public API."""
        screen = self.screen
        selected_paths = getattr(screen, "_selected_paths", set())
        selected_path = getattr(screen, "_selected_path", None)
        for index, option in enumerate(self.options):
            if not isinstance(option, SelectableDirectoryEntry):
                continue
            selected = (
                option.location in selected_paths or option.location == selected_path
            )
            if option.selected == selected:
                continue
            option.selected = selected
            self.replace_option_prompt_at_index(index, option.row_renderable())

    def _restart_type_ahead_timer(self) -> None:
        """Reset the inactivity timeout that clears the type-ahead buffer."""
        if self._type_ahead_timer is not None:
            self._type_ahead_timer.stop()
        self._type_ahead_timer = self.app.set_timer(0.8, self._reset_type_ahead)

    def _reset_type_ahead(self) -> None:
        """Clear the type-ahead buffer after a period of inactivity."""
        self._type_ahead_buffer = ""
        self._type_ahead_timer = None

    def _jump_to_prefix(self, prefix: str) -> None:
        """Move the highlight to the next entry whose name starts with prefix."""
        prefix = prefix.lower()
        start = (self.highlighted or -1) + 1
        options = self.options

        def match_at(index: int) -> bool:
            option = options[index]
            if not isinstance(option, DirectoryEntry):
                return False
            name = option.location.name.lower()
            return name.startswith(prefix)

        # Search from the item after the current highlight, wrapping around.
        for idx in range(start, len(options)):
            if match_at(idx):
                self._interaction_serial += 1
                self.highlighted = idx
                return
        for idx in range(0, start):
            if match_at(idx):
                self._interaction_serial += 1
                self.highlighted = idx
                return

    def _on_key(self, event: events.Key) -> None:
        """Handle type-ahead jumping and multi-select toggling.

        Navigation keys (arrows, page, home, end, enter, backspace) are left
        for the default OptionList bindings.  The space bar toggles selection
        in multi-select mode.  Printable letters drive type-ahead jumping;
        digits are reserved for the screen's bookmark-jump bindings unless a
        type-ahead prefix is already active.
        """
        if event.key in (
            "up",
            "down",
            "pageup",
            "pagedown",
            "home",
            "end",
            "enter",
            "backspace",
        ):
            return

        if event.key == "space":
            if getattr(self.screen, "multi_select", False):
                event.stop()
                event.prevent_default()
                self.post_message(self.ToggleSelection(self))
            elif getattr(self.screen, "context", "") == "character_import":
                event.stop()
                event.prevent_default()
                self.action_select()
            return

        if not event.is_printable or not event.character or len(event.character) != 1:
            return

        char = event.character
        if char.isspace():
            return

        # Digits jump bookmarks when no prefix is active; otherwise extend it.
        if char.isdigit():
            if self._type_ahead_buffer:
                event.stop()
                event.prevent_default()
                self._type_ahead_buffer += char
                self._jump_to_prefix(self._type_ahead_buffer)
                self._restart_type_ahead_timer()
            return

        # Printable characters start or extend the type-ahead prefix.
        event.stop()
        event.prevent_default()
        self._type_ahead_buffer += char.lower()
        self._jump_to_prefix(self._type_ahead_buffer)
        self._restart_type_ahead_timer()

    def _make_entry(self, record):
        screen = self.screen
        multi_select = getattr(screen, "multi_select", False)
        if multi_select or getattr(screen, "context", "") == "character_import":
            selected = (
                record.location in getattr(screen, "_selected_paths", set())
                if multi_select
                else record.location == getattr(screen, "_selected_path", None)
            )
            return SelectableDirectoryEntry(
                record.location, self._entry_styles, selected, record=record
            )
        return FormattedDirectoryEntry(
            record.location, self._entry_styles, record=record
        )

    def _notify_listing(self):
        super()._notify_listing()
        self.post_message(
            self.SearchCountChanged(
                self, len(self._display_records), self.search_filter.strip().lower()
            )
        )
        self.post_message(self.FilterHiddenCountChanged(self, self._filter_hidden))

    def _on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Select-only (task-430 AC#2): a single-click / OptionSelected
        highlights and, for a file, fills the filename input; it never
        auto-navigates a directory (opening is a separate action).
        """
        event.stop()
        option = event.option
        if not isinstance(option, DirectoryEntry):
            return
        if not is_dir(option.location):
            # File: keep the existing fill-filename behavior.
            self.post_message(self.Selected(self, option.location))
        # Directory: do nothing here -- highlight already moved; opening is
        # action_open_highlighted (Enter / double-click / Go).

    def action_open_highlighted(self) -> None:
        """Open the highlighted entry: descend a directory, or return a file."""
        if self.highlighted is None:
            return
        try:
            option = self.get_option_at_index(self.highlighted)
        except Exception:
            # ``highlighted`` can be stale (non-None but out of range) while the
            # option list repopulates asynchronously; Textual's OptionList then
            # raises ``OptionDoesNotExist`` (an ``OptionListError``, NOT an
            # ``IndexError``/``LookupError``). A mistimed Enter / double-click
            # must be a no-op, not crash the picker -- match the broad guard the
            # same lookup uses in ``_repopulate_display``.
            return
        if not isinstance(option, DirectoryEntry):
            return
        if is_dir(option.location):
            self._location = option.location.resolve()  # descend (vendored path)
        else:
            self.post_message(self.OpenFile(self, option.location))

    def on_click(self, event: events.Click) -> None:
        """Open the highlighted entry on a double-click (mouse roughly equals Enter).

        Args:
            event: The click event; ``event.chain`` distinguishes a single click
                (1) from a double click (>= 2).
        """
        if getattr(event, "chain", 1) >= 2:
            index = self._current_clicked_index(event)
            if index is not None:
                self._interaction_serial += 1
                self.highlighted = index
                self.action_open_highlighted()


# Keep the established public name while exposing the clearer state-owning name.
SearchableDirectoryNavigation = EnhancedDirectoryNavigation


class EnhancedFileDialog(BaseFileDialog):
    """Enhanced file picker with keyboard shortcuts, recent files, breadcrumbs, bookmarks, and search"""

    DEFAULT_CSS = (
        BaseFileDialog.DEFAULT_CSS
        + """
    .hidden {
        display: none;
    }

    EnhancedFileDialog Dialog {
        height: 95%;
        width: 95%;
        border-title-align: center;
        border-title-style: bold;
    }

    #dialog-body {
        height: 1fr;
        width: 1fr;
    }

    #filepicker-sidebar {
        width: 28;
        height: 1fr;
        border-right: solid $surface-lighten-2;
        background: $surface;
        display: none;
    }

    #filepicker-main {
        width: 1fr;
        height: 1fr;
    }

    #file-list-container {
        width: 1fr;
        height: 1fr;
    }

    #file-list-pane {
        width: 1fr;
        height: 1fr;
    }

    EnhancedFileDialog #file-list-header {
        height: auto;
        min-height: 1;
        padding: 0 1 0 2;
        color: $text-muted;
        text-style: bold;
        background: $surface;
        border-bottom: solid $surface-lighten-2;
    }

    #recent-locations, #bookmarks-panel {
        height: 1fr;
        border: none;
        background: $surface;
        padding: 0 1;
    }

    #recent-list, #bookmarks-list {
        height: 1fr;
        background: $surface;
    }

    .recent-item, .bookmark-item {
        padding: 0 1;
    }

    .empty-state {
        color: $text-muted;
        text-style: italic;
    }

    EnhancedFileDialog #bookmarks-list {
        height: 1fr;
        overflow-y: auto;
    }

    EnhancedFileDialog #bookmarks-list ListItem {
        height: 3;
        margin: 0;
        padding: 0 1;
    }

    .bookmark-item {
        padding: 0 1;
        height: 3;
        overflow: hidden;
    }

    .bookmark-item-icon {
        margin-right: 1;
    }

    .bookmarks-header {
        height: 2;
        padding: 0 1;
    }

    .bookmark-button, #add-bookmark {
        min-width: 1;
        width: 3;
        height: 1;
        margin: 0;
        padding: 0;
        text-align: center;
    }

    .bookmark-container {
        width: 100%;
        height: 3;
        align: left middle;
    }

    #current_path_display {
        display: none;
    }

    EnhancedFileDialog #path-breadcrumbs {
        height: 3;
        min-height: 3;
        padding: 0 1;
        margin-bottom: 1;
        background: $surface;
        border-bottom: tall $primary-lighten-1;
        align: center middle;
    }

    EnhancedFileDialog #path-breadcrumbs .breadcrumb-btn {
        min-width: 0;
        padding: 0 1;
        margin: 0;
        height: 1;
        background: transparent;
        border: none;
        color: $text;
        text-style: none;
    }

    EnhancedFileDialog #path-breadcrumbs .breadcrumb-btn:hover {
        background: $primary 20%;
        text-style: underline;
    }

    EnhancedFileDialog #path-breadcrumbs .breadcrumb-separator {
        margin: 0;
        padding: 0 1;
        color: $text-muted;
    }

    EnhancedFileDialog #path-breadcrumbs .breadcrumb-ellipsis {
        color: $text-disabled;
        padding: 0;
    }

    EnhancedFileDialog #path-input-container {
        height: 3;
        padding: 0 1;
    }

    EnhancedFileDialog #path-input {
        width: 1fr;
    }

    EnhancedFileDialog #go-to-path,
    EnhancedFileDialog #cancel-path-input {
        min-width: 7;
    }

    .search-active {
        border-title-style: bold;
        border-title-color: $warning;
    }

    .section-title {
        width: 1fr;
        text-style: bold;
    }

    .shortcut-hints {
        height: auto;
        min-height: 1;
        padding: 0 1;
        color: $text-muted;
        background: $surface-darken-1;
        text-align: center;
        text-style: italic;
    }

    .shortcut-hints.collapsed {
        text-align: right;
        text-style: none;
    }

    #select {
        background: $primary;
        color: $text;
        text-style: bold;
    }

    EnhancedFileDialog #error-line {
        height: auto;
        min-height: 1;
        padding: 0 1;
        color: $error;
        text-style: bold;
        display: none;
    }

    EnhancedFileDialog EnhancedDirectoryNavigation > .option-list--option-highlighted {
        background: $primary 30%;
        color: $text;
        text-style: bold;
    }

    EnhancedFileDialog EnhancedDirectoryNavigation:focus > .option-list--option-highlighted {
        background: $primary 50%;
        color: $text;
        text-style: bold;
    }

    EnhancedFileDialog #search-status {
        width: auto;
        min-width: 10;
        padding: 0 1;
        color: $text-muted;
        text-align: right;
        content-align: center middle;
    }

    EnhancedFileDialog #search-no-match {
        height: auto;
        padding: 1;
        color: $text-muted;
        text-style: italic;
        text-align: center;
    }

    EnhancedFileDialog #filter-hidden-notice {
        height: auto;
        padding: 1;
        color: $text-muted;
        text-style: italic;
        text-align: center;
    }

    EnhancedFileDialog #multi-select-info {
        height: auto;
        min-height: 1;
        padding: 0 1;
        color: $text-muted;
        text-align: right;
        display: none;
    }
    """
    )

    BINDINGS = [
        Binding("ctrl+b", "toggle_bookmarks", "Show bookmarks"),
        Binding("question_mark", "toggle_hints", "Toggle shortcuts"),
        # Overrides FileSystemPickerScreen's default Escape -> dismiss(None)
        # binding (base_dialog.py) so Escape closes the topmost open overlay
        # first (path bar / search / recent / bookmarks) and only dismisses
        # the picker once none are open (task-430 AC#4). Textual's binding
        # merge walks the MRO base-to-derived and lets the most-derived
        # class's binding for a given key win, so this fully replaces the
        # base binding -- no handler suppression needed (unlike message
        # dispatch, see ``_SUPPRESSED_BASE_HANDLERS`` below).
        Binding("escape", "smart_dismiss", "Close", show=False),
        *[
            Binding(str(n), f"jump_bookmark('{n}')", f"Bookmark {n}", show=False)
            for n in range(1, 10)
        ],
    ]

    SAFE_MODAL_CONTENT = "#enhanced-file-dialog"

    show_bookmarks = reactive(False)
    show_hints = reactive(True)

    # Base class handlers that this subclass replaces. Textual dispatches
    # decorated handlers from the whole MRO, so simply renaming the subclass
    # methods and adding no-op overrides is not enough to stop the base
    # implementations from firing. ``_get_dispatch_methods`` filters them out.
    _SUPPRESSED_BASE_HANDLERS = {
        BaseFileDialog._select_file,
        BaseFileDialog._confirm_file,
        FileSystemPickerScreen._on_breadcrumb_click,
        FileSystemPickerScreen._on_clear_search,
        FileSystemPickerScreen._on_directory_changed,
        FileSystemPickerScreen._on_path_input_submit,
        FileSystemPickerScreen._cancel,
    }

    def _get_dispatch_methods(self, method_name: str, message: Message):
        """Yield dispatch methods, skipping base handlers we replace."""
        for cls, method in super()._get_dispatch_methods(method_name, message):
            if method.__func__ in self._SUPPRESSED_BASE_HANDLERS:
                continue
            yield cls, method

    def __init__(
        self,
        location: Union[str, Path] = ".",
        title: str = "",
        select_button: str = "",
        cancel_button: str = "",
        *,
        filters: Optional[Union[Filters, List[str], Tuple[str, ...]]] = None,
        default_file: Optional[Union[str, Path]] = None,
        context: str = "default",
        multi_select: bool = False,
        remember_location: bool = True,
        preserve_selected_path: bool = False,
        id: Optional[str] = None,
        classes: Optional[str] = None,
        name: Optional[str] = None,
    ):
        # ``BaseFileDialog`` does not accept Textual screen kwargs such as
        # ``id`` or ``classes``; apply them manually after the base init.
        # Normalize legacy list/tuple filters to a Filters instance so the
        # dialog can safely read ``self.filters.selections`` during compose.
        filters = self._normalize_filters(filters)
        self.context = context
        self._remember_location = remember_location
        self._preserve_selected_path = preserve_selected_path
        remembered_directory = self._get_last_directory() if remember_location else None
        caller_location = Path(location)
        effective_location: Union[str, Path]
        if caller_location == Path("."):
            effective_location = resolve_file_picker_start(
                context,
                remembered_directory,
                home=Path.home(),
            )
        else:
            effective_location = location
        super().__init__(
            effective_location,
            title,
            select_button,
            cancel_button,
            filters=filters,
            default_file=default_file,
        )
        # The base class stores filters internally as ``_filters``; expose the
        # normalized value as ``self.filters`` for the input bar and callers.
        self.filters = filters
        if id is not None:
            self.id = id
        if classes is not None:
            self.classes = classes
        if name is not None:
            self.name = name
        self.context = context
        self.multi_select = multi_select
        self._selected_paths: set[Path] = set()
        self._selected_path: Optional[Path] = None
        self.recent_locations = RecentLocations(context=context)
        self.bookmarks_manager = BookmarksManager(context=context)
        self._last_directory = remembered_directory

    @staticmethod
    def _normalize_filters(
        filters: Optional[Union[Filters, List[str], Tuple[str, ...]]],
    ) -> Optional[Filters]:
        """Convert legacy list/tuple filters into a ``Filters`` instance.

        Args:
            filters: A ``Filters`` collection, an iterable of glob strings, or
                ``None``.

        Returns:
            A ``Filters`` instance or ``None``.
        """
        if filters is None or isinstance(filters, Filters):
            return filters
        patterns = list(filters)
        if not patterns:
            return None
        return Filters(("Filtered files", _make_glob_filter(patterns)))

    def _get_last_directory(self) -> Optional[Path]:
        """Get the last used directory for this context"""
        try:
            last_dir = get_cli_setting("filepicker", f"last_dir_{self.context}", None)
            if last_dir and Path(last_dir).is_dir():
                return Path(last_dir)
        except Exception:
            pass
        return None

    def _persist_recent_and_last_directory(
        self, last_directory: Optional[Path]
    ) -> None:
        """Persist recent-locations and the last directory as ONE deferred write.

        task-15470: this used to be two separate concerns, both firing a
        full config.toml read+atomic-rewrite+cache-reload straight on the
        event loop -- ``RecentLocations.add()`` persisted synchronously as
        part of its own body (called from ``_add_to_recent`` on every
        navigation, and from ``dismiss`` on every confirm), and
        ``_save_last_directory`` did the same for the last-dir key
        immediately next to it. Deferring only the last-dir half (the
        first task-15470 pass) left the recent-locations write still
        firing inline right beside it, neutering the fix for this click
        path entirely (review round). Both callers now update
        ``self.recent_locations`` in memory only (``persist=False``) and
        hand off here, which does both writes as one atomic
        ``save_settings_to_cli_config`` mutation instead of two separate
        ones. ``EnhancedFileDialog`` is a ``ModalScreen``, so
        ``self.app``/``run_worker`` are always available while it is open;
        app ownership keeps dismissal from cancelling the pending write.
        """
        section_values: dict[str, dict[str, object]] = {
            "filepicker": {
                f"recent_{self.context}": self.recent_locations.get_recent(),
            }
        }
        if last_directory is not None:
            dir_path = (
                last_directory if last_directory.is_dir() else last_directory.parent
            )
            section_values["filepicker"][f"last_dir_{self.context}"] = str(dir_path)

        def persist() -> None:
            try:
                save_settings_to_cli_config(section_values)
            except Exception as e:
                logger.error(
                    "Failed to persist file-picker recent/last-dir state: {}",
                    type(e).__name__,
                )

        self.app.run_worker(
            persist,
            thread=True,
            exit_on_error=False,
            group="file-picker-persist",
        )

    def compose(self) -> ComposeResult:
        """Compose the enhanced file picker UI.

        The base ``FileSystemPickerScreen`` (defined in
        ``Third_Party/textual_fspicker/base_dialog.py``) does not expose any
        compositional hooks for adding a bookmarks panel or for replacing its
        ``DirectoryNavigation`` with a search-aware subclass. To keep the
        enhancement isolated in this file, we deliberately mirror the base
        layout here and inject the extra widgets at the documented IDs.
        """
        from ..Third_Party.textual_fspicker.base_dialog import Dialog, InputBar
        from ..Third_Party.textual_fspicker.parts import DriveNavigation

        with Dialog(id="enhanced-file-dialog") as dialog:
            # TASK-34401: a str border title parses as markup; the caller's
            # title can quote a user or imported name, so paint it literally.
            dialog.border_title = Text(str(self._title))

            with Horizontal(id="dialog-body"):
                # Sidebar for bookmarks/recent (hidden by default)
                with VerticalScroll(id="filepicker-sidebar"):
                    with VerticalScroll(id="recent-locations"):
                        yield Label("📋 Recent", classes="section-title")
                        yield ListView(id="recent-list")

                    with VerticalScroll(id="bookmarks-panel"):
                        with Horizontal(classes="bookmarks-header"):
                            yield Label("⭐ Bookmarks", classes="section-title")
                            yield Button(
                                "➕", id="add-bookmark", classes="bookmark-button"
                            )
                        yield ListView(id="bookmarks-list")

                with Vertical(id="filepicker-main"):
                    # Path display (kept for base on_mount, hidden visually)
                    yield Label(id="current_path_display", markup=False)
                    with Horizontal(id="path-breadcrumbs"):
                        pass

                    # Path input field (hidden by default, shown with Ctrl+L)
                    with Horizontal(id="path-input-container", classes="hidden"):
                        yield PathInput(placeholder="Enter path...", id="path-input")
                        yield Button("Go", id="go-to-path", variant="primary")
                        yield Button(
                            "Cancel", id="cancel-path-input", variant="default"
                        )

                    # Search container (hidden by default)
                    with Horizontal(id="search-container"):
                        yield Input(placeholder="Search files...", id="search-input")
                        yield Button("Clear", id="clear-search", variant="default")
                        yield Label("", id="search-status")

                    # Shown when a search returns no results.
                    yield Static("", id="search-no-match", classes="hidden")

                    # Shown when the active file filter excludes entries (task-431 AC#2).
                    yield Static("", id="filter-hidden-notice", classes="hidden")

                    # Multi-select status (visible only in multi-select mode).
                    yield Static("", id="multi-select-info")

                    yield from self._listing_controls()

                    # Main directory navigation
                    with Horizontal(id="file-list-container"):
                        if sys.platform == "win32":
                            yield DriveNavigation(self._location)
                        with Vertical(id="file-list-pane"):
                            yield Static(
                                self._file_list_header(), id="file-list-header"
                            )
                            yield SearchableDirectoryNavigation(self._location)

                    yield Static(
                        "",
                        id="shortcut-hints",
                        classes="shortcut-hints",
                    )

                    # Dedicated error line above the input bar.
                    # Literal: errors quote typed paths and OS error text.
                    yield Static("", id="error-line", markup=False)

                    # Input bar with buttons
                    with InputBar():
                        yield from self._input_bar()
                        select_button = Button(
                            self._label(self._select_button, "Select"),
                            id="select",
                            variant="primary",
                        )
                        if self.context == "character_import":
                            # Roleplay's one Import picker takes every
                            # Roleplay format (frame slice B2b), so the copy
                            # names no kind.
                            select_button.tooltip = "Import the selected file."
                        yield select_button
                        cancel_button = Button(
                            self._label(self._cancel_button, "Cancel"),
                            id="cancel",
                            variant="default",
                        )
                        if self.context == "character_import":
                            cancel_button.tooltip = "Close without importing."
                        yield cancel_button

        # task-32606 deliberately does NOT yield a `Footer` here, although
        # the vendored base does and `EnhancedSelectDirectory` therefore
        # keeps showing the HOST screen's chips through the translucent
        # modal. A screen-docked footer takes the bottom terminal row, and
        # this dialog is `height: 95%` (the vendored one is 80%): at the
        # 60x24 these pickers are pinned at, adding it pushed the selection
        # marker off the bottom of the character-import picker and turned
        # three existing size pins red
        # (`test_file_picker_action_tooltips.py`,
        # `test_file_picker_progressive.py`). Giving this family the chips
        # needs a layout answer for that row, not one more `yield`.

    def on_mount(self) -> None:
        """Initialize the dialog on mount.

        No ``super().on_mount()``: Textual's dispatcher already invokes
        ``FileSystemPickerScreen.on_mount`` separately for this Mount event
        (it walks the whole MRO -- see
        ``Third_Party/textual_fspicker/base_dialog.py``'s
        ``_focus_initial_widget`` docstring for the same contract, and
        ``BaseAppScreen.on_mount``'s docstring for the general rule). This
        method's own work -- the bookmarks list and panel visibility -- reads
        only state already available at compose time (``#path-breadcrumbs``
        / ``#recent-list`` existing is a compose-time fact, not something the
        base's ``on_mount`` produces), so it does not need the base's
        ``on_mount`` to have run first.

        Hidden panels rely on inline ``styles.display`` rather than CSS
        ``display: none`` rules because the vendored base selectors do not
        reliably override container defaults in this subclass.
        """
        self._update_bookmarks_list()
        self._update_bookmark_button_state(
            self.query_one(SearchableDirectoryNavigation).location
        )
        try:
            self.query_one("#path-input-container").styles.display = "none"
            self.query_one("#search-container").styles.display = "none"
            self.query_one("#recent-locations").styles.display = "none"
            self.query_one("#bookmarks-panel").styles.display = "none"
            self.query_one("#filepicker-sidebar").styles.display = "none"
            # Breadcrumbs already show the path; the label is redundant and
            # often truncated.
            self.query_one("#current_path_display").styles.display = "none"
            self.watch_show_hints(self.show_hints)
            if self.multi_select:
                self.query_one("#multi-select-info").styles.display = "block"
                self._update_multi_select_ui()
        except Exception:
            pass

    def _sync_sidebar(self) -> None:
        """Show the sidebar if either panel is open, otherwise hide it."""
        try:
            sidebar = self.query_one("#filepicker-sidebar")
            sidebar.styles.display = (
                "block" if self.show_recent or self.show_bookmarks else "none"
            )
        except Exception:
            pass

    def watch_show_recent(self, show: bool) -> None:
        """Toggle recent locations visibility."""
        try:
            self.query_one("#recent-locations").styles.display = (
                "block" if show else "none"
            )
            if show:
                self.show_bookmarks = False
            self._sync_sidebar()
        except Exception:
            pass

    def action_show_recent(self) -> None:
        """Toggle the recent locations panel (explicit override)."""
        self.show_recent = not self.show_recent

    def watch_show_bookmarks(self, show: bool) -> None:
        """Toggle bookmarks panel visibility."""
        try:
            self.query_one("#bookmarks-panel").styles.display = (
                "block" if show else "none"
            )
            if show:
                self.show_recent = False
            self._sync_sidebar()
        except Exception:
            pass

    def watch_search_active(self, active: bool) -> None:
        """Toggle search container visibility."""
        try:
            self.query_one("#search-container").styles.display = (
                "block" if active else "none"
            )
            if active:
                self.query_one("#search-input", Input).focus()
        except Exception:
            pass

    def _shortcut_hint_text(self) -> str:
        """Full shortcut-hint text shown when the footer is expanded."""
        select_hint = self._label(self._select_button, "Select")
        hints = [
            "Ctrl+B Bookmarks",
            "Ctrl+R Recent",
            "Ctrl+F Search",
            "Ctrl+L Path",
            "1-9 Jump",
        ]
        if self.multi_select:
            hints.append("Space Toggle")
        hints.extend([f"Enter {select_hint}", "Esc Cancel", "? Hide"])
        return "  ".join(hints)

    def watch_show_hints(self, show: bool) -> None:
        """Expand or collapse the shortcut-hints footer."""
        try:
            hints = self.query_one("#shortcut-hints", Static)
            if show:
                hints.update(self._shortcut_hint_text())
                hints.remove_class("collapsed")
            else:
                hints.update("? Show shortcuts")
                hints.add_class("collapsed")
        except Exception:
            pass

    def action_toggle_hints(self) -> None:
        """Toggle the shortcut-hints footer."""
        self.show_hints = not self.show_hints

    def action_focus_path_input(self) -> None:
        """Toggle and focus the path input field."""
        try:
            path_container = self.query_one("#path-input-container")
            path_input = self.query_one("#path-input", Input)
            if path_container.styles.display == "none":
                path_container.styles.display = "block"
                path_input.value = str(
                    self.query_one(SearchableDirectoryNavigation).location
                )
                path_input.focus()
                path_input.selection = (0, len(path_input.value))
            else:
                path_container.styles.display = "none"
                self.query_one(SearchableDirectoryNavigation).focus()
        except Exception as e:
            self.notify(
                f"Error toggling path input: {e}",
                severity="error",
                timeout=2,
                markup=False,
            )

    @on(Button.Pressed, "#go-to-path")
    @on(Input.Submitted, "#path-input")
    def _on_path_input_submit(self, event=None) -> None:
        """Handle Ctrl+L path-bar submission (task-430 AC#3).

        The vendored ``FileSystemPickerScreen._on_path_input_submit``
        (``base_dialog.py``, suppressed via ``_SUPPRESSED_BASE_HANDLERS``
        above -- Textual dispatches ``@on``-decorated handlers from every
        class in the MRO, so overriding this method alone would not stop
        the base implementation from also firing) always navigates to a
        typed path's *parent* directory, silently dropping the filename for
        files. This override keeps that "cd" behavior for directories but,
        for an existing file, confirms and returns it instead.
        """
        try:
            path_input = self.query_one("#path-input", Input)
            path_str = path_input.value.strip()

            if not path_str:
                return

            # This is a *local* file picker: the user navigates their own
            # filesystem, so ``~/`` (home) and ``../..`` (parents) are
            # legitimate here -- ``validate_path_simple`` would reject both and
            # break navigation (it also refused shell metacharacters such as
            # ``;`` until TASK-38227). The one input that is never a valid
            # path is a NUL byte, so reject that explicitly (before any ``Path``
            # call, which would otherwise raise a bare ValueError).
            if "\x00" in path_str:
                self.notify(
                    "Path cannot contain null characters.",
                    severity="error",
                    timeout=3,
                )
                return

            if path_str.startswith("~"):
                path = Path(path_str).expanduser()
            else:
                path = Path(path_str)

            if not path.is_absolute():
                path = self.query_one(SearchableDirectoryNavigation).location / path

            if not self._preserve_selected_path or self.multi_select:
                path = path.resolve()

            if not path.exists():
                self.notify(
                    f"Path does not exist: {path}",
                    severity="error",
                    timeout=3,
                    markup=False,
                )
                return

            if path.is_dir():
                # Directory: keep the vendored "cd" behavior.
                self.query_one(SearchableDirectoryNavigation).location = path
                self.action_focus_path_input()  # close the bar; refocuses the nav
                return

            # Existing file: confirm/return it (task-430 AC#3) instead of
            # cd'ing to its parent and dropping the filename.
            self.action_focus_path_input()  # close the bar first

            if self.multi_select:
                self._toggle_path_selection(path)
                return

            try:
                file_name = self.query_one("#filename-input", Input)
            except Exception:
                return
            file_name.value = str(path)
            self._confirm_single()

        except Exception as e:
            self.notify(
                f"Error navigating to path: {e}",
                severity="error",
                timeout=3,
                markup=False,
            )

    def action_smart_dismiss(self) -> None:
        """Close the topmost open overlay; dismiss the picker only when none
        are open (task-430 AC#4).

        Priority: path bar -> search -> recent -> bookmarks -> dismiss. Each
        branch reuses the overlay's real close path rather than duplicating
        its logic.
        """
        try:
            path_open = self.query_one("#path-input-container").styles.display != "none"
        except Exception:
            path_open = False
        if path_open:
            self.action_focus_path_input()
            return

        if self.search_active:
            self._close_search_overlay()
            return

        if self.show_recent:
            self.show_recent = False
            return

        if self.show_bookmarks:
            self.show_bookmarks = False
            return

        self.dismiss_safe_once(None)

    @on(Button.Pressed, "#cancel")
    async def _cancel_safe(self, event: Button.Pressed) -> None:
        """Route the visible Cancel button through terminal safe dismissal."""
        event.stop()
        await self.request_safe_cancel(source="visible")

    def _select_file(self, event: DirectoryNavigation.Selected) -> None:
        """No-op override of ``BaseFileDialog._select_file``.

        The real selection handling happens in ``_on_select_file``. The base
        decorated handler is suppressed via ``_get_dispatch_methods`` because
        Textual dispatches decorated handlers from the whole MRO; a simple
        name-shadowing override is not sufficient to stop it from firing.
        """
        pass

    @on(DirectoryNavigation.Selected)
    def _on_select_file(self, event: DirectoryNavigation.Selected) -> None:
        """Handle a file being selected in the picker.

        In multi-select mode the list selection toggles the file in the
        selected set.  In single-select mode the file name is copied into the
        filename input for editing/confirmation.
        """
        if self.multi_select:
            self._toggle_path_selection(event.path)
            return

        if self.context == "character_import":
            self._selected_path = event.path
            try:
                self.query_one(EnhancedDirectoryNavigation).refresh_selection_markers()
            except Exception:
                pass
        try:
            file_name = self.query_one("#filename-input", Input)
        except Exception:
            return
        file_name.value = str(event.path.name)
        file_name.focus()

    @on(SearchableDirectoryNavigation.OpenFile)
    def _on_open_file(self, event: "SearchableDirectoryNavigation.OpenFile") -> None:
        """Handle a file being opened (Enter / double-click / Go on a file).

        Unlike ``_on_select_file`` (select-only, fills the filename input),
        opening a file confirms/returns it immediately -- routed through the
        existing single-file confirm path so ``must_exist``/filter checks
        still apply.
        """
        event.stop()

        if self.multi_select:
            self._toggle_path_selection(event.path)
            return

        if self.context == "character_import":
            self._selected_path = event.path
        try:
            file_name = self.query_one("#filename-input", Input)
        except Exception:
            return
        file_name.value = str(event.path.name)
        self._confirm_single()

    def _confirm_file(self, event: Input.Submitted | Button.Pressed) -> None:
        """No-op override of ``BaseFileDialog._confirm_file``.

        The real confirmation handling happens in ``_on_confirm_file`` and
        ``_on_select_button``. The base decorated handler is suppressed via
        ``_get_dispatch_methods``.
        """
        pass

    def _confirm_single(self) -> None:
        """Confirm the single filename currently in the input box."""
        if self.multi_select:
            # Multi-select uses _confirm_multi_select; this path has no filename input.
            return

        file_name = self.query_one("#filename-input", Input)

        # Only even try and process this if there's some input.
        if not file_name.value:
            # No filename typed: if an entry is highlighted, treat Go/Select
            # like "open" (task-430 AC#2) -- descend a highlighted directory,
            # or confirm/return a highlighted file -- instead of erroring or
            # no-op'ing. ``action_open_highlighted`` already routes a file
            # through ``OpenFile`` -> ``_on_open_file`` -> this method again
            # (this time with the filename filled in), so both cases are
            # handled without duplicating the must_exist/filter checks here.
            try:
                nav = self.query_one(SearchableDirectoryNavigation)
                highlighted = nav.highlighted
                option = (
                    nav.get_option_at_index(highlighted)
                    if highlighted is not None
                    else None
                )
            except Exception:
                option = None
            if isinstance(option, DirectoryEntry):
                nav.action_open_highlighted()
                return
            self._set_error(self.ERROR_A_FILE_MUST_BE_CHOSEN)
            return

        # If it looks like the user is typing in some sort of home
        # directory path...
        try:
            if file_name.value.startswith("~"):
                # ...let's simply expand and go with that.
                chosen = MakePath.of(file_name.value).expanduser()
            else:
                # It's not a home directory path, so let's combine with the
                # location of the directory navigator widget.
                chosen = self.query_one(DirectoryNavigation).location / file_name.value
            # Callers with a no-follow admission step need the selected leaf.
            if not self._preserve_selected_path:
                chosen = chosen.resolve()
        except (RuntimeError, OSError) as error:
            self._set_error(str(error))
            return

        # If it's a directory, approach it like it's the user simply
        # doing a "cd".
        try:
            if chosen.is_dir():
                if sys.platform == "win32":
                    if drive_letter := MakePath.of(chosen).drive:
                        # Ensure DriveNavigation is present before querying
                        try:
                            from ..Third_Party.textual_fspicker.parts import (
                                DriveNavigation,
                            )

                            drive_nav = self.query_one(DriveNavigation)
                            drive_nav.drive = drive_letter
                        except Exception:  # QueryError if not present
                            pass  # Silently ignore if DriveNavigation isn't there
                self.query_one(DirectoryNavigation).location = chosen
                self.query_one(DirectoryNavigation).focus()
                file_name.value = ""
                return
        except PermissionError:
            self._set_error(self.ERROR_PERMISSION_ERROR)
            return

        # If the chosen file passes the final tests...
        if self._should_return(chosen):
            # ...return it.
            self.dismiss(result=chosen)

    def _confirm_multi_select(self) -> None:
        """Confirm a multi-select pick and return the selected files."""
        if not self._selected_paths:
            self._set_error("Select at least one file")
            return
        self.dismiss(result=list(self._selected_paths))

    @on(Input.Submitted, "#filename-input")
    def _on_confirm_file(self, event: Input.Submitted) -> None:
        """Handle Enter in the filename input.

        In single-select mode this confirms the file.  In multi-select mode a
        non-empty value adds the file to the selection and an empty value
        confirms the current selection.
        """
        event.stop()

        if not self.multi_select:
            self._confirm_single()
            return

        try:
            file_name = self.query_one("#filename-input", Input)
        except Exception:
            self._confirm_multi_select()
            return

        if not file_name.value:
            self._confirm_multi_select()
            return

        try:
            if file_name.value.startswith("~"):
                chosen = MakePath.of(file_name.value).expanduser().resolve()
            else:
                chosen = (
                    self.query_one(DirectoryNavigation).location / file_name.value
                ).resolve()
        except (RuntimeError, OSError) as error:
            self._set_error(str(error))
            return

        if self._should_return(chosen):
            self._toggle_path_selection(chosen)
            file_name.value = ""

    @on(Button.Pressed, "#select")
    def _on_select_button(self, event: Button.Pressed) -> None:
        """Handle the main select/save/open button."""
        event.stop()
        if self.multi_select:
            self._confirm_multi_select()
        else:
            self._confirm_single()

    def _toggle_path_selection(self, path: Path) -> None:
        """Add or remove a file from the multi-select set."""
        if not path.is_file():
            self.notify("Only files can be selected", severity="warning", timeout=2)
            return
        if path in self._selected_paths:
            self._selected_paths.discard(path)
        else:
            self._selected_paths.add(path)
        self._update_multi_select_ui()
        try:
            self.query_one(SearchableDirectoryNavigation).refresh_selection_markers()
        except Exception:
            pass

    def action_toggle_selection(self) -> None:
        """Toggle selection for the currently highlighted file."""
        if not self.multi_select:
            return
        nav = self.query_one(SearchableDirectoryNavigation)
        highlighted = nav.highlighted
        if highlighted is None:
            return
        option = nav.get_option_at_index(highlighted)
        self._toggle_path_selection(option.location)

    def _update_multi_select_ui(self) -> None:
        """Refresh the multi-select status label and select button."""
        if not self.multi_select:
            return
        count = len(self._selected_paths)
        try:
            info = self.query_one("#multi-select-info", Static)
            if count == 0:
                info.update("No files selected")
            elif count == 1:
                info.update("1 file selected")
            else:
                info.update(f"{count} files selected")
        except Exception:
            pass
        try:
            btn = self.query_one("#select", Button)
            base = self._label(self._select_button, "Select")
            btn.label = f"{base} ({count})" if count else base
        except Exception:
            pass

    _MAX_VISIBLE_BREADCRUMBS = 5

    def _update_breadcrumbs(self, path: Path) -> None:
        """Update breadcrumb navigation using the base container.

        Very deep paths are collapsed in the middle so the current directory
        always remains readable.
        """
        try:
            breadcrumb_container = self.query_one("#path-breadcrumbs", Horizontal)
            breadcrumb_container.remove_children()

            parts = path.parts
            max_visible = self._MAX_VISIBLE_BREADCRUMBS
            if len(parts) > max_visible:
                # Root + ellipsis + tail so the current directory is visible.
                visible_indices = [0] + list(
                    range(len(parts) - max_visible + 2, len(parts))
                )
            else:
                visible_indices = list(range(len(parts)))

            for position, i in enumerate(visible_indices):
                part = parts[i]
                # Show the root as a home-ish icon rather than a raw "/" that
                # would collide with the separator.
                label = "🏠" if part == "/" else part
                partial_path = Path(*parts[: i + 1])

                if i > 0 and i != visible_indices[position - 1] + 1:
                    breadcrumb_container.mount(
                        Label("…", classes="breadcrumb-separator breadcrumb-ellipsis")
                    )

                # TASK-34401: labels and tooltips parse markup; names are not ours.
                btn = Button(
                    escape_markup(label), variant="default", classes="breadcrumb-btn"
                )
                btn.tooltip = escape_markup(str(partial_path))
                btn.data = partial_path
                breadcrumb_container.mount(btn)

                if position < len(visible_indices) - 1:
                    breadcrumb_container.mount(
                        Label("›", classes="breadcrumb-separator")
                    )
        except Exception:
            pass

    @on(Button.Pressed, ".breadcrumb-btn")
    def _on_breadcrumb_click(self, event: Button.Pressed) -> None:
        """Navigate to the directory represented by a breadcrumb button."""
        event.stop()
        path = getattr(event.button, "data", None)
        if isinstance(path, Path) and path.exists():
            try:
                self.query_one(SearchableDirectoryNavigation).location = path
            except Exception:
                pass

    def _load_recent_locations(self) -> None:
        """Populate the recent locations list from persistent storage."""
        try:
            recent_list = self.query_one("#recent-list", ListView)
            recent_list.clear()

            recent = self.recent_locations.get_recent()
            if not recent:
                empty_item = ListItem(
                    Label(
                        "No recent files yet. Open a file to see it here.",
                        classes="recent-item empty-state",
                    )
                )
                empty_item.data = None
                recent_list.append(empty_item)
                return

            for item in recent:
                path_str = item["path"]
                name = item["name"]
                file_type = item.get("type", "file")
                icon = "📁" if file_type == "directory" else "📄"
                list_item = ListItem(
                    Label(
                        f"{icon} {name} - {path_str}",
                        classes="recent-item",
                        markup=False,
                    )
                )
                list_item.data = path_str
                recent_list.append(list_item)
        except Exception:
            pass

    def _add_to_recent(self, path: Path, file_type: str) -> None:
        """Persist a recent location and refresh the list."""
        self.recent_locations.add(path, file_type, persist=False)
        self._persist_recent_and_last_directory(path)
        self._load_recent_locations()

    def _update_bookmarks_list(self):
        """Update the bookmarks list."""
        try:
            bookmarks_list = self.query_one("#bookmarks-list", ListView)
            bookmarks_list.clear()

            bookmarks = self.bookmarks_manager.get_bookmarks()
            if not bookmarks:
                empty_item = ListItem(
                    Label(
                        "No bookmarks. Press Ctrl+D to bookmark the current directory.",
                        classes="bookmark-item empty-state",
                    )
                )
                empty_item.data = None
                bookmarks_list.append(empty_item)
                return

            for bookmark in bookmarks:
                path = bookmark["path"]
                name = bookmark["name"]
                icon = bookmark.get("icon", "📁")
                if len(name) > 15:
                    name = name[:12] + "..."
                list_item = ListItem(
                    Horizontal(
                        Label(icon, classes="bookmark-item-icon", markup=False),
                        Label(name, classes="bookmark-item", markup=False),
                        classes="bookmark-container",
                    )
                )
                list_item.data = path
                bookmarks_list.append(list_item)
        except Exception as e:
            logger.error(f"Error updating bookmarks list: {e}")

    def _update_bookmark_button_state(self, path: Path):
        """Update the bookmark button based on current directory."""
        try:
            btn = self.query_one("#add-bookmark", Button)
            if self.bookmarks_manager.is_bookmarked(path):
                btn.label = "⭐"
                btn.tooltip = "Remove bookmark"
            else:
                btn.label = "➕"
                btn.tooltip = "Add bookmark"
        except Exception:
            pass

    def _filename_placeholder(self) -> str:
        """Placeholder text for the filename input."""
        if getattr(self, "filters", None):
            return "File name (filtered by selected type)"
        return "File name"

    def _file_list_header(self) -> RenderableType:
        """Return a column header matching DirectoryEntry's layout."""
        show_selection_marker = (
            getattr(self, "multi_select", False) or self.context == "character_import"
        )
        return _ResponsiveDirectoryRow(
            marker="" if show_selection_marker else None,
            selected=False,
            icon="",
            name="Name",
            size="Size",
            modified="Modified",
        )

    def action_toggle_bookmarks(self) -> None:
        """Toggle bookmarks panel."""
        self.show_bookmarks = not self.show_bookmarks

    def action_toggle_recent(self) -> None:
        """Toggle recent locations panel (compatibility alias)."""
        self.show_recent = not self.show_recent

    def action_toggle_hidden(self) -> None:
        """Toggle showing hidden files (compatibility alias)."""
        self.query_one(SearchableDirectoryNavigation).toggle_hidden()
        self.notify("Hidden files toggled", timeout=2)

    def _action_hidden(self) -> None:
        """Override the base ``hidden`` action to use the notifying toggle."""
        self.action_toggle_hidden()

    def action_bookmark_current(self) -> None:
        """Add or remove current directory from bookmarks."""
        dir_nav = self.query_one(SearchableDirectoryNavigation)
        current_path = dir_nav.location

        if self.bookmarks_manager.is_bookmarked(current_path):
            self.bookmarks_manager.remove(current_path)
            self.notify(
                f"Removed bookmark: {current_path.name}", timeout=2, markup=False
            )
        else:
            self.bookmarks_manager.add(current_path)
            self.notify(f"Added bookmark: {current_path.name}", timeout=2, markup=False)

        self._update_bookmarks_list()
        self._update_bookmark_button_state(current_path)

    def _jump_to_bookmark(self, index: int) -> None:
        """Jump to the bookmark at ``index`` if one exists.

        Does nothing when an input field is focused so typing filenames or
        search queries is not hijacked.
        """
        focused = self.screen.focused if self.screen else None
        if isinstance(focused, Input):
            return

        bookmarks = self.bookmarks_manager.get_bookmarks()
        if 0 <= index < len(bookmarks):
            raw_path = bookmarks[index]["path"]
            try:
                path = validate_path_simple(raw_path, require_exists=True)
            except ValueError as exc:
                self.notify(
                    f"Invalid bookmark path: {exc}", severity="warning", markup=False
                )
                return
            dir_nav = self.query_one(SearchableDirectoryNavigation)
            dir_nav.location = path
            self._update_bookmark_button_state(path)
            self.notify(
                f"Jumped to: {bookmarks[index]['name']}", timeout=1, markup=False
            )

    def action_jump_bookmark(self, index: str) -> None:
        """Jump to the bookmark at the 1-based index supplied by the binding."""
        try:
            idx = int(index) - 1
        except ValueError:
            return
        self._jump_to_bookmark(idx)

    def _set_error(self, message: str = "") -> None:
        """Show or clear the dedicated error line.

        Overrides the base implementation that paints errors into the dialog's
        border subtitle, which is too easy to miss.
        """
        try:
            error_line = self.query_one("#error-line", Static)
        except Exception:
            # Fall back to the base border-subtitle behavior if the dedicated
            # line is not in the DOM.
            super()._set_error(message)
            return

        if message:
            error_line.update(message)
            error_line.styles.display = "block"
        else:
            error_line.update("")
            error_line.styles.display = "none"

    @on(DirectoryNavigation.Changed)
    def _on_directory_changed(self, event: DirectoryNavigation.Changed) -> None:
        """React to directory navigation.

        Mirrors the base handler but deliberately skips ``_add_to_recent`` so
        the config is not rewritten on every directory change. Persistence
        happens in ``dismiss`` instead.
        """
        self._set_error()
        try:
            current_path_label = self.query_one("#current_path_display", Label)
            current_path_label.update(str(event.control.location))
        except Exception:
            pass
        self._update_breadcrumbs(event.control.location)
        self._update_bookmark_button_state(event.control.location)

    @on(ListView.Selected, "#bookmarks-list")
    def handle_bookmark_selection(self, event: ListView.Selected):
        """Handle selection from bookmarks list."""
        if hasattr(event.item, "data") and event.item.data is not None:
            path = Path(event.item.data)
            if path.exists():
                dir_nav = self.query_one(SearchableDirectoryNavigation)
                dir_nav.location = path
                self.show_bookmarks = False
                self._update_bookmark_button_state(path)
            else:
                self.notify(
                    f"Path no longer exists: {path}", severity="warning", markup=False
                )

    @on(Button.Pressed, "#add-bookmark")
    def handle_bookmark_button(self, event: Button.Pressed):
        """Handle bookmark button press."""
        self.action_bookmark_current()

    def _on_clear_search(self, event: Button.Pressed) -> None:
        """No-op override of ``FileSystemPickerScreen._on_clear_search``.

        The real clear handling happens in ``_on_clear_search_enhanced``. The
        base decorated handler is suppressed via ``_get_dispatch_methods``.
        """
        pass

    @on(Button.Pressed, "#clear-search")
    def _on_clear_search_enhanced(self, event: Button.Pressed) -> None:
        """Clear the search input and reset the directory filter."""
        event.stop()
        self._close_search_overlay()

    def _close_search_overlay(self) -> None:
        """Clear and close the search overlay.

        Shared by the Clear-search button (``_on_clear_search_enhanced``)
        and ``action_smart_dismiss`` (task-430 AC#4) so Esc closes search
        the same way the button does.
        """
        try:
            search_input = self.query_one("#search-input", Input)
            search_input.value = ""
        except Exception:
            pass
        self.search_active = False
        try:
            self.query_one(SearchableDirectoryNavigation).search_filter = ""
        except Exception:
            pass

    @on(SearchableDirectoryNavigation.SearchCountChanged)
    def _on_search_count_changed(
        self, event: SearchableDirectoryNavigation.SearchCountChanged
    ) -> None:
        """Update the search status label and no-match notice."""
        try:
            status = self.query_one("#search-status", Label)
            no_match = self.query_one("#search-no-match", Static)
            if event.query:
                status.update(f"{event.count} result{'s' if event.count != 1 else ''}")
                if event.count == 0:
                    message = (
                        f"No files match '{event.query}'"
                        if event.navigation._scan_finished
                        else "No matches yet — still scanning…"
                    )
                    no_match.update(Text(message))
                    no_match.styles.display = "block"
                else:
                    no_match.styles.display = "none"
            else:
                status.update("")
                no_match.styles.display = "none"
        except Exception:
            pass

    @on(SearchableDirectoryNavigation.FilterHiddenCountChanged)
    def _on_filter_hidden_count_changed(
        self, event: SearchableDirectoryNavigation.FilterHiddenCountChanged
    ) -> None:
        """Update the 'N hidden by filter' notice (task-431 AC#2)."""
        try:
            notice = self.query_one("#filter-hidden-notice", Static)
            if event.count:
                notice.update(f"{event.count} hidden by filter")
                notice.styles.display = "block"
            else:
                notice.update("")
                notice.styles.display = "none"
        except Exception:
            pass

    @on(SearchableDirectoryNavigation.ToggleSelection)
    def _on_toggle_selection(
        self, event: SearchableDirectoryNavigation.ToggleSelection
    ) -> None:
        """Toggle selection for the currently highlighted file."""
        self.action_toggle_selection()

    def dismiss(self, result: Optional[Union[Path, List[Path]]]) -> None:
        """Override dismiss to save recent location(s) and last directory.

        task-15470 review round: this used to call ``recent_locations.add()``
        (which persisted synchronously as part of its own body) directly on
        the event loop, once per confirm -- the exact click-path config
        rewrite the audit was about, still firing here even after
        ``_save_last_directory`` (right below it) had already been deferred.
        The in-memory update stays here (cheap, no I/O); persistence for
        both recent-locations and the last directory is coalesced into one
        deferred, off-loop write via `_persist_recent_and_last_directory`.
        """
        if not self._remember_location:
            super().dismiss(result)
            return
        if self.context == "character_import":
            if isinstance(result, Path) and result.is_file():
                self.recent_locations.add(result, "file", persist=False)
                self._persist_recent_and_last_directory(result)
            super().dismiss(result)
            return
        if isinstance(result, list):
            for path in result:
                self.recent_locations.add(
                    path, "file" if path.is_file() else "directory", persist=False
                )
        elif result:
            self.recent_locations.add(
                result, "file" if result.is_file() else "directory", persist=False
            )
        # Preserves the original ordering: dir_nav.location wins when the
        # query succeeds (even for a list `result`, which never set one
        # itself), otherwise a single non-list `result` is the fallback. A
        # character import deliberately keeps that fallback so the next import
        # opens beside the selected card rather than the currently viewed path.
        last_directory: Optional[Path] = (
            result if not isinstance(result, list) and result else None
        )
        if self.context != "character_import":
            try:
                dir_nav = self.query_one(SearchableDirectoryNavigation)
                last_directory = dir_nav.location
            except Exception:
                pass

        self._persist_recent_and_last_directory(last_directory)

        super().dismiss(result)


class EnhancedFileOpen(EnhancedFileDialog):
    """Enhanced file open dialog with bookmarks and recent files"""

    ERROR_FILE_MUST_EXIST = "The file must exist"

    def __init__(
        self,
        location: Union[str, Path] = ".",
        title: str = "Open File",
        *,
        filters: Optional[Union[Filters, List[str], Tuple[str, ...]]] = None,
        must_exist: bool = True,
        multi_select: bool = False,
        context: str = "file_open",
        remember_location: bool = True,
        preserve_selected_path: bool = False,
        select_button: Optional[str] = None,
        cancel_button: str = "Cancel",
        id: Optional[str] = None,
        classes: Optional[str] = None,
        name: Optional[str] = None,
    ):
        effective_select_button = select_button
        if effective_select_button is None:
            effective_select_button = (
                "Import" if context == "character_import" else "Open"
            )
        super().__init__(
            location=location,
            title=title,
            select_button=effective_select_button,
            cancel_button=cancel_button,
            filters=filters,
            context=context,
            multi_select=multi_select,
            remember_location=remember_location,
            preserve_selected_path=preserve_selected_path,
            id=id,
            classes=classes,
            name=name,
        )
        self.must_exist = must_exist
        self.multi_select = multi_select

    def _should_return(self, candidate: Path) -> bool:
        """Final check on a picked file before returning it."""
        if self.must_exist and not candidate.exists():
            self._set_error(self.ERROR_FILE_MUST_EXIST)
            return False
        return True

    def _input_bar(self) -> ComposeResult:
        """Provide input widgets for file selection"""
        from ..Utils.prune_safe_select import PruneSafeSelect

        if not self.multi_select:
            yield PathInput(
                placeholder=self._filename_placeholder(), id="filename-input"
            )
        if self.filters:
            yield PruneSafeSelect(
                self.filters.selections, prompt="File type", value=0, id="file-filter"
            )


class EnhancedFileSave(EnhancedFileDialog):
    """Enhanced file save dialog with bookmarks and recent files"""

    def __init__(
        self,
        location: Union[str, Path] = ".",
        title: str = "Save File",
        *,
        filters: Optional[Union[Filters, List[str], Tuple[str, ...]]] = None,
        default_filename: str = "",
        context: str = "file_save",
        select_button: str = "Save",
        cancel_button: str = "Cancel",
        id: Optional[str] = None,
        classes: Optional[str] = None,
        name: Optional[str] = None,
    ):
        super().__init__(
            location=location,
            title=title,
            select_button=select_button,
            cancel_button=cancel_button,
            filters=filters,
            default_file=default_filename,
            context=context,
            id=id,
            classes=classes,
            name=name,
        )
        self.default_filename = default_filename

    def _input_bar(self) -> ComposeResult:
        """Provide input widgets for file saving"""
        from ..Utils.prune_safe_select import PruneSafeSelect

        yield PathInput(
            value=self.default_filename,
            placeholder=self._filename_placeholder(),
            id="filename-input",
        )
        if self.filters:
            yield PruneSafeSelect(
                self.filters.selections, prompt="File type", value=0, id="file-filter"
            )


class EnhancedSelectDirectory(EnhancedFileDialog):
    """Enhanced directory selection dialog.

    Mirrors the vendored ``SelectDirectory`` contract -- a directory-only
    listing whose select button returns the directory currently viewed --
    on the ``EnhancedFileDialog`` chrome (breadcrumbs, search, bookmarks,
    hints, per-context remembered start directory), so screens that use the
    enhanced family everywhere keep a single picker look (TASK-16477).
    """

    RETURNS_A_FOLDER = True
    """Directory-only, so it opens on its "Folder path" field (task-32606)."""

    # The file-flow select button would query the (absent) filename input;
    # this dialog replaces it with the viewed-directory confirm below.
    _SUPPRESSED_BASE_HANDLERS = {
        *EnhancedFileDialog._SUPPRESSED_BASE_HANDLERS,
        EnhancedFileDialog._on_select_button,
    }

    def __init__(
        self,
        location: Union[str, Path] = ".",
        title: str = "Select directory",
        *,
        select_button: str = "Select",
        cancel_button: str = "Cancel",
        context: str = "directory_select",
        id: Optional[str] = None,
        classes: Optional[str] = None,
        name: Optional[str] = None,
    ):
        """Initialise the directory selection dialog.

        Args:
            location: Optional starting location; ``"."`` resolves through
                the per-context remembered start directory.
            title: Dialog title.
            select_button: Label for the confirm button.
            cancel_button: Label for the cancel button.
            context: Persistence context key (last-dir / recents).
            id: Optional Textual widget id.
            classes: Optional Textual widget classes.
            name: Optional Textual widget name.

        Notes:
            Directory picking never takes file filters or multi-select;
            both are fixed off by this constructor.
        """
        super().__init__(
            location=location,
            title=title,
            select_button=select_button,
            cancel_button=cancel_button,
            filters=None,
            context=context,
            multi_select=False,
            id=id,
            classes=classes,
            name=name,
        )

    def on_mount(self) -> None:
        """Restrict the listing to directories once the DOM is ready.

        The MRO walk still invokes ``EnhancedFileDialog.on_mount`` and
        ``FileSystemPickerScreen.on_mount`` (breadcrumb init) for this Mount
        event; see ``EnhancedFileDialog.on_mount``'s docstring.
        """
        nav = self.query_one(SearchableDirectoryNavigation)
        nav.show_files = False
        self._sync_dir_path_input(nav.location)

    def _input_bar(self) -> ComposeResult:
        """Provide the labelled path input for direct navigation.

        AC#2 (task-32122): a persistent "Folder path" label, not just a
        placeholder that vanishes the moment the user types.
        """
        from textual.widgets import Label

        yield Label("Folder path:", id="dir-path-label")
        # `PathInput`: `_sync_dir_path_input` pre-fills this with the
        # browsed directory on mount and on every navigation, so the click
        # that focuses it must select that value (task-32251).
        yield PathInput(id="dir-path-input", placeholder="Type path or select below")

    def _dir_nav(self) -> SearchableDirectoryNavigation:
        return self.query_one(SearchableDirectoryNavigation)

    def _sync_dir_path_input(self, location: Path) -> None:
        try:
            self.query_one("#dir-path-input", Input).value = str(location)
        except Exception:
            pass

    def _shortcut_hint_text(self) -> str:
        """Directory-mode hints: Enter descends, the select button confirms."""
        select_hint = self._label(self._select_button, "Select")
        hints = [
            "Ctrl+B Bookmarks",
            "Ctrl+R Recent",
            "Ctrl+F Search",
            "Ctrl+L Path",
            "1-9 Jump",
            "Enter Open",
            f"{select_hint} use this folder",
            "Esc Cancel",
            "? Hide",
        ]
        return "  ".join(hints)

    @on(DirectoryNavigation.Changed)
    def _sync_dir_path_on_nav_change(self, event: DirectoryNavigation.Changed) -> None:
        """Keep the path input in step with breadcrumb navigation."""
        self._sync_dir_path_input(event.control.location)

    @on(Input.Submitted, "#dir-path-input")
    def _on_dir_path_submit(self, event: Input.Submitted) -> None:
        """Navigate to the typed path, mirroring the vendored dialog.

        Validation mirrors ``_on_path_input_submit`` (the Ctrl+L bar):
        a local file picker navigates the user's own filesystem, so
        ``validate_path_simple`` is deliberately NOT applied here -- it
        rejects legitimate ``~/`` and ``../..`` path segments (and, until
        TASK-38227, shell metacharacters) and would break navigation. The
        one input that is never
        a valid path (a NUL byte) is rejected explicitly before any
        ``Path`` construction, which would otherwise raise a bare
        ``ValueError`` out of this handler (Qodo review, TASK-16478).
        """
        event.stop()
        value = event.value.strip()
        if not value:
            return
        result = resolve_typed_directory(value, self._dir_nav().location)
        if isinstance(result, Path):
            self._dir_nav().location = result
            return
        self._set_error(result)
        self.query_one("#dir-path-input", Input).focus()

    @on(Button.Pressed, "#select")
    def _select_viewed_directory(self, event: Button.Pressed) -> None:
        """Return the typed directory, resolving it before the browsed one.

        Used to always return ``_dir_nav().location`` -- the directory
        merely being browsed -- silently discarding a path the user typed
        but never pressed Enter on (task-32122 AC#1). Resolving the field
        first, with an empty field falling back to the browsed directory
        (``resolve_typed_directory``'s own empty-value behavior, matching
        ``_sync_dir_path_input`` keeping the field in step with
        navigation), keeps the no-typing case unchanged.
        """
        event.stop()
        value = self.query_one("#dir-path-input", Input).value
        result = resolve_typed_directory(value, self._dir_nav().location)
        if isinstance(result, Path):
            self.dismiss(result=result)
            return
        self._set_error(result)
        self.query_one("#dir-path-input", Input).focus()
