"""The app-integrated base dialog code for the other picker dialogs.

This vendored fork intentionally uses the application's safe-modal contract and
therefore requires a small patch when syncing from or extracting to upstream.
"""

##############################################################################
# Backward compatibility.
from __future__ import annotations

##############################################################################
# Python imports.
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, TypeAlias, Union

##############################################################################
# Third-party imports.
from rich.console import RenderableType
from rich.table import Table
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Event, Mount
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Label,
    Input,
    ListView,
    ListItem,
    Static,
    Select,
)

##############################################################################
# Local imports.
from ...Widgets.modal_dismissal import SafeModalDismissMixin
from ...Utils.prune_safe_select import PruneSafeSelect
from ...Utils.input_validation import (
    escape_markup,
    validate_file_picker_sort_direction,
    validate_file_picker_sort_key,
)
from .parts import DirectoryNavigation, DriveNavigation
from .parts.progressive_directory_navigation import SORT_OPTIONS
from .path_maker import MakePath


##############################################################################
def resolve_default_location(location: Union[str, Path]) -> Union[str, Path]:
    """Swap the bare "." default for the user's home directory.

    A raw ``FileSystemPickerScreen`` subclass with no other location logic
    of its own (``FileOpen``, ``SelectDirectory``) otherwise opens wherever
    the process happened to be launched from -- an implementation detail
    no user picked (task-32122 Step 4: "Import once" opened at the process
    cwd). Scoped to those two callers rather than ``FileSystemPickerScreen.
    __init__`` itself: ``EnhancedFileDialog`` already resolves its own
    start location (a per-context remembered directory, see
    ``resolve_file_picker_start`` in ``enhanced_file_picker.py``) before
    calling super().__init__, and several of ITS tests rely on a literal
    "." reaching ``DirectoryNavigation`` unchanged (it means "the actual
    process cwd" there, e.g. a ``monkeypatch.chdir(tmp_path)`` fixture) --
    resolving "." at the shared base broke those.

    Args:
        location: The caller's requested starting location, ``str`` or
            ``Path``. Only the bare current-directory spelling (``"."``,
            the ``__init__`` default) is special-cased.

    Returns:
        ``Path.home()`` when ``location`` is exactly ``"."``; otherwise
        ``location`` unchanged, same type and value as passed in (a
        non-default string stays a string, a ``Path`` stays a ``Path``).
    """
    return Path.home() if Path(location) == Path(".") else location


##############################################################################
def resolve_typed_directory(value: str, current: Path) -> Union[Path, str]:
    """Resolve a typed field value to an absolute directory, or an error.

    The single validation block shared by every folder-picker Select action:
    Enter-to-navigate and Select-to-confirm across ``EnhancedSelectDirectory``
    (``enhanced_file_picker.py``), the vendored ``SelectDirectory``, and
    ``FileOpen(offer_select_folder=True)`` all call this one function
    (task-32122 round 2) instead of keeping three copies that had already
    drifted -- one resolved a relative path against the process cwd instead
    of the browsed directory, one dropped the NUL-byte guard, and the
    caught-exception width differed between them.

    Args:
        value: The raw field text, used exactly as typed -- leading and
            trailing spaces are significant and valid in POSIX folder
            names (Qodo review round 4), so only a *whitespace-only* value
            is treated as "nothing typed"; a genuinely padded name is kept
            intact for comparison and path construction. Callers that need
            to first decide whether a non-empty value should even count as
            "typed" (e.g. it merely echoes a just-clicked file's name) do
            that before calling this.
        current: The directory currently being browsed -- the fallback for
            an empty/unchanged value, and the base a relative typed value
            resolves against.

    Returns:
        The resolved absolute ``Path`` when it names an existing directory,
        or an error string ready for ``_set_error`` when it does not.
    """
    if not value.strip() or value == str(current):
        # Unchanged from what's being browsed: return the exact object,
        # not a re-resolved reconstruction (macOS "/tmp" -> "/private/tmp"
        # would otherwise change the result of a plain, no-typing Select).
        return current
    if "\x00" in value:
        return "Path cannot contain null characters."
    try:
        target = MakePath.of(value).expanduser()
        if not target.is_absolute():
            target = current / target
        target = target.resolve()
        if target.is_dir():
            return target
        if target.exists():
            return f"Not a directory: {target.name}"
    except PermissionError:
        # A friendly, errno-free message (matches
        # FileSystemPickerScreen.ERROR_PERMISSION_ERROR) -- the generic
        # `str(error)` branch below would otherwise leak a raw
        # "[Errno 13] Permission denied: ..." to the user.
        return FileSystemPickerScreen.ERROR_PERMISSION_ERROR
    except (RuntimeError, OSError, ValueError) as error:
        return str(error)
    return f"Path not found: {value}"


##############################################################################
def _listing_column_headers() -> RenderableType:
    """Build the Name / Size / Modified header row for the listing.

    (task-3304, MI-15) The directory listing renders three data columns
    with nothing naming them -- a bare right-aligned number next to a
    timestamp read as noise. The grid mirrors ``DirectoryEntry
    ._as_renderable``'s exact column recipe (pad 1 / icon 3 / name 1fr /
    size 10 / time 20 / pad 1) so the headers land over their columns.
    Known drift: when the list overflows, the OptionList's vertical
    scrollbar shifts the data columns left by its width relative to this
    header; and on Windows the DriveNavigation pane sits left of the
    listing. Both offsets are cosmetic and accepted.
    """
    headers = Table.grid(expand=True)
    headers.add_column(no_wrap=True, width=1)
    headers.add_column(no_wrap=True, justify="left", width=3)
    headers.add_column(no_wrap=True, justify="left", ratio=1)
    headers.add_column(no_wrap=True, justify="right", width=10)
    headers.add_column(no_wrap=True, justify="right", width=20)
    headers.add_column(no_wrap=True, width=1)
    headers.add_row("", "", "Name", "Size", "Modified", "")
    return headers


##############################################################################
class Dialog(Vertical):
    """Layout class for the main dialog area."""


##############################################################################
class InputBar(Horizontal):
    """The input bar area of the dialog."""


##############################################################################
class PathInput(Input):
    """A path/file-name field that behaves like a shell's path prompt.

    Every path field in these dialogs arrives PRE-FILLED with the
    directory being browsed, so the two things a user does to it -- click
    into it, or select everything and retype -- have to replace that
    pre-fill rather than append to it (task-32251).

    Two behaviours, both absent from Textual's ``Input``:

    * ``ctrl+a`` selects the field. Textual binds ``home,ctrl+a`` to "go
      to start", and a focused widget's own bindings beat the screen's,
      so the terminal-standard "select everything I typed" is only
      reachable from a subclass (task-32229, which introduced this class
      as ``FileNameInput`` for the one field ``BaseFileDialog`` owns).
    * The click that FOCUSES the field selects all of it. ``Input``
      already selects on focus (``select_on_focus``, default on), but
      ``_on_mouse_down`` then collapses that selection to the click
      point -- so click-then-type concatenated the typed path onto the
      pre-filled one and produced `/Users/me/Users/me/notes`
      (reproduced live; the resulting "Path not found" was painted into
      the dialog's bottom border). A click on an ALREADY focused field
      still positions the cursor, which is what a second click is for.
    """

    BINDINGS = [Binding("ctrl+a", "select_all", show=False)]

    #: Armed by the ``Focus`` event and consumed by the next ``MouseDown``.
    #: ``Screen._forward_event`` focuses a widget BEFORE forwarding the
    #: mouse-down to it, and ``set_focus`` only posts ``Focus`` when focus
    #: actually moves, so the focusing click always arrives as ``Focus``
    #: then ``MouseDown``. That ORDER is necessary but not sufficient: the
    #: flag is sticky, so without the disarms below, a ``Focus`` from Tab
    #: and a much later deliberate click-to-place-the-caret look the same
    #: (review F2 reproduced exactly that: Tab in, click at offset 3, the
    #: whole path selected, next keystroke wipes it).
    #:
    #: Two disarms narrow it to the real thing. A keystroke means the user
    #: is typing, not pointing. A ``MouseMove`` means the pointer has
    #: crossed the field since the focus -- which a deliberate click needs
    #: and a genuine click-to-focus does not, because there the move
    #: PRECEDES the focus (Textual forwards ``MouseMove`` without touching
    #: focus; only ``MouseDown`` focuses).
    #:
    #: Residual, accepted: a pointer already resting on the field when Tab
    #: focuses it, clicked without moving, still re-selects. That needs a
    #: hover-position check the terminal does not reliably give us.
    _select_on_focusing_click: bool = False

    # NOTE for all three handlers: Textual dispatches `_on_*` to EVERY class
    # in the MRO that defines it, most-derived first -- so `Input`'s own
    # handler runs for the same event whether or not this one calls `super()`
    # (calling it would simply run it twice), and it runs AFTER this one.
    # That is why the select-all below is deferred rather than done inline:
    # `Input._on_mouse_down` collapses the selection to the click point, and
    # it has the last word inside the dispatch.

    def _on_focus(self, event: Any) -> None:
        self._select_on_focusing_click = True

    async def _on_key(self, event: Any) -> None:
        self._select_on_focusing_click = False

    async def _on_mouse_move(self, event: Any) -> None:
        self._select_on_focusing_click = False

    async def _on_mouse_down(self, event: Any) -> None:
        if self._select_on_focusing_click and self.value:
            self.call_next(self.action_select_all)
        self._select_on_focusing_click = False


##############################################################################
ButtonLabel: TypeAlias = Union[str, Callable[[str], str]]
"""The type for a button label value."""


##############################################################################
class FileSystemPickerScreen(SafeModalDismissMixin, ModalScreen[Path | None]):
    """Base screen for the dialogs in this library."""

    SAFE_MODAL_CONTENT = "#file-system-picker-dialog"

    DEFAULT_CSS = """
        FileSystemPickerScreen #listing-controls {
            height: auto;
            width: 1fr;
        }
        FileSystemPickerScreen #listing-sort-label {
            width: auto;
            content-align: center middle;
        }
        FileSystemPickerScreen #listing-controls Select {
            width: 1fr;
        }
        FileSystemPickerScreen #listing-controls SelectCurrent Static#label {
            text-wrap: nowrap;
            text-overflow: ellipsis;
        }
        FileSystemPickerScreen #listing-progress {
            height: auto;
            color: $text-muted;
        }

    FileSystemPickerScreen {
        align: center middle;

        Dialog {
            width: 80%;
            height: 80%;
            border: $border;
            background: $panel;
            border-title-color: $text;
            border-title-background: $panel;
            border-subtitle-color: $text;
            border-subtitle-background: $error;

            OptionList, OptionList:focus {
                background: $panel;
                background-tint: $panel;
            }
        }

        #current_path_display {
            width: 1fr;
            padding: 0 1;
            margin-bottom: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            color: $text-muted;
        }
        
        #path-breadcrumbs {
            height: 3;
            padding: 1;
            background: $surface;
            margin-bottom: 1;
        }
        
        #path-breadcrumbs Button {
            min-width: 0;
            padding: 0 1;
            margin: 0;
            height: 1;
            background: transparent;
            border: none;
        }
        
        #path-breadcrumbs Button:hover {
            background: $boost;
        }
        
        #clear-search {
            background: $boost;
            border: none;
        }
        
        #path-breadcrumbs .breadcrumb-separator {
            margin: 0 1;
            color: $text-muted;
        }
        
        #recent-locations {
            height: 10;
            border: solid $primary;
            background: $surface;
            margin-bottom: 1;
            display: none;
        }
        
        #recent-locations.visible {
            display: block;
        }
        
        #search-container {
            height: 3;
            padding: 0 1;
            margin-bottom: 1;
            display: none;
        }
        
        #search-container.visible {
            display: block;
        }
        
        #search-input {
            width: 1fr;
        }

        /* task-3304 (MI-15) / task-14825 #5: the header cells must land on
           their own data columns. The listing insets its content THREE
           ways, and the original padding compensated for only the first:
             1. DirectoryNavigation's `border: blank`      -> 1 cell each side
             2. OptionList's own default `padding: 0 1`    -> 1 cell each side
             3. the vertical scrollbar, on the right only  -> 2 cells
           (2) cost a permanent one-cell skew (the `Size` header ended at
           col 188 over values ending at 186 in the live capture) and (3)
           added two more the moment the list overflowed -- shipped as
           "cosmetic and accepted", which reads as a broken table. The
           scrollbar half is made deterministic by reserving the gutter
           below rather than by guessing whether it is showing. */
        #file-dialog-column-headers {
            height: 1;
            padding: 0 4 0 2;
            color: $text-muted;
        }

        DirectoryNavigation {
            height: 1fr;
            /* Reserve the scrollbar column whether or not it is showing:
               without this the whole listing shifts 2 cells left as soon
               as a directory overflows, and no static header can be right
               in both states. */
            scrollbar-gutter: stable;
        }

        InputBar {
            dock: bottom;
            height: auto;
            align: right middle;
            padding-top: 1;
            padding-right: 1;
            padding-bottom: 1;
            Button {
                margin-left: 1;
            }
        }

        /* task-32122 Step 3: SelectDirectory/FileOpen(offer_select_folder)
           had no on-screen Enter-vs-Select hint at all -- only the
           EnhancedFileDialog family had one, and neither of those two
           pickers uses it. Empty text (the default -- see _hint_text())
           renders as a blank line, so compose() only yields this when a
           dialog overrides _hint_text() to return something. */
        #picker-hint-line {
            height: 1;
            padding: 0 1;
            color: $text-muted;
            text-style: italic;
        }

        /* task-32251 AC#2: the refusal reason, on its own row under the
           input bar rather than inside the dialog's bottom border. */
        #picker-error-line {
            height: auto;
            padding: 0 1;
            color: $error;
            text-style: bold;
        }
    }
    """

    ERROR_PERMISSION_ERROR = "Permission error"
    """Error to tell there user there was a problem with permissions."""

    RETURNS_A_FOLDER: bool = False
    """Can confirming this dialog hand back a DIRECTORY? (task-32606)

    The one fact that decides initial focus (``_focus_initial_widget``): a
    dialog whose answer is a folder opens on its path field, because typing
    or pasting a path is what a keyboard user does first there. Declared
    per class for the dialogs that always return one (``SelectDirectory``,
    ``EnhancedSelectDirectory``) and shadowed per instance by ``FileOpen``,
    which only learns the answer from its ``offer_select_folder`` argument
    at construction -- hence a plain ``bool`` annotation rather than
    ``ClassVar``, which would forbid exactly that. A file-only dialog
    leaves it False and keeps browsing-first focus.
    """

    SELECT_BUTTON_DEFAULT = "Select"
    """Default label for the confirm button, when the caller names none.

    A class attribute rather than a literal in ``compose`` so a folder-only
    dialog can say "Select folder" -- the same verb+noun the files-and-folder
    door already uses for the button that returns a directory (task-32611
    AC#3). Critique #4 met "Select folder" on Import once and a bare "Select"
    on the other two doors of the same decision.
    """

    FOLDER_CONFIRM_LABEL = "Select folder"
    """What the hint line calls the action that commits a folder.

    One literal, read by ``_hint_text`` for every folder-returning dialog and
    by the "Select folder" button ``compose`` adds on a dialog that offers
    files as well; see ``SELECT_BUTTON_DEFAULT`` above for the folder-only
    half.
    """

    BINDINGS = [
        # Order is the footer's order (task-32606): `Footer` lays its chips
        # out left to right in binding order and scrolls the overflow off
        # the right edge, so at 100 columns only the first few are read.
        # The way out leads, then the path actions, then the conveniences.
        Binding("escape", "request_safe_cancel", "Cancel"),
        Binding("ctrl+l", "focus_path_input", "Edit path directly"),
        Binding("ctrl+f", "focus_search", "Search in directory"),
        Binding("full_stop", "hidden", "Toggle hidden"),
        Binding("ctrl+h", "hidden", "Toggle hidden files"),
        Binding("f5", "refresh", "Refresh directory"),
        Binding("ctrl+d", "bookmark_current", "Bookmark directory"),
        Binding("ctrl+r", "show_recent", "Show recent locations"),
        # LAST on purpose (review round 1): `check_action` vetoes this on
        # every dialog that does not offer a folder, and Textual's `Footer`
        # renders a vetoed binding DIM rather than dropping it -- so on
        # those dialogs this is a dead chip. Ordered here it is the first
        # thing a narrow terminal scrolls off the right edge instead of
        # eating 23 of 60 columns ahead of every live action.
        Binding("ctrl+s", "select_current_folder", "Select this folder"),
    ]
    """The bindings for the dialog."""

    show_recent = reactive(False)
    """Whether to show recent locations panel."""

    search_active = reactive(False)
    """Whether search is active."""

    def __init__(
        self,
        location: str | Path = ".",
        title: str = "",
        select_button: ButtonLabel = "",
        cancel_button: ButtonLabel = "",
        *,
        notes_context: str = "",
    ) -> None:
        """Initialise the dialog.

        Args:
            location: Optional starting location.
            title: Optional title.
            select_button: Label or format function for the select button.
            cancel_button: Label or format function for the cancel button.
            notes_context: Non-empty on the Library's three Notes folder
                doors, naming which of them this is (task-32643). It buys two
                things and nothing else: the ctrl+r panel offers the roots
                THIS door recently returned, and folder rows carry a bounded
                note count and a vault marker. Every other picker in the app
                leaves it blank and is unchanged -- "12 notes" is a useful
                badge when choosing where notes live and noise in a model-file
                or character-card picker.
        """
        super().__init__()
        self._notes_context = notes_context
        """Which Notes folder door this is, or "" for every other picker."""
        self._location = location
        """The starting location."""
        self._title = title
        """The title for the dialog."""
        self._select_button = select_button
        """The text prompt for the select button, or a function to format it."""
        self._cancel_button = cancel_button
        """The text prompt for the cancel button, or a function to format it."""
        self._recent_locations: List[Dict[str, Any]] = []
        """Recent file/directory locations."""

    def _input_bar(self) -> ComposeResult:
        """Provide any widgets for the input bar, before the buttons."""
        yield from ()

    def _hint_text(self) -> str:
        """One-line Enter-vs-Select hint shown above the input bar.

        Empty unless this dialog can return a folder: a plain file-only
        ``FileOpen`` or a ``FileSave`` has no folder-selection ambiguity to
        clarify, and ``compose()`` simply does not yield the line when this
        returns "" -- so callers unrelated to task-32122 (character import,
        skill-folder import, TTS model directories, ...) render exactly as
        before.

        ONE wording for every folder-returning door (task-32611 AC#3).
        ``SelectDirectory`` and ``FileOpen(offer_select_folder=True)`` each
        used to override this with its own sentence, and critique #4 read the
        difference off two doors of the same decision: "Select folder to use
        this folder" on Import once against "Select to use this folder" on
        Folder files. Keyed on ``RETURNS_A_FOLDER`` -- the same single
        declarative fact that decides initial focus (task-32606) -- rather
        than on a second per-dialog flag.
        """
        if not self.RETURNS_A_FOLDER:
            return ""
        return f"Enter Open  ·  {self.FOLDER_CONFIRM_LABEL} to use this folder"

    @staticmethod
    def _label(label: ButtonLabel, default: str) -> str:
        """Create a label for use with a button.

        Args:
            label: The label value for the button.
            default: The default label for the button.

        Returns:
            The formatted label.
        """
        # If the label is callable, then call it with the default as a
        # parameter; otherwise use it as-is as it'll be a string.
        return label(default) if callable(label) else label or default

    def _default_listing_sort(self) -> str:
        """The sort key this dialog opens on (task-32611 AC#4, task-32643 AC#1).

        A dialog whose answer is a FOLDER opens folders-first, name-ascending:
        critique #4 opened all three Notes folder doors on "Discovery order"
        and got a vault rendered as ``Reading, scratch.txt, Inbox, Archive,
        Projects, Daily, ... attachments`` -- files and folders interleaved,
        unsorted, in a dialog whose whole job is choosing between the folders.
        A picker that can only return a FILE keeps "Discovery order", where
        rows appearing in the order the disk yields them is the point (the
        listing is usable before enumeration finishes), and "Discovery order"
        stays on the menu for both.

        Deliberately app-wide, and worth saying out loud because the review
        asked: this is keyed on the declarative fact, so EVERY folder-choosing
        dialog changed, not only the three Notes doors -- skill-folder import,
        workspace bind, TTS model and voice directories, external model
        directories, podcast export, and `EnhancedSelectDirectory`'s Personas
        and vLLM callers. Scoping it to three doors would have meant a second
        list to keep in step with `RETURNS_A_FOLDER`, and folders-first is the
        right default wherever the folders ARE the choice.

        Keyed on ``RETURNS_A_FOLDER`` -- the one declarative fact task-32606
        introduced for exactly this question -- so ``FileOpen``'s per-instance
        answer is honoured and no second flag has to be kept in step.
        """
        return "folders" if self.RETURNS_A_FOLDER else "discovery"

    def _listing_controls(self) -> ComposeResult:
        default_sort = self._default_listing_sort()
        with Horizontal(id="listing-controls"):
            yield Label("Sort", id="listing-sort-label")
            yield PruneSafeSelect(
                SORT_OPTIONS,
                value=default_sort,
                allow_blank=False,
                compact=True,
                id="listing-sort",
            )
            yield PruneSafeSelect(
                [("Ascending", "ascending"), ("Descending", "descending")],
                value="ascending",
                allow_blank=False,
                compact=True,
                id="listing-direction",
                disabled=default_sort == "discovery",
            )
        yield Static("Scanning…", id="listing-progress", markup=False)

    @on(Select.Changed, "#listing-sort")
    @on(Select.Changed, "#listing-direction")
    def _change_listing_sort(self, event: Select.Changed) -> None:
        event.stop()
        navigation = self.query_one(DirectoryNavigation)
        try:
            if event.select.id == "listing-sort":
                value = validate_file_picker_sort_key(event.value)
                navigation.sort_key = value
                self.query_one("#listing-direction", Select).disabled = (
                    value == "discovery"
                )
            elif event.select.id == "listing-direction":
                value = validate_file_picker_sort_direction(event.value)
                navigation.sort_descending = value == "descending"
        except ValueError:
            return

    @on(DirectoryNavigation.ListingChanged)
    def _listing_changed(self, event) -> None:
        event.stop()
        self.query_one("#listing-progress", Static).update(
            event.navigation.listing_status
        )

    def compose(self) -> ComposeResult:
        """Compose the child widgets.

        Returns:
            The widgets to compose.
        """
        with Dialog(id="file-system-picker-dialog") as dialog:
            # TASK-34401.1: a str border title parses as markup; the caller's
            # title can quote a user or imported name, so paint it literally.
            dialog.border_title = Text(str(self._title))

            # Recent locations panel (hidden by default)
            with VerticalScroll(id="recent-locations"):
                yield Label("Recent Locations", classes="section-title")
                yield ListView(id="recent-list")

            # Path display and breadcrumbs
            yield Label(id="current_path_display", markup=False)
            with Horizontal(id="path-breadcrumbs"):
                # Breadcrumbs will be dynamically populated
                pass

            # Path input field (hidden by default, shown with Ctrl+L)
            with Horizontal(id="path-input-container", classes="hidden"):
                yield PathInput(placeholder="Enter path...", id="path-input")
                yield Button("Go", id="go-to-path", variant="primary")
                yield Button("Cancel", id="cancel-path-input", variant="default")

            # Search container (hidden by default)
            with Horizontal(id="search-container"):
                yield Input(placeholder="Search files...", id="search-input")
                yield Button("Clear", id="clear-search", variant="default")

            # Column headers for the listing below (task-3304, MI-15).
            yield Static(_listing_column_headers(), id="file-dialog-column-headers")

            yield from self._listing_controls()

            # Main directory navigation
            with Horizontal():
                if sys.platform == "win32":
                    yield DriveNavigation(self._location)
                yield DirectoryNavigation(self._location)

            if hint_text := self._hint_text():
                yield Static(hint_text, id="picker-hint-line")

            # Input bar with buttons
            with InputBar():
                yield from self._input_bar()
                yield Button(
                    self._label(self._select_button, self.SELECT_BUTTON_DEFAULT),
                    id="select",
                )
                # (task-2222) Opt-in folder affordance: a file picker whose
                # caller also accepts a directory can offer "this folder"
                # without a second dialog. Off by default, so every other
                # caller's bar is unchanged.
                if getattr(self, "_offer_select_folder", False):
                    yield Button(self.FOLDER_CONFIRM_LABEL, id="select-current-folder")
                yield Button(self._label(self._cancel_button, "Cancel"), id="cancel")

            # task-32251 AC#2: the refusal used to be the Dialog's
            # border_subtitle -- painted INTO the bottom border rule, where
            # nobody reads it. It belongs on its own row under the field it
            # is about. Always mounted, display-toggled by `_set_error`.
            error_line = Static("", id="picker-error-line", markup=False)
            error_line.display = False
            yield error_line

        # task-32606 AC#2: a ModalScreen is translucent, so the host
        # screen's own footer shows straight through it -- critique #4
        # pressed Tab three times inside this dialog and kept reading
        # Library's "/ focus search | F6 next pane | esc notes", with
        # nothing on screen naming a single control inside the dialog.
        #
        # Docked at SCREEN level, not inside `Dialog`: an opaque footer on
        # the bottom row REPLACES the host screen's chips for as long as
        # the modal is up. Inside the dialog it would merely add a second
        # key row eight lines above a contradicting one -- the "two
        # instructions at once" defect the same critique flags elsewhere.
        yield Footer()

    async def on_event(self, event: Event) -> None:
        """Drop the Mount of a dialog going away before it composed.

        Textual mounts no children into a pruning screen, or into any screen
        once the app is exiting, but still sends it Mount, and every mount
        handler in this family queries those children.
        """
        if isinstance(event, Mount) and (
            self._pruning or self._closing or self.app._exit
        ):
            return
        await super().on_event(event)

    def on_mount(self) -> None:
        """Focus the initial widget on mount and set the initial path."""
        dir_nav = self.query_one(DirectoryNavigation)
        # Both families reach this: Textual dispatches `on_mount` to every
        # class in the MRO, so `EnhancedFileDialog`, which builds its own
        # navigation in its own `compose`, is configured here too rather than
        # needing the same two lines copied into it.
        dir_nav.sort_key = self._default_listing_sort()
        dir_nav.show_folder_notes = bool(self._notes_context)
        current_path_label = self.query_one("#current_path_display", Label)
        current_path_label.update(str(dir_nav.location))

        # Initialize breadcrumbs
        self._update_breadcrumbs(dir_nav.location)

        # Load recent locations
        self._load_recent_locations()

        self._focus_initial_widget()

    def _focus_initial_widget(self) -> None:
        """Focus whichever widget should hold focus right after mounting.

        A dialog that ``RETURNS_A_FOLDER`` opens on its path field, with
        any pre-filled value selected so the first keystroke replaces it:
        typing or pasting a path is the first thing a keyboard user does
        there, and with the listing focused every character went into the
        listing's type-ahead instead (task-32540 for Import once,
        task-32606 for the whole family -- critique #4 reproduced Folder
        files' "Choose File Notes Folder" swallowing a typed path and made
        that door mouse-only). Anything else defaults to the directory
        listing, where Enter on a row is the natural first keystroke.

        ``FileSave`` (file_save.py) still overrides this for its own,
        unrelated reason: its seeded filename must be confirmable with one
        Enter (task-1479).

        This is a plain method call, not a message handler: overriding it
        resolves via normal Python MRO, unlike Textual's ``on_mount``/`@on`
        dispatch, which invokes a handler defined on *every* class in the
        MRO rather than just the most-derived one -- a subclass adding its
        own ``on_mount`` here would run *before*, not instead of, this
        class's own ``on_mount`` (dispatch order walks the MRO
        most-derived-first, so a naming-convention override defined earlier
        in the walk fires and then gets clobbered by this method's own
        ``dir_nav.focus()`` call afterwards).
        """
        if self.RETURNS_A_FOLDER:
            # Read generically via InputBar's one Input child, the way
            # `_resolve_select_folder_target` already reads it: the field's
            # id differs per dialog (#path_input, #dir-path-input, the
            # anonymous FileNameInput).
            fields = self.query("InputBar Input")
            if fields:
                path_field = fields.first(Input)
                path_field.focus()
                if path_field.value:
                    path_field.selection = (0, len(path_field.value))
                return
        self.query_one(DirectoryNavigation).focus()

    def _set_error(self, message: str = "") -> None:
        """Set or clear the error message on the row under the input bar.

        task-32251 AC#2: this used to write ``Dialog.border_subtitle``,
        which renders the reason inside the dialog's bottom border rule
        (reproduced live: ``+-- Path not found: ... -+``). The border is
        left clean and the reason gets a row of its own.

        Args:
            message: Optional message to show as an error.
        """
        # `EnhancedFileDialog` mirrors this layout with its own `#error-line`
        # and overrides `_set_error`; it reaches this body only as a fallback,
        # where there is nothing to write to.
        for line in self.query("#picker-error-line"):
            line.update(message)
            line.display = bool(message)

    @on(DriveNavigation.DriveSelected)
    def _change_drive(self, event: DriveNavigation.DriveSelected) -> None:
        """Reload DirectoryNavigation in response to drive change."""
        """Reload DirectoryNavigation in response to drive change."""
        dir_nav = self.query_one(DirectoryNavigation)
        dir_nav.location = event.drive_root

    @on(DirectoryNavigation.Changed)
    def _on_directory_changed(self, event: DirectoryNavigation.Changed) -> None:
        """Clear any error and update the path display."""
        self._set_error()
        current_path_label = self.query_one("#current_path_display", Label)
        current_path_label.update(str(event.control.location))

        # Update breadcrumbs
        self._update_breadcrumbs(event.control.location)

        # Add to recent locations
        self._add_to_recent(event.control.location, "directory")

    def _clear_error(self) -> None:
        """Clear any error that might be showing."""
        self._set_error()

    @on(DirectoryNavigation.PermissionError)
    def _show_permission_error(
        self, event: DirectoryNavigation.PermissionError
    ) -> None:
        """Show any permission error bubbled up from the directory navigator."""
        if event.path == event.control.location:
            self._set_error(self.ERROR_PERMISSION_ERROR)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Hide the folder shortcut on dialogs that do not offer it.

        (task-2222 Qodo round) The binding is declared on the shared base,
        so without this every picker advertised a ctrl+s that did nothing
        -- including in the F1 help. Returning None removes it from both
        the key map and the listing.

        Args:
            action: The action name being checked.
            parameters: The action's parameters.

        Returns:
            ``None`` to hide the folder action when this dialog does not
            offer it; otherwise the base class's decision.
        """
        if action == "select_current_folder" and not getattr(
            self, "_offer_select_folder", False
        ):
            return None
        return super().check_action(action, parameters)

    def _resolve_select_folder_target(self) -> Union[Path, str]:
        """Resolve the input bar's typed field, else the directory being viewed.

        Used to always dismiss with ``DirectoryNavigation.location`` -- the
        directory merely being browsed -- silently discarding a path the
        user typed into the "File name" field but never pressed Enter on
        (task-32122 AC#1). The field lives in ``BaseFileDialog._input_bar``
        (``file_dialog.py``), not here, so it's read generically via
        ``InputBar``'s one ``Input`` child rather than importing that
        module (this base is shared by ``SelectDirectory`` too, which has
        its own differently-shaped input bar and never sets
        ``_offer_select_folder``, so this path never runs for it).

        Returns:
            The resolved absolute ``Path`` when the field is empty or
            names an existing directory, or an error string ready for
            ``_set_error`` when it names something else.
        """
        dir_nav = self.query_one(DirectoryNavigation)
        try:
            field = self.query_one(InputBar).query_one(Input)
            raw_value = field.value
        except Exception:
            raw_value = ""
        value = raw_value.strip()
        if value and raw_value == getattr(self, "_select_folder_click_fill", None):
            # A single click on a file fills this field with its basename
            # (file_dialog.py's _select_file, so a click-then-Open flow
            # works) -- that is not the user typing a folder path, so
            # Select folder must not mistake it for one and error with
            # "Not a directory: <file>" (review round 2, Important 1).
            # ``_select_folder_click_fill`` (set/cleared by _select_file /
            # _update_field_label) is the click-provenance flag itself --
            # NOT "does the value match whatever's highlighted": that
            # earlier approach falsely swallowed a typed, never-clicked
            # ".." too, since DirectoryNavigation defaults `highlighted`
            # to 0 on every repopulate and ".." is always option 0 in a
            # non-root directory (review round 3).
            value = ""
        return resolve_typed_directory(value, dir_nav.location)

    def _confirm_select_folder(self) -> None:
        """Resolve the typed field first, then the directory being viewed.

        "Open" keeps descending into directories; this returns the one on
        screen (or the one typed), which is how every OS folder picker
        behaves (task-2222, task-32122).
        """
        result = self._resolve_select_folder_target()
        if isinstance(result, Path):
            self.dismiss(result)
            return
        self._set_error(result)
        try:
            self.query_one(InputBar).query_one(Input).focus()
        except Exception:
            pass

    def action_select_current_folder(self) -> None:
        """Keyboard route to the folder affordance (task-2222)."""
        if getattr(self, "_offer_select_folder", False):
            self._confirm_select_folder()

    @on(Button.Pressed, "#select-current-folder")
    def _select_current_folder(self, event: Button.Pressed) -> None:
        """Handle the "Select folder" button (task-2222).

        Args:
            event: The button press event.
        """
        event.stop()
        self._confirm_select_folder()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        """Peel transient surfaces for Escape, otherwise cancel immediately."""
        if source != "escape":
            self.dismiss_safe_once(None)
            return

        path_container = self.query_one("#path-input-container")
        if not path_container.has_class("hidden"):
            self._on_cancel_path_input()
            return

        if self.search_active:
            self.query_one("#search-input", Input).value = ""
            self.search_active = False
            self.query_one(DirectoryNavigation).search_filter = ""
            self.query_one(DirectoryNavigation).focus()
            return

        if self.show_recent:
            self.show_recent = False
            self.query_one(DirectoryNavigation).focus()
            return

        self.dismiss_safe_once(None)

    @on(Button.Pressed, "#cancel")
    async def _cancel(self, event: Button.Pressed) -> None:
        """Cancel the dialog.

        Args:
            event: The even to handle.
        """
        event.stop()
        await self.request_safe_cancel(source="visible")

    def _action_hidden(self) -> None:
        """Action for toggling the display of hidden entries."""
        self.query_one(DirectoryNavigation).toggle_hidden()
        self.notify("Hidden files toggled", timeout=2)

    def action_focus_path_input(self) -> None:
        """Toggle and focus the path input field."""
        try:
            path_container = self.query_one("#path-input-container")
            path_input = self.query_one("#path-input", Input)

            # Toggle visibility
            if path_container.has_class("hidden"):
                path_container.remove_class("hidden")
                # Set current path as the initial value
                dir_nav = self.query_one(DirectoryNavigation)
                path_input.value = str(dir_nav.location)
                path_input.focus()
                # Select all text in the input
                path_input.selection = (0, len(path_input.value))
            else:
                path_container.add_class("hidden")
                # Return focus to directory navigation
                self.query_one(DirectoryNavigation).focus()
        except Exception as e:
            self.notify(
                f"Error toggling path input: {e}",
                severity="error",
                timeout=2,
                markup=False,
            )

    def action_refresh(self) -> None:
        """Refresh the current directory listing."""
        dir_nav = self.query_one(DirectoryNavigation)
        # Force refresh by resetting location
        current = dir_nav.location
        dir_nav.location = current
        self.notify("Directory refreshed", timeout=2)

    def action_bookmark_current(self) -> None:
        """Bookmark the current directory."""
        dir_nav = self.query_one(DirectoryNavigation)
        current_path = dir_nav.location
        # This would need to be implemented with proper bookmark storage
        self.notify(f"Bookmarked: {current_path.name}", timeout=2, markup=False)

    def action_show_recent(self) -> None:
        """Toggle the recent locations panel.

        Deliberately still opens when there is nothing to show. Refusing to
        would read better, but ``test_fspicker_keyboard_save`` pins the
        Escape-peel ORDER (path bar, then search, then recents) by opening all
        three transients on an empty picker, and that contract is worth more
        than the empty-box nicety. The empty panel predates task-32643 and is
        unchanged by it.
        """
        self.show_recent = not self.show_recent

    def action_focus_search(self) -> None:
        """Toggle search mode and focus search input."""
        self.search_active = not self.search_active
        if self.search_active:
            try:
                search_input = self.query_one("#search-input", Input)
                search_input.focus()
            except Exception:
                pass

    _MAX_VISIBLE_BREADCRUMBS = 5
    """Segment count above which the middle collapses (task-32554 AC#3).

    Note the off-by-two in the name, inherited deliberately: a collapsed
    trail renders the root plus the last ``_MAX_VISIBLE_BREADCRUMBS - 2``
    segments -- four crumbs, not five. The value and the arithmetic are
    copied verbatim from ``EnhancedFileDialog._update_breadcrumbs`` so the
    two pickers agree on how deep a path is "deep"; renaming it here alone
    would make them look different when they are not.
    """

    def _update_breadcrumbs(self, path: Path) -> None:
        """Update breadcrumb navigation, collapsing a deep path in the middle.

        task-32554 AC#3 (critique #3, assessor A 27): every segment was
        rendered, so a 100+ character location ran straight off the dialog's
        right edge and the crumbs that name where you ARE -- the last few --
        were the ones clipped away. Root + "…" + the tail keeps the current
        directory and its parents on one line; each crumb still carries its
        own absolute path as its tooltip, and ``#current_path_display`` above
        still shows the location in full.
        """
        try:
            breadcrumb_container = self.query_one("#path-breadcrumbs", Horizontal)
            breadcrumb_container.remove_children()

            parts = path.parts
            max_visible = self._MAX_VISIBLE_BREADCRUMBS
            if len(parts) > max_visible:
                visible_indices = [0, *range(len(parts) - max_visible + 2, len(parts))]
            else:
                visible_indices = list(range(len(parts)))

            for position, i in enumerate(visible_indices):
                partial_path = Path(*parts[: i + 1])

                # A gap since the previous shown crumb gets one ellipsis.
                if i > 0 and i != visible_indices[position - 1] + 1:
                    breadcrumb_container.mount(
                        Label("…", classes="breadcrumb-separator breadcrumb-ellipsis")
                    )

                # Create button for each path component. TASK-34401.1: labels
                # and tooltips parse markup and names are not ours, so both are
                # escaped; the click reads the path from `data`, not the tooltip.
                btn = Button(
                    escape_markup(parts[i]), variant="default", classes="breadcrumb-btn"
                )
                btn.tooltip = escape_markup(str(partial_path))
                btn.data = partial_path
                breadcrumb_container.mount(btn)

                # Add separator if not last
                if position < len(visible_indices) - 1:
                    breadcrumb_container.mount(
                        Label("/", classes="breadcrumb-separator")
                    )
        except Exception:
            # Silently fail if breadcrumbs can't be updated
            pass

    def _load_recent_locations(self) -> None:
        """Load recent locations from storage."""
        try:
            recent_list = self.query_one("#recent-list", ListView)
            recent_list.clear()

            for path in self._get_recent_paths():
                item = ListItem(Label(str(path), markup=False))
                item.data = path  # Store path in data attribute
                recent_list.append(item)
        except Exception:
            pass

    def _get_recent_paths(self) -> List[Path]:
        """The roots this door recently returned, newest first (task-32643 AC#3).

        Empty -- as it has always been -- for every picker that passes no
        ``notes_context``. For the three that do, the source is the store the
        enhanced picker family already keeps (``[filepicker] recent_<context>``
        in config.toml), written by
        ``Library.library_browse_location.remember_browse_directory``, which
        all three doors already call on a worker after a selection. Reusing it
        rather than inventing a second recents format is also why the read is
        cheap enough for mount: it is one ``get_cli_setting`` off the cached
        config.

        Imported lazily: ``Widgets.enhanced_file_picker`` imports this module,
        so a module-level import here is a cycle.

        Returns:
            Existing directories only. The stored value is persisted user
            state, i.e. a trust boundary, so every entry goes through the same
            validator the start directory does; anything relative, traversing
            or since deleted is dropped rather than offered.
        """
        if not self._notes_context:
            return []
        try:
            from ...Library.library_browse_location import validated_browse_directory
            from ...Widgets.enhanced_file_picker import RecentLocations

            paths = []
            for entry in RecentLocations(context=self._notes_context).get_recent():
                validated = validated_browse_directory(entry.get("path"))
                if validated is not None and validated not in paths:
                    paths.append(validated)
            return paths
        except Exception:
            # Deliberately path-free and non-fatal: a picker must still open
            # when the recents store is unreadable.
            return []

    def _add_to_recent(self, path: Path, file_type: str) -> None:
        """Note a BROWSED directory. A no-op here; overridden by the enhanced family.

        Deliberately not the write behind ``_get_recent_paths``: this fires on
        every ``DirectoryNavigation.Changed``, i.e. on merely passing through a
        folder on the way somewhere else, and task-32643 AC#3 is about the
        roots a door actually RETURNED. Those are written by
        ``Library.library_browse_location.remember_browse_directory``, off the
        event loop, from the same selection that already persists the
        start directory.
        """

    @on(Button.Pressed, ".breadcrumb-btn")
    def _on_breadcrumb_click(self, event: Button.Pressed) -> None:
        """Handle breadcrumb navigation clicks."""
        path = getattr(event.button, "data", None)
        if isinstance(path, Path):
            try:
                dir_nav = self.query_one(DirectoryNavigation)
                dir_nav.location = path
            except Exception:
                pass

    @on(ListView.Selected, "#recent-list")
    def _on_recent_selected(self, event: ListView.Selected) -> None:
        """Handle selection from recent locations.

        On a Notes folder door, Enter on an offered root IS the answer and
        dismisses with it (task-32643 AC#3): navigating there and making the
        user press Select as well would leave the root two keystrokes away,
        not one. Everywhere else it still just moves the listing -- on a file
        picker a recent DIRECTORY is a place to look, not a result.

        Keyed on ``notes_context`` and not on ``RETURNS_A_FOLDER`` alone,
        deliberately: these entries are roots this door RETURNED, so choosing
        one is choosing an answer. `EnhancedSelectDirectory`'s own recents are
        places the user has been, and turning selection there into a dismiss
        would change a picker (Personas, vLLM model directories) outside this
        task.
        """
        if hasattr(event.item, "data") and event.item.data:
            try:
                path = Path(event.item.data)
                if not path.exists():
                    return
                if self._notes_context and self.RETURNS_A_FOLDER and path.is_dir():
                    self.dismiss(path)
                    return
                dir_nav = self.query_one(DirectoryNavigation)
                dir_nav.location = path if path.is_dir() else path.parent
                self.show_recent = False
            except Exception:
                pass

    @on(Input.Changed, "#search-input")
    def _on_search_changed(self, event: Input.Changed) -> None:
        """Handle search input changes."""
        try:
            dir_nav = self.query_one(DirectoryNavigation)
            dir_nav.search_filter = event.value
        except Exception:
            pass

    @on(Button.Pressed, "#clear-search")
    def _on_clear_search(self) -> None:
        """Clear the search input."""
        try:
            search_input = self.query_one("#search-input", Input)
            search_input.value = ""
            self.search_active = False
        except Exception:
            pass

    def watch_show_recent(self, show: bool) -> None:
        """React to show_recent changes.

        Opening the panel also FOCUSES the list (task-32643 AC#3): with focus
        left on the path field, reaching an offered root still cost a Tab walk
        through the listing, which is the navigation the recents exist to
        avoid. Focused, the first root is highlighted and Enter takes it.

        Scoped to a dialog with a ``notes_context``, i.e. to the panel this
        task actually filled. `EnhancedFileDialog` keeps its own recents list
        and appends a "No recent files yet" placeholder row when it is empty,
        so focusing unconditionally would strand a keyboard user on a dead
        row in a picker nothing here asked me to change.
        """
        try:
            recent_panel = self.query_one("#recent-locations")
            recent_panel.set_class(show, "visible")
            if not (show and self._notes_context):
                return
            recent_list = self.query_one("#recent-list", ListView)
            if recent_list.children:
                if recent_list.index is None:
                    recent_list.index = 0
                recent_list.focus()
        except Exception:
            pass

    def watch_search_active(self, active: bool) -> None:
        """React to search_active changes."""
        try:
            search_container = self.query_one("#search-container")
            search_container.set_class(active, "visible")
        except Exception:
            pass

    @on(Button.Pressed, "#go-to-path")
    @on(Input.Submitted, "#path-input")
    def _on_path_input_submit(self, event=None) -> None:
        """Handle path input submission."""
        try:
            path_input = self.query_one("#path-input", Input)
            path_str = path_input.value.strip()

            if not path_str:
                return

            # Expand user home directory if needed
            if path_str.startswith("~"):
                path = Path(path_str).expanduser()
            else:
                path = Path(path_str)

            # Make path absolute if it's relative
            if not path.is_absolute():
                dir_nav = self.query_one(DirectoryNavigation)
                path = dir_nav.location / path

            # Resolve the path
            path = path.resolve()

            # Check if path exists
            if not path.exists():
                self.notify(
                    f"Path does not exist: {path}",
                    severity="error",
                    timeout=3,
                    markup=False,
                )
                return

            # Navigate to the path
            dir_nav = self.query_one(DirectoryNavigation)
            if path.is_dir():
                dir_nav.location = path
            else:
                # If it's a file, navigate to its parent directory AND highlight
                # the file in the list, so a keyboard user who typed a full path
                # lands on the file instead of on '..' (TASK-378).
                dir_nav.show_and_highlight(path)

            # Hide the path input
            path_container = self.query_one("#path-input-container")
            path_container.add_class("hidden")
            dir_nav.focus()

        except Exception as e:
            self.notify(
                f"Error navigating to path: {e}",
                severity="error",
                timeout=3,
                markup=False,
            )

    @on(Button.Pressed, "#cancel-path-input")
    def _on_cancel_path_input(self) -> None:
        """Cancel path input and hide the container."""
        try:
            path_container = self.query_one("#path-input-container")
            path_container.add_class("hidden")
            self.query_one(DirectoryNavigation).focus()
        except Exception:
            pass


### base_dialog.py ends here
