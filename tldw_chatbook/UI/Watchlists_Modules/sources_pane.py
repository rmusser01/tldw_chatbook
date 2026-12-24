"""Sources pane for the watchlists screen."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger
from rich.cells import cell_len
from rich.style import Style
from rich.text import Text
from textual import events
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.css.query import NoMatches
from textual.dom import NoScreen
from textual.widgets import Button, DataTable, Input, Select, Static, Switch, TextArea
from textual.widgets._data_table import CellDoesNotExist

from ...Subscriptions.html_text import strip_control_characters
from ...Subscriptions.noise_defaults import (
    default_ignore_selectors_text,
    first_invalid_selector,
    invalid_selector_message,
)
from ...Utils.input_validation import sanitize_string, validate_text_input, validate_url
from ...Utils.prune_safe_select import PruneSafeSelect
from ...Widgets.recompose_capture_guard import RecomposeCaptureGuard
from .bulk_sources_modal import OpenBulkSourcesRequested
from .humane_time import humane_timestamp
from .inspector_pane import CheckNowRequested, PreviewRequested
from .table_selection import IdSelectionModel, highlight_is_user_driven, row_with_id
from .watchlists_help import SOURCE_HINT

try:  # Private Textual name, pinned by a test; without it a list loses its highlight.
    from textual.widgets._select import SelectOverlay
except ImportError:  # pragma: no cover - only after a Textual upgrade renames it
    SelectOverlay = None


DEFAULT_SOURCE_FREQUENCY_SECONDS = 3600


class SourceSelected(Message):
    """Posted when the user selects a source in the sources table."""

    def __init__(self, source: dict[str, Any] | None) -> None:
        self.source = source
        super().__init__()


class SourceSelectionChanged(Message):
    """Posted when the canonical multi-source selection changes."""

    def __init__(self, source_ids: tuple[str, ...]) -> None:
        self.source_ids = source_ids
        super().__init__()


class CreateWatchlistFromSelectedRequested(Message):
    """Create one collection atomically from canonical selected source IDs."""

    def __init__(self, source_ids: tuple[str, ...]) -> None:
        self.source_ids = source_ids
        super().__init__()


class LocalSourceFiled(Message):
    """A new or reused local source was successfully filed in a named list."""

    def __init__(self, watchlist_id: int, source_id: int) -> None:
        super().__init__()
        self.watchlist_id = watchlist_id
        self.source_id = source_id


class CreateSourceCancelled(Message):
    """Restore the caller after explicitly discarding the open feed draft."""


class NewDestinationRequested(Message):
    """Name a Watchlist without losing the current source draft."""


class CreateSourceRequested(Message):
    """Posted when the user submits the new-source form."""

    def __init__(
        self, runtime_backend: str, payload: dict[str, Any], *, check: bool = False
    ) -> None:
        self.check = check
        self.runtime_backend = runtime_backend
        self.payload = payload
        super().__init__()


class EditSourceRequested(Message):
    """Edit the focused row, independent of the checked set."""

    def __init__(self, source: dict[str, Any]) -> None:
        self.source = source
        super().__init__()


class ImportOpmlRequested(Message):
    """Posted when the user requests an OPML import."""


class ExportOpmlRequested(Message):
    """Posted when the user requests an OPML export."""


class CreateFormDraftChanged(Message):
    """Posted whenever a create-form draft field changes.

    `SourcesPane` lives inside a `WatchlistsWorkbench` region, and that
    region is swapped for a freshly built one whenever it collapses or
    expands, or whenever the section switches — each of which constructs a
    brand new `SourcesPane`. (Until task-15461 the trigger was wider still:
    `region_layout` was `recompose=True`, so `[` on the left rail — a region
    unrelated to Sources — rebuilt this pane too.) Without this message the
    screen has no way to know what was typed, so the draft would be silently
    lost on the next such rebuild.
    The owning screen mirrors this into its own state and seeds it back into
    the freshly-constructed pane.
    """

    def __init__(
        self,
        name: str,
        url: str,
        tags: str,
        ignore_selectors: str | None = None,
        source_type: str | None = None,
        destination: Any = None,
        active: bool | None = None,
        frequency: int | None = None,
    ) -> None:
        self.name = name
        self.url = url
        self.tags = tags
        #: The noise-selector text, or None when the pane has nothing to
        #: report (it only ever posts a string, but the screen stores None
        #: for "untouched", so the field is optional for any other caller).
        self.ignore_selectors = ignore_selectors
        #: TASK-2302. The chosen type and destination, carried for the same
        #: reason the three free-text fields are: both are pane-local state
        #: that a workbench rebuild would otherwise reset to a class default,
        #: silently moving a source the user had already aimed somewhere.
        #: Both are None when the poster has nothing to report -- the pane's
        #: own `_post_create_draft_changed` always fills them in, and a
        #: destination of "no watchlist" is the `UNASSIGNED_DESTINATION`
        #: string, never None, precisely so the two cases stay distinct.
        self.source_type = source_type
        self.destination = destination
        self.active = active
        self.frequency = frequency
        super().__init__()


class CreateFormVisibilityChanged(Message):
    """Posted whenever the create form opens or closes, for the same reason
    `CreateFormDraftChanged` exists: `show_create_form` is pane-local state
    that would otherwise reset to its class default on every rebuild."""

    def __init__(self, is_open: bool) -> None:
        self.is_open = is_open
        super().__init__()


class InspectSourceRequested(Message):
    """Enter requests the Inspector after normal row activation."""


class SourceTable(DataTable):
    """Keep native cursor movement and distinguish checkbox hits from names."""

    class CheckboxPressed(Message):
        def __init__(self, source_id: str) -> None:
            self.source_id = source_id
            super().__init__()

    def on_click(self, event: events.Click) -> None:
        # DataTable consumes clicks before they bubble to the pane. Let it
        # move the cursor normally, but capture the painted ID before it does.
        source_id = event.style.meta.get("source_checkbox")
        if event.button == 1 and source_id is not None:
            self.post_message(self.CheckboxPressed(source_id))

    def action_select_cursor(self) -> None:
        """Inspect on Enter. Clicking the focused row only activates it."""
        super().action_select_cursor()
        if self.row_count:
            self.post_message(InspectSourceRequested())


class SourcesPane(RecomposeCaptureGuard, Vertical):
    """Source list, search/filter, and create form for watchlists."""

    #: task-876: Rich's own terminal-agnostic "current item" idiom (see
    #: `snippet_editor.py`'s `_WHITESPACE_MARKER_STYLE`), used because a
    #: `DataTable` cell's `Text` cannot reference Textual CSS variables
    #: ($ds-focus-bg etc.) the way a widget's own styles can. Unlike
    #: NotificationsPane, `selected_source` below is deliberately NOT
    #: `recompose=True` (a selection must not rebuild the table under the
    #: user), so this style is also applied via a targeted `update_cell`
    #: pass in `_update_selection_highlight` rather than solely in
    #: `compose()`.
    _SELECTED_ROW_STYLE = "reverse bold"

    sources = reactive[list[dict[str, Any]]](list, recompose=True)
    selected_source = reactive[dict[str, Any] | None](None)
    #: TASK-2309. The source ids ("id" field, the same namespaced form
    #: `selected_source` carries) with a check currently in flight anywhere
    #: on the screen -- not just the one selected here, since the Inspector
    #: can trigger a check for a source that is not this pane's current
    #: selection. `WatchlistsCollectionsScreen._checks_in_flight` is the
    #: source of truth; this mirrors it in, the same way `sources` mirrors
    #: `_loaded_sources`. Deliberately NOT `recompose=True`: a check starting
    #: or finishing must not rebuild the table under the user (the same
    #: reason `selected_source` above is not), so `watch_busy_source_ids`
    #: repaints the one button that can show it, surgically.
    busy_source_ids = reactive[frozenset[str]](frozenset())
    #: task-15460: the five filters are PLAIN reactives. All five were
    #: `recompose=True`, so a single character typed into the search box (or
    #: the tags box) tore down and rebuilt this entire pane -- toolbar, the
    #: eight-control create form if it happened to be open, and the table --
    #: and `recompose()` then had to put focus back into the input it had
    #: just destroyed. A `DataTable`'s rows are data, not widgets, so
    #: re-populating it (`_refresh_table_rows`) mounts nothing and leaves
    #: the focused `Input`, its caret and any open form exactly where they
    #: were. Only form visibility below still changes which controls exist.
    search_query = reactive("")
    source_type_filter = reactive("all")
    status_filter = reactive("all")
    active_filter = reactive("all")
    tags_filter = reactive("")
    show_create_form = reactive(False, recompose=True)
    show_filter_editor = reactive(False, recompose=True)
    # Backend changes repaint their dependent controls in place. Rebuilding
    # the pane would replace the Sources table, lose its focus/cursor, and
    # let the replacement table's initial highlight look like user input.
    create_runtime_backend = reactive("local")
    create_form_source_types = reactive[tuple[str, ...]](("rss", "atom", "url"))
    # Seed values for the create form's free-text inputs. No `recompose=True`:
    # these only need to be read once per `compose()` call (to seed the
    # Input's `value=`), which already happens whenever `show_create_form` (or
    # anything else) triggers a rebuild — see `CreateFormDraftChanged`.
    create_draft_name = reactive("")
    create_draft_url = reactive("")
    create_draft_tags = reactive("")
    create_draft_active = reactive(True)
    # TASK-1362 (spec §2). Seeds `#sources-create-ignore-selectors`. Its
    # default is the shipped noise set, so a form that has never been touched
    # opens *prefilled and visible* -- that prefill lives here, in the form,
    # rather than being applied silently at save time, because the user has to
    # be able to see and edit what is being suppressed. It is a draft like the
    # three above for the same reason: a workbench rebuild constructs a new
    # pane, and re-seeding the default over a user's edit (or over a field
    # they deliberately emptied) would be re-filling it behind their back.
    create_draft_ignore_selectors = reactive(default_ignore_selectors_text())
    # TASK-2302. Which watchlist the new source will JOIN, and the choices
    # offered for it. Both are screen-seeded (the pane has no service of its
    # own; see `_build_detail_pane`), and both are plain reactives -- read
    # once per `compose()` to build the Select, exactly like the three drafts
    # above. `create_draft_destination` is a draft in the same sense too: a
    # workbench rebuild constructs a brand new pane, and re-deriving the
    # destination from the scope there would silently overwrite a choice the
    # user had already made in a form that is still open.
    watchlist_choices = reactive[list[dict[str, Any]]](list)
    default_destination = reactive[Any]("unassigned")
    create_draft_destination = reactive[Any]("unassigned")
    # TASK-2302. The chosen source type decides whether the already-mounted
    # ignore-selectors field is displayed. This is an in-place repaint for
    # the same table-preservation reason as the backend reactives above.
    create_draft_source_type = reactive("rss")

    #: The value the destination Select carries for "no watchlist". A string
    #: rather than `None`: `Select` reserves a `NoSelection` sentinel of its
    #: own and this control is `allow_blank=False`, so "unassigned" has to be
    #: a real, selectable option value like any other.
    UNASSIGNED_DESTINATION = "unassigned"
    MISSING_DESTINATION = "choose-destination"
    validate_destination: Callable[[int], Awaitable[bool]] | None = None

    #: Source types `ignore_selectors` can actually affect. Mirrors
    #: `InspectorPane._URL_FAMILY_SOURCE_TYPES` -- the same question, asked of
    #: a type the user is choosing rather than of a source that exists.
    _URL_FAMILY_TYPES = frozenset({"url", "url_list", "sitemap", "site"})

    # Plain attribute, not a reactive: mirrors which row `compose()` last
    # painted as selected, so `_update_selection_highlight` knows which row
    # to revert without re-deriving it from `selected_source`'s OLD value
    # (a one-argument `watch_selected_source` only ever sees the new one).
    _highlighted_source_key: str | None = None

    #: TASK-38586: whether `compose()` has already armed the first-row
    #: arrival selection. Once per pane instance — see `compose()`.
    _arrival_selection_seeded: bool = False

    #: The create form's focusable controls, in visual order (TASK-1035).
    #: `compose()` yields them in this order and the form is a plain
    #: `Vertical`, so DOM order, paint order and Tab order are the same list.
    #:
    #: TASK-2302: `sources-create-ignore-selectors` is now rendered only for
    #: url-family types, so this tuple is a superset of what is mounted at
    #: any one moment. That is fine for both readers -- it is a membership
    #: test in `_focused_create_field_id` and a focus target in `recompose`,
    #: which already tolerates a missing id (`NoMatches`).
    _CREATE_FORM_FIELD_IDS = (
        "sources-create-name",
        "sources-create-url",
        "sources-create-type",
        "sources-create-active",
        "sources-create-watchlist",
        "sources-create-new-watchlist",
        "sources-create-tags",
        "sources-create-frequency",
        "sources-create-ignore-selectors",
        "sources-create-check",
        "sources-create-submit",
        "sources-create-cancel",
    )

    #: The noise field's visible label and its help copy, carried as the
    #: TextArea's border title/subtitle (TASK-1362). Border rows are rows the
    #: field already spends on its border, and the Sources pane is 16 rows
    #: tall at 160x42 with the create form open -- two extra `Static` rows for
    #: this text is two rows the form does not have. Both strings are painted
    #: whenever the field is, which a tooltip would not be.
    #:
    #: TASK-1362 close-out (spec AC#2): the help copy also states
    #: `change_threshold`'s role, since it is the other half of "why did/did
    #: not a change fire" and has no live UI of its own to explain it in.
    #:
    #: TASK-2302 (F11/F12) SHORTENED both strings, and the first version of
    #: this comment justified that with a re-measurement that was itself
    #: wrong -- it read 53/78 columns off a test harness that loads no
    #: stylesheet at all. Corrected by the whole-branch review, which
    #: measured through the production stylesheet: TASK-1362's figure above
    #: is RIGHT. The field is **93** columns at 160x42 and **168** at
    #: 235x52, so the previous 65-character label and 83-character help copy
    #: both fit that layout with room to spare, and the truncation the UAT
    #: filed ("…changes always report; change_threshold") is NOT explained by
    #: this layout -- see the task-2302 notes; it is unresolved, and may be a
    #: narrower terminal or an older build.
    #:
    #: The shorter strings are kept anyway, on their own merits rather than
    #: on a width argument: they say the same thing in half the columns, they
    #: cannot truncate at any size this app supports, and the syntax detail
    #: they displaced moves to the tooltip, which has no width budget at all
    #: -- the same trade the Inspector's copy of this field documents for its
    #: own, even shorter label. `test_the_noise_help_text_fits_the_field_it_
    #: is_painted_on` now measures through the production stylesheet, so the
    #: numbers here are checkable rather than asserted.
    _IGNORE_SELECTORS_LABEL = "Ignore elements (CSS selectors, one per line)"
    _IGNORE_SELECTORS_HELP = "Silence noise; change_threshold limits volume."
    _IGNORE_SELECTORS_TOOLTIP = (
        "One rule per line; a comma inside a line groups selectors, as in "
        ":is(.a, .b). Matching elements are dropped before the page is "
        "compared, so their churn stops reporting a change. Changes to what "
        "is left always report; change_threshold limits how much has to move "
        "before they do."
    )

    #: Cap on the stored selector text. Generous next to the shipped default
    #: (~180 characters) and the Tags field's 1000, because a long-watched
    #: page legitimately accumulates rules.
    _IGNORE_SELECTORS_MAX_LENGTH = 4000

    #: How often a new source is checked, in seconds. Mirrors the
    #: `check_frequency INTEGER DEFAULT 3600` column in Subscriptions_DB, so
    #: leaving the control alone reproduces the database default (TASK-1210).
    _FREQUENCY_OPTIONS = [
        ("Every 15m", 900),
        ("Every 1h", DEFAULT_SOURCE_FREQUENCY_SECONDS),
        ("Every 6h", 21_600),
        ("Every 24h", 86_400),
    ]
    create_draft_frequency = reactive(DEFAULT_SOURCE_FREQUENCY_SECONDS)

    #: Which create-form control `recompose()` should focus once it has
    #: remounted this pane's children. See `recompose` for why focus has to
    #: be re-homed by hand.
    _pending_create_focus: str | None = None
    _focus_new_after_cancel = False
    _invalid_url = False

    #: Ceiling on `_confirm_create_focus`'s self-reschedule (Qodo, TASK-1345
    #: follow-up). See that method's docstring for why a bound is safe here.
    _CREATE_FOCUS_CONFIRM_MAX_ATTEMPTS = 20

    #: UI labels are pane-owned while each backend owns its ordered form
    #: contract. The filter vocabulary stays broader and backend-independent.
    _SOURCE_TYPE_LABELS = {
        "rss": "RSS",
        "atom": "Atom",
        "feed": "Feed",
        "playlist": "Playlist",
        "channel": "Channel",
        "url": "Web page",
        "site": "Site",
        "forum": "Forum",
    }

    _FILTER_TYPE_OPTIONS = [
        ("All", "all"),
        ("RSS", "rss"),
        ("Atom", "atom"),
        ("Feed", "feed"),
        ("Playlist", "playlist"),
        ("Channel", "channel"),
        ("Web page", "url"),
    ]

    _STATUS_OPTIONS = [
        ("All statuses", "all"),
        ("OK", "ok"),
        ("Error", "error"),
        ("Paused", "paused"),
        ("Pending", "pending"),
    ]

    _ACTIVE_OPTIONS = [
        ("All", "all"),
        ("Active", "active"),
        ("Inactive", "inactive"),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._multi_selection = IdSelectionModel()
        self._authoritative_source_ids: tuple[str, ...] = ()

    @property
    def selected_source_ids(self) -> frozenset[str]:
        """Return the canonical source IDs selected for a bulk action."""
        return self._multi_selection.selected_ids

    def set_selected_source_ids(self, source_ids: tuple[str, ...]) -> None:
        """Seed selection restored by the owning screen or a bulk result."""
        self._multi_selection.replace(source_ids)
        if self._authoritative_source_ids:
            self._multi_selection.prune(self._authoritative_source_ids)
        self._update_multi_selection_ui()

    def set_authoritative_source_ids(self, source_ids: tuple[str, ...]) -> None:
        """Mirror the owning screen's full-reload order for selected IDs.

        The selection is pruned to them in place: picks and the shift-range
        anchor that still exist are kept (review of #3107, round 3, Q4).
        """
        self._authoritative_source_ids = tuple(dict.fromkeys(source_ids))
        selected = self._multi_selection.selected_ids
        if self._authoritative_source_ids and selected:
            self._multi_selection.prune(self._authoritative_source_ids)
            if self._multi_selection.selected_ids != selected:
                self._update_multi_selection_ui()

    def configure_create_backend(
        self, backend: str, source_types: tuple[str, ...]
    ) -> None:
        """Configure the backend and ordered source types used by the form.

        Args:
            backend: ``local`` or ``server``.
            source_types: Non-empty backend form contract containing ``rss``.

        Raises:
            ValueError: If either contract value is invalid.
        """
        if backend not in {"local", "server"}:
            raise ValueError("Create backend must be 'local' or 'server'.")
        if (
            not isinstance(source_types, tuple)
            or not source_types
            or "rss" not in source_types
        ):
            raise ValueError("Create source types must be non-empty and include 'rss'.")

        if self.is_mounted:
            self.create_runtime_backend = backend
            self.create_form_source_types = source_types
            return

        self.set_reactive(SourcesPane.create_runtime_backend, backend)
        self.set_reactive(SourcesPane.create_form_source_types, source_types)

    @property
    def _displayed_type(self) -> str:
        """A temporary backend fallback must not replace a compatible draft."""
        return (
            self.create_draft_source_type
            if self.create_draft_source_type in self.create_form_source_types
            else "rss"
        )

    def watch_create_runtime_backend(self, _backend: str) -> None:
        """Repaint backend-dependent controls without replacing the table."""
        self._sync_create_backend_controls()

    def watch_create_form_source_types(self, _source_types: tuple[str, ...]) -> None:
        """Update the mounted type choices without rebuilding the pane."""
        self._sync_create_backend_controls()

    def watch_create_draft_source_type(self, _source_type: str) -> None:
        self._sync_source_type_fields()

    def _sync_source_type_fields(self) -> None:
        """Update type-specific fields without resetting a pending destination."""
        if not self.is_mounted:
            return
        for field in self.query("#sources-create-ignore-selectors"):
            field.display = (
                self.create_runtime_backend == "local"
                and self._type_takes_ignore_selectors(self._displayed_type)
            )
        for help_text in self.query("#sources-create-url-help").results(Static):
            help_text.update(self._address_help())

    def watch_watchlist_choices(self, _choices: list[dict[str, Any]]) -> None:
        """Offer changed choices in an open form; the chosen draft is kept.

        If a named destination disappears, keep the other fields and require
        a deliberate new choice before Create becomes available again.
        """
        try:
            self._sync_destination_options(
                self.query_one("#sources-create-watchlist", Select)
            )
        except NoMatches:
            pass

    def select_new_destination(self, watchlist_id: int) -> None:
        """Show the saved list and retain its identity across remounts."""
        destination = self.query_one("#sources-create-watchlist", Select)
        destination.value = watchlist_id
        destination.focus()

    def _sync_destination_options(self, destination: Select) -> None:
        """Re-offer the destination choices, keeping an open list's highlight.

        `Select.set_options` rebuilds the expanded overlay and drops its
        highlight; it is put back on the same choice when that is still
        offered (review of #3107, round 2, item Y2).
        """
        overlay = None
        if SelectOverlay is not None and destination.expanded:
            overlay = next(iter(destination.query(SelectOverlay)), None)
        shown = getattr(destination, "_options", None)  # private, pinned likewise
        index = None if overlay is None else overlay.highlighted
        keep = None if index is None or shown is None else shown[index][1]
        options = self._destination_options()
        with destination.prevent(Select.Changed):
            destination.set_options(options)
            destination.value = self._resolved_destination()
        self._sync_submit_destination(destination.value)
        values = [value for _label, value in options]
        if keep is not None and keep in values:
            overlay.highlighted = values.index(keep)

    def _sync_create_backend_controls(self) -> None:
        """Patch the small backend-dependent surface in place when mounted."""
        if not self.is_mounted:
            return
        local_backend = self.create_runtime_backend == "local"
        try:
            add_several = self.query_one("#sources-add-several-button", Button)
            add_several.label = (
                "Add several…" if local_backend else "Add several (Local only)"
            )
            add_several.disabled = not local_backend
        except NoMatches:
            pass
        try:
            create_selected = self.query_one(
                "#sources-create-watchlist-selected", Button
            )
            create_selected.label = self._group_label()
            create_selected.disabled = (
                not local_backend
                or not 1 <= len(self._multi_selection.selected_ids) <= 100
            )
        except NoMatches:
            pass
        try:
            type_select = self.query_one("#sources-create-type", Select)
            with type_select.prevent(Select.Changed):
                type_select.set_options(
                    [
                        (self._SOURCE_TYPE_LABELS[value], value)
                        for value in self.create_form_source_types
                    ]
                )
                type_select.value = self._displayed_type
        except NoMatches:
            pass
        try:
            self.query_one("#sources-create-frequency").display = local_backend
            self.query_one("#sources-create-frequency-label").display = local_backend
            self.query_one("#sources-create-check-help").display = local_backend
            self.query_one("#sources-create-check").display = local_backend
        except NoMatches:
            pass
        self._sync_source_type_fields()
        try:
            destination_label = self.query_one(
                "#sources-create-watchlist-label", Static
            )
            destination_label.update(
                "Watchlist" if local_backend else "Watchlist (Local only)"
            )
            destination = self.query_one("#sources-create-watchlist", Select)
            self._sync_destination_options(destination)
            destination.disabled = not local_backend
            self.query_one("#sources-create-new-watchlist").display = local_backend
        except NoMatches:
            pass

    def compose(self):
        # TASK-38586. The focus gate on the highlight handlers also filters
        # the row-0 announcement a freshly built table posts, which until
        # now was what selected the first source on arrival — TASK-1100's
        # "Preview and Check now armed on arrival". Arm it here instead,
        # before the toolbar below reads `selected_source` for its
        # `disabled=` values, so the first paint is already correct rather
        # than waiting for an announcement the gate now blocks.
        #
        # Once per pane instance ONLY. A later recompose (filter editor,
        # create form, a sources reload) must not bring a selection back:
        # the screen clears this pane's selection on purpose when the tree
        # moves to another scope (`_apply_tree_scope` →
        # `_clear_pane_selections`), and a rebuild resurrecting it is
        # exactly the phantom-selection class TASK-38586 closes.
        if not self._arrival_selection_seeded and self.selected_source is None:
            first_visible = next(iter(self._filtered_sources()), None)
            if first_visible is not None:
                self._arrival_selection_seeded = True
                self.selected_source = first_visible
                if not self.is_mounted:
                    self.call_later(self._announce_arrival_selection, first_visible)
        # Seed visible IDs before composing the selection count. Restored
        # checks would otherwise all look hidden until the next interaction.
        table = SourceTable(id="sources-table")
        # TASK-2313, AC#2: "checked"/"Check now" is the vocabulary this
        # screen uses everywhere else for the same fetch action (the
        # button here and on the Inspector, toasts like "It will be
        # checked on its normal schedule."); this column was the one
        # holdout still saying "scraped".
        # redesign PR-2 Task 2 review finding 1: "Next check" restores the
        # next-check-due visibility the Schedules Queue used to carry for
        # watchlist sources before that projection was dropped from the
        # unified list -- see `source_next_check_text`.
        table.add_columns(
            "Name", "Type", "Status", "Last checked", "Next check", "Active"
        )
        self._populate_table(table)
        with Vertical(id="sources-toolbar"):
            # TASK-995: `compact=True` on every Input/Select in a
            # `.destination-filter-strip` row. That class pins `height: 1`
            # (layout/_panes.tcss) while a bordered Input/Select is three
            # rows, so without this the whole strip painted as its own top
            # border and nothing else -- no search box, no filters, no
            # `New source` -- and a new user had no way to add a source at
            # all. Widths are pinned alongside it in features/_watchlists.tcss
            # (in the bundle, which outranks any widget DEFAULT_CSS).
            with Horizontal(classes="destination-filter-strip"):
                yield Input(
                    placeholder="Search sources...",
                    id="sources-search-input",
                    value=self.search_query,
                    # `select_on_focus=False` is load-bearing (same as
                    # `#items-search-input`, task-2513): Textual's default
                    # `select_on_focus=True` makes the programmatic refocus
                    # after a recompose select ALL text, so the user's next
                    # keystroke REPLACES the half-typed query instead of
                    # appending to it. Typing no longer causes that
                    # recompose (task-15460), but opening the create form
                    # still does, and a click back into the box must land
                    # the caret rather than arm the term for deletion.
                    select_on_focus=False,
                    compact=True,
                )
                # TASK-2303 AC#1: `New source`, not `New Source`, and never
                # `Add`. NEW is the create verb across this screen; ADD is
                # membership (the rail's `Add existing…`, the Inspector's
                # `Add to watchlist…`). The two must not be near-synonyms.
                yield Button(
                    "New source",
                    id="sources-new-button",
                    variant="primary",
                    tooltip=(
                        "Create a source that does not exist yet. To put a "
                        "source you already have into a watchlist, use "
                        "Add existing in the rail."
                    ),
                )
                yield Button(
                    (
                        "Add several…"
                        if self.create_runtime_backend == "local"
                        else "Add several (Local only)"
                    ),
                    id="sources-add-several-button",
                    variant="default",
                    disabled=self.create_runtime_backend != "local",
                )
                yield Button("Filters", id="sources-filter-toggle", variant="default")
            if self.show_filter_editor:
                with Horizontal(
                    id="sources-filter-editor", classes="destination-filter-strip"
                ):
                    yield Static("Type", classes="sources-filter-label")
                    yield PruneSafeSelect(
                        self._FILTER_TYPE_OPTIONS,
                        value=self.source_type_filter,
                        id="sources-type-select",
                        allow_blank=False,
                        compact=True,
                    )
                    yield Static("Status", classes="sources-filter-label")
                    yield PruneSafeSelect(
                        self._STATUS_OPTIONS,
                        value=self.status_filter,
                        id="sources-status-filter",
                        allow_blank=False,
                        compact=True,
                    )
                    yield Static("Active", classes="sources-filter-label")
                    yield PruneSafeSelect(
                        self._ACTIVE_OPTIONS,
                        value=self.active_filter,
                        id="sources-active-filter",
                        allow_blank=False,
                        compact=True,
                    )
                    yield Static("Tags", classes="sources-filter-label")
                    yield Input(
                        placeholder="Tags (comma separated)...",
                        id="sources-tags-filter",
                        value=self.tags_filter,
                        compact=True,
                    )
            with Horizontal(classes="destination-filter-strip"):
                yield Button(
                    "Preview",
                    id="sources-preview-button",
                    disabled=self.selected_source is None,
                )
                # TASK-2309: busy state read at compose time too, not only via
                # the surgical `_update_action_buttons` repaint below -- this
                # pane is reconstructed from scratch on every workbench
                # rebuild (`_build_detail_pane`), and the screen seeds
                # `busy_source_ids` onto the fresh instance BEFORE it mounts,
                # so the very first paint has to already reflect an
                # in-flight check rather than waiting for a watcher that
                # cannot repaint a widget that does not exist yet.
                check_now_busy = self._is_check_now_busy(self.selected_source)
                yield Button(
                    self._check_label(check_now_busy),
                    id="sources-check-now-button",
                    disabled=self.selected_source is None or check_now_busy,
                )
                yield Button(
                    "Edit row",
                    id="sources-edit-button",
                    compact=True,
                    disabled=self.selected_source is None,
                )
                yield Button(
                    "Import OPML", id="sources-import-opml-button", compact=True
                )
                yield Button(
                    "Export OPML", id="sources-export-opml-button", compact=True
                )

            if not self.show_create_form:
                with Horizontal(id="sources-selection-actions"):
                    yield Static(
                        Text(self._selection_status_text()),
                        id="sources-selection-status",
                    )
                    yield Button(
                        self._group_label(),
                        id="sources-create-watchlist-selected",
                        disabled=(
                            self.create_runtime_backend != "local"
                            or not 1 <= len(self._multi_selection.selected_ids) <= 100
                        ),
                    )

        if self.show_create_form:
            # TASK-1035: a `Vertical`, not a `Grid`. Nothing styled
            # `#sources-create-form`, so the `Grid` fell back to Textual's
            # defaults -- one column, and rows that share the container's
            # height as `1fr` each. Measured at 235x52 that spread seven
            # controls over 23 rows with blank gaps between them, put
            # `Create` on row 40 and `Cancel` three rows below it (the
            # "stacked with blank rows" the UAT reported), and starved
            # `#sources-table` down to a single row. A `Vertical` of
            # auto-height children stacks them tight, in visual = DOM =
            # Tab order, which is what the New-watchlist dialog does too.
            with VerticalScroll(id="sources-create-form", can_focus=False):
                # Layout changes retain the inputs, caret and tab sequence.
                with Horizontal(classes="sources-create-identity-row"):
                    for key, label, example, value in (
                        ("name", "Name", "Morning news", self.create_draft_name),
                        ("url", "URL", "https://…", self.create_draft_url),
                    ):
                        yield Horizontal(
                            Static(label, classes="sources-create-field-label"),
                            Input(
                                placeholder=example,
                                id=f"sources-create-{key}",
                                value=value,
                            ),
                            classes="sources-address-field",
                        )
                help_text = Static(self._address_help(), id="sources-create-url-help")
                help_text.display = not self._invalid_url
                yield help_text
                error = Static(
                    "Enter a full URL such as https://example.org/feed",
                    id="sources-create-url-error",
                )
                error.display = self._invalid_url
                yield error
                yield Horizontal(
                    Static("Type", classes="sources-create-field-label"),
                    PruneSafeSelect(
                        [
                            (self._SOURCE_TYPE_LABELS[value], value)
                            for value in self.create_form_source_types
                        ],
                        value=self._displayed_type,
                        id="sources-create-type",
                        compact=True,
                        allow_blank=False,
                    ),
                    Static(
                        "Active · On" if self.create_draft_active else "Active · Off",
                        classes="sources-create-active-label",
                    ),
                    Switch(
                        value=self.create_draft_active,
                        id="sources-create-active",
                    ),
                    classes="sources-create-type-row",
                )
                # TASK-2302 AC#1: where this source will LAND, stated before
                # it is submitted and changeable. The 2026-08-04 UAT created
                # a source with a watchlist in scope, the first-run guidance
                # having just promised "press New source to add a feed to
                # it", and the source silently went to Unassigned. One
                # compact row: this is a single-value choice, and the form
                # has no full-height row to spare (see the pairing notes
                # above).
                new_destination = Button(
                    "New Watchlist…",
                    id="sources-create-new-watchlist",
                    compact=True,
                    tooltip="Save a new Watchlist now. Your feed stays a draft until you press Create.",
                )
                new_destination.display = self.create_runtime_backend == "local"
                yield Horizontal(
                    Static(
                        (
                            "Watchlist"
                            if self.create_runtime_backend == "local"
                            else "Watchlist (Local only)"
                        ),
                        id="sources-create-watchlist-label",
                        classes="sources-create-field-label",
                    ),
                    PruneSafeSelect(
                        self._destination_options(),
                        value=self._resolved_destination(),
                        id="sources-create-watchlist",
                        allow_blank=False,
                        compact=True,
                        disabled=self.create_runtime_backend != "local",
                    ),
                    new_destination,
                    classes="sources-create-destination-row",
                )
                detail = Static(
                    "", markup=False, id="sources-destination-value", classes="h-auto"
                )
                detail.display = False
                yield detail
                # Tags and the check cadence share a row for the same reason
                # Type and Active do: the pane has no spare rows, and a sixth
                # full-height row would push `Create`/`Cancel` off the bottom.
                # `compact=True` on both, matching the toolbar strips two rows
                # above: it takes the row from three rows to one, which is the
                # rest of what the noise field below costs (TASK-1362).
                with Horizontal(classes="sources-create-tags-row"):
                    yield Static("Tags", classes="sources-create-field-label")
                    yield Input(
                        placeholder="Optional",
                        tooltip="Optional tags, separated by commas",
                        id="sources-create-tags",
                        value=self.create_draft_tags,
                        compact=True,
                    )
                    frequency_label = Static(
                        "Feed checks",
                        id="sources-create-frequency-label",
                        classes="sources-create-field-label",
                    )
                    frequency_label.display = self.create_runtime_backend == "local"
                    yield frequency_label
                    frequency = PruneSafeSelect(
                        self._FREQUENCY_OPTIONS,
                        value=self.create_draft_frequency,
                        id="sources-create-frequency",
                        allow_blank=False,
                        compact=True,
                    )
                    frequency.display = self.create_runtime_backend == "local"
                    yield frequency
                check_help = Static(
                    "Feed checks only. Schedule briefings separately.",
                    id="sources-create-check-help",
                )
                check_help.display = self.create_runtime_backend == "local"
                yield check_help
                # The noise control, spec §2: prefilled, visible, and editable
                # before the source is ever checked. A source's *volume* is
                # not the problem -- a page whose ad slot or view counter
                # rewrites itself reports a change every single check, and
                # nothing on this screen previously let a user say so.
                #
                # TASK-2302 AC#4: rendered only for the types it can affect.
                # CSS selectors describe elements on a scraped PAGE; for an
                # RSS/Atom feed there are no elements for a rule to match, so
                # prefilling four rows of them was prominent, prefilled and
                # inert -- and it cost the rows this form needed for the
                # destination above. The Inspector's own copy of this editor
                # has always been gated the same way
                # (`_is_url_family_source`).
                ignore_selectors = self._ignore_selectors_field()
                ignore_selectors.display = (
                    self.create_runtime_backend == "local"
                    and self._type_takes_ignore_selectors(self._displayed_type)
                )
                yield ignore_selectors
                # `.dialog-buttons` is the same one-row, side-by-side pairing
                # `WatchlistNameDialog` uses for its own Create/Cancel, so the
                # two creation flows read the same (TASK-1035 AC#6). Only the
                # alignment is overridden for this inline form -- see
                # `features/_watchlists.tcss`.
                with Horizontal(classes="dialog-buttons sources-create-buttons"):
                    missing = self._resolved_destination() == self.MISSING_DESTINATION
                    check = Button(
                        "Add and check",
                        id="sources-create-check",
                        variant="primary",
                        disabled=missing,
                        tooltip="Save, then contact this source to fetch items.",
                    )
                    check.display = self.create_runtime_backend == "local"
                    yield check
                    yield Button(
                        "Create",
                        id="sources-create-submit",
                        variant="success",
                        disabled=missing,
                    )
                    yield Button(
                        "Cancel", id="sources-create-cancel", variant="default"
                    )
                    yield Static("Save before opening Settings.")

        yield table

    def _populate_table(self, table: DataTable) -> None:
        """Add one row per filtered source, painting the selected one.

        Shared by `compose()` and `_refresh_table_rows` so the initial paint
        and a filter change can never draw the same row differently.

        Args:
            table: The sources table, already carrying its columns and empty
                of rows.
        """
        selected_key = (
            str(self.selected_source.get("id")) if self.selected_source else None
        )
        filtered = self._filtered_sources()
        self._multi_selection.set_visible_ids(
            tuple(str(source.get("id") or id(source)) for source in filtered)
        )
        for source in filtered:
            row_key = str(source.get("id") or id(source))
            table.add_row(
                *self._source_row_cells(
                    source,
                    row_key == selected_key,
                    row_key in self._multi_selection.selected_ids,
                ),
                key=row_key,
            )
        # The rows were just painted fresh from `selected_source` itself, so
        # this is authoritative going forward -- see
        # `_update_selection_highlight`'s docstring for why a later,
        # non-rebuilding selection change needs to know what to revert.
        self._highlighted_source_key = selected_key

    def _refresh_table_rows(self) -> None:
        """Re-populate the table for a filter change, without a recompose.

        task-15460. `DataTable` rows are data rather than widgets, so
        clearing and re-adding them destroys no widget: the toolbar, an open
        create form, the focused `Input` and its caret all survive a
        keystroke that changes what the table shows. `clear()` keeps the
        columns, which `_update_selection_highlight` reads back.
        """
        try:
            table = self.query_one("#sources-table", DataTable)
        except NoMatches:
            # Seeded before mount by `_build_detail_pane`; `compose()` will
            # apply the filter when it builds the table.
            return
        with table.prevent(DataTable.RowHighlighted, DataTable.CellHighlighted):
            table.clear()
            self._populate_table(table)
            # Rejoin the Inspector target when it returns to the filtered view.
            # A redraw alone never grants authority to the fallback first row.
            key = self._highlighted_source_key
            if key is not None and key in self._multi_selection.visible_ids:
                table.move_cursor(row=table.get_row_index(key), animate=False)
        try:
            self.query_one("#sources-selection-status", Static).update(
                Text(self._selection_status_text())
            )
        except NoMatches:
            pass

    @classmethod
    def _type_takes_ignore_selectors(cls, source_type: Any) -> bool:
        """Whether `ignore_selectors` can affect a source of this type."""
        return str(source_type or "").strip().lower() in cls._URL_FAMILY_TYPES

    def _destination_options(self) -> list[tuple[Text, Any]]:
        """Options for the destination Select: Unassigned, then watchlists.

        Unassigned is always available. A missing destination gets a placeholder
        until the user explicitly chooses another option. Labels are `Text`,
        not `str`: a watchlist name is user-typed, and Textual renders a
        plain-string option through its markup parser.
        """
        options: list[tuple[Text, Any]] = [
            (Text("Unassigned (no watchlist)"), self.UNASSIGNED_DESTINATION)
        ]
        if self.create_runtime_backend != "local":
            return options
        for watchlist in self.watchlist_choices:
            try:
                watchlist_id = int(watchlist["id"])
            except (KeyError, TypeError, ValueError):
                continue
            options.append(
                (
                    Text(str(watchlist.get("name") or f"Watchlist {watchlist_id}")),
                    watchlist_id,
                )
            )
        if self.create_draft_destination not in {value for _, value in options}:
            options.insert(
                0, (Text("Choose a Watchlist or Unassigned"), self.MISSING_DESTINATION)
            )
        return options

    def _resolved_destination(self) -> Any:
        """Never fall back to an unrequested local destination."""
        if self.create_runtime_backend != "local":
            return self.UNASSIGNED_DESTINATION
        draft = self.create_draft_destination
        if any(draft == value for _label, value in self._destination_options()):
            return draft
        return self.MISSING_DESTINATION

    def _sync_submit_destination(self, value: Any) -> None:
        for button in self.query(
            "#sources-create-submit, #sources-create-check"
        ).results(Button):
            button.disabled = value == self.MISSING_DESTINATION

    def _ignore_selectors_field(self) -> TextArea:
        """The prefilled noise-selector field (TASK-1362, spec §2).

        A `TextArea` rather than an `Input` because the stored format is one
        rule per line: newlines separate independent rules and a comma inside
        a line is a CSS selector group, so a single-line control could not
        express the shipped default at all.

        Returns:
            The field, labelled and seeded from `create_draft_ignore_selectors`.
        """
        field = TextArea(
            self.create_draft_ignore_selectors,
            id="sources-create-ignore-selectors",
            # Wrapped, despite one-rule-per-line being the stored format. The
            # field's inner width at 160x42 is 89 columns and the first
            # shipped rule is exactly 89, so `soft_wrap=False` spends one of
            # the field's two content rows on a horizontal scrollbar and
            # leaves a single rule visible. A wrapped continuation row reads
            # as part of the rule above it; a scrollbar eating a quarter of
            # the field does not read as anything.
            soft_wrap=True,
        )
        field.border_title = self._IGNORE_SELECTORS_LABEL
        field.border_subtitle = self._IGNORE_SELECTORS_HELP
        # The long form, where nothing can truncate it (TASK-2302).
        field.tooltip = self._IGNORE_SELECTORS_TOOLTIP
        return field

    @staticmethod
    def source_status_text(source: dict[str, Any]) -> str:
        """What the Status column says about this source.

        TASK-1090. This read `source.get("status")` alone -- a key **no**
        watchlists normalizer emits. `normalize_local_subscription_row`
        publishes `status_summary` (`active`, `inactive`, `error`,
        `error (3)`), and the server normalizer the same. So the Status column
        rendered `-` for every source in every state, including one whose last
        check had just failed: `subscriptions.last_error` was written and the
        screen showed nothing.

        The bare `status` key is kept as a fallback because it is the shape
        this pane's own tests and any hand-built row use.

        Args:
            source: A source row as published to `sources`.

        Returns:
            The status text, or `-` when the backend reported none.
        """
        return str(source.get("status_summary") or source.get("status") or "-")

    @staticmethod
    def source_last_scraped_text(source: dict[str, Any]) -> str:
        """What the Last scraped column says. Same defect as `status` above:
        the normalizers publish `last_checked_or_scraped_at`, so this column
        read `-` even immediately after a successful check.

        TASK-2308: rendered through `humane_timestamp`, in the viewer's local
        zone. The stored value is a full UTC ISO-8601 string with
        microseconds -- 32 characters, in a table whose Name column is the
        one people actually read.

        Args:
            source: A normalized source dict; `last_checked_or_scraped_at`
                (the current normalizer field) is preferred, falling back to
                the older `last_scraped` for any hand-built row that still
                uses it.

        Returns:
            `humane_timestamp` of whichever of the two fields is present, or
            `"-"` when neither is.
        """
        return humane_timestamp(
            source.get("last_checked_or_scraped_at") or source.get("last_scraped")
        )

    @staticmethod
    def source_next_check_text(source: dict[str, Any]) -> str:
        """What the Next check column says.

        Redesign PR-2 Task 2's review (finding 1): the Schedules Queue
        used to project every local watchlist subscription's next-check
        time (`WatchlistProjection._compute_next_run` = `last_checked (or
        created_at) + check_frequency`) into a queue row; Task 2 dropped
        watchlist projections from that unified list per the locked
        product decision that they "have their own home" -- except they
        did not have one anywhere in Watchlists, so that removal orphaned
        this pane's only surviving "when will this run again" signal.
        This column restores it, computed the SAME way, rendered through
        this pane's own `humane_timestamp` idiom (not the Queue's old
        "(overdue Nd)" annotation -- this pane has no other row that uses
        that vocabulary).

        `check_frequency` rides `source["settings"]`
        (`watchlist_normalizers._local_source_settings` already publishes
        it there for a local subscription). A server-backed watchlist
        source's normalizer never receives a check_frequency equivalent
        (grepped: the field is Subscriptions_DB-only, no server model
        carries it) -- those rows honestly read `"-"`, exactly as they
        did in the now-removed Queue projection (`WatchlistProjection`
        only ever read from the local `Subscriptions_DB`).

        Args:
            source: A normalized source dict.

        Returns:
            `humane_timestamp` of the computed next-check time, or `"-"`
            when there is not enough data (no check_frequency, or never
            checked and never created).
        """
        # Function-local import: `Scheduling.services` eagerly imports the
        # full `SchedulingService`/`SchedulingServerClient` stack on
        # package init (same ADR-097 "keep it off the boot census"
        # reasoning already used throughout `schedules_workbench.py` for
        # `scheduler.queue` imports) -- this pane should not pay that
        # weight just to reuse two pure functions.
        from ...Scheduling.services.watchlist_projection import _compute_next_run

        settings = source.get("settings")
        check_frequency = (
            settings.get("check_frequency") if isinstance(settings, dict) else None
        )
        next_run = _compute_next_run(
            source.get("last_checked_or_scraped_at"),
            check_frequency,
            source.get("created_at"),
        )
        if next_run is None:
            return "-"
        return humane_timestamp(next_run)

    @staticmethod
    def _source_row_cells(
        source: dict[str, Any], highlighted: bool, checked: bool = False
    ) -> tuple[Text, ...]:
        """One row's cell values, styled if `highlighted` (task-876).

        Shared between `compose()` (the initial/any-other-reason render) and
        `_update_selection_highlight` (a same-instance selection change,
        which must not rebuild the table) so both draw an identical row.
        """
        style = SourcesPane._SELECTED_ROW_STYLE if highlighted else ""
        # Batch-4 review, I1. `name` is remote-derived: OPML import
        # (`WatchlistOpmlService.parse`) hands an `<outline text=...>`
        # attribute straight to this field with zero sanitization, and a C1
        # control byte (0x80-0x9F, e.g. a single-byte CSI introducer) is
        # valid in XML 1.0's character range -- it survives the OPML parse
        # untouched and would otherwise reach this `Text` cell (and Rich's
        # real render) verbatim. `Text.append`/`Text(...)` only protects
        # against Rich MARKUP, not raw control bytes -- see
        # `html_text.strip_control_characters`'s own docstring, which closed
        # this exact hole for the reader; it did not extend to this pane.
        name = Text("[x] " if checked else "[ ] ", style=style)
        name.stylize(Style(meta={"source_checkbox": str(source.get("id"))}), 0, 3)
        name.append(
            strip_control_characters(
                source.get("name") or source.get("title") or "Untitled"
            )
        )
        return (
            name,
            Text(str(source.get("source_type") or "-"), style=style),
            Text(SourcesPane.source_status_text(source), style=style),
            Text(SourcesPane.source_last_scraped_text(source), style=style),
            Text(SourcesPane.source_next_check_text(source), style=style),
            Text("Yes" if source.get("active") else "No", style=style),
        )

    @staticmethod
    def _matches_status_filter(source: dict[str, Any], status_filter: str) -> bool:
        """Whether a source matches the Status filter's chosen value.

        TASK-1090. Compared `source.get("status")` to the option value with
        `==`, which could never be true for a real source: the normalizers
        publish `status_summary`, and its error form carries a count
        (`error (3)`). Filtering to `Error` -- the whole point of the filter
        for someone whose feeds have started failing -- returned nothing.

        Args:
            source: A source row as published to `sources`.
            status_filter: One of the `_STATUS_OPTIONS` values.

        Returns:
            True when the source's status belongs to that filter bucket.
        """
        status = SourcesPane.source_status_text(source).lower()
        if status_filter == "error":
            # `paused` belongs in the Error bucket too (task-2050 review):
            # an auto-paused source is one that failed PAST the threshold --
            # the most broken feed there is -- and its `status_summary` now
            # reads "paused" rather than "error (N)" (paused wins the
            # precedence). A user filtering to Error to triage broken feeds
            # must not silently miss exactly those. The dedicated Paused
            # bucket below narrows further when wanted.
            return status.startswith("error") or status == "paused"
        if status_filter == "ok":
            # `active` is what a healthy local source reports; `ok` is the
            # hand-built shape used by this pane's own tests.
            return status in ("ok", "active")
        return status == status_filter

    def _filtered_sources(self) -> list[dict[str, Any]]:
        query = self.search_query.strip().lower()
        type_filter = self.source_type_filter
        status_filter = self.status_filter
        active_filter = self.active_filter
        tags_filter = self.tags_filter
        required_tags = (
            [tag.strip().lower() for tag in tags_filter.split(",") if tag.strip()]
            if tags_filter
            else []
        )
        results: list[dict[str, Any]] = []
        for source in self.sources:
            if (
                type_filter != "all"
                and str(source.get("source_type") or "").lower() != type_filter
            ):
                continue
            if status_filter != "all" and not self._matches_status_filter(
                source, status_filter
            ):
                continue
            if active_filter == "active" and not source.get("active"):
                continue
            if active_filter == "inactive" and source.get("active"):
                continue
            if required_tags:
                source_tags = {str(tag).lower() for tag in (source.get("tags") or [])}
                if not any(tag in source_tags for tag in required_tags):
                    continue
            if query:
                text = " ".join(
                    str(source.get(key) or "")
                    for key in ("name", "title", "url", "source_type", "status")
                ).lower()
                if query not in text:
                    continue
            results.append(source)
        return results

    # task-15460: one watcher per filter, all doing the same in-place
    # re-populate. Written out rather than shared through a `watch` alias so
    # each reactive's name still appears where a reader looks for it.
    def watch_search_query(self, search_query: str) -> None:
        self._refresh_table_rows()

    def watch_source_type_filter(self, source_type_filter: str) -> None:
        self._refresh_table_rows()

    def watch_status_filter(self, status_filter: str) -> None:
        self._refresh_table_rows()

    def watch_active_filter(self, active_filter: str) -> None:
        self._refresh_table_rows()

    def watch_tags_filter(self, tags_filter: str) -> None:
        self._refresh_table_rows()

    def watch_sources(self, sources: list[dict[str, Any]]) -> None:
        """Treat assigned rows as visible-order input, never deletion truth."""

    def _address_help(self) -> str:
        if self.create_runtime_backend != "local":
            return "Enter a full address such as https://example.org/feed"
        return (
            "RSS or Atom feeds use https://example.org/feed\n"
            "Web page tracks changes at https://example.org/news"
        )

    def _show_url_error(self, invalid: bool) -> None:
        self._invalid_url = invalid
        self.query_one("#sources-create-url-error").display = invalid
        self.query_one("#sources-create-url-help").display = not invalid

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "sources-search-input":
            self.search_query = event.value
        elif event.input.id == "sources-tags-filter":
            self.tags_filter = event.value
        elif event.input.id == "sources-create-name":
            self.create_draft_name = event.value
            self._post_create_draft_changed()
        elif event.input.id == "sources-create-url":
            self.create_draft_url = event.value
            if self._invalid_url and validate_url(event.value.strip()):
                self._show_url_error(False)
            self._post_create_draft_changed()
        elif event.input.id == "sources-create-tags":
            self.create_draft_tags = event.value
            self._post_create_draft_changed()
        event.stop()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Mirror the noise field's text into the draft (TASK-1362).

        Same contract as the three `Input`s above: without this the text is
        pane-local, and the next workbench rebuild re-seeds the field from
        `create_draft_ignore_selectors`'s default -- silently restoring rules
        the user had just deleted.

        Only this field's own event is consumed. A blanket `event.stop()`
        would swallow the `Changed` of any `TextArea` a future descendant of
        this pane adds, leaving its owner with no signal and no clue why.
        """
        if event.text_area.id == "sources-create-ignore-selectors":
            self.create_draft_ignore_selectors = event.text_area.text
            self._post_create_draft_changed()
            event.stop()

    def _post_create_draft_changed(self) -> None:
        self.post_message(
            CreateFormDraftChanged(
                name=self.create_draft_name,
                url=self.create_draft_url,
                tags=self.create_draft_tags,
                ignore_selectors=self.create_draft_ignore_selectors,
                source_type=self.create_draft_source_type,
                destination=self.create_draft_destination,
                active=self.create_draft_active,
                frequency=self.create_draft_frequency,
            )
        )

    def _clear_create_draft(self) -> None:
        """Reset the draft, e.g. after a successful submit or Cancel."""
        self._invalid_url = False
        self.create_draft_name = ""
        self.create_draft_url = ""
        self.create_draft_tags = ""
        self.create_draft_active = True
        self.create_draft_frequency = DEFAULT_SOURCE_FREQUENCY_SECONDS
        # Back to the pane's defaults, not to whatever was just submitted:
        # the next form is a NEW source, which starts at the scope the user
        # is looking at (TASK-2302) and at the default feed type.
        self.create_draft_source_type = "rss"
        self.create_draft_destination = self.default_destination
        # Back to the shipped default, not to empty: the next time the form
        # opens it is a *new* source, which gets the prefill again. Only a
        # user emptying the field for a source they are creating right now
        # means "this one watches everything" (spec §2).
        self.create_draft_ignore_selectors = default_ignore_selectors_text()
        self._post_create_draft_changed()

    def watch_show_create_form(self, is_open: bool) -> None:
        """Tell the owning screen the create form opened or closed.

        Mirrors `show_create_form` into a `CreateFormVisibilityChanged`
        message so the screen can persist it across a workbench rebuild —
        see that message's docstring for why this pane cannot just rely on
        its own reactive surviving a recompose.

        Also arms the first field to take focus once the recompose this
        assignment triggers has finished mounting it (TASK-1035) — the
        `is_mounted` guard keeps that to a genuinely interactive open, so a
        pane constructed pre-mount by `_build_detail_pane` (re-seeding an
        already-open form after a workbench rebuild) does not later yank
        focus away from wherever the user actually left it.

        Args:
            is_open: The form's new visibility.
        """
        self.set_class(is_open, "sources-editing")
        if self.is_mounted:
            if is_open:
                self._pending_create_focus = self._CREATE_FORM_FIELD_IDS[0]
                # TASK-2302 AC#1: opening the form aims it at the scope the
                # user is looking at right now. Gated on `is_mounted` for the
                # same reason the focus arm above is: `_build_detail_pane`
                # re-opens an already-open form on every workbench rebuild,
                # and resetting the destination there would throw away a
                # choice the user had already made.
                self.create_draft_destination = self.default_destination
            self.post_message(CreateFormVisibilityChanged(is_open))

    def on_mount(self) -> None:
        self.set_class(self.show_create_form, "sources-editing")

    def on_resize(self, event: events.Resize) -> None:
        if self.show_create_form:
            self.call_after_refresh(self._reveal_editor_target)

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if event.widget.id in self._CREATE_FORM_FIELD_IDS:
            self.call_after_refresh(self._reveal_editor_target)

    def _reveal_editor_target(self) -> None:
        """Keep the focused input and its validation or selection in view."""
        target = self._focused_create_field_id()
        if target is None:
            return
        form = self.query_one_optional("#sources-create-form", VerticalScroll)
        if form is None:
            return
        detail = form.query_one("#sources-destination-value", Static)
        choice = form.query_one("#sources-create-watchlist", Select)
        label = next(
            (
                str(label)
                for label, key in self._destination_options()
                if key == choice.value
            ),
            "",
        )
        show_choice = (
            target == choice.id and cell_len(label) >= choice.content_size.width - 3
        )
        detail.update(label if show_choice else "")
        detail.display = show_choice
        related = {
            "sources-create-url": "#sources-create-url-error"
            if self._invalid_url
            else "#sources-create-url-help",
            "sources-create-frequency": "#sources-create-check-help",
            "sources-create-watchlist": "#sources-destination-value",
        }.get(target)

        def reveal() -> None:
            if not form.is_attached or self._focused_create_field_id() != target:
                return
            if related and (note := form.query_one(related)).display:
                form.scroll_to_widget(note, animate=False, immediate=True)
            form.scroll_to_widget(self.screen.focused, animate=False, immediate=True)

        self.call_after_refresh(reveal)

    def _focused_create_field_id(self) -> str | None:
        """Id of this pane's create-form control that currently has focus."""
        if not self.show_create_form or not self.is_mounted:
            return None
        try:
            focused = self.screen.focused
        except NoScreen:
            return None
        if focused is None or focused.id not in self._CREATE_FORM_FIELD_IDS:
            return None
        return focused.id if self in focused.ancestors_with_self else None

    async def recompose(self) -> None:
        """Re-home focus into the create form after this pane rebuilds.

        TASK-1035. `show_create_form` is `reactive(..., recompose=True)`, and
        `Widget.recompose` removes and remounts *every* child of this pane.
        Textual does not move focus when the focused widget is removed that
        way, so pressing `New source` — a `Button` inside this very pane —
        destroyed the widget holding focus and left `Screen.focused` at
        `None`. The form then opened with nothing focused anywhere on the
        screen: typing went to the void, and `Tab` restarted at the head of
        the screen's focus chain (the top navigation bar), 37 presses away
        from the first form field. That is what the 2026-07-28 UAT reported
        as "the create-source form cannot be filled in".

        TASK-1345: `.focus()` below only *schedules* the actual focus change
        (`Widget.focus` posts to `app.call_later`) -- it has not landed by
        the time this method returns. The previous version read and cleared
        `_pending_create_focus` *before* that schedule fired, so a SECOND
        `recompose=True` assignment landing in that gap (`sources` reloading
        from `_load_sources`, a filter changing) remounted the form's fields
        out from under the still-pending callback: it then fired on a
        **detached** widget and was silently dropped, and because the intent
        was already `None`, the interleaving recompose had nothing to
        re-apply either (`_focused_create_field_id()` also reports `None` --
        focus never actually landed). The armed intent was lost to the
        interleave.

        The fix keeps `_pending_create_focus` STICKY -- armed across this
        method -- and only clears it once `_confirm_create_focus` (scheduled
        below) observes that focus has actually landed on the target.
        Whichever recompose in a burst runs LAST therefore wins: each one
        re-applies `.focus()` against whatever is currently mounted, and the
        intent survives until one of them is actually confirmed.

        task-3071 adds a third case ahead of these, checked first: the
        search box (`#sources-search-input`) held focus when the teardown
        started. It used to be that `search_query` was `reactive(...,
        recompose=True)`, so every keystroke rebuilt this pane and destroyed
        the focused input mid-word -- only the first character of a search
        ever landed (the exact bug `ItemsPane.recompose` fixed in
        task-2513). task-15460 removed that trigger (the filters are plain
        reactives now), but the case remains live for every OTHER rebuild
        that can land while the search box is focused -- a `sources` reload,
        a region collapse, the create form opening. Search focus is restored
        to the fresh input and the create-form path below is skipped for
        that rebuild, so a still-armed `_pending_create_focus` cannot yank
        the caret out of the box.

        Two create-form cases are handled, and only these two — focus is
        never taken from anywhere outside this pane's own create form or
        the search box:

        1. The form just opened: `watch_show_create_form` armed
           `_pending_create_focus` with the first field, matching
           `WatchlistNameDialog.on_mount`, which focuses its input.
        2. The form was already open with one of its fields focused, and
           something *else* rebuilt this pane underneath it — a `sources`
           reload, a region collapse. The draft text already survives that
           (`CreateFormDraftChanged`); this puts the caret back with it.
           `_focused_create_field_id()` reports the user's real, CURRENT
           in-form focus and is checked *first* (Qodo, TASK-1345 follow-up)
           precisely so this case wins even while a stale
           `_pending_create_focus` from case 1 is still armed — a user who
           Tabs away during the confirm window is not yanked back to field 0
           by a later, unrelated rebuild.
        """
        # Order matters (Qodo, TASK-1345 follow-up): the user's CURRENT
        # in-form focus wins over the sticky intent, not the other way
        # round. Three cases, all covered by `_focused_create_field_id`'s
        # own guard (it returns `None` unless `screen.focused` is one of
        # this form's fields):
        #   * Mid-burst (case 1, between `.focus()` scheduling and it
        #     landing): `screen.focused` is still `None` (or the widget
        #     that held focus before the form opened), so
        #     `_focused_create_field_id()` reports `None` and the sticky
        #     `_pending_create_focus` correctly wins, carrying the intent
        #     through the drop.
        #   * The user has since Tabbed to another in-form field while the
        #     confirm callback is still armed for a different target: that
        #     field now wins over the stale intent, so an unrelated
        #     recompose landing in that window cannot yank them back to it.
        #   * First open, before the burst's own `.focus()` has run:
        #     `screen.focused` is still the `New source` button, which is
        #     not one of `_CREATE_FORM_FIELD_IDS`, so
        #     `_focused_create_field_id()` is `None` and
        #     `_pending_create_focus` (armed to field 0 by
        #     `watch_show_create_form`) still supplies the target.
        # task-3071: the search box is this pane's OTHER focusable a
        # recompose destroys -- no longer once per keystroke (task-15460),
        # but still on every rebuild that can land while the user is typing
        # -- so capture it alongside the create-form cases.
        # `self.screen.focused`,
        # NOT `self.app.focused`, for the same ScreenStackError reason
        # `ItemsPane.recompose` documents.
        try:
            focused = self.screen.focused if self.is_mounted else None
        except NoScreen:
            focused = None
        search_had_focus = focused is not None and focused.id == "sources-search-input"
        # Capture whether the create form is mounted NOW, while the old DOM
        # still exists: after the rebuild, `show_create_form` alone cannot
        # distinguish "the form is OPENING with this recompose" (its
        # focus-on-open must win over the search box) from "the form was
        # already open" (an in-flight keystroke's focus must win).
        # Qodo, PR #1418.
        form_was_open = bool(self.query("#sources-create-form"))
        restore = self._focused_create_field_id() or self._pending_create_focus
        await super().recompose()
        # Guard explicitly after the await: the pane can be torn down while
        # `super().recompose()` is in flight (a section switch, a region
        # collapse), matching how `lab_frame.py` bails out of its own
        # post-recompose work.
        if not self.is_mounted or not self.is_running:
            return
        if not self.show_create_form:
            # The form closed (Cancel/Create) while this recompose was in
            # flight. Any focus intent still armed is for a form that no
            # longer exists -- drop it so it cannot resurface later and
            # steal focus for an unrelated rebuild (TASK-1345). This runs
            # BEFORE the search branch so a closed form's stale intent is
            # cleared even when the search box keeps focus (Qodo, PR #1418).
            self._pending_create_focus = None
            if self._focus_new_after_cancel:
                self._focus_new_after_cancel = False
                button = self.query_one_optional("#sources-new-button", Button)
                if button is not None:
                    button.focus()
                self.post_message(CreateSourceCancelled())
                return
            if search_had_focus:
                self.call_after_refresh(self._restore_search_focus)
            return
        if search_had_focus and form_was_open:
            # Typing mid-search must keep the box: refocus the fresh input
            # and never let a still-armed create-form intent yank the caret
            # away mid-keystroke -- the same "the user's CURRENT focus wins
            # over a stale intent" ordering the TASK-1345 follow-up pinned
            # for in-form fields. Gated on `form_was_open`: when THIS
            # recompose is the one mounting the form, focus-on-open wins
            # instead (falls through to the restore path below), so the
            # form's auto-focus-first-field behavior survives the screen's
            # deferred open firing while the search box happens to be
            # focused (Qodo, PR #1418).
            self.call_after_refresh(self._restore_search_focus)
            return
        if not restore:
            return
        try:
            self.query_one(f"#{restore}").focus()
        except NoMatches:
            # The only *expected* miss: the form closed, or its fields were
            # rebuilt under a different id, between arming `restore` and
            # getting here. Debug is right for that -- it is not a fault.
            logger.opt(exception=True).debug(
                f"SourcesPane: #{restore} was gone after recompose; nothing to focus."
            )
            return
        except Exception:  # noqa: BLE001 - a widget failure must leave the form usable
            # Anything else is a real fault in the focus path, and this pane
            # exists in its current form *because* focus silently going
            # missing after a recompose shipped to users once already
            # (TASK-1035). Logging that at debug would hide the next
            # occurrence behind "focus is randomly missing" with no signal,
            # so it is warned. Still swallowed: a broken focus restore must
            # not take the screen down with it.
            logger.opt(exception=True).warning(
                f"SourcesPane: unexpected failure focusing #{restore} after "
                "recompose; the create form may open with nothing focused."
            )
            return
        # Keep the intent armed (TASK-1345) and confirm once it has actually
        # landed -- see `_confirm_create_focus` and the docstring above.
        self._pending_create_focus = restore
        self.call_after_refresh(self._confirm_create_focus, restore)

    def _restore_search_focus(self) -> None:
        """Focus the freshly recomposed search input, caret at end of query.

        The search half of `recompose()`'s focus preservation (task-3071),
        mirroring `ItemsPane._restore_search_focus`: the input this runs
        against is always the LIVE replacement mounted by
        `super().recompose()`, so a missing match just means the pane was
        torn down in between -- bail quietly.
        """
        try:
            search = self.query_one("#sources-search-input", Input)
        except NoMatches:
            return
        search.focus()
        search.cursor_position = len(search.value)

    def _confirm_create_focus(self, target: str, attempts: int = 0) -> None:
        """Clear the sticky create-focus intent once landed -- or once the
        form is usable some other way.

        TASK-1345. See `recompose`: `.focus()` only *schedules* the focus
        change, so this is the seam that turns "we asked for focus" into
        "focus actually arrived". Scheduled via `call_after_refresh`, which
        runs after the next screen refresh -- if `.focus()`'s own scheduled
        callback has not fired yet by then, this defers to the refresh after
        THAT one, and so on, until it either confirms, is superseded, or the
        form is usable some other way (below).

        Two outcomes once focus is observed (Qodo, TASK-1345 follow-up -- the
        previous version cleared the intent ONLY when focus was the exact
        `target`, so it either never cleared or rescheduled forever whenever
        focus landed anywhere else):

        1. `screen.focused` is any real widget -- an in-form field (the
           original `target` OR a sibling the user Tabbed to), or something
           outside the form (they clicked away). Either way the mid-burst
           drop is over and the intent's job is done, so it clears without
           re-pulling focus. Clearing on ANY landed focus, not only `target`,
           is what lets `recompose`'s focused-first ordering keep the user
           where they are instead of a stale intent yanking them back.
        2. `screen.focused` is still `None` -- the genuine mid-burst drop
           this whole mechanism exists for. Reschedule, up to
           `_CREATE_FOCUS_CONFIRM_MAX_ATTEMPTS` (20) refreshes. That ceiling
           is safe: every real interleave this pane has to tolerate resolves
           within a handful of refreshes (Textual's own internal
           `call_later`/`call_after_refresh` scheduling, not user-paced
           input), so 20 sits nowhere near a burst any production interleave
           produces. It only ever fires when focus is genuinely never going
           to land -- at which point the form remains fully usable via click
           or Tab, and an unbounded reschedule would just be silent,
           permanent per-refresh work with the intent stuck armed forever.

        Guarded on identity (`self._pending_create_focus != target`): if a
        later recompose has since armed a *different* target, that
        recompose's own confirmation owns clearing the intent, and this
        stale one must not clear a newer arm out from under it.
        """
        if self._pending_create_focus != target:
            return
        if not self.is_mounted or not self.is_running or not self.show_create_form:
            # Torn down or closed while this confirmation was pending --
            # the intent is stale either way.
            self._pending_create_focus = None
            return
        try:
            focused = self.screen.focused
        except NoScreen:
            focused = None
        if focused is not None:
            # Focus reached something real -- an in-form field (the original
            # `target`, OR a sibling the user Tabbed to while this was still
            # pending) OR a widget outside the form (they clicked away).
            # Either way the mid-burst drop this mechanism exists for is over
            # and the intent's job is done: clear it so `recompose`'s
            # focused-first ordering keeps the user wherever they actually
            # are, and never re-pull focus back. (Qodo, TASK-1345 follow-up:
            # the previous version cleared ONLY on the exact `target`, so a
            # stale intent could either reschedule forever or, via the old
            # `pending`-first `recompose` ordering, yank the user off a field
            # they had moved to.)
            self._pending_create_focus = None
            return
        if attempts >= self._CREATE_FOCUS_CONFIRM_MAX_ATTEMPTS:
            # Outcome 3, bound reached: give up rather than reschedule
            # forever with the intent stuck armed. Type-only: no field
            # values, just the target control id and the attempt count.
            logger.debug(
                f"SourcesPane: focus for #{target} never confirmed after "
                f"{attempts} refreshes; giving up -- the form is still "
                "usable via click or Tab."
            )
            self._pending_create_focus = None
            return
        self.call_after_refresh(self._confirm_create_focus, target, attempts + 1)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "sources-type-select":
            self.source_type_filter = str(event.value or "all")
        elif event.select.id == "sources-status-filter":
            self.status_filter = str(event.value or "all")
        elif event.select.id == "sources-active-filter":
            self.active_filter = str(event.value or "all")
        elif event.select.id == "sources-create-type":
            # TASK-2302. The watcher updates the noise field's display in
            # place, preserving the form and the unrelated Sources table.
            source_type = str(event.value or "rss")
            if (
                event.select.value == event.value
                and source_type in self.create_form_source_types
            ):
                self.create_draft_source_type = source_type
                self._post_create_draft_changed()
        elif event.select.id == "sources-create-watchlist":
            if (
                self.create_runtime_backend != "local"
                or event.value != event.select.value
            ):
                return
            self._sync_submit_destination(event.value)
            self.create_draft_destination = event.value
            self.call_after_refresh(self._reveal_editor_target)
            self._post_create_draft_changed()
        elif event.select.id == "sources-create-frequency":
            try:
                self.create_draft_frequency = int(event.value)
            except (TypeError, ValueError):
                self.create_draft_frequency = DEFAULT_SOURCE_FREQUENCY_SECONDS
            self._post_create_draft_changed()
        event.stop()

    def on_switch_changed(self, event: Switch.Changed) -> None:
        """Mirror the Active switch into the durable create-form draft.

        Args:
            event: The switch-change event emitted by the create form.
        """
        if event.switch.id == "sources-create-active":
            self.create_draft_active = event.value
            for label in self.query(".sources-create-active-label").results(Static):
                label.update("Active · On" if event.value else "Active · Off")
            self._post_create_draft_changed()
            event.stop()

    def _cancel_create_form(self) -> None:
        self._focus_new_after_cancel = True
        self.show_create_form = False
        self._clear_create_draft()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = str(event.button.id)
        if button_id == "sources-new-button":
            self.show_create_form = True
        elif button_id == "sources-add-several-button":
            self.post_message(OpenBulkSourcesRequested())
        elif button_id == "sources-create-watchlist-selected":
            source_ids = self._ordered_selected_source_ids()
            if source_ids:
                self.post_message(CreateWatchlistFromSelectedRequested(source_ids))
        elif button_id == "sources-filter-toggle":
            self.show_filter_editor = not self.show_filter_editor
        elif button_id == "sources-create-cancel":
            self._cancel_create_form()
        elif button_id == "sources-create-new-watchlist":
            self.post_message(NewDestinationRequested())
        elif button_id in ("sources-create-submit", "sources-create-check"):
            if event.button.has_focus and (
                not self.query_one(
                    "#sources-create-form", VerticalScroll
                ).scrollable_content_region.contains_region(event.button.region)
                or not event.button.is_on_screen
                or not self.screen.region.contains_region(event.button.region)
            ):
                self._reveal_editor_target()
                return
            self._submit_create_form(check=button_id == "sources-create-check")
        elif button_id == "sources-edit-button" and self.selected_source is not None:
            self.post_message(EditSourceRequested(self.selected_source))
        elif button_id == "sources-preview-button" and self.selected_source is not None:
            self.post_message(PreviewRequested(self.selected_source))
        elif (
            button_id == "sources-check-now-button" and self.selected_source is not None
        ):
            self.post_message(CheckNowRequested(self.selected_source))
        elif button_id == "sources-import-opml-button":
            self.post_message(ImportOpmlRequested())
        elif button_id == "sources-export-opml-button":
            self.post_message(ExportOpmlRequested())
        event.stop()

    def _submit_create_form(self, *, check: bool = False) -> None:
        name = sanitize_string(
            self.query_one("#sources-create-name", Input).value.strip(), max_length=255
        )
        url = sanitize_string(
            self.query_one("#sources-create-url", Input).value.strip(), max_length=2000
        )
        if not name:
            self.query_one("#sources-create-name", Input).focus()
            self.app.notify("Source name is required.", severity="error")
            return
        if not validate_text_input(name, max_length=255):
            self.app.notify(
                "Source name contains invalid characters or is too long.",
                severity="error",
            )
            return
        if not validate_url(url):
            self._show_url_error(True)
            self.query_one("#sources-create-url", Input).focus()
            return
        submitted_type = self.query_one("#sources-create-type", Select).value
        raw_text = str(submitted_type)
        source_type = raw_text
        if source_type not in self.create_form_source_types:
            text = strip_control_characters(raw_text)
            text = " ".join(text.split())
            if len(text) > 40:
                text = f"{text[:39]}…"
            display = self._SOURCE_TYPE_LABELS.get(source_type, text or "Unknown")
            labels = [
                self._SOURCE_TYPE_LABELS[value]
                for value in self.create_form_source_types
            ]
            if len(labels) == 1:
                choices = labels[0]
            elif len(labels) == 2:
                choices = " or ".join(labels)
            else:
                choices = f"{', '.join(labels[:-1])}, or {labels[-1]}"
            self.app.notify(
                f"{self.create_runtime_backend.title()} sources don't support "
                f"'{display}'. Choose {choices}.",
                severity="error",
                markup=False,
            )
            return
        active = self.query_one("#sources-create-active", Switch).value
        tags_text = sanitize_string(
            self.query_one("#sources-create-tags", Input).value.strip(), max_length=1000
        )
        raw_tags = (
            [tag.strip() for tag in tags_text.split(",") if tag.strip()]
            if tags_text
            else []
        )
        tags: list[str] = []
        for tag in raw_tags:
            clean = sanitize_string(tag, max_length=100)
            if clean and validate_text_input(clean, max_length=100):
                tags.append(clean)
            else:
                self.app.notify(
                    f"Tag '{tag}' was skipped due to invalid content.",
                    severity="warning",
                )
        # TASK-2302 AC#1/#2: whatever the destination Select is SHOWING is
        # what travels with the request. Read off the mounted control rather
        # than off `create_draft_destination` so the payload cannot disagree
        # with the row the user is looking at.
        if self.create_runtime_backend != "local":
            destination = self.UNASSIGNED_DESTINATION
        else:
            try:
                destination = self.query_one("#sources-create-watchlist", Select).value
            except NoMatches:
                return
            if destination == self.MISSING_DESTINATION:
                return
        watchlist_id = (
            None if destination == self.UNASSIGNED_DESTINATION else int(destination)
        )
        payload: dict[str, Any] = {
            "name": name,
            "url": url,
            "source_type": source_type,
            "active": active,
            "tags": tags,
            # `None` means Unassigned, which is a real destination and not a
            # missing one -- the pane always supplies this key.
            "watchlist_id": watchlist_id,
        }
        if self.create_runtime_backend == "local":
            try:
                check_frequency = int(
                    self.query_one("#sources-create-frequency", Select).value
                )
            except NoMatches:
                # A teardown can race submission. Preserve the frequency
                # already held by the durable form draft in that case.
                check_frequency = self.create_draft_frequency
            except (TypeError, ValueError):
                check_frequency = DEFAULT_SOURCE_FREQUENCY_SECONDS
            # The control stays mounted so backend switches can update it
            # without replacing the table, but only URL-family sources can
            # use its value. Empty means watch every part of the page.
            if self._type_takes_ignore_selectors(source_type):
                ignore_selectors = sanitize_string(
                    self.query_one("#sources-create-ignore-selectors", TextArea).text,
                    max_length=self._IGNORE_SELECTORS_MAX_LENGTH,
                ).strip()
            else:
                ignore_selectors = ""
            bad_selector = first_invalid_selector(ignore_selectors)
            if bad_selector is not None:
                self.app.notify(
                    invalid_selector_message(bad_selector),
                    severity="error",
                    markup=False,
                )
                return
            payload["check_frequency"] = check_frequency
            payload["ignore_selectors"] = ignore_selectors
        if watchlist_id is not None and self.validate_destination is not None:
            target = self.query_one("#sources-create-watchlist", Select)
            self.run_worker(
                self._submit_checked(
                    target, watchlist_id, payload, self._form_values(), check=check
                ),
                group="source-submit",
                exclusive=True,
            )
        else:
            self._post_submission(payload, check=check)

    def _form_values(self) -> tuple[Any, ...]:
        """Read live edits even if the corresponding Changed event is still queued."""
        return tuple(
            field.text if isinstance(field, TextArea) else field.value
            for field in self.query_one("#sources-create-form").query("*")
            if isinstance(field, (Input, Select, Switch, TextArea))
        )

    async def _submit_checked(
        self,
        target: Select,
        wid: int,
        payload: dict[str, Any],
        submitted: tuple[Any, ...],
        *,
        check: bool,
    ) -> None:
        """A stale choice or late check cannot submit another form."""
        if self.validate_destination is None or not await self.validate_destination(
            wid
        ):
            return
        if (
            self.show_create_form
            and target.is_attached
            and target.value == wid
            and self.create_runtime_backend == "local"
        ):
            if self._form_values() != submitted:
                verb = "Add and check" if check else "Create"
                self.app.notify(
                    f"Feed details changed. Review them and choose {verb} again.",
                    markup=False,
                )
                return
            self._post_submission(payload, check=check)

    def _post_submission(self, payload: dict[str, Any], *, check: bool) -> None:
        self.post_message(
            CreateSourceRequested(
                self.create_runtime_backend,
                payload,
                check=check,
            )
        )
        # ``show_create_form`` is ``recompose=True``. Closing it immediately
        # can tear this pane down before the queued CreateSourceRequested
        # reaches the owning screen, silently dropping a valid submission.
        # Queue the destructive UI reset behind the request instead.
        if not self.call_later(self._finish_create_submit):
            self._finish_create_submit()

    def _finish_create_submit(self) -> None:
        """Close and clear the form after its submit request has propagated."""
        self.show_create_form = False
        self._clear_create_draft()

    def _activate_source(self, source_id: str) -> None:
        # A preloaded pane can select row zero before its watcher can post.
        # Explicit activation must still reach the inspector on an equal value.
        source = row_with_id(self.sources, source_id)
        if source is not None and source == self.selected_source:
            self.post_message(SourceSelected(source))
        else:
            self.selected_source = source

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        event.stop()
        self._activate_source(str(event.row_key.value))

    def on_data_table_cell_selected(self, event: DataTable.CellSelected) -> None:
        event.stop()
        self._activate_source(str(event.cell_key.row_key.value))

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        """Select on cursor movement, which is what a mouse click produces.

        TASK-1100. `RowSelected`/`CellSelected` fire on *activation* — Enter,
        or a second click — not when a click merely moves the cursor onto a
        row. So clicking a source did not select it: `selected_source` stayed
        `None`, `Preview` and `Check now` stayed disabled, and pressing
        `Check now` returned silently because `handle_check_now_requested`
        early-returns on `entity is None`.

        That is why "Check now" appeared to do nothing at all in the
        2026-07-28 live UAT — verified against real feeds, zero runs and zero
        items, with the scrape backend itself working perfectly when driven
        directly.

        TASK-38586. A rebuild of this table also posts a highlight for
        whatever row the cursor falls back on — `_refresh_table_rows` clears
        and re-adds rows on every filter keystroke, and the `sources`
        reactive recomposes the whole table. Acting on those let typing in
        the search box re-select the first filtered row, and the resulting
        `SourceSelected` retarget the Inspector — Check now/Preview/Delete
        could then act on a row the user never chose. Gate on focus exactly
        like the five sibling panes (`highlight_is_user_driven`): user input
        always arrives at a table that owns focus, a rebuild's announcement
        does not. (TASK-1100's own "first row armed on arrival" relied on
        that announcement; `compose()` now arms it explicitly instead.)
        """
        event.stop()
        if not highlight_is_user_driven(event):
            return
        if event.row_key is not None and event.row_key.value is not None:
            self.select_source_by_id(str(event.row_key.value))

    def on_data_table_cell_highlighted(self, event: DataTable.CellHighlighted) -> None:
        """Same, for a table whose cursor is cell-shaped rather than row-shaped."""
        event.stop()
        if not highlight_is_user_driven(event):
            return
        row_key = getattr(event.cell_key, "row_key", None)
        if row_key is not None and row_key.value is not None:
            self.select_source_by_id(str(row_key.value))

    def select_source_by_id(self, source_id: str) -> None:
        """Select the source with the given id and notify listeners."""
        self.selected_source = row_with_id(self.sources, source_id)

    def _announce_arrival_selection(self, source: dict[str, Any]) -> None:
        """Tell the screen about an arrival row picked before mount (TASK-46630).

        `watch_selected_source` posts only once the pane is mounted, and the
        arrival row can be picked earlier: in the first compose, when the pane
        is built with its rows loaded, or in a recompose that Textual runs at
        the end of the pane's Mount dispatch, when rows land while the
        end-of-Compose flush is running.
        Unannounced, the row stayed highlighted with Preview/Check now armed
        while the Inspector showed nothing, and clicking it changed nothing
        because it was already selected. Queued with `call_later`, this runs
        once mounting has finished, and only if the row is still selected.
        """
        if self.selected_source is source:
            self.post_message(SourceSelected(source))

    def watch_selected_source(self, source: dict[str, Any] | None) -> None:
        if self.is_mounted:
            self.post_message(SourceSelected(source))
        self._update_action_buttons()
        self._update_selection_highlight(source)

    def watch_busy_source_ids(self, _busy_source_ids: frozenset[str]) -> None:
        """Repaint Check now, without a recompose, when a check starts or ends.

        TASK-2309. Mirrors `watch_selected_source`'s repaint-not-rebuild
        choice above, for the identical reason.

        Args:
            _busy_source_ids: The reactive's new value (Textual's watcher
                convention passes it), unused directly -- `_update_action_
                buttons`/`_is_check_now_busy` re-read the current value off
                `self.busy_source_ids` instead, the same indirection
                `watch_selected_source` already uses for its own reactive.
        """
        self._update_action_buttons()

    def _is_check_now_busy(self, source: dict[str, Any] | None) -> bool:
        """Whether `source` (typically `self.selected_source`) has a check
        in flight right now, per the screen's `busy_source_ids` mirror."""
        if source is None:
            return False
        source_key = str(source.get("id") or "")
        return bool(source_key) and source_key in self.busy_source_ids

    def _update_selection_highlight(self, source: dict[str, Any] | None) -> None:
        """Move the table's selected-row highlight without rebuilding it.

        Mirrors `_update_action_buttons` immediately below: `selected_source`
        is deliberately not `recompose=True` (a selection must not rebuild
        the table under the user -- it would discard scroll position and
        the DataTable's own cursor), so a bare reactive assignment leaves
        `compose()`'s row styling stale. This targets exactly the two rows
        that changed -- the previous highlight (if any, reverted) and the
        new one (if present in the currently-filtered table) -- via
        `DataTable.update_cell`, the same "surgical update, not a rebuild"
        approach `_update_action_buttons` already takes for the two action
        buttons.
        """
        new_key = str(source.get("id")) if source else None
        old_key = self._highlighted_source_key
        if new_key == old_key:
            return
        try:
            table = self.query_one("#sources-table", DataTable)
        except NoMatches:
            self._highlighted_source_key = new_key
            return
        column_keys = list(table.columns)
        for row_key, highlighted in ((old_key, False), (new_key, True)):
            if row_key is None:
                continue
            candidate = next(
                (s for s in self.sources if str(s.get("id") or "") == row_key), None
            )
            if candidate is None:
                continue
            cells = self._source_row_cells(
                candidate,
                highlighted,
                row_key in self._multi_selection.selected_ids,
            )
            for column_key, value in zip(column_keys, cells, strict=False):
                try:
                    table.update_cell(row_key, column_key, value, update_width=False)
                except CellDoesNotExist:
                    pass
        self._highlighted_source_key = new_key

    def on_key(self, event: events.Key) -> None:
        """Cancel a focused draft or dispatch selection commands to the table."""
        if event.key == "escape" and self._focused_create_field_id():
            event.stop()
            self._cancel_create_form()
            return
        if not self.apply_selection_command(event.key):
            return
        event.stop()

    def on_source_table_checkbox_pressed(
        self, event: SourceTable.CheckboxPressed
    ) -> None:
        event.stop()
        self.apply_selection_command("space", clicked_id=event.source_id)

    def apply_selection_command(
        self, command: str, *, clicked_id: str | None = None
    ) -> bool:
        """Apply one focus-valid key/palette selection command."""
        try:
            table = self.query_one("#sources-table", DataTable)
        except NoMatches:
            return False
        if not table.has_focus:
            return False
        # A filter can hide every checked source. Clearing needs no row cursor.
        if command == "x":
            self._multi_selection.clear()
            self._update_multi_selection_ui()
            return True
        if table.row_count == 0 or table.cursor_row < 0:
            return False
        row_key, _column_key = table.coordinate_to_cell_key((table.cursor_row, 0))
        source_id = str(row_key.value)
        if command == "space":
            if (
                clicked_id is not None
                and clicked_id not in self._multi_selection.visible_ids
            ):
                return False
            self._multi_selection.toggle(clicked_id or source_id)
        elif command in {"shift+up", "shift+down"}:
            # DataTable.sort reorders the view without changing the source list.
            self._multi_selection.set_visible_ids(
                tuple(str(row.key.value) for row in table.ordered_rows)
            )
            target_id = self._multi_selection.shift(
                source_id, -1 if command == "shift+up" else 1
            )
            table.move_cursor(
                row=self._multi_selection.visible_ids.index(target_id),
                animate=False,
            )
        elif command == "v":
            self._multi_selection.toggle_visible()
        else:
            return False
        self._update_multi_selection_ui()
        return True

    def _ordered_selected_source_ids(self) -> tuple[str, ...]:
        selected = self._multi_selection.selected_ids
        order = self._authoritative_source_ids or tuple(
            str(source.get("id"))
            for source in self.sources
            if source.get("id") is not None
        )
        return tuple(source_id for source_id in order if source_id in selected)

    def _update_multi_selection_ui(self) -> None:
        """Refresh selection markers, count, action state, and owner mirror."""
        try:
            table = self.query_one("#sources-table", DataTable)
            name_column = list(table.columns.keys())[0]
            for source in self._filtered_sources():
                source_id = str(source.get("id") or id(source))
                highlighted = source_id == self._highlighted_source_key
                name = self._source_row_cells(
                    source,
                    highlighted,
                    source_id in self._multi_selection.selected_ids,
                )[0]
                table.update_cell(source_id, name_column, name, update_width=False)
            self.query_one("#sources-selection-status", Static).update(
                Text(self._selection_status_text())
            )
            self._update_action_buttons()
            group_button = self.query_one("#sources-create-watchlist-selected", Button)
            group_button.label = self._group_label()
            group_button.disabled = (
                self.create_runtime_backend != "local"
                or not 1 <= len(self._multi_selection.selected_ids) <= 100
            )
        except (CellDoesNotExist, NoMatches, IndexError):
            pass
        if self.is_mounted:
            self.post_message(
                SourceSelectionChanged(self._ordered_selected_source_ids())
            )

    def _group_label(self) -> str:
        if self.create_runtime_backend != "local":
            return "Create Watchlist from selected (Local only)"
        count = len(self._multi_selection.selected_ids)
        return (
            f"Group {count} selected…" if count else "Create Watchlist from selected…"
        )

    def _selection_status_text(self) -> str:
        count = len(self._multi_selection.selected_ids)
        if count > 100:
            return f"{self._multi_selection.status_text} · choose at most 100"
        # The row verbs act on the focused row, not on the checked set. Its name
        # goes last: a long one is what may be cut off, not the key hints.
        row = self.selected_source or {}
        title = row.get("title") or row.get("name")
        name = " ".join(strip_control_characters(str(title or "")).split())
        named = f" · Row: {name}" if name else ""
        if self._multi_selection.hidden_count:
            return f"{self._multi_selection.status_text}  {SOURCE_HINT}{named}"
        return f"{count} selected, 0 hidden  {SOURCE_HINT}{named}"

    def _update_action_buttons(self) -> None:
        """Keep Preview/Check-now in step with this pane's own selection.

        `selected_source` is deliberately not `recompose=True` (a selection
        change must not rebuild the table under the user), so the `disabled=`
        values `compose()` baked in never move on their own -- exactly the
        reason `RunsPane` already carries a method of this name for Cancel
        and Re-run. Without it the two buttons keep whatever state the last
        *recompose* happened to leave them in: armed against a source the
        screen has since deselected (whole-branch review, Finding 4), or
        greyed out over a source the user just clicked.
        """
        try:
            preview_button = self.query_one("#sources-preview-button", Button)
            check_now_button = self.query_one("#sources-check-now-button", Button)
        except NoMatches:
            return
        disabled = self.selected_source is None
        preview_button.disabled = disabled
        self.query_one("#sources-edit-button", Button).disabled = disabled
        if status := self.query("#sources-selection-status"):
            status.first(Static).update(Text(self._selection_status_text()))
        # TASK-2309: Check now additionally disables, and relabels, while the
        # selected source has a check in flight -- the busy state a second,
        # confused click must see rather than silently queuing a duplicate
        # run. `Preview` is unaffected: it makes no write and a check running
        # is no reason to block reading the same feed.
        check_now_busy = self._is_check_now_busy(self.selected_source)
        check_now_button.disabled = disabled or check_now_busy
        check_now_button.label = self._check_label(check_now_busy)

    def _check_label(self, busy: bool) -> str:
        if busy:
            return "Checking..."
        return "Check row" if self._multi_selection.selected_ids else "Check now"
