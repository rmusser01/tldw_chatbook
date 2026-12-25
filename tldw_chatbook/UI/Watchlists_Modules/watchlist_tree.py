"""Left-rail watchlist tree: roots, watchlists, lazily-loaded sources.

This is the screen's primary navigation surface. Selecting a node sets a
*scope* that the centre header's scoped summary and the Items region read,
which is why the message carries a structured `TreeScope` rather than a
bare id — "watchlist 1" and "source 10 inside watchlist 1" are different
scopes with the same numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self

from tldw_chatbook.Utils.input_validation import escape_markup
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Button, Static


if TYPE_CHECKING:
    from ...Subscriptions.watchlist_bundle_service import WatchlistBundleService


def read_rail_watchlists(service: WatchlistBundleService) -> list[dict[str, Any]]:
    """Attach the writing clock off-loop in one batch, never per tree node."""
    rows = service.list_rail_watchlists()
    scheduled = {r["id"]: r for r in rows if r.get("schedule_revision") is not None}
    if not scheduled:
        return rows

    from ...Scheduling.services.briefing_projection import (
        has_successful_feed_check,
        next_briefing_eligibility,
    )
    from .briefing_receipts import local_schedule_time
    from .screen_diagnostics import LOCAL_ERRORS, logger

    try:
        schedules = service.db.list_briefing_schedules()
    except LOCAL_ERRORS as exc:
        logger.warning("Could not read Watchlist timing ({})", type(exc).__name__)
        return rows
    for schedule in schedules:
        row = scheduled.get(schedule["watchlist_id"])
        if (
            not row
            or schedule["briefing_schedule_revision"] != row["schedule_revision"]
        ):
            continue
        if not schedule["member_count"]:
            row["briefing_status"] = "Blocked · Add a feed"
        elif not has_successful_feed_check(schedule):
            row["briefing_status"] = "Needs a successful check"
        else:
            try:
                due = local_schedule_time(next_briefing_eligibility(schedule))
            except (TypeError, ValueError, OverflowError, KeyError):
                row["briefing_status"] = "Check schedule time"
            else:
                row["briefing_status"] = f"Next attempt\n{due}"
    return rows


ALL_SOURCES_BUCKET = -2
UNASSIGNED_BUCKET = -1
# The Starred smart feed (TASK-3072 plan task 6). Its badge rides the same
# `counts` mapping as every other node -- the screen inserts this bucket
# from `get_flagged_items_count()` on every tree-data load, so the badge
# refreshes through the existing debounced counts path.
STARRED_BUCKET = -3
# The Today smart feed (TASK-3791 plan task 4): unread items at/after local
# midnight, from `get_unread_items_count_since`. All Unread needs no bucket
# of its own -- its badge is the same unread count `ALL_SOURCES_BUCKET`
# already carries (one fact, two angles).
TODAY_BUCKET = -4

# App-controlled constant, never user data: the same markup rule as the
# article list's glyphs (`_STAR_GLYPH` there) -- a remote feed title never
# supplies this string.
_STARRED_LABEL = "★ Starred"

SourceParentContext = Literal["all", "unassigned", "unread", "watchlist"]
AggregateRootKind = Literal["all", "unassigned", "unread"]


@dataclass(frozen=True)
class TreeScope:
    """What the user has selected, as the panes need to understand it.

    Args:
        kind: Selected aggregate, watchlist, source, or smart-feed kind.
        watchlist_id: Selected watchlist or contextual source parent id.
        source_id: Selected source id.
        parent_context: Parent occurrence that qualifies a source selection.
    """

    kind: Literal[
        "all", "unassigned", "watchlist", "source", "starred", "unread", "today"
    ]
    watchlist_id: int | None = None
    source_id: int | None = None
    parent_context: SourceParentContext | None = None


class TreeScopeChanged(Message):
    """Posted when the tree selection changes."""

    def __init__(self, scope: TreeScope) -> None:
        self.scope = scope
        super().__init__()


class TreeViewChanged(Message):
    """Posted when the user opens or closes a node, or changes the tag filter.

    The owning screen mirrors this, for the same reason `SourcesPane` posts
    `CreateFormDraftChanged`: this widget is built by a factory the screen
    calls on every full recompose (a section switch, a tree-data reload, a
    local-snapshot apply), so a brand new `WatchlistTree` is constructed and
    pane-local view state would silently reset under the user.

    Args:
        user_view: The sending tree's own `WatchlistTree.user_view`, not a copy:
            a message that lands late then still tells its latest state.
    """

    def __init__(self, user_view: Mapping[str, Any]) -> None:
        self.user_view = user_view
        super().__init__()


def with_toggles(open_keys: frozenset[Any], toggles: Mapping[Any, bool]) -> frozenset:
    """Apply what the user opened or closed to a set of open nodes.

    Args:
        open_keys: The nodes that are open now.
        toggles: ``True`` for each node the user opened, ``False`` for closed.

    Returns:
        A frozenset of the nodes that are open afterwards.
    """
    return frozenset(k for k in {*open_keys, *toggles} if toggles.get(k, True))


class CreateWatchlistRequested(Message):
    """Posted when the user asks for a new watchlist (task-895).

    Carries no id: creation has no subject yet. The owning screen prompts
    for a name and calls ``WatchlistBundleService.create``; the tree does
    not touch the service itself, matching how every other action on this
    screen is routed (`CreateSourceRequested`, `SaveRuleRequested`, ...).
    """


class RenameWatchlistRequested(Message):
    """Posted when the user asks to rename the watchlist in scope."""

    def __init__(self, watchlist_id: int) -> None:
        self.watchlist_id = watchlist_id
        super().__init__()


class DeleteWatchlistRequested(Message):
    """Posted when the user asks to delete the watchlist in scope."""

    def __init__(self, watchlist_id: int) -> None:
        self.watchlist_id = watchlist_id
        super().__init__()


class AddSourceToWatchlistRequested(Message):
    """Posted when the user asks to add a source to the watchlist in scope."""

    def __init__(self, watchlist_id: int) -> None:
        self.watchlist_id = watchlist_id
        super().__init__()


class RemoveSourceFromWatchlistRequested(Message):
    """Posted when the user asks to drop the source node in scope.

    Both ids are carried because membership is many-to-many: "source 10"
    alone does not say which watchlist it is being removed from, the same
    reason the source node's own id is watchlist-qualified.
    """

    def __init__(self, watchlist_id: int, source_id: int) -> None:
        self.watchlist_id = watchlist_id
        self.source_id = source_id
        super().__init__()


def _being_removed(widget: Widget) -> bool:
    """Whether Textual is removing ``widget``: it reports it hidden meanwhile."""
    return not widget.display and widget.styles.display != "none"


def _on_twin(
    button: Button,
    apply: Callable[[Button], object],
    tree: WatchlistTree | None = None,
) -> None:
    """Run ``apply`` on ``button``'s twin in the rebuilt tree, once it exists.

    Queued on the tree when only its children are being replaced, else on
    the screen: the queue the rebuild itself runs on (the tree's recompose,
    the screen's `_drain_surface_refresh`), so the callback runs once the new
    buttons are mounted. A rebuild run from anywhere else could get there
    first and find no twin; the press or focus is then dropped, as before.
    A tag button is matched by its text, because its id is its position in a
    list the rebuild may have changed. Nothing happens when the entry is gone.

    Args:
        button: The button that was pressed or focused.
        apply: What to do to its twin.
        tree: The button's tree, when the caller knows it: the button may
            already be detached by the tree's own recompose.
    """
    if tree is None:
        tree = next((n for n in button.ancestors if isinstance(n, WatchlistTree)), None)
    try:
        host: Widget = (
            tree
            if tree is not None and not _being_removed(tree)
            else (tree or button).screen
        )
    except Exception:  # noqa: BLE001 - already detached: nothing to hand over to
        return
    tag = (button.id or "").startswith("wl-tree-tag-")
    label = str(button.label)

    def run() -> None:
        selector = ".watchlist-tree-tag" if tag else f"#{button.id}"
        for twin in host.query(selector).results(Button):
            if (
                twin is not button
                and twin.display
                and (not tag or str(twin.label) == label)
            ):
                apply(twin)
                return

    host.call_later(run)


class _TreeButton(Button):
    """A tree button whose press and focus outlive a rebuild of the tree.

    The screen replaces the whole tree on every reload, and the tree
    recomposes itself on an expand, a tag filter or a write switch; both
    remove every button. `Button.press` posted `Pressed` to the button, to
    bubble up from there, so a press queued just before a rebuild was dropped
    with the old button, and a focused button left focus on the rail body
    (TASK-46250). Here the press goes straight to the tree, and a press or
    focus held by something being removed moves to the same entry in the
    rebuilt tree.
    """

    def press(self) -> Self:
        if self.disabled or self.styles.display == "none":
            return self
        tree = next((n for n in self.ancestors if isinstance(n, WatchlistTree)), None)
        if tree is None:
            return super().press()
        if self.display:
            self._start_active_affect()
        if not tree.post_message(Button.Pressed(self)):
            _on_twin(self, lambda twin: twin.press())
        return self

    def on_blur(self) -> None:
        """Keep focus on this entry when a rebuild took it away."""
        if not _being_removed(self):
            return
        try:
            screen = self.screen
        except Exception:  # noqa: BLE001 - already detached
            return
        fallback = screen.focused
        if fallback is not None and fallback not in self.ancestors:
            return  # moved by the user, not by the removal: leave it there

        def refocus(twin: Button) -> None:
            # `set_focus`, not `twin.focus()`: that applies later, through the
            # app's queue, and so could override a focus set after this check.
            if screen.focused is fallback:
                screen.set_focus(twin)

        _on_twin(self, refocus)


class OpenWatchlistBriefing(Message):
    """Open the current result for a named list."""

    def __init__(self, watchlist_id: int) -> None:
        super().__init__()
        self.watchlist_id = watchlist_id


class WatchlistTree(Vertical):
    """Roots, watchlists with counts, lazily-expanded sources, tag filters."""

    expanded: reactive[frozenset[int]] = reactive(frozenset(), recompose=True)
    expanded_root_kinds: reactive[frozenset[AggregateRootKind]] = reactive(
        frozenset(), recompose=True
    )
    active_tag: reactive[str | None] = reactive(None, recompose=True)
    # task-876: the node matching the screen's `tree_scope` -- read-only from
    # this widget's own perspective. Unlike `expanded`/`active_tag`, this
    # value never originates from a click inside the tree itself: a real
    # tree click already knows which scope it just posted (the owning screen
    # reconciles `tree_scope` in `_apply_tree_scope`, since a breadcrumb
    # promotion moves the same reactive without touching this widget at
    # all), so there is no watcher here mirroring it back up -- only the
    # screen writes it, via `_build_tree_pane` (seeding a freshly constructed
    # instance, the same way `expanded`/`active_tag` are seeded) and
    # `watch_tree_scope` (pushing into the still-mounted instance after a
    # real click or a breadcrumb promotion, since neither rebuilds this
    # widget on its own).
    active_scope: reactive["TreeScope | None"] = reactive(None)
    # task-895: why the five write verbs cannot run right now, or `None`
    # when they can. A single string because it is used verbatim in two
    # places -- the disabled buttons' tooltips and the visible note under
    # them -- so there is no way for the hover copy and the on-screen copy
    # to drift apart. Screen-owned like every other reactive here (the
    # screen derives it from `runtime_backend` and service availability),
    # and `recompose=True` because it changes which buttons are disabled.
    write_disabled_reason: reactive[str | None] = reactive(None, recompose=True)
    selection_disabled_reason: reactive[str | None] = reactive(None, recompose=True)

    def __init__(
        self,
        watchlists: Sequence[Mapping[str, Any]],
        counts: Mapping[int, Mapping[str, int]],
        source_rows_loader: Callable[[int], Sequence[Mapping[str, Any]]],
        expanded: frozenset[int] | Sequence[int] = (),
        active_tag: str | None = None,
        active_scope: "TreeScope | None" = None,
        write_disabled_reason: str | None = None,
        source_counts: Mapping[int, Mapping[str, int]] | None = None,
        all_source_rows: Sequence[Mapping[str, Any]] = (),
        unassigned_source_rows: Sequence[Mapping[str, Any]] = (),
        expanded_root_kinds: Sequence[AggregateRootKind] = (),
        unread_pin_source_id: int | None = None,
        selection_disabled_reason: str | None = None,
        schedules_enabled: bool = True,
        scheduler_running: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.add_class("watchlist-tree")
        self._watchlists = list(watchlists)
        self._schedules_enabled = schedules_enabled
        self._scheduler_running = scheduler_running
        self._counts = dict(counts)
        self._load_source_rows = source_rows_loader
        # Per-source {total, unread} for the source-node badges (task-2513
        # Task 8). `counts` above is keyed by watchlist/bucket and cannot
        # answer for a source; a source missing here renders no badge,
        # which is the honest state for "no items yet".
        self._source_counts: dict[int, Mapping[str, int]] = dict(source_counts or {})
        self._all_source_rows = self._sorted_source_rows(all_source_rows)
        self._unassigned_source_rows = self._sorted_source_rows(unassigned_source_rows)
        self._unread_pin_source_id = unread_pin_source_id
        self._source_cache: dict[int, list[Mapping[str, Any]]] = {}
        # What the user changed on THIS tree, by reactive name: opened (True) or
        # closed (False) nodes, and the tag filter once it was touched. Not whole
        # sets, as a recovery rail hides what is open (TASK-48491). The screen
        # reads it on each change message and on a rebuild, which can run before
        # the message lands (TASK-48460). Never cleared, so it outranks the
        # screen's copy while this tree is mounted: a reset on the screen side
        # must also reach the tree.
        self.user_view: dict[str, Any] = {"expanded": {}, "expanded_root_kinds": {}}
        # `set_reactive`, not plain assignment: both reactives are
        # `recompose=True`, so assigning here would queue a recompose of a
        # widget that has not composed once yet -- rebuilding identical
        # children a tick after mount -- and would fire the watchers below,
        # bouncing the seeded value straight back at the screen as if the
        # user had just expanded something. `set_reactive` sets the value
        # without validators or watchers, and `compose()` reads it on the
        # FIRST render because it runs after this constructor.
        self.set_reactive(WatchlistTree.expanded, frozenset(expanded))
        self.set_reactive(
            WatchlistTree.expanded_root_kinds,
            frozenset(expanded_root_kinds),
        )
        self.set_reactive(WatchlistTree.active_tag, active_tag)
        self.set_reactive(WatchlistTree.active_scope, active_scope)
        self.set_reactive(WatchlistTree.write_disabled_reason, write_disabled_reason)
        self.set_reactive(
            WatchlistTree.selection_disabled_reason,
            selection_disabled_reason,
        )

    # --- rendering ---

    #: TASK-2304 AC#3. Every node in this tree renders a bare number after
    #: its name, and nothing on screen said what that number counted -- the
    #: 2026-08-04 UAT watched it read 0 while the centre header said
    #: "(1 source)" and reasonably concluded the two disagreed about the same
    #: fact. They never described the same fact: this one is UNREAD ITEMS
    #: (`SubscriptionsDB.get_watchlist_item_counts`), the header's is SOURCES
    #: in the current tree scope.
    #:
    #: A legend row rather than a per-node suffix ("All sources  0 unread"):
    #: the rail's interior is 26 columns (`.watchlists-region-left_rail` is
    #: 28 wide), a suffix costs 7 of them on EVERY node, and any label that
    #: overflows renders with an ellipsis -- which
    #: `test_watchlists_left_rail_is_labelled_when_expanded` rightly fails on.
    #: One row labels every node at once and cannot truncate. The tooltips
    #: say it too, so the answer is available both ways.
    _COUNT_LEGEND = "Counts: unread items"

    def compose(self) -> ComposeResult:
        yield from self._action_bar()
        yield Static(
            self._COUNT_LEGEND,
            id="wl-tree-count-legend",
            classes="watchlist-tree-count-legend",
        )
        yield from self._aggregate_root_node(
            "all", "All sources", ALL_SOURCES_BUCKET, self._all_source_rows
        )
        yield from self._aggregate_root_node(
            "unassigned",
            "Unassigned",
            UNASSIGNED_BUCKET,
            self._unassigned_source_rows,
        )
        # TASK-3791 plan task 4: the smart-feed cluster. All Unread reads
        # the same bucket as All sources (its badge IS the global unread
        # count); Today's rides TODAY_BUCKET, which the screen inserts from
        # the local-midnight unread count on every tree-data load.
        yield from self._aggregate_root_node(
            "unread",
            "All Unread",
            ALL_SOURCES_BUCKET,
            [
                row
                for row in self._all_source_rows
                if self._source_counts.get(int(row["id"]), {}).get("unread", 0) > 0
                or int(row["id"]) == self._unread_pin_source_id
            ],
        )
        yield self._root_node("today", "Today", TODAY_BUCKET)
        yield self._root_node(
            "starred",
            _STARRED_LABEL,
            STARRED_BUCKET,
            phrase=self._starred_phrase,
        )

        for watchlist in self._visible_watchlists():
            yield from self._watchlist_node(watchlist)

        tags = self._all_tags()
        if tags:
            yield Static("", classes="watchlist-tree-spacer")
            for index, tag in enumerate(tags):
                # Tag text is free-form (spaces, slashes, non-ASCII) and
                # Textual ids are restricted to [a-zA-Z_-][a-zA-Z0-9_-]*, so
                # the id is the tag's position in the ordered tag list, not
                # the tag text itself. The visible label still shows the
                # (escaped) tag text.
                button = _TreeButton(
                    f"#{escape_markup(tag)}",
                    id=f"wl-tree-tag-{index}",
                    compact=True,
                    tooltip=(
                        f'Clear the "{escape_markup(tag)}" tag filter.'
                        if tag == self.active_tag
                        else f'Show only watchlists tagged "{escape_markup(tag)}".'
                    ),
                )
                button.add_class("watchlist-tree-tag")
                if tag == self.active_tag:
                    button.add_class("is-active")
                yield button

    # Copy for an action that *could* run but has no subject yet. Kept
    # beside the action table rather than inlined so the two "pick
    # something first" messages read as one vocabulary, and so a disabled
    # button always has a reason -- a bare `disabled=True` with no tooltip
    # is the shape of defect this program has already fixed once.
    _NEEDS_WATCHLIST = "Select a watchlist in the tree first."
    _NEEDS_SOURCE = "Select a source inside a watchlist first."

    # Matched exactly, not by prefix: `wl-tree-remove-source` and
    # `wl-tree-node-source-1-10` would both survive a naive
    # `startswith("wl-tree-")` split, and the node ids are parsed positionally
    # further down.
    _ACTION_BUTTON_IDS = frozenset(
        {
            "wl-tree-new",
            "wl-tree-rename",
            "wl-tree-delete",
            "wl-tree-add-source",
            "wl-tree-remove-source",
        }
    )

    def _action_bar(self) -> ComposeResult:
        """The tree's five write verbs, plus why they are off when they are.

        Rendered above the roots so the rail reads "here is what you can do,
        here is what you have". Enablement is derived from `active_scope`
        (rename/delete/add operate on the watchlist in scope; remove
        operates on the source node in scope) and from
        `write_disabled_reason`, which the screen sets when the backend or
        the runtime cannot service a write at all.

        Every disabled button carries the reason as its tooltip, and the
        blocking reason is *also* rendered as a visible line when it is not
        scope-related -- a user should not have to hover to learn that the
        server backend has no wire path for these edits.
        """
        scope = self.active_scope
        reason = self.write_disabled_reason
        on_watchlist = (
            scope is not None
            and scope.kind == "watchlist"
            and scope.watchlist_id is not None
        )
        on_source = (
            scope is not None
            and scope.kind == "source"
            and scope.watchlist_id is not None
            and scope.source_id is not None
        )

        def action(
            label: str,
            button_id: str,
            *,
            allowed: bool,
            blocked_copy: str,
            ready_copy: str,
        ) -> Button:
            disabled_reason = reason if reason else (None if allowed else blocked_copy)
            button = _TreeButton(
                label,
                id=button_id,
                compact=True,
                disabled=disabled_reason is not None,
                tooltip=disabled_reason or ready_copy,
            )
            button.add_class("watchlist-tree-action")
            return button

        yield Horizontal(
            action(
                "New",
                "wl-tree-new",
                allowed=True,
                blocked_copy="",
                ready_copy="Create a new watchlist.",
            ),
            action(
                "Rename",
                "wl-tree-rename",
                allowed=on_watchlist,
                blocked_copy=self._NEEDS_WATCHLIST,
                ready_copy="Rename the selected watchlist.",
            ),
            action(
                "Delete",
                "wl-tree-delete",
                allowed=on_watchlist,
                blocked_copy=self._NEEDS_WATCHLIST,
                ready_copy="Delete the selected watchlist. Its sources are kept.",
            ),
            classes="watchlist-tree-actions",
        )
        yield Horizontal(
            # TASK-2303 AC#1. This button ASSIGNS a source that already
            # exists; it does not make one. Labelled "Add source" it was one
            # of three near-synonyms on the same screen ("Add source",
            # "Create source", "New Source") covering two different
            # operations, and the 2026-08-04 UAT read it as a third way to
            # create a feed. The vocabulary is split by verb now: NEW brings
            # a source into existence, ADD files one that already does, and
            # the tooltip names the other operation so a user who wanted it
            # is not left guessing.
            action(
                "Add existing",
                "wl-tree-add-source",
                allowed=on_watchlist,
                blocked_copy=self._NEEDS_WATCHLIST,
                ready_copy=(
                    "Add a source you already have to the selected watchlist. "
                    "To make a new one, use New source under Sources."
                ),
            ),
            action(
                "Remove",
                "wl-tree-remove-source",
                allowed=on_source,
                blocked_copy=self._NEEDS_SOURCE,
                ready_copy="Remove the selected source from its watchlist.",
            ),
            classes="watchlist-tree-actions",
        )
        if reason:
            yield Static(
                reason,
                id="wl-tree-actions-unavailable",
                classes="watchlist-tree-actions-note",
            )

    @staticmethod
    def _unread_phrase(unread: int) -> str:
        """ "3 unread items" / "1 unread item" / "No unread items".

        TASK-2304 AC#3, the hover half of the answer. Says the word the bare
        number cannot, on the node the pointer is actually over, including
        the zero case -- "0" beside a name the user has just assigned a
        source to is the exact reading the UAT could not resolve.
        """
        if unread == 0:
            return "No unread items"
        noun = "item" if unread == 1 else "items"
        return f"{unread} unread {noun}"

    @staticmethod
    def _starred_phrase(starred: int) -> str:
        """The Starred root's hover phrase (TASK-3072).

        The legend row labels the rail's numbers "unread items"; this one
        badge counts STARRED items instead, so the node's own tooltip must
        say the true word -- the same TASK-2304 AC#3 honesty rule, applied
        to the one node the legend does not describe.
        """
        if starred == 0:
            return "No starred items"
        noun = "item" if starred == 1 else "items"
        return f"{starred} starred {noun}"

    def _root_node(
        self,
        key: str,
        label: str,
        bucket: int,
        *,
        phrase: Callable[[int], str] | None = None,
    ) -> Button:
        count = self._counts.get(bucket, {}).get("unread", 0)
        phrase_fn = phrase if phrase is not None else self._unread_phrase
        button = _TreeButton(
            f"{label}  {count}",
            id=f"wl-tree-node-{key}",
            compact=True,
            tooltip=f"Show {label.lower()}. {phrase_fn(count)}.",
        )
        button.add_class("watchlist-tree-root")
        # `key` is a root kind -- "all", "unassigned", "unread", "today" or
        # "starred" (the only five callers, in `compose()`) -- each also a
        # valid `TreeScope.kind` value.
        if self.active_scope == TreeScope(kind=key):
            button.add_class("is-active")
        return button

    def _aggregate_root_node(
        self,
        key: AggregateRootKind,
        label: str,
        bucket: int,
        rows: Sequence[Mapping[str, Any]],
    ) -> ComposeResult:
        """Render one aggregate parent with separate expansion and scope targets."""
        is_open = key in self.expanded_root_kinds
        expander = _TreeButton(
            "▾" if is_open else "▸",
            id=f"wl-tree-expand-root-{key}",
            compact=True,
            tooltip=f"{'Collapse' if is_open else 'Expand'} {label.lower()}.",
        )
        expander.add_class("watchlist-tree-expander")
        yield Horizontal(
            expander,
            self._root_node(key, label, bucket),
            classes="watchlist-tree-row",
        )
        if is_open:
            if rows:
                for row in rows:
                    yield self._source_node(row, parent_context=key)
            else:
                empty_copy = {
                    "all": "No Watchlists sources yet.",
                    "unassigned": "No unassigned feeds",
                    "unread": "No unread feeds",
                }[key]
                yield Static(
                    empty_copy,
                    id=f"wl-tree-empty-{key}",
                    classes="watchlist-tree-empty",
                )

    def _source_node(
        self,
        row: Mapping[str, Any],
        *,
        parent_context: SourceParentContext,
        watchlist_id: int | None = None,
    ) -> Button:
        """Render one occurrence of a feed beneath its contextual parent."""
        source_id = int(row["id"])
        source_name = escape_markup(str(row["name"]))
        source_unread = self._source_counts.get(source_id, {}).get("unread", 0)
        badge = f"  {source_unread}" if source_unread > 0 else ""
        occurrence = (
            f"{watchlist_id}-{source_id}"
            if parent_context == "watchlist"
            else f"{parent_context}-{source_id}"
        )
        source = _TreeButton(
            f"    {source_name}{badge}",
            id=f"wl-tree-node-source-{occurrence}",
            compact=True,
            disabled=self.selection_disabled_reason is not None,
            tooltip=(
                self.selection_disabled_reason
                or (
                    f"Show items from {source_name}. "
                    f"{self._unread_phrase(source_unread)}."
                )
            ),
        )
        source.add_class("watchlist-tree-source")
        if self.active_scope == TreeScope(
            kind="source",
            parent_context=parent_context,
            watchlist_id=watchlist_id,
            source_id=source_id,
        ):
            source.add_class("is-active")
        return source

    def _watchlist_node(self, watchlist: Mapping[str, Any]) -> ComposeResult:
        watchlist_id = int(watchlist["id"])
        unread = self._counts.get(watchlist_id, {}).get("unread", 0)
        is_open = watchlist_id in self.expanded
        caret = "▾" if is_open else "▸"
        watchlist_name = escape_markup(str(watchlist["name"]))

        expander = _TreeButton(
            caret,
            id=f"wl-tree-expand-{watchlist_id}",
            compact=True,
            tooltip=(
                f"Collapse {watchlist_name}."
                if is_open
                else f"Expand {watchlist_name}."
            ),
        )
        expander.add_class("watchlist-tree-expander")

        node = _TreeButton(
            f"{watchlist_name}  {unread}",
            id=f"wl-tree-node-watchlist-{watchlist_id}",
            compact=True,
            tooltip=(
                f"Show sources in {watchlist_name}. {self._unread_phrase(unread)}."
            ),
        )
        node.add_class("watchlist-tree-watchlist")
        if self.active_scope == TreeScope(kind="watchlist", watchlist_id=watchlist_id):
            node.add_class("is-active")

        # TASK-997: one row, not two. These were yielded as two separate
        # children of the tree's `Vertical`, so the chevron stacked ABOVE the
        # name -- and, inheriting Textual's `min-width: 16`, painted seven
        # columns in from the left of a 26-column rail rather than beside
        # anything. Every watchlist cost two rows of the screen's primary
        # navigation. The row is a container, so both buttons keep their own
        # ids, and a press goes straight to `on_button_pressed` (`_TreeButton`).
        yield Horizontal(expander, node, classes="watchlist-tree-row")
        scheduled = watchlist.get("schedule_revision") is not None
        if scheduled:
            status = watchlist.get("briefing_status") or "Timing unavailable"
            if not self._schedules_enabled:
                status = "Scheduling disabled"
            elif not self._scheduler_running:
                status = "Scheduler stopped"
            yield Static(
                status,
                id=f"wl-tree-schedule-{watchlist_id}",
                classes="h-auto",
                markup=False,
            )
        if watchlist.get("has_briefing") or scheduled:
            yield _TreeButton(
                "Open latest" if watchlist.get("has_briefing") else "View schedule",
                id=f"wl-tree-latest-{watchlist_id}",
                compact=True,
                tooltip=escape_markup(f"Open Briefings for {watchlist['name']}"),
            )

        if is_open:
            for row in self._sorted_source_rows(self._source_rows(watchlist_id)):
                # A source can belong to more than one watchlist, so the id
                # is qualified by watchlist — otherwise two expanded
                # watchlists sharing a source would mount two buttons with
                # the same id (a MountError) and the scope would be
                # ambiguous besides.
                yield self._source_node(
                    row,
                    parent_context="watchlist",
                    watchlist_id=watchlist_id,
                )

    # --- data ---

    def _visible_watchlists(self) -> list[Mapping[str, Any]]:
        if self.active_tag is None:
            return self._watchlists
        return [w for w in self._watchlists if self.active_tag in (w.get("tags") or [])]

    def _all_tags(self) -> list[str]:
        seen: list[str] = []
        for watchlist in self._watchlists:
            for tag in watchlist.get("tags") or []:
                if tag not in seen:
                    seen.append(tag)
        return seen

    def _source_rows(self, watchlist_id: int) -> list[Mapping[str, Any]]:
        """Fetch a watchlist's sources once, on first expand."""
        if watchlist_id not in self._source_cache:
            self._source_cache[watchlist_id] = list(
                self._load_source_rows(watchlist_id)
            )
        return self._source_cache[watchlist_id]

    @staticmethod
    def _sorted_source_rows(
        rows: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]]:
        """Return stable, case-insensitive feed order for every branch."""
        return sorted(
            rows,
            key=lambda row: (str(row.get("name") or "").casefold(), int(row["id"])),
        )

    # --- interaction ---

    def _note_toggles(self, name: str, old: frozenset, new: frozenset) -> None:
        """Record and report which nodes the user opened or closed."""
        if self.is_mounted:
            self.user_view[name].update({key: key in new for key in old ^ new})
            self.post_message(TreeViewChanged(self.user_view))

    def watch_expanded(self, old: frozenset[int], new: frozenset[int]) -> None:
        """Tell the owning screen what is open, so it survives a recompose.

        Args:
            old: Watchlist ids that were expanded.
            new: Watchlist ids that are expanded now.
        """
        self._note_toggles("expanded", old, new)

    def watch_expanded_root_kinds(
        self, old: frozenset[AggregateRootKind], new: frozenset[AggregateRootKind]
    ) -> None:
        """Mirror independently expanded aggregate parents to the screen.

        Args:
            old: Aggregate root kinds that were expanded.
            new: Aggregate root kinds that are expanded now.
        """
        self._note_toggles("expanded_root_kinds", old, new)

    def watch_active_tag(self, tag: str | None) -> None:
        """Tell the owning screen the tag filter, for the same reason.

        Args:
            tag: Active tag filter, or ``None`` when cleared.
        """
        if self.is_mounted:
            self.user_view["active_tag"] = tag
            self.post_message(TreeViewChanged(self.user_view))

    def watch_active_scope(self, scope: TreeScope | None) -> None:
        """Move the active marker in place so scope commits retain focus.

        Args:
            scope: Committed navigation scope, or ``None``.
        """
        if not self.is_mounted:
            return
        self._sync_scope_action_controls(scope)
        for button in self.query(".is-active"):
            button.remove_class("is-active")
        button_id = self._scope_button_id(scope)
        if button_id is None:
            return
        try:
            self.query_one(f"#{button_id}", Button).add_class("is-active")
        except NoMatches:
            return

    def _sync_scope_action_controls(self, scope: TreeScope | None) -> None:
        """Patch scope-dependent action buttons without recomposing the tree."""
        on_watchlist = (
            scope is not None
            and scope.kind == "watchlist"
            and scope.watchlist_id is not None
        )
        on_watchlist_source = (
            scope is not None
            and scope.kind == "source"
            and scope.parent_context == "watchlist"
            and scope.watchlist_id is not None
            and scope.source_id is not None
        )
        actions = (
            (
                "wl-tree-rename",
                on_watchlist,
                self._NEEDS_WATCHLIST,
                "Rename the selected watchlist.",
            ),
            (
                "wl-tree-delete",
                on_watchlist,
                self._NEEDS_WATCHLIST,
                "Delete the selected watchlist. Its sources are kept.",
            ),
            (
                "wl-tree-add-source",
                on_watchlist,
                self._NEEDS_WATCHLIST,
                "Add a source you already have to the selected watchlist. "
                "To make a new one, use New source under Sources.",
            ),
            (
                "wl-tree-remove-source",
                on_watchlist_source,
                self._NEEDS_SOURCE,
                "Remove the selected source from its watchlist.",
            ),
        )
        for button_id, allowed, blocked_copy, ready_copy in actions:
            try:
                button = self.query_one(f"#{button_id}", Button)
            except NoMatches:
                continue
            disabled_reason = self.write_disabled_reason or (
                None if allowed else blocked_copy
            )
            button.disabled = disabled_reason is not None
            button.tooltip = disabled_reason or ready_copy

    @staticmethod
    def _scope_button_id(scope: TreeScope | None) -> str | None:
        """Return the exact mounted occurrence id for a tree scope."""
        if scope is None:
            return None
        if scope.kind in {"all", "unassigned", "unread", "today", "starred"}:
            return f"wl-tree-node-{scope.kind}"
        if scope.kind == "watchlist" and scope.watchlist_id is not None:
            return f"wl-tree-node-watchlist-{scope.watchlist_id}"
        if scope.kind != "source" or scope.source_id is None:
            return None
        if scope.parent_context == "watchlist" and scope.watchlist_id is not None:
            occurrence = f"{scope.watchlist_id}-{scope.source_id}"
        elif scope.parent_context in {"all", "unassigned", "unread"}:
            occurrence = f"{scope.parent_context}-{scope.source_id}"
        else:
            return None
        return f"wl-tree-node-source-{occurrence}"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if _being_removed(self):
            # This tree is being replaced, so its state may be stale: press
            # the same entry in the new one instead (TASK-46250).
            event.stop()
            _on_twin(event.button, lambda twin: twin.press(), tree=self)
            return

        if button_id in self._ACTION_BUTTON_IDS:
            event.stop()
            self._post_action(button_id)
            return

        if button_id.startswith("wl-tree-latest-"):
            event.stop()
            self.post_message(OpenWatchlistBriefing(int(button_id.rsplit("-", 1)[1])))
            return

        if button_id.startswith("wl-tree-expand-"):
            event.stop()
            if button_id.startswith("wl-tree-expand-root-"):
                root_kind = button_id.removeprefix("wl-tree-expand-root-")
                expanded_roots = set(self.expanded_root_kinds)
                expanded_roots.symmetric_difference_update({root_kind})
                self.expanded_root_kinds = frozenset(expanded_roots)
                return
            watchlist_id = int(button_id.rsplit("-", 1)[1])
            expanded = set(self.expanded)
            expanded.symmetric_difference_update({watchlist_id})
            self.expanded = frozenset(expanded)
            return

        if button_id.startswith("wl-tree-tag-"):
            event.stop()
            index = int(button_id[len("wl-tree-tag-") :])
            tags = self._all_tags()
            if 0 <= index < len(tags):
                tag = tags[index]
                self.active_tag = None if tag == self.active_tag else tag
            return

        scope: TreeScope | None = None
        if button_id == "wl-tree-node-all":
            scope = TreeScope(kind="all")
        elif button_id == "wl-tree-node-unassigned":
            scope = TreeScope(kind="unassigned")
        elif button_id == "wl-tree-node-unread":
            scope = TreeScope(kind="unread")
        elif button_id == "wl-tree-node-today":
            scope = TreeScope(kind="today")
        elif button_id == "wl-tree-node-starred":
            scope = TreeScope(kind="starred")
        elif button_id.startswith("wl-tree-node-watchlist-"):
            scope = TreeScope(
                kind="watchlist", watchlist_id=int(button_id.rsplit("-", 1)[1])
            )
        elif button_id.startswith("wl-tree-node-source-"):
            if self.selection_disabled_reason is not None:
                return
            remainder = button_id[len("wl-tree-node-source-") :]
            parent_part, _, source_part = remainder.partition("-")
            if parent_part in {"all", "unassigned", "unread"}:
                scope = TreeScope(
                    kind="source",
                    parent_context=parent_part,
                    source_id=int(source_part),
                )
            else:
                scope = TreeScope(
                    kind="source",
                    parent_context="watchlist",
                    watchlist_id=int(parent_part),
                    source_id=int(source_part),
                )

        if scope is not None:
            event.stop()
            self.post_message(TreeScopeChanged(scope))

    def _post_action(self, button_id: str) -> None:
        """Turn an action press into the matching request message.

        Re-checks `write_disabled_reason` and the scope rather than trusting
        the `disabled=` flag `compose()` baked in: a disabled Button never
        emits `Pressed`, so in practice this is belt-and-braces -- but the
        scope can also be pushed in from the screen (`watch_tree_scope`)
        between renders, and posting a rename for a scope that names no
        watchlist would hand the screen an id it cannot resolve.
        """
        if self.write_disabled_reason:
            return
        if button_id == "wl-tree-new":
            self.post_message(CreateWatchlistRequested())
            return

        scope = self.active_scope
        if scope is None:
            return
        if button_id == "wl-tree-remove-source":
            if (
                scope.kind == "source"
                and scope.parent_context == "watchlist"
                and scope.watchlist_id is not None
                and scope.source_id is not None
            ):
                self.post_message(
                    RemoveSourceFromWatchlistRequested(
                        watchlist_id=int(scope.watchlist_id),
                        source_id=int(scope.source_id),
                    )
                )
            return

        if scope.kind != "watchlist" or scope.watchlist_id is None:
            return
        watchlist_id = int(scope.watchlist_id)
        if button_id == "wl-tree-rename":
            self.post_message(RenameWatchlistRequested(watchlist_id))
        elif button_id == "wl-tree-delete":
            self.post_message(DeleteWatchlistRequested(watchlist_id))
        elif button_id == "wl-tree-add-source":
            self.post_message(AddSourceToWatchlistRequested(watchlist_id))
