"""Shared Console shell region framing helper.

Moved verbatim out of ``ChatScreen._frame_console_region`` (wave-1 console
decomposition) so region widgets under `UI/Console_Modules/` can apply the
same visible workbench frame without importing `chat_screen` itself, which
would create an import cycle (the screen imports the regions).

TASK-20937.3: the workbench is one edge-owned surface. The grid owns only
its top/bottom separators, Context owns its right divider, Inspect owns its
left divider, and the transcript owns no frame edge.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from typing import Any

from textual.css.query import QueryError
from textual.message_pump import NoActiveAppError
from textual.widgets import Button

from ...Chat.console_rail_state import console_rail_width_band

#: Canonical home of the Console shell frame color/border constants (moved
#: here from `chat_screen.py`, wave-1 console decomposition task 2, so this
#: module never needs to import the screen it is extracted from — that
#: import would be circular once `chat_screen.py` imports `frame_console_
#: region` back from here). `chat_screen.py` imports these three names from
#: this module for its own remaining direct references.
CONSOLE_FRAME_COLOR = "#6f7782"
CONSOLE_FRAME_BORDER = ("solid", CONSOLE_FRAME_COLOR)
CONSOLE_QUIET_FRAME_BORDER = ("none", CONSOLE_FRAME_COLOR)
CONSOLE_FOCUS_FRAME_BORDER = ("solid", "#0178D4")


def frame_console_region(
    widget: Any,
    *,
    top: bool = True,
    bottom: bool = True,
    edges: tuple[str, ...] | None = None,
    variant: str = "solid",
) -> Any:
    """Apply a visible Textual-native workbench frame.

    Args:
        widget: The Console shell region widget to frame in place.
        top: When False, suppresses the top border (used where an adjacent
            region already renders that edge).
        bottom: When False, suppresses the bottom border (used inside the
            workspace grid, whose own bottom border is the bottom stack's
            single separator — TASK-17651).
        edges: Explicit frame edges. When omitted, the legacy top/bottom
            switches apply and left/right remain present.
        variant: ``"solid"`` for the standard visible frame, ``"quiet"`` for
            a borderless frame that still carries the frame color.

    Returns:
        The same `widget`, mutated in place with frame styling applied.
    """
    widget.remove_class(
        "console-frame-solid",
        "console-frame-quiet",
        "border-none",
        "console-frame-top",
        "console-frame-right",
        "console-frame-bottom",
        "console-frame-left",
    )
    widget.add_class(
        "console-frame-quiet" if variant == "quiet" else "console-frame-solid"
    )
    if variant == "quiet":
        return widget
    if edges is None:
        edges = tuple(
            edge
            for edge, enabled in (
                ("top", top),
                ("right", True),
                ("bottom", bottom),
                ("left", True),
            )
            if enabled
        )
    for edge in edges:
        widget.add_class(f"console-frame-{edge}")
    return widget


def _set_class_restyling_only(
    region: Any, class_name: str, on: bool, reached: list[Any]
) -> None:
    """Toggle ``class_name`` on ``region``, restyling only it and ``reached``.

    A plain ``set_class`` makes Textual restyle the region's whole subtree.
    Each caller passes every node a rule naming its class can style (each
    bound pinned by a test), so restyling only those is exact.
    """
    region.set_class(on, class_name, update=False)
    try:
        region.app.stylesheet.update_nodes([region, *reached], animate=True)
    except NoActiveAppError:
        pass


#: The transcript focus cue; one rule paints it, on the title row.
TRANSCRIPT_REGION_FOCUSED = "console-transcript-region-focused"


def _paint_transcript_region_focus(region: Any, focused: bool) -> None:
    """Toggle the transcript focus cue without restyling every row.

    The class sits on the region so its one rule reaches the title row, but
    the region holds every transcript row and a class change restyles its
    whole subtree: 29-37 s per focus change at 3,000 rows (TASK-33628.5.1).
    Only the region and the title can match a rule naming the class (pinned
    by ``Tests/UI/test_console_long_chat_bounds.py``), so only they restyle.
    """
    if region.has_class(TRANSCRIPT_REGION_FOCUSED) == focused:
        return
    reached: list[Any] = []
    try:
        reached.append(region.query_one("#console-transcript-title"))
    except QueryError:
        pass
    _set_class_restyling_only(region, TRANSCRIPT_REGION_FOCUSED, focused, reached)


#: The edge focus cue on the four edge-owned regions. Its rules style only
#: the region's own divider and the region's collapse/open control.
EDGE_REGION_FOCUSED = "console-edge-region-focused"


def _paint_edge_region_focus(
    framed: Any, focused_within: bool, focus_control: Any | None
) -> None:
    """Toggle a rail's edge focus cue without restyling the rail's subtree.

    A plain ``set_class`` makes Textual restyle the region's whole subtree:
    every node in the Inspect rail (about 160) or the Context rail (about
    140, conversation browser included). Live, that held the UI loop a
    median 47 ms on each Inspect-rail open and 62 ms on each close, up to
    293 ms in one callback at load 12-16 (TASK-33620.15.1.4). Only the
    region and its control can match a rule naming the class (pinned by
    ``Tests/UI/test_console_edge_focus_restyle_scope.py``), so only they
    restyle.
    """
    if framed.has_class(EDGE_REGION_FOCUSED) != focused_within:
        _set_class_restyling_only(
            framed,
            EDGE_REGION_FOCUSED,
            focused_within,
            [] if focus_control is None else [focus_control],
        )
    if focus_control is not None:
        focus_control.styles.text_style = "bold underline" if focused_within else "none"


def sync_console_focus_paint(screen: Any, focused: Any | None) -> None:
    """Paint dimension-stable focus cues on the Console-owned rail edges."""

    try:
        transcript_region = screen.query_one("#console-transcript-region")
    except QueryError:
        pass
    else:
        _paint_transcript_region_focus(
            transcript_region,
            screen._is_descendant_or_self(focused, transcript_region),
        )
    for region_id, accent_edge, control_id in (
        ("console-left-rail", "right", "console-context-rail-collapse"),
        ("console-context-rail-handle", "right", "console-context-rail-open"),
        ("console-right-rail", "left", "console-inspector-rail-collapse"),
        ("console-inspector-rail-handle", "left", "console-inspector-rail-open"),
    ):
        try:
            framed = screen.query_one(f"#{region_id}")
        except QueryError:
            continue
        focused_within = screen._is_descendant_or_self(focused, framed)
        try:
            focus_control = framed.query_one(f"#{control_id}", Button)
        except QueryError:
            focus_control = None
        _paint_edge_region_focus(framed, focused_within, focus_control)


def rail_resize_pending(screen: Any) -> bool:
    """Return whether a width change still waits for the Console's rail handler.

    A settings save or a cold config postpones that handler, and Textual holds
    the resize event itself for a moment. With no width band to compare with,
    any postponed resize counts, as it does for the handler.

    Args:
        screen: The Console screen.
    """
    band = screen._last_console_workspace_width_band
    if band is None:
        # Nothing handled since a compose, or a swap that left it to the handler.
        postponed = getattr(screen, "_console_config_retries", None) or {}
        return "_adapt_console_workspace_to_width" in postponed
    return band != console_rail_width_band(screen._console_rail_available_columns())


@contextmanager
def rail_width_handoff(screen: Any, rail_state: Any) -> Iterator[None]:
    """Carry focus and the collapse notice across a width change's rail swap.

    Wrap the visibility sync that swaps the rails: hiding a control drops its
    focus, so what was focused and open has to be read first. Nothing is carried
    or announced on a Console kept alive behind another tab: the keyboard is in
    that tab, and the notice, given once per session, would show over it.

    Args:
        screen: The Console screen, with both rails and handles mounted.
        rail_state: The rail state the wrapped sync applies.
    """
    if screen not in screen.app.screen_stack:
        yield
        return
    focused = screen.focused  # Its own, kept also under a dialog.
    sides = []
    for rail_id, handle_id, name, is_open in (
        ("console-left-rail", "console-context-rail-handle", "context", rail_state.left_open),
        ("console-right-rail", "console-inspector-rail-handle", "inspector", rail_state.right_open),
    ):
        rail = screen.query_one(f"#{rail_id}")
        handle = screen.query_one(f"#{handle_id}")
        sides.append((rail, handle, name, is_open, bool(rail.display)))
    yield
    # TASK-32327: a rail the width closes is named, not silently gone.
    screen._notify_console_responsive_rail_collapse(
        rail_state=rail_state,
        left_was_open=sides[0][-1],
        right_was_open=sides[1][-1],
    )
    for rail, handle, name, is_open, _was_open in sides:
        if not is_open and screen._is_descendant_or_self(focused, rail):
            owner, action = handle, "open"
        elif is_open and screen._is_descendant_or_self(focused, handle):
            owner, action = rail, "collapse"
        else:
            continue
        button = screen.query_one(f"#console-{name}-rail-{action}", Button)
        if owner.display and button.display:
            button.focus()


def _app_style_inputs(app: Any) -> tuple:
    return frozenset(app.classes), app.pseudo_classes


def note_suspend_style_inputs(screen: Any) -> None:
    """Record the App's classes and pseudo-classes as the screen leaves (TASK-38950)."""
    screen._console_suspend_style_inputs = _app_style_inputs(screen.app)


def skip_unchanged_resume_restyle(screen: Any, event: Any) -> None:
    """Spare a return Textual's whole-screen restyle when no style input moved.

    TASK-38950: ``Screen._on_screen_resume`` restyles every node when its
    ``ScreenResume`` asks, and ``switch_screen`` always asks: 538-554 of the
    Console's 555 nodes on each return, 55-58 ms of CPU at load 9. A node's own
    class or pseudo-class change restyles it at once, current screen or not.
    What a covered screen misses is a reparse of the rules (a theme change, a
    sheet another screen loaded) and a change to the App node's classes or
    pseudo-classes, which restyle only the screens on top. So the flag is
    cleared only when the rules are the very list the last full restyle used
    and the App's classes and pseudo-classes are the ones it used and the ones
    the screen left with. This runs before Textual's handler (the dispatch
    walks the most derived class first), which still does all its other work.

    Every ``pop_screen`` posts ``refresh_styles=False`` and Textual restyles
    nothing. If the App's classes or pseudo-classes moved while the screen was
    covered, its nodes may hold the old ones, so the next return restyles.
    """
    app = screen.app
    if not event.refresh_styles:
        if _app_style_inputs(app) != getattr(
            screen, "_console_suspend_style_inputs", None
        ):
            screen._console_resume_style_inputs = None
        return
    inputs = (app.stylesheet.rules, *_app_style_inputs(app))
    styled = getattr(screen, "_console_resume_style_inputs", None)
    if (
        styled is not None
        and styled[0] is inputs[0]
        and styled[1:]
        == inputs[1:]
        == getattr(screen, "_console_suspend_style_inputs", None)
    ):
        event.refresh_styles = False
    screen._console_resume_style_inputs = inputs


#: Style rules a widget's rendered style reads from its ancestors as well as
#: itself (Textual 8.2.8 ``Widget.get_visual_style`` / ``DOMNode.rich_style``
#: walk the ancestors for these). A child caches that style keyed on its OWN
#: pseudo classes and clears it only when it is itself restyled, so a rule
#: setting one of these on a node needs the node's subtree restyled too.
ANCESTOR_READ_RULES = frozenset(
    {
        "auto_color",
        "color",
        "background",
        "background_tint",
        "text_style",
        "opacity",
        "text_opacity",
        "tint",
        "link_color",
        "auto_link_color",
        "link_background",
        "link_style",
        "link_color_hover",
        "auto_link_color_hover",
        "link_background_hover",
        "link_style_hover",
    }
)


def apply_scoped_breakpoints(
    node: Any, breakpoints: list[tuple[int, str]], height: int
) -> None:
    """Set ``node``'s breakpoint class, restyling only what its rules style.

    TASK-38950: Textual's ``Screen._on_resize`` flips a breakpoint class with a
    whole-screen restyle, on the Console's first layout and at every height
    change across 24/25 rows. A rule naming the class can style only the nodes
    its target selector names (the key Textual's ``rules_map`` matches nodes
    by); their subtrees are restyled too only when the rule sets a property
    descendants read from them (``ANCESTOR_READ_RULES``, TASK-39132). Same
    class choice as ``Screen._get_breakpoint_classes``; an empty name means
    no class at or above its threshold (the shell's ``-console-compact``).
    """
    wanted = dict.fromkeys((name for _, name in breakpoints if name), False)
    for threshold, name in sorted(breakpoints, reverse=True):
        if height >= threshold:
            if name:
                wanted[name] = True
            break
    if all(node.has_class(name) == on for name, on in wanted.items()):
        return
    node.update_classes(wanted, update=False)
    stylesheet = node.app.stylesheet
    rules = stylesheet.rules
    cached = getattr(node, "_console_breakpoint_names", None)
    if cached is not None and cached[0] is rules and cached[1] == frozenset(wanted):
        names, deep = cached[2:]
    else:  # One scan per parsed sheet: 5,843 selector strings cost 139 ms at load 86.
        names, deep = set(), set()
        for rule in rules:
            selectors = rule.selectors
            if any(f".{name}" in selectors for name in wanted):
                names |= rule.selector_names
                if ANCESTOR_READ_RULES & rule.styles.get_rules().keys():
                    deep |= rule.selector_names
        node._console_breakpoint_names = (rules, frozenset(wanted), names, deep)
    targets = [n for n in node.walk_children(with_self=True) if n._selector_names & names]
    stylesheet.update_nodes(
        dict.fromkeys(
            chain.from_iterable(
                n.walk_children(with_self=True) if n._selector_names & deep else (n,)
                for n in targets
            )
        ),
        animate=False,
    )
