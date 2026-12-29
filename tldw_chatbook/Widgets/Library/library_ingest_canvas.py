"""Library ingest canvas: local-file ingest form + job queue (render-from-state)."""

from __future__ import annotations

import re
import weakref
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any

from tldw_chatbook.Utils.input_validation import escape_markup
from textual import on
from textual.app import ComposeResult
from textual.compose import compose
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.events import DescendantFocus
from textual.message import Message
from textual.geometry import Size
from textual.widget import Widget
from textual.widgets import (
    Button,
    Checkbox,
    Collapsible,
    Input,
    Select,
    Static,
    TextArea,
)

from tldw_chatbook.Library.ingest_capabilities import (
    ANALYSIS_STATE_FIELD,
    OptionField,
    TypeGroupCapabilities,
    _is_installed,
    capabilities_for_backend,
    field_disabled_state,
    get_capabilities,
    select_option_label,
    type_group_state_summary,
)
from tldw_chatbook.Library.library_ingest_jobs import IngestJobState
from tldw_chatbook.Workspaces.conversation_browser_state import (
    format_console_relative_age,
)
from tldw_chatbook.Library.library_ingest_state import (
    INGEST_CANCEL_BATCH_ID_PREFIX,
    INGEST_STORAGE_RECEIPT,
    WEB_LOCAL_SINGLE_PAGE_NOTE,
    validate_ingest_option_value,
    IngestQueueGroup,
    IngestQueueRow,
    LibraryIngestCanvasState,
    build_intro_lines,
    build_web_scope_note,
    format_ingest_progress_line,
    group_ingest_queue_rows,
    library_ingest_retry_label,
)
from tldw_chatbook.Widgets.Library.library_canvas_sync import (
    PostRecomposeCallback,
)
from tldw_chatbook.Widgets.detach_safe_text_area import DetachSafeTextArea


def _command_short_name(command: str) -> str:
    """A compact identifier for an install command's copy button.

    Prefers the pyproject extra (``pip install -e ".[audio]"`` -> ``audio``)
    because that is the part users recognise; anything else truncates.

    (live-verify round) The bracketed spelling this used to return
    (``.[audio]``) never reached the screen: a ``Button`` label is parsed
    as Textual content markup, which ate ``[audio]`` as a style tag and
    left every one of the six or seven stacked buttons rendering the
    identical string "Copy install command (.)" -- the disambiguation was
    invisible exactly when there was most to disambiguate. The extra's
    bare name says the same thing and survives the renderer.
    """
    match = re.search(r"\[([^\]]+)\]", command)
    if match:
        return match.group(1)
    return command if len(command) <= 24 else f"{command[:23]}…"


#: (task-14822) The fold that holds the per-warning detail. The title is a
#: ``CollapsibleTitle``, which is a tab stop -- the detail is keyboard
#: reachable, not mouse-only.
INGEST_TOOLING_FOLD_TITLE = "What's missing"

#: The fold's id. Named once: the summary keeps its expansion across
#: recompose off it, and the canvas's option-panel handler must NOT claim it.
INGEST_TOOLING_FOLD_ID = "ingest-preflight-tooling-detail"

#: (task-14824 AC#3) The path field's persistent label. Names both accepted
#: shapes, because the field takes either -- the placeholder said so and
#: then disappeared.
INGEST_PATH_LABEL_COPY = "File, folder or URL to import"

#: The combined-command copy button's id. Deliberately NOT prefixed
#: ``ingest-preflight-copy-command-`` (the per-extra buttons' prefix, which
#: the shared handler parses an index out of).
INGEST_COPY_ALL_COMMANDS_ID = "ingest-preflight-copy-all-commands"

#: (task 11, spec §9.3 / AC 39) The chunking-template picker's contract.
#: The widget id follows the ``opt-<group>-<name>`` convention so the generic
#: option-value bubble parses it with no extra handler; ``chunk_template`` is
#: the exact key ``_ingest_job_options`` reads as the picker slot of the §9.1
#: resolution order (Task 10).
INGEST_CHUNK_TEMPLATE_FIELD = "chunk_template"
INGEST_CHUNK_TEMPLATE_PICKER_ID = "opt-generic-chunk_template"
#: The default choice's VALUE -- the empty string, so an untouched form
#: submits a falsy picker choice and resolution falls through to the config
#: default / plain options (today's behavior exactly).
INGEST_CHUNK_TEMPLATE_NONE_VALUE = ""
#: The default choice's LABEL (spec §9.3's exact wording).
INGEST_CHUNK_TEMPLATE_NONE_LABEL = "None (manual settings)"
#: (task 4, auto-selection spec §4.3, AC 7) The "Auto" option's value --
#: the RESERVED sentinel name ``auto_selection.AUTO_SENTINEL`` (the string
#: is duplicated here rather than imported so the canvas keeps its
#: import-light, Chunking-free import graph; ``Tests/UI/
#: test_library_ingest_template_picker.py`` pins the equality). No user
#: template can hold the name -- create/rename refuse it case-insensitively
#: on the whole word (Qodo #4), and the populate filter drops any legacy
#: cased row -- so the sentinel can never shadow a real row. None stays
#: the DEFAULT (ruling §8.3).
INGEST_CHUNK_TEMPLATE_AUTO_VALUE = "auto"
#: The Auto option's LABEL -- plain "Auto" (no markup, no suffix).
INGEST_CHUNK_TEMPLATE_AUTO_LABEL = "Auto"
#: What the picker's label line says (it is not a capability-schema field,
#: so it carries no schema hint).
INGEST_CHUNK_TEMPLATE_LABEL = "Chunking template"


def install_command_button_label(command: str) -> str:
    """One label shape for a per-extra copy button, at any count.

    (task-14825 / task-14822 AC#4) The suffix used to be dropped whenever
    there happened to be exactly one command, so the same control had two
    label shapes -- and a user who learned the one-warning wording did not
    recognise the nine-warning one.
    """
    return f"Copy install command ({_command_short_name(command)})"


def combined_install_command(commands: Sequence[str]) -> str:
    """ONE command installing the union of the missing extras.

    (task-14822 AC#4) Nine stacked buttons said "you must install nine
    things"; the truth is one pip invocation. Every warning command this
    codebase produces is ``pip install -e ".[<extra>]"``
    (``OptionalFeatureInfo.source_install_command``), so the union folds
    into a single bracket list in first-seen order. Anything that does not
    match that shape is NOT rewritten -- the commands are chained instead,
    because silently reshaping a command a user is about to paste into a
    shell is worse than a long one.

    Args:
        commands: The distinct install commands, in first-appearance order.

    Returns:
        The combined command, or ``""`` when there are none. A single
        command is returned unchanged.
    """
    commands = [command for command in commands if command.strip()]
    if not commands:
        return ""
    if len(commands) == 1:
        return commands[0]
    extras: list[str] = []
    for command in commands:
        match = re.fullmatch(r'pip install -e "\.\[([^\]]+)\]"', command.strip())
        if match is None:
            return " && ".join(commands)
        for extra in match.group(1).split(","):
            extra = extra.strip()
            if extra and extra not in extras:
                extras.append(extra)
    return f'pip install -e ".[{",".join(extras)}]"'


def preflight_advisory_lines(state: Any) -> tuple[str, ...]:
    """Pre-flight notes that name no missing component.

    (xhigh review round, G2) Not every pre-flight warning is a packaging
    warning: the URL probe emits ``{"label": "Could not check the link",
    "hint": ...}`` with NO ``feature`` key when a site answers oddly. That
    note was counted into "N optional components aren't installed" -- a
    note described as a package -- and then hidden inside the collapsed
    fold, so the one thing the pre-flight actually had to say about the
    link was the one thing not on screen.

    The split is the state's to declare (a rendered line cannot be
    reverse-engineered back into its warning dict); this reads it and
    degrades to "no notes" when the state does not carry the field, which
    is exactly the pre-split behaviour.

    Args:
        state: The canvas render state.

    Returns:
        The advisory note lines, in pre-flight order.
    """
    return tuple(getattr(state, "advisory_lines", ()) or ())


def preflight_tooling_lines(state: Any) -> tuple[str, ...]:
    """The warning lines that DO name a missing component.

    ``advisory_lines`` is the authority on which lines are notes; whether
    the state also leaves them in ``warning_lines`` is not this widget's
    business, so they are filtered out here either way.

    Args:
        state: The canvas render state.

    Returns:
        The tooling-warning lines, in pre-flight order.
    """
    advisory = set(preflight_advisory_lines(state))
    return tuple(
        line
        for line in (getattr(state, "warning_lines", ()) or ())
        if line not in advisory
    )


def ingest_tooling_summary_line(state: Any) -> str:
    """The one line that replaces the tooling-warning wall.

    (task-14822) ``LibraryIngestPreflightSummary`` used to emit one
    ``Static`` per warning -- eleven of them, CSS-double-spaced, plus nine
    copy buttons -- which owned the entire first viewport and read as
    "this app is broken". This states the blast radius in staged FILES,
    which is what the user actually has at stake.

    Everything is read from task-14820's single ``IngestForecast``, never
    recomputed here -- two independently-derived counts on one screen is
    precisely the P1 defect that arc exists to fix. That includes the
    VERB: ``consent_affected`` sums files whose group is missing a
    REQUIRED feature (``will_fail_tooling`` -- doomed) with files merely
    missing an OPTIONAL one (``at_risk`` -- degraded), and this line used
    to call every one of them "optional tooling … may fail". Live, 21 PDFs
    without the pdf extra rendered "⚠ 21 of 21 files need optional tooling
    — those imports may fail." beside a commit line reading "0 will import
    · 21 will fail (need tooling)": the same contradiction, re-created
    inside the fold built to remove it.

    Without a forecast the line falls back to what IS known (how many
    components are missing) rather than inventing a file count.

    Args:
        state: The canvas render state.

    Returns:
        A single ``⚠``-prefixed sentence. The glyph, not the colour,
        carries the severity (monochrome rule).
    """
    warning_count = len(preflight_tooling_lines(state))
    forecast = getattr(state, "forecast", None)
    affected = int(getattr(forecast, "consent_affected", 0) or 0)
    if forecast is None or not affected:
        noun = "component" if warning_count == 1 else "components"
        verb = "isn't" if warning_count == 1 else "aren't"
        tail = (
            "some imports may fail."
            if forecast is None
            else "no staged file needs them."
        )
        return f"⚠ {warning_count} optional {noun} {verb} installed — {tail}"
    # ``staged_total`` is optional: the proportion is what turns "eleven
    # warnings" back into "3 of your 21 files", so it is used whenever the
    # forecast carries it.
    staged_total = int(getattr(forecast, "staged_total", 0) or 0)
    doomed = int(getattr(forecast, "will_fail_tooling", 0) or 0)
    degraded = int(getattr(forecast, "at_risk", 0) or 0)
    scope = (
        f"{affected} of {staged_total} files"
        if staged_total
        else (f"{affected} file" if affected == 1 else f"{affected} files")
    )
    singular = affected == 1 and not staged_total
    verb = "needs" if singular else "need"
    if doomed and degraded:
        # Both fates in one selection: stating one verb for both is the
        # defect, so both are stated, in the commit line's own vocabulary.
        return (
            f"⚠ {scope} {verb} more tooling — {doomed} will fail, {degraded} may fail."
        )
    if doomed:
        outcome = "that import will fail." if singular else "those imports will fail."
        return f"⚠ {scope} {verb} tooling that isn't installed — {outcome}"
    # Degraded only -- and the defensive case of a forecast that reports an
    # affected count without the split, where the softer claim is the only
    # one still supported by what it does say.
    outcome = "that import may fail." if singular else "those imports may fail."
    return f"⚠ {scope} {verb} optional tooling — {outcome}"


def ingest_summary_lines(state: Any) -> tuple[Any, ...]:
    """What ``LibraryIngestPreflightSummary`` paints from ``state``.

    TASK-34000.33 (structural tick fix): a registry tick repaints the summary
    only when this changed -- it is form state, so normally never.
    """
    return tuple(
        getattr(state, name, None)
        for name in (
            "duplicate_line",
            "empty_line",
            "errors",
            "errors_are_path_problem",
            "estimate_line",
            "preflight_checking",
            "type_breakdown_line",
            "unsupported_line",
            "warning_commands",
        )
    )


class LibraryIngestPreflightSummary(Vertical):
    """Render-from-state pre-flight summary block (task-2042).

    Its own widget so the screen can recompose JUST these lines when a
    pre-flight result lands: recomposing the whole canvas remounted the
    Start/Browse buttons between a mouse-down and its mouse-up, silently
    swallowing the first click after typing.
    """

    def __init__(self, state: LibraryIngestCanvasState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state
        # (xhigh review round, G3) The fold's expansion is state, not a
        # widget accident: the screen calls ``refresh(recompose=True)`` on
        # THIS widget on every registry tick, so a hard-coded
        # ``collapsed=True`` snapped the fold shut under a user mid-read
        # during an active import. Kept on the instance because the
        # instance survives that recompose; seeded from the render state so
        # that once the screen persists the flag (the option panels'
        # ``expanded_type_groups`` convention), it survives the FULL
        # recompose a structural change forces too.
        self.tooling_detail_expanded = bool(
            getattr(state, "tooling_detail_expanded", False)
        )
        self.add_class("w-fill")
        self.add_class("h-auto")

    @on(Collapsible.Expanded)
    @on(Collapsible.Collapsed)
    def _remember_tooling_fold(
        self,
        event: Collapsible.Expanded | Collapsible.Collapsed,
    ) -> None:
        """Keep the fold's expansion across recompose, and report it.

        The message is the durable half: this widget is render-only, so the
        screen owns persistence exactly as it does for
        ``OptionPanelToggled``. The event is deliberately NOT stopped --
        the canvas's option-panel handler ignores this id.
        """
        if (event.collapsible.id or "") != INGEST_TOOLING_FOLD_ID:
            return
        expanded = isinstance(event, Collapsible.Expanded)
        self.tooling_detail_expanded = expanded
        self.post_message(LibraryIngestCanvas.ToolingDetailToggled(expanded=expanded))

    def compose(self) -> ComposeResult:
        state = self.state
        if state.preflight_checking:
            yield Static(
                "Checking…",
                id="ingest-preflight-status",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            return
        if state.errors:
            for index, error in enumerate(state.errors):
                # (task-3312 #2) Verbatim, not escape-then-parse: the
                # escape_markup/content-markup pairing leaks a literal
                # backslash for mixed bracket runs (see the queue-row
                # comment in ``LibraryIngestQueuePanel.compose``).
                yield Static(
                    error,
                    id=f"ingest-preflight-error-{index}",
                    classes="library-ingest-quiet-line",
                    markup=False,
                )
            if state.errors_are_path_problem:
                # Re-running the same analysis on the same bad path fails
                # identically; the useful action is picking a real one.
                yield Button(
                    "Choose a file…",
                    id="ingest-preflight-choose",
                    classes="library-canvas-action",
                    compact=True,
                )
            else:
                yield Button(
                    "Retry",
                    id="ingest-preflight-retry",
                    classes="library-canvas-action",
                    compact=True,
                )
        # (xhigh review round, G2) A pre-flight note that names no missing
        # component -- the URL probe's "the site answered 403 to our check"
        # -- is not tooling and must not be folded away behind "What's
        # missing": it is the only thing on screen saying the link could
        # not be confirmed.
        for index, note in enumerate(preflight_advisory_lines(state)):
            yield Static(
                note,
                id=f"ingest-preflight-note-{index}",
                classes="library-ingest-quiet-line",
                markup=False,
            )
        tooling_lines = preflight_tooling_lines(state)
        if tooling_lines:
            # (task-14822) ONE line at canvas level; the eleven warnings and
            # their per-extra copy buttons live inside the fold below. The
            # wall used to own the entire first viewport, drowning the two
            # lines that DO matter (unsupported/empty) at identical weight.
            yield Static(
                ingest_tooling_summary_line(state),
                id="ingest-preflight-tooling-summary",
                classes="library-ingest-tooling-summary",
                markup=False,
            )
            # The combined command sits OUTSIDE the fold: recovering from a
            # missing dependency must stay one press away, and one pip
            # invocation is the truth the nine stacked buttons obscured.
            commands = tuple(state.warning_commands)
            if combined_install_command(commands):
                yield Button(
                    "Copy install command",
                    id=INGEST_COPY_ALL_COMMANDS_ID,
                    classes=("library-canvas-action ingest-preflight-copy-command"),
                    compact=True,
                )
            with Collapsible(
                title=INGEST_TOOLING_FOLD_TITLE,
                collapsed=not self.tooling_detail_expanded,
                id=INGEST_TOOLING_FOLD_ID,
            ):
                for index, warning in enumerate(tooling_lines):
                    yield Static(
                        f"⚠ {warning}",
                        id=f"ingest-preflight-warning-{index}",
                        classes="library-ingest-quiet-line",
                        markup=False,
                    )
                # (task-3304, MI-17) The pip command must be recoverable AT
                # the warning -- the guardrail modal used to hold the only
                # copy button, and a command read off a wrapped prose line
                # is a transcription exercise. One compact button per
                # DISTINCT command (several features often share one
                # extra), each disambiguated by its extra name in a label
                # shape that no longer changes with the count.
                #
                # (xhigh review round, G5) ...but ONLY when there is more
                # than one: at exactly one command the combined button
                # above already carries that identical string, so the pair
                # rendered the same command twice under two different
                # labels -- the one-label-shape defect task-14822 fixed,
                # re-introduced one level down.
                if len(commands) > 1:
                    for index, command in enumerate(commands):
                        yield Button(
                            install_command_button_label(command),
                            id=f"ingest-preflight-copy-command-{index}",
                            classes=(
                                "library-canvas-action ingest-preflight-copy-command"
                            ),
                            compact=True,
                        )
        if state.type_breakdown_line:
            yield Static(
                state.type_breakdown_line,
                id="ingest-type-breakdown",
                classes="library-ingest-quiet-line",
                markup=False,
            )
        if state.estimate_line:
            yield Static(
                state.estimate_line,
                id="ingest-estimate",
                classes="library-ingest-quiet-line",
                markup=False,
            )
        # (task-14822 AC#3) These two are OUTCOMES of this import ("5
        # unsupported files will be skipped", "1 empty file will fail"),
        # not facts about the environment -- they used to share
        # ``library-ingest-quiet-line`` with the eleven tooling warnings
        # and drowned in them at identical weight.
        if state.unsupported_line:
            yield Static(
                state.unsupported_line,
                id="ingest-unsupported-summary",
                classes="library-ingest-outcome-line",
                markup=False,
            )
        if state.empty_line:
            yield Static(
                state.empty_line,
                id="ingest-empty-summary",
                classes="library-ingest-outcome-line",
                markup=False,
            )
        if state.duplicate_line:
            yield Static(
                state.duplicate_line,
                id="ingest-duplicate-summary",
                classes="library-ingest-quiet-line",
                markup=False,
            )


def _cancel_remaining_button(group: IngestQueueGroup) -> Button | None:
    """A local batch's "Cancel remaining (N)" while it has files waiting.

    Reuses the row Cancel's classes, so the screen's existing
    ``.library-ingest-cancel`` relay delivers it to the controller.
    """
    if not (group.cancel_remaining and group.batch_id):
        return None
    return _kept_queue_button(Button(
        group.cancel_label,
        id=f"{INGEST_CANCEL_BATCH_ID_PREFIX}{group.batch_id}",
        classes=(
            "library-canvas-action library-ingest-cancel library-ingest-row-action"
        ),
        compact=True,
        tooltip=(
            "Stops the files that have not started. Files already "
            "importing finish and are kept."
        ),
    ))


class _BatchHeaderRow(Horizontal):
    """A batch's header line and, while files wait, its Cancel button.

    TASK-34000.33 (L-30b live fix). One row, so the button sits on the
    header's first line: under a header that wraps (at 100x30 it wraps
    whenever a file is writing), the button moved a line from tick to tick,
    and a press and its release landed on different widgets.
    """

    def __init__(self, group: IngestQueueGroup) -> None:
        header = Static(
            group.header_line, classes="library-ingest-batch-header", markup=False
        )
        cancel = _cancel_remaining_button(group)
        super().__init__(
            header,
            *((cancel,) if cancel is not None else ()),
            classes="library-ingest-batch-header-row",
        )
        self.header_static = header
        self.cancel_button = cancel
        #: The run's first job id: what a rebuild matches this row on.
        self.row_key = group.job_ids[0]

    @property
    def _focus_sort_key(self) -> tuple[int, int]:
        """Keep this kept row ahead of its own rows in Tab order (r3).

        Textual sorts siblings by laid-out position, and a widget mounted
        since the last layout has none (``Region()``: a key near ``(0, 0)``).
        Queue rows are kept by job id now (structural tick fix), but a tick
        still mounts a new action row when a file gains one -- "Open in
        Library" as it finishes -- and for that frame it sorted ahead of this
        row: Tab from the path field visited it before "Cancel remaining"
        (the Tab Pilot: 1-2 of ~10 reconciles without this). While rows
        under this one are unarranged it takes their smallest key; Python's
        stable sort then keeps the queue's DOM order, its visual order.

        Overrides a private Textual property (textual is exact-pinned; a bump
        must re-run the Tab Pilot in test_library_ingest_batch_cancel.py).
        """
        own = super()._focus_sort_key
        parent = self.parent
        if parent is None:
            return own
        siblings = list(parent.children)
        keys = [own]
        for sibling in siblings[siblings.index(self) + 1 :]:
            if isinstance(sibling, _BatchHeaderRow):
                break
            if not sibling.virtual_region.area:
                keys.append(sibling._focus_sort_key)
        return min(keys)

    async def adopt(self, fresh: "_BatchHeaderRow") -> bool:
        """Take ``fresh``'s text and button in place.

        Returns:
            True when a focused Cancel button went (nothing is left waiting).
        """
        if self.header_static.content != fresh.header_static.content:
            self.header_static.update(fresh.header_static.content)
        mine, theirs = self.cancel_button, fresh.cancel_button
        if theirs is None:
            if mine is None:
                return False
            had_focus = mine.has_focus
            if had_focus:
                self.screen.set_focus(None)
            self.cancel_button = None
            await mine.remove()
            return had_focus
        if mine is None:
            self.cancel_button = theirs
            await self.mount(theirs)
            return False
        if str(mine.label) != str(theirs.label):
            mine.label = theirs.label
        mine.tooltip = theirs.tooltip
        return False


def _kept_queue_button(button: Button) -> Button:
    """A queue button that a repaint keeps: no press flash (task-31945's rule).

    Textual drops a press that lands during the previous press's 0.2 s
    ``-active`` flash. A rebuilt queue hid that -- the second press met a
    fresh button -- but queue buttons are now kept across repaints, so a
    quick second press (Show then Hide the files, a two-press Clear) would be
    lost, exactly as on the Library list rows ``library_row_button`` fixed.
    """
    button.active_effect_duration = 0
    return button


class _RowActions(Horizontal):
    """A queue row's (or a collapsed group's) action buttons.

    TASK-34000.33 (structural tick fix): keyed by its row, so a registry tick
    keeps it and its buttons -- the same widgets from tick to tick, a label
    or a button added or removed in place.
    """

    def __init__(self, *buttons: Button, id: str) -> None:
        super().__init__(*buttons, id=id, classes="library-ingest-row-actions")
        #: The buttons this row asks for; what ``adopt`` reads off a fresh copy.
        self.buttons = [_kept_queue_button(button) for button in buttons]

    async def adopt(self, fresh: "_RowActions") -> bool:
        """Take ``fresh``'s buttons in place.

        Returns:
            True when a removed button held focus.
        """
        self.buttons = fresh.buttons
        return await _reconcile_keyed_children(self, fresh.buttons)


def _sync_library_classes(old: Widget, fresh: Widget) -> None:
    """Match ``old``'s ``library-*`` classes to ``fresh``'s.

    Only the classes this module sets: a mounted Button also carries
    Textual's own (variant, compact), which a fresh copy has not got yet.
    """
    mine = {name for name in old.classes if name.startswith("library-")}
    theirs = {name for name in fresh.classes if name.startswith("library-")}
    if mine != theirs:
        old.remove_class(*(mine - theirs))
        old.add_class(*(theirs - mine))


def _queue_child_key(node: Widget) -> str | None:
    if isinstance(node, _BatchHeaderRow):
        return f"header:{node.row_key}"
    return node.id


async def _adopt_queue_child(old: Widget, fresh: Widget) -> bool | None:
    """Update ``old`` in place to match ``fresh``.

    Returns:
        None when ``old`` cannot take ``fresh`` (another kind of widget);
        otherwise whether a control removed inside it held focus.
    """
    if type(old) is not type(fresh):
        return None
    if isinstance(old, (_BatchHeaderRow, _RowActions)):
        return await old.adopt(fresh)
    if isinstance(old, Button):
        lost = False
        if str(old.label) != str(fresh.label):
            old.label = fresh.label
        if old.disabled != fresh.disabled:
            if fresh.disabled and old.has_focus:
                old.screen.set_focus(None)
                lost = True
            old.disabled = fresh.disabled
        if old.tooltip != fresh.tooltip:
            old.tooltip = fresh.tooltip
        _sync_library_classes(old, fresh)
        return lost
    if type(old) is Static:
        if old.content != fresh.content:
            old.update(fresh.content)
        _sync_library_classes(old, fresh)
        return False
    return None


async def _reconcile_keyed_children(
    parent: Widget,
    fresh: list[Widget],
    adopt: Callable[[Widget, Widget], Any] = _adopt_queue_child,
) -> bool:
    """Make ``parent``'s children match ``fresh``, keeping widgets by key.

    TASK-34000.33 (structural tick fix). A kept widget takes the fresh copy's
    text, label and classes in place; a new key mounts at its place; a gone
    key is removed. A tick therefore replaces nothing a user can be pressing,
    and focus and scroll stay where they are.

    Returns:
        True when a removed widget held focus (focus is then cleared, for the
        caller to land it).
    """
    current = [
        child for child in parent.children if not child.has_class("-textual-system")
    ]
    by_key: dict[str, Widget] = {}
    for child in current:
        key = _queue_child_key(child)
        if key is not None and key not in by_key:
            by_key[key] = child
    ordered: list[Widget] = []
    kept: list[Widget] = []
    # Identity sets, never list membership: a 1,000-file batch is ~2,000
    # children, and ``x in list`` per child was quadratic per tick (review
    # round 5, M2).
    kept_ids: set[int] = set()
    focus_lost = False
    for node in fresh:
        key = _queue_child_key(node)
        old = by_key.pop(key, None) if key is not None else None
        if old is not None:
            adopted = await adopt(old, node)
            if adopted is not None:
                focus_lost = focus_lost or bool(adopted)
                kept.append(old)
                kept_ids.add(id(old))
                node = old
        ordered.append(node)
    stale = [child for child in current if id(child) not in kept_ids]
    focused = parent.app.focused
    if focused is not None and stale:
        stale_ids = {id(widget) for widget in stale}
        if id(focused) in stale_ids or any(
            id(node) in stale_ids for node in focused.ancestors
        ):
            # Cleared before the removal so Textual does not hand it to
            # unrelated chrome; the caller lands it next to where it was.
            parent.screen.set_focus(None)
            focus_lost = True
    if stale:
        await parent.remove_children(stale)
    in_place = [child for child in parent.children if id(child) in kept_ids]
    if any(a is not b for a, b in zip(in_place, kept)):
        for previous, widget in zip(kept, kept[1:]):
            parent.move_child(widget, after=previous)
    pending: list[Widget] = []
    for widget in ordered:
        if id(widget) in kept_ids:
            if pending:
                await parent.mount_all(pending, before=widget)
                pending = []
        else:
            pending.append(widget)
    if pending:
        await parent.mount_all(pending)
    return focus_lost


class _KeyedQueueChildren:
    """A queue repaint that updates its rows in place, keyed by job.

    TASK-34000.33 (structural tick fix; owner ruling 2026-12-10: a progress
    tick updates only the queue rows in place). Every repaint of the queue
    -- a registry tick, a row toggle -- reconciles the panel's children by
    key (``_reconcile_keyed_children``) instead of rebuilding them, so the
    widgets under the pointer and the one holding focus are the ones the
    next frame still shows. When a control that held focus goes (a batch's
    "Cancel remaining" once nothing waits), focus lands on the next control
    below where it was, else on the same id if it came back as a new widget,
    else on the path field.
    """

    async def recompose(self) -> None:
        if not self.is_attached or self._pruning:
            return
        focused = self.app.focused
        inside = focused is not None and self in focused.ancestors
        focused_id = focused.id if inside else None
        before = [
            child for child in self.children if not child.has_class("-textual-system")
        ]
        holder: Widget | None = None
        position = 0
        if inside:
            holder = next(
                (c for c in before if c is focused or c in focused.ancestors), None
            )
            if holder is not None and holder is not focused:
                controls = [w for w in holder.walk_children() if w.focusable]
                position = next(
                    (i for i, w in enumerate(controls) if w is focused), 0
                )
        async with self.batch():
            focus_lost = await _reconcile_keyed_children(
                self, list(compose(self)), self._adopt_child
            )
        if not focus_lost:
            return
        if focused is not None and focused.is_attached:
            # Still here but disabled (an action that went unavailable): the
            # documented fallback is the path field.
            self._restore_queue_focus("#library-ingest-path")
            return
        match = next(iter(self.query(f"#{focused_id}")), None) if focused_id else None
        if match is not None and match.focusable:
            self.screen.set_focus(match)
            return
        if not isinstance(holder, (_RowActions, _BatchHeaderRow)):
            # A queue-level action that went (Clear finished once nothing is
            # left to clear): the documented fallback is the path field.
            self._restore_queue_focus("#library-ingest-path")
            return
        # A row's control that went (a batch's "Cancel remaining" once
        # nothing waits, a row's Cancel as its file finishes, a Retry
        # absorbed into a collapsed group): the next control below where it
        # was, never back up to the path field while anything follows
        # (review round 5, M1).
        self._focus_below(before, holder, position)

    def _focus_below(
        self, before: list[Widget], holder: Widget | None, position: int
    ) -> None:
        """Focus the first control at or after where focus was, else the path field.

        Args:
            before: The panel's children before the repaint.
            holder: The child that held focus then (kept, or now gone).
            position: Focus's index among ``holder``'s controls then.
        """
        if holder is not None and holder.parent is self:
            controls = [w for w in holder.walk_children() if w.focusable]
            if position < len(controls):
                self.screen.set_focus(controls[position])
                return
            self._focus_next_under(holder)
            return
        index = before.index(holder) if holder in before else len(before)
        survivors = [child for child in before[:index] if child.parent is self]
        self._focus_next_under(survivors[-1] if survivors else None)

    async def _adopt_child(self, old: Widget, fresh: Widget) -> bool | None:
        return await _adopt_queue_child(old, fresh)

    def _focus_next_under(self, row: Widget | None) -> None:
        """Focus the first control below ``row``, else the path field."""
        children = list(self.children)
        start = children.index(row) + 1 if row in children else 0
        for child in children[start:]:
            for widget in child.walk_children(with_self=True):
                if widget.focusable:
                    self.screen.set_focus(widget)
                    return
        self._restore_queue_focus("#library-ingest-path")


class LibraryIngestQueuePanel(PostRecomposeCallback, _KeyedQueueChildren, Vertical):
    """Render-from-state queue block: counts, rows, actions, clear, recent.

    Its own widget so registry job ticks recompose ONLY the queue (task-2042):
    the whole-canvas recompose they used to trigger remounted the form
    widgets (swallowing in-flight clicks) and snapped the canvas scroll.

    (task-32216) ...which is also why it needs ``PostRecomposeCallback``:
    that recompose runs on THIS widget's message pump, so a follow-up queued
    with the SCREEN's ``call_after_refresh`` has no ordering against it and
    fires while the old children are still mounted. A row toggle that wants
    focus back on the control it flipped queues here instead.
    """

    def __init__(self, state: LibraryIngestCanvasState, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.state = state
        # (task-32231) Which collapsed outcome groups the user has opened,
        # by group key. Panel-owned rather than canvas-state-owned because
        # it is a transient disclosure, not a fact about the queue: job
        # ticks recompose this panel's CHILDREN while the panel itself keeps
        # identity, so an expansion survives every tick that matters.
        self.expanded_groups: set[str] = set()
        self._recent_collapsed = True
        #: The Recent list's lines as last painted (``_adopt_child``).
        self._recent_signature: tuple[str, ...] = ()
        self.add_class("w-fill")
        self.add_class("h-auto")

    async def recompose(self) -> None:
        """Remember the Recent fold, then repaint in place (keyed)."""
        recent = next(iter(self.query("#library-ingest-recent")), None)
        if isinstance(recent, Collapsible):
            self._recent_collapsed = recent.collapsed
        await super().recompose()

    async def _adopt_child(self, old: Widget, fresh: Widget) -> bool | None:
        """Keep "Recent imports" (and its focusable title), refilling its list."""
        if isinstance(old, Collapsible) and type(old) is type(fresh):
            items = self._recent_item_widgets(self.state)
            signature = tuple(str(item.content) for item in items)
            if signature != self._recent_signature:
                contents = old.query_one(Collapsible.Contents)
                await contents.remove_children()
                await contents.mount_all(items)
                self._recent_signature = signature
            return False
        return await _adopt_queue_child(old, fresh)

    def _restore_queue_focus(self, control_selector: str) -> None:
        """Restore before older action callbacks, without replacing newer focus."""
        focused = self.app.focused
        if (focused is not None and focused.is_attached) or self.parent is None:
            return
        for selector in (control_selector, "#library-ingest-path"):
            try:
                target = self.parent.query_one(selector)
            except NoMatches:
                continue
            if not target.focusable:
                continue
            # Synchronous so an older pending action sees this newer focus.
            self.screen.set_focus(target)
            return

    def compose(self) -> ComposeResult:
        state = self.state
        # (task-2221 owner ruling) The tally leads with the LATEST batch;
        # the lifetime line stays secondary below it.
        if state.latest_batch_line:
            yield Static(
                state.latest_batch_line,
                id="library-ingest-latest-batch",
                markup=False,
            )
        if state.index_preparation_line:
            # TASK-34000.33 (L-33c): the one-time embedding-model download a
            # first import starts, named with its source; cleared when done.
            yield Static(
                state.index_preparation_line,
                id="library-ingest-index-preparation",
                markup=False,
            )
        if state.queue_counts_line:
            yield Static(
                state.queue_counts_line,
                id="library-ingest-queue-counts",
                markup=False,
            )
        if not state.queue_rows and state.queue_empty_line:
            yield Static(
                state.queue_empty_line,
                id="library-ingest-queue-empty",
                markup=False,
            )
        if state.show_analyze_skipped:
            # (task-28007 AC#1/AC#2) One run-summary action over every
            # analysis-skipped id currently in the queue -- the id is
            # fixed/singular (never job- or batch-suffixed), so this is
            # the ONLY place it is composed.
            yield _kept_queue_button(Button(
                f"Analyze {len(state.analyze_skipped_media_ids)} skipped",
                id="library-ingest-analyze-skipped",
                classes="library-canvas-action",
                compact=True,
                disabled=state.analyze_skipped_running,
            ))
        # (task-2221) Per-submission group headers: rendered before the
        # first row of each headed group. Rows keep their flat order and
        # identity semantics -- the header is an extra Static, not a
        # container, so the in-place update paths are untouched.
        headers_before: dict[str, IngestQueueGroup] = {}
        for group in state.queue_groups:
            if group.header_line and group.job_ids:
                headers_before[group.job_ids[0]] = group
        # (task-32231) One entry per OUTCOME group, not per row: a folder
        # import with a single cause used to paint one identical row (and
        # its three buttons) per file. A run of one renders exactly what it
        # rendered before; a longer run collapses until the user asks.
        index = 0
        for group in group_ingest_queue_rows(
            state.queue_rows, expanded=self.expanded_groups
        ):
            if len(group.members) == 1:
                yield from self._compose_queue_row(
                    index, group.members[0], headers_before
                )
                index += 1
                continue
            leader = group.members[0]
            # The batch header belongs above the group, and only once --
            # letting the leader's own row re-emit it on expansion painted
            # "four-md — 4 files · now · 4 failed" twice (live-caught).
            member_headers = dict(headers_before)
            header_group = member_headers.pop(leader.job_id, None)
            if header_group is not None:
                yield from self._compose_batch_header(header_group)
            group_classes = "library-ingest-row library-ingest-row-with-actions"
            if leader.state == IngestJobState.FAILED:
                group_classes += " library-ingest-row-failed"
            elif leader.state == IngestJobState.SKIPPED:
                group_classes += " library-ingest-row-skipped"
            yield Static(
                group.line,
                id=f"library-ingest-group-{group.key}",
                classes=group_classes,
                markup=False,
            )
            yield _RowActions(
                *self._group_action_buttons(group),
                id=f"library-ingest-group-actions-{group.key}",
            )
            for member in group.members:
                if group.expanded:
                    yield from self._compose_queue_row(index, member, member_headers)
                index += 1
        # Below the rows: it appears mid-batch, and above them it would move
        # "Cancel remaining" under the pointer.
        if any(row.state == IngestJobState.DONE for row in state.queue_rows):
            yield Static(
                INGEST_STORAGE_RECEIPT,
                id="library-ingest-ready",
                classes="status-label",
                markup=False,
            )
        if state.queue_show_clear_finished:
            yield _kept_queue_button(Button(
                state.queue_clear_finished_label,
                id="library-ingest-clear-finished",
                classes="library-canvas-action",
                compact=True,
            ))
        # (task-2100) Hidden when empty: after a clear it expanded to an
        # unlabeled empty shell (round-3 critique; deliberately flips the
        # earlier always-visible contract on that evidence).
        if state.recent_jobs:
            items = self._recent_item_widgets(state)
            self._recent_signature = tuple(str(item.content) for item in items)
            with Collapsible(
                title="Recent imports",
                collapsed=self._recent_collapsed,
                id="library-ingest-recent",
            ):
                yield from items

    def _recent_item_widgets(self, state: LibraryIngestCanvasState) -> list[Static]:
        """The "Recent imports" lines: a name line and a muted path line per job."""
        items: list[Static] = []
        for job in state.recent_jobs:
            dismissed_suffix = " (dismissed)" if getattr(job, "dismissed", False) else ""
            # (task-2223) Basename + relative time first -- a list of
            # ~130-char absolute paths was unscannable. The full path keeps
            # a muted second line.
            name = PurePath(str(job.source_path)).name
            age = (
                format_console_relative_age(
                    job.finished_at_wall,
                    now=datetime.now(timezone.utc),
                )
                if getattr(job, "finished_at_wall", "")
                else ""
            )
            age_suffix = f" · {age}" if age else ""
            # (task-3305, MI-14) ``markup=False`` already renders these
            # literally -- escaping on top of it painted the escape
            # backslashes into bracketed filenames.
            items.append(
                Static(
                    f"{name} — {job.state.value}{dismissed_suffix}{age_suffix}",
                    classes="library-ingest-recent-item",
                    markup=False,
                )
            )
            items.append(
                Static(
                    str(job.source_path),
                    classes="library-ingest-recent-path",
                    markup=False,
                )
            )
        return items

    def _group_action_buttons(self, group: Any) -> Iterator[Button]:
        """A collapsed outcome group's buttons (see ``_RowActions``)."""
        yield Button(
            (
                f"Hide the {len(group.members)} files"
                if group.expanded
                else f"Show the {len(group.members)} files"
            ),
            id=f"library-ingest-group-expand-{group.key}",
            classes=(
                "library-canvas-action library-ingest-group-expand "
                "library-ingest-row-action"
            ),
            compact=True,
        )
        # (review finding 1) The SAME predicate the member rows use
        # (`row.can_retry and not stt_actions`, below): an
        # ``stt_failure`` offers "Choose another GGUF…" / "Retry
        # with faster-whisper" INSTEAD of a bare Retry, because a
        # plain requeue fails the same way against the same broken
        # provider. A folder of audio files failing on one missing
        # model is a contiguous run of identical failures, so it
        # collapses -- and the collapsed row must not offer what the
        # expanded rows withhold. Those recovery actions are
        # per-file (a GGUF picker addresses one job), so they stay
        # behind "Show the N files" rather than being lifted here.
        if group.can_retry and not any(
            actions and "retry" not in actions
            for actions in map(_stt_recovery_actions, group.members)
        ):
            yield Button(
                "Retry all",
                id=f"library-ingest-group-retry-{group.key}",
                classes=(
                    "library-canvas-action library-ingest-group-retry "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if group.can_dismiss:
            yield Button(
                "Dismiss all",
                id=f"library-ingest-group-dismiss-{group.key}",
                classes=(
                    "library-canvas-action "
                    "library-ingest-group-dismiss "
                    "library-ingest-row-action"
                ),
                compact=True,
            )

    def _row_action_buttons(
        self, row: IngestQueueRow, stt_actions: frozenset[str]
    ) -> Iterator[Button]:
        """One queue row's buttons, keyed by job id (see ``_RowActions``)."""
        if row.can_open:
            yield Button(
                "Open in Library",
                id=f"library-ingest-open-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-open "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_open_on_server:
            # Its own action rather than a reworded "Open in
            # Library": that one resolves a LOCAL media row, and a
            # server ingest has none. The label says where the
            # content actually is. The id prefix must not collide
            # with ``library-ingest-open-`` (that handler strips
            # the prefix to recover a job id).
            yield Button(
                "View on server",
                id=f"library-ingest-view-server-{row.job_id}",
                classes=(
                    "library-canvas-action "
                    "library-ingest-view-server "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_show_details:
            yield Button(
                "Hide details" if row.details_expanded else "Show details",
                id=f"library-ingest-details-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-details "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if "choose_another_gguf" in stt_actions:
            yield Button(
                "Choose another GGUF…",
                id=f"library-ingest-choose-gguf-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-choose-gguf "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if "retry_faster_whisper" in stt_actions:
            yield Button(
                "Retry with faster-whisper",
                id=(f"library-ingest-retry-faster-whisper-{row.job_id}"),
                classes=(
                    "library-canvas-action "
                    "library-ingest-retry-faster-whisper "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_retry and (not stt_actions or "retry" in stt_actions):
            yield Button(
                ("Retry Research source" if row.research_owned else "Retry"),
                id=f"library-ingest-retry-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-retry "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_cancel:
            yield Button(
                "Cancel",
                id=f"library-ingest-cancel-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-cancel "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_force_stop:
            yield Button(
                "Force stop",
                id=f"library-ingest-force-stop-{row.job_id}",
                classes=(
                    "library-canvas-action "
                    "library-ingest-force-stop "
                    "library-ingest-row-action"
                ),
                compact=True,
            )
        if row.can_dismiss:
            yield Button(
                "Dismiss",
                id=f"library-ingest-dismiss-{row.job_id}",
                classes=(
                    "library-canvas-action library-ingest-dismiss "
                    "library-ingest-row-action"
                ),
                compact=True,
            )

    def _compose_batch_header(self, group: IngestQueueGroup) -> ComposeResult:
        """A batch's header row: its header line, then -- while a local batch
        still has files waiting -- its "Cancel remaining (N)" action
        (TASK-34000.33, L-30b). See ``_BatchHeaderRow``.
        """
        yield _BatchHeaderRow(group)

    def _compose_queue_row(
        self,
        index: int,
        row: IngestQueueRow,
        headers_before: dict[str, IngestQueueGroup],
    ) -> ComposeResult:
        """Render one queue row: its line, progress, details and actions.

        Split out of ``compose`` for task-32231 so a collapsed outcome group
        can skip its members and an expanded one can render them unchanged.
        The body below is the pre-existing per-row rendering, verbatim.

        Args:
            index: The row's position in ``state.queue_rows`` -- the id
                suffix, kept global so collapsing never renumbers a row.
            row: The row to render.
            headers_before: Batch header group keyed by its run's first job id.

        Returns:
            The row's widgets.
        """
        header_group = headers_before.get(row.job_id)
        if header_group is not None:
            yield from self._compose_batch_header(header_group)
        # A source filename or error can contain markup syntax (a
        # literal "[/bracket]" in the name, an error quoting config
        # keys) -- ``markup=False`` below renders it verbatim, which
        # both keeps a hostile filename from raising MarkupError at
        # mount time (the L3a lesson) AND never leaks an escape
        # backslash. The old ``escape_markup``-then-parse pairing did:
        # rich's escape skips a bracket run that never closes as a tag
        # while escaping the inner closed ones, and Textual's content
        # markup then leaves the first escape's backslash literal --
        # the live "\[web_security]" receipt (task-3312 #2).
        row_classes = "library-ingest-row"
        has_progress_line = row.state in (
            IngestJobState.PARSING,
            IngestJobState.WRITING,
        ) or bool(row.progress)
        if has_progress_line:
            row_classes += " library-ingest-row-with-progress"
        # (task-2230 a11y) Severity gets a colour IN ADDITION to the
        # glyph+word it already carries -- failed and done rows were
        # byte-identical in colour, so scanning a tall queue for the
        # one failure was a linear read.
        if row.state == IngestJobState.FAILED:
            row_classes += " library-ingest-row-failed"
        elif row.state == IngestJobState.SKIPPED:
            row_classes += " library-ingest-row-skipped"
        stt_actions = _stt_recovery_actions(row)
        has_actions = (
            row.can_open
            or row.can_open_on_server
            or row.can_retry
            or row.can_dismiss
            or row.can_cancel
            or row.can_force_stop
            or row.can_show_details
            or bool(stt_actions)
        )
        if has_actions:
            # A row with action buttons below it gets its own
            # bottom-margin trimmed to 0 (A3) -- the actions row's own
            # ``.library-ingest-row-actions`` margin supplies the "tight
            # gap above, blank line below" spacing instead, so the
            # button(s) read as belonging to THIS row rather than the
            # one below it. Plain rows (queued/running, or a done row
            # with no action) keep their own margin for row-to-row
            # spacing.
            row_classes += " library-ingest-row-with-actions"
        yield Static(
            row.line,
            id=f"library-ingest-row-{index}",
            classes=row_classes,
            markup=False,
        )
        if has_progress_line and row.state is not None:
            progress = row.progress
            if progress is None and row.state is IngestJobState.WRITING:
                progress = {"phase": "writing"}
            yield Static(
                format_ingest_progress_line(progress, state=row.state),
                id=f"library-ingest-progress-{row.job_id}",
                classes="library-ingest-progress",
                markup=False,
            )
        if row.details_expanded and row.detail_lines:
            for line_index, detail_line in enumerate(row.detail_lines):
                yield Static(
                    detail_line,
                    id=(f"library-ingest-detail-{row.job_id}-{line_index}"),
                    classes="library-ingest-detail-line",
                    markup=False,
                )
        # Row-action buttons are keyed by the job's registry-assigned
        # ``job_id`` -- these ARE click targets and the registry mutates
        # asynchronously between a render and a click; an index-keyed id
        # can silently point at a different job by the time it's pressed
        # (PR #591 review, F1). One Horizontal per row so a failed row's
        # actions sit on one line (L5, F1b).
        if has_actions:
            yield _RowActions(
                *self._row_action_buttons(row, stt_actions),
                id=f"library-ingest-actions-{row.job_id}",
            )


#: ``retry`` keeps the plain Retry beside the others, for a cause that can pass.
_STT_RECOVERY_ACTIONS = frozenset(
    {"choose_another_gguf", "retry", "retry_faster_whisper"}
)


def _stt_recovery_actions(row: IngestQueueRow) -> frozenset[str]:
    """Return the bounded STT recovery actions this row offers.

    Takes the ROW, not its ``error_detail``, so the two conditions that
    withhold a plain Retry live together (re-review finding A). They were
    split across the two call sites -- the row applied the ``research_owned``
    exemption, the grouped row did not -- and a run of research-owned STT
    failures hid "Retry all" while every one of its own member rows offered
    "Retry Research source". One owner, one rule, both callers.

    A Research-Workspace-owned job is exempt: its recovery is the durable
    source's own re-run, not a model this screen can pick for it.
    """
    if row.research_owned:
        return frozenset()
    error_detail = row.error_detail
    if not error_detail or error_detail.get("category") != "stt_failure":
        return frozenset()
    actions = error_detail.get("actions")
    if not isinstance(actions, list):
        return frozenset()
    return frozenset(
        action
        for action in actions
        if isinstance(action, str) and action in _STT_RECOVERY_ACTIONS
    )


def _summarise_option(field: Any, value: Any) -> str:
    """Describe one option for the collapsed panel title, in plain language.

    The title used to be a dump of internal field names and repr'd values
    (``analyze=False, chunk=False, chunk_size=500, chunk_overlap=100``), which
    told a first-time user nothing about what any of it does. (task-3305)
    Select values resolve through their display labels -- the raw token
    (``pymupdf4llm``) must not leak into the title either.
    """
    if field.type == "checkbox":
        return f"{field.label}: {'on' if value else 'off'}"
    if field.type == "select":
        return f"{field.label}: {select_option_label(field, value)}"
    if field.type == "textarea":
        return f"{field.label}: {'set' if str(value).strip() else 'empty'}"
    return f"{field.label}: {value}"


def _option_is_default(field: Any, value: Any) -> bool:
    """Whether ``value`` is (semantically) the field's schema default.

    Form echoes hold display text, so a number field's ``"1000"`` must
    compare equal to its schema default ``1000``.
    """
    if field.type == "checkbox":
        return bool(value) == bool(field.default)
    return str(value) == str(field.default)


#: (task-3305, MI-16) Collapsed titles cap at this many name:value pairs --
#: the audio panel's full dump ran ~140 characters with a dangling empty
#: value; a receipt nobody can scan is not a receipt.
_TITLE_MAX_PAIRS = 3


def _is_packaging_gate(field: Any, *, is_installed: Any) -> bool:
    """Whether ``field`` is inert because a PACKAGE is missing.

    (xhigh review round, G4) The distinction task-14824 was after and the
    title lost: a ``depends_on`` feature that is not installed is work the
    user must do OUTSIDE the app, and it is the reason a keyboard user
    cannot reach at all (Textual drops a ``disabled`` widget from the tab
    order). A closed ``enabled_when`` sibling gate is neither -- it is the
    form working as designed, recoverable right here on a control that IS
    focusable. Counting both made a fully working default Web panel lead
    its receipt with "2 options unavailable — single-page fetch selected".

    This is the same first branch :func:`field_disabled_state` evaluates,
    and it is checked in the same order: a field whose package is missing
    is packaging-gated whatever its sibling gate says.

    Args:
        field: The option field under evaluation.
        is_installed: Feature-availability probe.

    Returns:
        ``True`` when the field's packaging gate is the closed one.
    """
    depends_on = getattr(field, "depends_on", None)
    return depends_on is not None and not is_installed(depends_on)


def build_type_group_title(
    cap: TypeGroupCapabilities,
    values: dict[str, Any],
    *,
    is_installed: Any = None,
) -> str:
    """Collapsed-panel title: group label + the few most salient facts.

    (task-3305, MI-16) Shared by ``_compose_type_group`` and the screen's
    in-place receipt update so the two renders can never drift. Rules:
    empty values are skipped outright (never ``"…folder: ,"``);
    changed-from-default pairs outrank untouched defaults (a receipt is
    about what the user chose); at most :data:`_TITLE_MAX_PAIRS` pairs
    render, with a trailing ``…`` naming the omission.

    Three later findings ride the same one-line receipt, ahead of the
    pairs because each of them changes what the panel MEANS:

    - (task-14826 AC#2) An invalid value inside a COLLAPSED panel was
      invisible: ``-ingest-option-invalid`` is applied to the ``Input``,
      which lives in the collapsed body, so the gate said "fix the
      highlighted options" while nothing on screen was highlighted. The
      title leads with a ``⚠`` and names the field. Text, not a CSS class,
      deliberately: the screen's in-place update assigns ``Collapsible
      .title`` and nothing else, so a class-based marker would drift --
      and a mark that survives monochrome is the house rule anyway.
    - (task-14824 AC#2) A disabled control is removed from the tab order
      by Textual outright, so the ``— needs X installed`` reasons written
      for keyboard users were unreachable by keyboard. The title is a
      ``CollapsibleTitle``, which IS a tab stop, so a blocked group states
      its reason there.
    - (task-14825 #7) Disabled fields no longer contribute pairs at all:
      the title advertised ``Extract text (OCR): on`` while the control
      below it read ``— needs OCR backend installed``.

    Args:
        cap: The group's capability schema.
        values: Current per-group option values (missing keys fall back to
            schema defaults).
        is_installed: Feature-availability probe forwarded to
            :func:`field_disabled_state`. Defaults to this module's own
            ``_is_installed`` so the late lookup keeps working for tests
            that patch it.

    Returns:
        The full title string, e.g.
        ``"Audio & video — 13 options unavailable — needs faster-whisper
        installed"``.
    """
    probe = _is_installed if is_installed is None else is_installed
    changed: list[str] = []
    blocked_reasons: list[str] = []
    blocked_count = 0
    invalid_labels: list[str] = []
    for field in cap.fields:
        value = values.get(field.name, field.default)
        disabled, reason = field_disabled_state(field, cap, values, is_installed=probe)
        if disabled:
            # (task-14825 #7) No disabled field contributes a value pair --
            # advertising a setting the user cannot change is a promise the
            # panel does not keep. But only a PACKAGING gate counts as
            # "unavailable" (G4): a closed sibling gate is the form working.
            if _is_packaging_gate(field, is_installed=probe):
                blocked_count += 1
                if reason and reason not in blocked_reasons:
                    blocked_reasons.append(reason)
            continue
        if validate_ingest_option_value(field, value):
            invalid_labels.append(field.label)
            continue
        if value is None or str(value).strip() == "":
            continue
        if field.name == ANALYSIS_STATE_FIELD:
            # (task-28007 AC#6) Its state already leads the title via
            # `type_group_state_summary`; a pair would stutter it.
            continue
        if not _option_is_default(field, value):
            changed.append(_summarise_option(field, value))
    # Order: the blocker first (nothing in this panel can be committed
    # while it stands), then what the USER chose (the receipt's whole
    # point), then the blocked-options clause -- which is never dropped by
    # the cap, because being droppable is what made it unreachable -- then
    # Omit untouched defaults: collapsed titles are change receipts, not a
    # second copy of the schema. This keeps the default state scannable.
    shown: list[str] = []
    if invalid_labels:
        extra = f" (+{len(invalid_labels) - 1} more)" if len(invalid_labels) > 1 else ""
        shown.append(f"⚠ {invalid_labels[0]} needs fixing{extra}")
    blocked_clause = ""
    if blocked_count:
        noun = "option" if blocked_count == 1 else "options"
        blocked_clause = f"{blocked_count} {noun} unavailable"
        if blocked_reasons:
            # Every reason collected above is a packaging one by
            # construction, so the first is the right one to carry -- the
            # preference used to be applied here over a mixed list, which
            # is what let within-form gates onto a healthy panel's title.
            blocked_clause += f" — {blocked_reasons[0]}"
    reserved = len(shown) + (1 if blocked_clause else 0)
    shown.extend(changed[: max(_TITLE_MAX_PAIRS - reserved, 0)])
    if blocked_clause:
        shown.append(blocked_clause)
    if len(changed) > len([pair for pair in shown if pair in changed]):
        shown.append("…")
    label = type_group_state_summary(cap, values)
    if not shown:
        return label
    return f"{label} — {', '.join(shown)}"


def ingest_scope_label(cap: TypeGroupCapabilities, has_files: bool) -> str:
    """Scope-line copy for one options panel.

    Shared by ``_compose_type_group`` and the screen's in-place dynamic
    update (task-2042 review): per-group file counts change without the
    group SET changing, so the label must be updatable without a panel
    recompose -- one source keeps the two paths from drifting.

    Args:
        cap: The group's capability schema (supplies the display label).
        has_files: Whether the current pre-flight staged files for it.

    Returns:
        The scope sentence for the panel. (task-3305, MI-16) Composed from
        the group's noun phrases, not its category label -- "Applies to all
        Plain text & HTML in this import." was not a sentence.
    """
    singular = cap.noun_singular or cap.label
    plural = cap.noun_plural or cap.label
    return (
        f"Applies to every {singular} in this import."
        if has_files
        else f"Applies to {plural} if this import contains any."
    )


def _option_label(field: OptionField, disabled_note: str = "") -> str:
    """Keep field hints and disabled reasons identical on mount and updates."""
    label = field.label
    if field.type != "select" and field.hint:
        label += f" ({field.hint})"
    return f"{label} — {disabled_note}" if disabled_note else label


def _parakeet_install_label(provider: str) -> str:
    label = "Install verified Parakeet v2 INT8 (630.6 MiB)…"
    if provider != "parakeet-onnx":
        label += " — needs the parakeet-onnx provider"
    return label


class StateGlyphCheckbox(Checkbox):
    """Checkbox whose glyph carries on/off without color (task-2043).

    Stock ``ToggleButton`` renders ``BUTTON_INNER = "X"`` for BOTH states --
    on/off is a color change only, invisible in monochrome. The renderer
    reads ``self.BUTTON_INNER``, so a per-instance shadow tracked in
    ``watch_value`` gives a glyph-level state: ``✓`` checked, blank not.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.BUTTON_INNER = "✓" if self.value else " "

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Measure wrapped option labels instead of ToggleButton's one-row cap."""
        return self.render().get_height(self.styles, width) if width else 0

    def watch_value(self) -> None:
        self.BUTTON_INNER = "✓" if self.value else " "
        super().watch_value()


def _toggle_label(*, enabled: bool, text: str) -> str:
    """Return a toggle Button's visible label, ``☐``/``☑`` convention (task-32235)."""
    from ...Library.library_shell_state import (
        LIBRARY_GLYPH_SELECTED,
        LIBRARY_GLYPH_UNSELECTED,
    )

    return f"{LIBRARY_GLYPH_SELECTED if enabled else LIBRARY_GLYPH_UNSELECTED} {text}"


#: (task-3304, MI-08) The task-1623 fold-indicator convention: a reserved
#: bottom row saying more content exists, shown only while the canvas
#: actually overflows -- a mid-sentence clip must never be the only signal.
INGEST_FOLD_HINT_COPY = "▼ more — scroll for the rest"


class LibraryIngestCanvas(PostRecomposeCallback, VerticalScroll):
    """Render the Library ingest canvas: the local-file ingest form and its job queue.

    ``VerticalScroll`` root (the L3a clipping lesson -- a plain ``Vertical``
    canvas clips content past the fold); every child is stacked full-width,
    mirroring ``LibraryNotesCanvas``'s sync panel. Per-type option panels
    are rendered from ``ingest_capabilities.py`` schemas and post messages
    for all state changes so the screen can persist them.
    """

    #: TASK-34000.33 (L-30b live fix): the focused control and its content row
    #: when focus was last revealed (``_reveal_focused_control_if_moved``).
    _revealed_focus: tuple[Widget, int] | None = None
    #: TASK-34000.33 (L-30b live fix r3): the control a rebuild is handing
    #: focus back to, and -- until focus moves elsewhere -- the control whose
    #: restored focus no reveal may scroll to (``restore_focus_keeping_scroll``).
    _restoring_focus_of: Widget | None = None
    _focus_parked: Widget | None = None

    # (task-3314) The two-press Start confirm rides the gate line; while
    # armed it carries the warning treatment. Theme tokens only (the same
    # rule the retired guardrail modal's CSS was pinned to); the "⚠" glyph
    # in the copy keeps the state legible in monochrome.
    DEFAULT_CSS = """
    LibraryIngestCanvas .-ingest-start-confirm {
        color: $warning;
        text-style: bold;
    }
    """

    class OptionValueChanged(Message):
        """A per-type option value changed."""

        def __init__(
            self,
            group: str,
            name: str,
            value: Any,
            *,
            source_widget: Widget | None = None,
        ) -> None:
            super().__init__()
            self.group = group
            self.name = name
            self.value = value
            self.source_widget = source_widget

    class OptionPanelToggled(Message):
        """A per-type options panel was expanded or collapsed."""

        def __init__(self, group: str, expanded: bool) -> None:
            super().__init__()
            self.group = group
            self.expanded = expanded

    class ToolingDetailToggled(Message):
        """The pre-flight tooling fold was expanded or collapsed.

        (xhigh review round, G3) Posted by
        ``LibraryIngestPreflightSummary`` so the screen can persist the
        expansion the way it persists ``expanded_type_groups`` -- without
        it, the full recompose a structural change forces rebuilds the
        summary widget and the fold reverts to closed.
        """

        def __init__(self, *, expanded: bool) -> None:
            super().__init__()
            self.expanded = expanded

    class DirectoryBrowseRequested(Message):
        """A directory-backed text option requested a native picker."""

        def __init__(self, group: str, name: str) -> None:
            super().__init__()
            self.group = group
            self.name = name

    class ParakeetInstallRequested(Message):
        """The user requested the curated Parakeet v2 installer."""

    class ExternalPreparationCancelRequested(Message):
        """The user requested cancellation of external-model preparation."""

    class TranscribeCppGGUFRequested(Message):
        """The user requested a local transcribe.cpp GGUF picker."""

    def __init__(
        self,
        state: LibraryIngestCanvasState,
        *,
        external_busy: bool = False,
        external_status: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.state = state
        self.external_busy = external_busy
        self.external_status = external_status
        self.add_class("w-fill")
        self.styles.min_width = 40
        # Value each option widget was last rendered/reported with, keyed by
        # ``(group, field name)``. Seeded by ``_compose_type_group`` so that a
        # widget announcing the value we just gave it is recognised as mount
        # noise rather than a user edit -- see ``_handle_option_value_changed``.
        self._reported_option_values: dict[tuple[str, str], Any] = {}
        # (task 11, spec §9.3) Live chunking-template names, fetched off the
        # mount path via the scope service (see ``_fetch_chunk_templates``).
        # Lives on the CANVAS, not a child, because ``sync_state`` recomposes
        # the children -- a rebuilt ``Select`` re-reads this cache so the
        # populated list survives every re-render without a re-query.
        self._chunk_template_names: list[str] = []
        # TASK-41723: each form field still owing its mount echo, with the
        # value it was composed with. See ``_stop_form_field_echo``. Kept
        # across rebuilds, so an earlier build's late echo is still dropped;
        # a field that is gone drops out of it.
        self._form_field_echoes: weakref.WeakKeyDictionary[Input, str] = (
            weakref.WeakKeyDictionary()
        )

    def sync_post_import_status(self, state: LibraryIngestCanvasState) -> None:
        """Update post-import receipt and indexing status notice in place (WF3-01/07)."""
        for receipt in self.query("#library-ingest-post-import-receipt"):
            if str(receipt.content) != state.post_import_receipt_line:
                receipt.update(state.post_import_receipt_line)
            receipt.display = bool(state.post_import_receipt_line)
        for box in self.query("#library-ingest-index-status-box"):
            box.display = bool(state.index_status_notice)
        for notice in self.query("#library-ingest-index-status-notice"):
            if str(notice.content) != state.index_status_notice:
                notice.update(state.index_status_notice)

    def sync_state(self, state: LibraryIngestCanvasState) -> None:
        """Rebuild only the mounted ingest canvas from a complete snapshot.

        Args:
            state: Complete ingest form and submission state to render.
        """
        self.state = state
        self._reported_option_values.clear()
        self.refresh(recompose=True)

    def sync_option_group(
        self, group: str, state: LibraryIngestCanvasState, *, apply_values: bool = True
    ) -> None:
        """Update one group's values and dependencies without replacing editors.

        Args:
            group: Existing capability group whose options changed or reset.
            state: Fresh snapshot after applying the user's option change.
            apply_values: Apply a reset/snapshot to editors. False refreshes
                dependencies while preserving newer edits awaiting delivery.
        """
        self.state = state
        # An outgoing group's last event can arrive after its source was removed.
        if group not in state.type_groups or not self.query(f"#type-group-{group}"):
            return
        cap = capabilities_for_backend(get_capabilities(group), state.ingest_backend)
        # sync_state assigns its snapshot before the backend's new controls
        # mount. Let that pending compose consume this snapshot rather than
        # querying the outgoing backend's incompatible body.
        required_ids = [f"opt-{group}-{field.name}" for field in cap.fields]
        if group == "generic" and state.ingest_backend != "server":
            required_ids.append(INGEST_CHUNK_TEMPLATE_PICKER_ID)
        if any(not self.query(f"#{widget_id}") for widget_id in required_ids):
            return
        values = state.form.type_options.get(group, {})
        for field in cap.fields:
            widget_id = f"opt-{group}-{field.name}"
            widget = self.query_one(f"#{widget_id}")
            value = values.get(field.name, field.default)
            disabled, reason = field_disabled_state(
                field, cap, values, is_installed=_is_installed
            )
            label = _option_label(field, reason if disabled else "")
            if isinstance(widget, Checkbox):
                value = bool(value)
                widget.label = label
            else:
                self.query_one(f"#{widget_id}-label", Static).update(label)
                if isinstance(widget, Select):
                    if not apply_values:
                        value = widget.value
                    error = (
                        "" if disabled else validate_ingest_option_value(field, value)
                    )
                    if error:
                        value = "__invalid_saved_option__"
                    elif value not in field.options:
                        value = (
                            field.default
                            if field.default in field.options
                            else field.options[0]
                        )
                    line = self.query_one(f"#{widget_id}-error", Static)
                    if bool(error) != line.display:
                        options = [
                            (select_option_label(field, opt), opt)
                            for opt in field.options
                        ]
                        if error:
                            options.insert(0, ("Choose a supported provider", value))
                        self._reported_option_values[(group, field.name)] = value
                        with widget.prevent(Select.Changed):
                            widget.set_options(options)
                            widget.value = value
                else:
                    value = str(value)
            if apply_values:
                # Seed before assigning so reset events cannot resurrect stale values.
                self._reported_option_values[(group, field.name)] = value
                # These are state echoes, not edits. Two queued snapshots otherwise
                # emit alternating Changed events and can keep replaying each other.
                with widget.prevent(
                    Checkbox.Changed, Select.Changed, Input.Changed, TextArea.Changed
                ):
                    if isinstance(widget, TextArea):
                        if widget.text != value:
                            widget.load_text(value)
                    elif widget.value != value:
                        widget.value = value
            else:
                value = widget.text if isinstance(widget, TextArea) else widget.value
            widget.disabled = disabled or self.external_busy
            if field.directory_picker:
                self.query_one(
                    f"#{widget_id}-browse", Button
                ).disabled = widget.disabled
            if field.type in ("text", "number", "textarea", "select"):
                error = "" if disabled else validate_ingest_option_value(field, value)
                widget.set_class(bool(error), "-ingest-option-invalid")
                line = self.query_one(f"#{widget_id}-error", Static)
                line.update(error)
                line.display = bool(error)
        if group == "generic" and state.ingest_backend != "server":
            picker = self.query_one(f"#{INGEST_CHUNK_TEMPLATE_PICKER_ID}", Select)
            value = values.get(
                INGEST_CHUNK_TEMPLATE_FIELD, INGEST_CHUNK_TEMPLATE_NONE_VALUE
            )
            if value not in (
                INGEST_CHUNK_TEMPLATE_NONE_VALUE,
                INGEST_CHUNK_TEMPLATE_AUTO_VALUE,
                *self._chunk_template_names,
            ):
                value = INGEST_CHUNK_TEMPLATE_NONE_VALUE
            if apply_values:
                self._reported_option_values[(group, INGEST_CHUNK_TEMPLATE_FIELD)] = (
                    value
                )
                with picker.prevent(Select.Changed):
                    if picker.value != value:
                        picker.value = value
            chunk_on = bool(values.get("chunk", True))
            picker.disabled = not chunk_on or self.external_busy
            label = INGEST_CHUNK_TEMPLATE_LABEL
            if not chunk_on:
                label += " — needs Chunk content on"
            self.query_one(f"#{INGEST_CHUNK_TEMPLATE_PICKER_ID}-label", Static).update(
                label
            )
        elif group == "web":
            self.query_one("#web-local-scope-note").display = bool(
                build_web_scope_note(state.ingest_backend, values)
            )
        elif group == "audio_video":
            provider = values.get("transcription_provider", "default")
            install = self.query_one("#opt-audio_video-install-parakeet-v2", Button)
            install.label = _parakeet_install_label(provider)
            install.disabled = provider != "parakeet-onnx" or self.external_busy
            configured = state.transcribe_cpp_configured
            status = self.query_one("#opt-audio_video-transcribe-cpp-status", Static)
            status.update(
                "Local GGUF configured." if configured else "No local GGUF configured."
            )
            chooser = self.query_one(
                "#opt-audio_video-choose-transcribe-cpp-gguf", Button
            )
            chooser.label = "Choose another GGUF…" if configured else "Choose GGUF…"
            chooser.disabled = self.external_busy
            status.display = chooser.display = provider == "transcribe-cpp"
        self.query_one(
            f"#type-group-{group}", Collapsible
        ).title = build_type_group_title(cap, values)
        self.call_after_refresh(self._reveal_focused_control)

    def _reveal_focused_control(self) -> None:
        """Reveal current focus after labels, queue content or layout settle."""
        if not self.is_attached:
            return
        focused = self.screen.focused
        if focused is not None and self in focused.ancestors:
            self._revealed_focus = (focused, self._content_y(focused))
            if focused is self._focus_parked:
                return  # handed back by a rebuild: the restored scroll stands
            # A reveal is a no-op while focus is visible, even if an older
            # animation is about to move it under the docks. Stop that motion
            # at its current position before measuring the current target.
            self.scroll_to(y=self.scroll_y, animate=False, immediate=True)
            focused.scroll_visible(animate=False, immediate=True)

    def _content_y(self, widget: Widget) -> int:
        """``widget``'s row in the canvas content, whatever the scroll.

        Summed from container-relative virtual regions, so a scroll that the
        last layout has not caught up with cannot skew it.
        """
        y = 0
        node: Any = widget
        while node is not None and node is not self:
            y += node.virtual_region.y
            node = node.parent
        return y

    def _reveal_focused_control_if_moved(self) -> None:
        """Reveal focus only when a height change moved it in the content.

        TASK-34000.33 (L-30b live fix): the path field keeps focus while the
        user scrolls the canvas with the wheel, and every queue tick that
        changed the queue's height scrolled the canvas back up to it -- at
        100x30 "Cancel remaining" could not stay on screen during a batch.
        Content that grows ABOVE the focused control still moves it, and is
        still followed.
        """
        if not self.is_attached:
            return
        focused = self.screen.focused
        if focused is None or self not in focused.ancestors:
            return
        current = (focused, self._content_y(focused))
        if self._revealed_focus is None:
            # A rebuilt canvas has no baseline yet: nothing has moved.
            self._revealed_focus = current
            return
        if self._revealed_focus == current:
            return
        self._reveal_focused_control()

    def restore_focus_keeping_scroll(self, widget: Widget) -> None:
        """Give ``widget`` focus back after a rebuild without scrolling to it.

        TASK-34000.33 (L-30b live fix r3). ``focus(scroll_visible=False)``
        alone is not enough: ``on_descendant_focus`` reveals every newly
        focused control, and the new canvas's first ``on_resize`` reveals it
        again, so each rebuild after a submit pulled the canvas back up to
        the path field the user had scrolled away from. The control stays
        parked -- no reveal scrolls to it -- until focus moves elsewhere.
        """
        self._restoring_focus_of = widget
        self._focus_parked = widget
        widget.focus(scroll_visible=False)

    def _remember_focus_row(self) -> None:
        """Record the focused control's content row without scrolling."""
        focused = self.screen.focused if self.is_attached else None
        if focused is not None and self in focused.ancestors:
            self._revealed_focus = (focused, self._content_y(focused))

    def _compose_type_group(
        self,
        group: str,
        cap: TypeGroupCapabilities,
        values: dict[str, Any],
        expanded: bool,
        has_files: bool = True,
    ) -> Collapsible:
        """Build a collapsible options panel for one detected type group."""
        # A control that does not apply to the effective backend must not
        # render: this schema filter is the mode-visibility source of truth,
        # ahead of both the field body and the collapsed summary title.
        visible_cap = capabilities_for_backend(cap, self.state.ingest_backend)
        # (task-2016) The generic panel is always rendered so global options
        # stay reachable -- but claiming "Applies to all X in this import."
        # with zero such files staged was a false statement.
        scope_label = ingest_scope_label(visible_cap, has_files)
        children: list[Any] = [Static(scope_label, classes="type-group-scope")]
        cap_fields_by_name = {f.name: f for f in visible_cap.fields}

        for field in visible_cap.fields:
            value = values.get(field.name, field.default)
            # Two independent reasons a field can be uneditable: its tooling
            # is not installed, or the sibling field that gates it is off.
            # (task-3304, MI-07) One shared computation returns BOTH the
            # disabled flag and the reason annotation, so the inert state
            # and its explanation can never disagree. ``_is_installed`` is
            # passed as this module's own global on purpose: tests patch
            # ``library_ingest_canvas._is_installed`` and the late lookup
            # keeps that seam working.
            disabled, disabled_note = field_disabled_state(
                field, visible_cap, values, is_installed=_is_installed
            )
            control_disabled = disabled or self.external_busy
            widget_id = f"opt-{group}-{field.name}"

            if field.type == "checkbox":
                self._reported_option_values[(group, field.name)] = bool(value)
                checkbox_label = _option_label(field, disabled_note if disabled else "")
                children.append(
                    StateGlyphCheckbox(
                        checkbox_label,
                        value=bool(value),
                        id=widget_id,
                        disabled=control_disabled,
                    )
                )
            elif field.type == "select":
                # (task-3305, MI-09) Human display labels; the VALUE side
                # (and everything persisted/submitted) stays the internal
                # token.
                select_options = [
                    (select_option_label(field, opt), opt) for opt in field.options
                ]
                select_value = value if value in field.options else field.default
                if select_value not in field.options and field.options:
                    select_value = field.options[0]
                error_message = (
                    "" if disabled else validate_ingest_option_value(field, value)
                )
                if error_message:
                    # Show a repairable choice instead of silently painting Auto
                    # while the persisted provider remains invalid. Selecting
                    # Auto must emit a real change that corrects the form.
                    select_value = "__invalid_saved_option__"
                    select_options.insert(
                        0, ("Choose a supported provider", select_value)
                    )
                self._reported_option_values[(group, field.name)] = select_value
                select_label = _option_label(field, disabled_note if disabled else "")
                children.append(
                    Static(
                        select_label,
                        id=f"{widget_id}-label",
                        classes="type-group-field-label",
                        markup=False,
                    )
                )
                children.append(
                    Select(
                        select_options,
                        value=select_value,
                        id=widget_id,
                        disabled=control_disabled,
                        allow_blank=False,
                    )
                )
                error_line = Static(
                    error_message,
                    id=f"{widget_id}-error",
                    classes="type-group-field-error",
                    markup=False,
                )
                error_line.display = bool(error_message)
                children.append(error_line)
                if group == "web" and field.name == "scrape_method":
                    # (task-3303 AC5) Local single-page honesty, right under
                    # the control that promises otherwise: the local article
                    # path fetches ONE page, so a multi-page method selected
                    # while targeting this machine must say so. Always
                    # mounted, display-managed (select changes recompose,
                    # but the stable structure keeps in-place updates safe).
                    scope_note = Static(
                        WEB_LOCAL_SINGLE_PAGE_NOTE,
                        id="web-local-scope-note",
                        classes="type-group-scope",
                        markup=False,
                    )
                    scope_note.display = bool(
                        build_web_scope_note(self.state.ingest_backend, values)
                    )
                    children.append(scope_note)
            else:
                self._reported_option_values[(group, field.name)] = str(value)
                # Keep identity and units visible after the placeholder disappears.
                label_text = _option_label(field, disabled_note if disabled else "")
                children.append(
                    Static(
                        label_text,
                        id=f"{widget_id}-label",
                        classes="type-group-field-label",
                        markup=False,
                    )
                )
                if field.type == "textarea":
                    input_widget = DetachSafeTextArea(
                        str(value),
                        # Prompts must keep newlines; a single-line Input
                        # would silently flatten the instructions the user
                        # supplied.
                        placeholder=field.placeholder or field.label,
                        id=widget_id,
                        disabled=control_disabled,
                    )
                    # TextArea defaults to ``height: 1fr``. Bound it inside
                    # an option panel so two prompts remain compact-viewport
                    # reachable instead of consuming all available height.
                    input_widget.add_class("h-4")
                    input_widget.styles.min_width = 0
                else:
                    input_widget = Input(
                        value=str(value),
                        # (task-3305) Example content when the schema
                        # provides it; a placeholder repeating the label
                        # line directly above is stutter.
                        placeholder=field.placeholder or field.label,
                        id=widget_id,
                        disabled=control_disabled,
                    )
                if field.directory_picker:
                    input_widget.add_class("w-fill")
                    input_widget.styles.min_width = 0
                    browse_button = Button(
                        "Browse…",
                        id=f"{widget_id}-browse",
                        classes=(
                            "library-canvas-action library-ingest-directory-browse"
                        ),
                        compact=True,
                        disabled=control_disabled,
                    )
                    browse_button.add_class("w-auto")
                    path_row = Horizontal(
                        input_widget,
                        browse_button,
                        classes="library-ingest-path-actions",
                    )
                    path_row.add_class("w-full")
                    path_row.add_class("h-3")
                    children.append(path_row)
                    if field.name == "transcription_model_dir":
                        children.append(
                            Static(
                                "This import and its retries only · does not "
                                "change Lab Models or your global source.",
                                id="library-external-scope-helper",
                                classes="type-group-scope",
                                markup=False,
                            )
                        )
                else:
                    children.append(input_widget)
                # (task-2130) Inline validation message -- a text line, not a
                # color-only border. Display-managed so typing updates it in
                # place without recomposing the panel.
                # A disabled field no longer gates Start (Qodo round) --
                # its error line hides with it, so message and gate agree.
                error_message = (
                    "" if disabled else validate_ingest_option_value(field, value)
                )
                if error_message:
                    # (task-2230 a11y) Persistent marker: the stock invalid
                    # border only paints while focused.
                    input_widget.add_class("-ingest-option-invalid")
                error_line = Static(
                    error_message,
                    id=f"{widget_id}-error",
                    classes="type-group-field-error",
                    markup=False,
                )
                error_line.display = bool(error_message)
                children.append(error_line)

        if (
            group == "generic"
            and str(self.state.ingest_backend).strip().lower() != "server"
        ):
            # (task 11, spec §9.3 / AC 39) The chunking-template picker.
            # HIDDEN in server mode via the same compose-time filter that is
            # this file's mode-visibility source of truth for schema fields
            # (``capabilities_for_backend`` above): a server-mode snapshot
            # never carries a template, and Task 10's ``build_server_ingest_
            # kwargs`` strip is the defensive half for stale snapshots.
            # (task 4, auto-selection §4.3) The static "Auto" option rides
            # beside None with the reserved sentinel value; None stays the
            # default. Options come from the canvas-level cache, so a
            # recompose re-renders the populated list without re-querying
            # the DB. escape_markup: template names are user-authored free
            # text and ``Select`` parses its labels as markup (the
            # bench_editor precedent) -- an unescaped ``[red]`` in a name
            # would be eaten as a style tag.
            available = [
                INGEST_CHUNK_TEMPLATE_NONE_VALUE,
                INGEST_CHUNK_TEMPLATE_AUTO_VALUE,
                *self._chunk_template_names,
            ]
            picker_value = values.get(
                INGEST_CHUNK_TEMPLATE_FIELD, INGEST_CHUNK_TEMPLATE_NONE_VALUE
            )
            if picker_value not in available:
                picker_value = INGEST_CHUNK_TEMPLATE_NONE_VALUE
            self._reported_option_values[("generic", INGEST_CHUNK_TEMPLATE_FIELD)] = (
                picker_value
            )
            chunk_on = bool(values.get("chunk", True))
            picker_label = INGEST_CHUNK_TEMPLATE_LABEL
            if not chunk_on:
                picker_label = f"{picker_label} — needs Chunk content on"
            children.append(
                Static(
                    picker_label,
                    id=f"{INGEST_CHUNK_TEMPLATE_PICKER_ID}-label",
                    classes="type-group-field-label",
                    markup=False,
                )
            )
            children.append(
                Select(
                    [
                        (
                            INGEST_CHUNK_TEMPLATE_NONE_LABEL,
                            INGEST_CHUNK_TEMPLATE_NONE_VALUE,
                        ),
                        (
                            INGEST_CHUNK_TEMPLATE_AUTO_LABEL,
                            INGEST_CHUNK_TEMPLATE_AUTO_VALUE,
                        ),
                        *[
                            (escape_markup(name), name)
                            for name in self._chunk_template_names
                        ],
                    ],
                    value=picker_value,
                    id=INGEST_CHUNK_TEMPLATE_PICKER_ID,
                    disabled=(not chunk_on) or self.external_busy,
                    allow_blank=False,
                )
            )

        if group == "audio_video":
            provider = cap_fields_by_name["transcription_provider"]
            provider_value = values.get("transcription_provider", provider.default)
            install_gated = provider_value != "parakeet-onnx"
            install_label = _parakeet_install_label(provider_value)
            children.append(
                Button(
                    install_label,
                    id="opt-audio_video-install-parakeet-v2",
                    classes="library-canvas-action",
                    compact=True,
                    disabled=install_gated or self.external_busy,
                )
            )
            configured = self.state.transcribe_cpp_configured
            status = Static(
                "Local GGUF configured." if configured else "No local GGUF configured.",
                id="opt-audio_video-transcribe-cpp-status",
                classes="type-group-scope",
                markup=False,
            )
            chooser = Button(
                "Choose another GGUF…" if configured else "Choose GGUF…",
                id="opt-audio_video-choose-transcribe-cpp-gguf",
                classes="library-canvas-action",
                compact=True,
                disabled=self.external_busy,
            )
            status.display = chooser.display = provider_value == "transcribe-cpp"
            children.extend((status, chooser))

        children.append(
            Button(
                "Reset to defaults",
                id=f"opt-{group}-reset",
                classes="library-canvas-action library-ingest-option-reset",
                compact=True,
                disabled=self.external_busy,
            )
        )

        panel = Vertical(*children, classes="type-group-contents")
        # (task-3305, MI-16) Shared with the screen's in-place receipt
        # update: capped, empty-skipping, changed-values-first.
        title = build_type_group_title(visible_cap, values)
        return Collapsible(
            panel,
            title=title,
            collapsed=not expanded,
            id=f"type-group-{group}",
        )

    def _form_field(self, value: str, **kwargs: Any) -> Input:
        """An ``Input`` whose mount echo ``_stop_form_field_echo`` will drop."""
        field = Input(value=value, **kwargs)
        if value:  # an empty value is the default, so it is never announced
            self._form_field_echoes[field] = value
        return field

    def compose(self) -> ComposeResult:
        state = self.state
        yield Static(
            state.header,
            id="library-ingest-header",
            classes="destination-section",
            markup=False,
        )
        # State before action: "Imports run on this machine." then the button
        # that changes it. Rendering the button first read as a contradiction
        # top-to-bottom -- "Import on the server / Imports run on this machine"
        # (spotted on screen, not in a test).
        if state.server_quiet_line:
            yield Static(
                state.server_quiet_line,
                id="library-ingest-server-line",
                classes="library-ingest-quiet-line",
                markup=False,
            )
        if state.show_backend_switch:
            # Only offered when a server is actually configured; otherwise there
            # is no choice to make and a dead toggle would be worse than none.
            yield Button(
                "Import on this machine"
                if state.ingest_backend == "server"
                else "Import on the server",
                id="library-ingest-backend-switch",
                classes="library-canvas-action",
                compact=True,
                disabled=self.external_busy,
            )
        if state.unavailable_line:
            yield Static(
                state.unavailable_line,
                id="library-ingest-unavailable-line",
                classes="library-ingest-quiet-line",
                markup=False,
            )
        # (task-14824 AC#3) The primary control's identity was
        # placeholder-only -- and a placeholder is gone the moment the field
        # holds a path, which is exactly when a long absolute path needs
        # saying what it IS. Same fix task-2012 applied to the option
        # fields, finally applied to the field above them.
        yield Static(
            INGEST_PATH_LABEL_COPY,
            id="library-ingest-path-label",
            classes="library-ingest-field-label",
            markup=False,
        )
        yield self._form_field(
            state.form.path,
            placeholder="Path to a local file or a URL…",
            id="library-ingest-path",
            classes="library-ingest-field",
            disabled=self.external_busy,
        )
        with Horizontal(classes="library-ingest-path-actions"):
            yield Button(
                "Browse…",
                id="library-ingest-browse",
                classes="library-canvas-action",
                compact=True,
                disabled=self.external_busy,
            )
            # (task-2042) Always mounted, shown/hidden via ``display`` so a
            # path appearing/disappearing never changes the canvas's widget
            # STRUCTURE -- structural changes force a full recompose, and a
            # full recompose in the type-then-click window swallows the
            # click in flight.
            clear_button = Button(
                "Clear",
                id="library-ingest-clear-path",
                classes="library-canvas-action",
                compact=True,
                disabled=self.external_busy,
            )
            clear_button.display = state.show_clear_path
            yield clear_button
        # WF3-07: 1-line post-import confirmation docked to the top of the
        # canvas (``dock: top`` in `_library_panels.tcss`) so completion stays
        # visible above the fold even at 80x24.
        post_receipt = Static(
            state.post_import_receipt_line,
            id="library-ingest-post-import-receipt",
            classes="library-ingest-post-import-receipt",
            markup=False,
        )
        post_receipt.display = bool(state.post_import_receipt_line)
        yield post_receipt
        # WF3-01: post-ingest semantic indexing notice + Settings link.
        index_notice_box = Vertical(
            id="library-ingest-index-status-box",
            classes="library-ingest-index-status-box",
        )
        index_notice_box.display = bool(state.index_status_notice)
        with index_notice_box:
            yield Static(
                state.index_status_notice,
                id="library-ingest-index-status-notice",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            yield Button(
                "RAG & Embeddings settings",
                id="library-ingest-open-rag-settings",
                classes="library-canvas-action",
                compact=True,
                tooltip=(
                    "Open Settings ▸ Library & RAG to configure embeddings "
                    "and semantic indexing."
                ),
            )
        # (task-2016/2042) Intro lines: always mounted, ``display``-managed
        # (the screen's typing handler toggles them live; keeping them in
        # the tree keeps intro transitions non-structural).
        for index, line in enumerate(build_intro_lines()):
            intro = Static(
                line,
                id=f"library-ingest-intro-{index}",
                classes="library-ingest-quiet-line library-ingest-intro",
                markup=False,
            )
            intro.display = bool(state.intro_lines)
            yield intro
        # Pre-flight summary lines live in their own render-from-state child
        # so a result landing recomposes ONLY them (task-2042).
        yield LibraryIngestPreflightSummary(
            state, id="library-ingest-preflight-summary"
        )
        # (task-2016) Bulk expand/collapse over exactly one panel is
        # noise -- the generic panel is always appended, so a single
        # entry means there is nothing to expand "all" of. Panels render
        # regardless of ``preflight_checking`` (a re-analysis lasts well
        # under a second; hiding them made the checking flag structural,
        # forcing exactly the full recompose task-2042 removes).
        if len(state.type_groups) > 1:
            with Horizontal(classes="library-ingest-options-bulk"):
                yield Button(
                    "Expand all",
                    id="ingest-expand-all",
                    classes="library-canvas-action",
                    compact=True,
                )
                yield Button(
                    "Collapse all",
                    id="ingest-collapse-all",
                    classes="library-canvas-action",
                    compact=True,
                )
        if state.type_groups:
            for group in state.type_groups:
                cap = get_capabilities(group)
                values = state.form.type_options.get(group, {})
                expanded = group in state.expanded_type_groups
                yield self._compose_type_group(
                    group,
                    cap,
                    values,
                    expanded,
                    has_files=bool(state.type_group_file_counts.get(group)),
                )
        # TASK-15702: placeholders disappear as soon as the user types and
        # therefore cannot carry field identity. Keep short, persistent
        # labels above the three optional metadata fields; placeholders are
        # now examples/default guidance only.
        with Horizontal(id="library-ingest-metadata-row"):
            with Vertical(classes="library-ingest-metadata-field"):
                yield Static(
                    "Title (optional)",
                    id="library-ingest-title-label",
                    classes="library-ingest-field-label",
                    markup=False,
                )
                yield self._form_field(
                    state.form.title,
                    placeholder="Defaults to source name",
                    id="library-ingest-title",
                    classes="library-ingest-field",
                )
            with Vertical(classes="library-ingest-metadata-field"):
                yield Static(
                    "Author (optional)",
                    id="library-ingest-author-label",
                    classes="library-ingest-field-label",
                    markup=False,
                )
                yield self._form_field(
                    state.form.author,
                    placeholder="e.g. Ada Lovelace",
                    id="library-ingest-author",
                    classes="library-ingest-field",
                )
            with Vertical(classes="library-ingest-metadata-field"):
                yield Static(
                    "Keywords (optional)",
                    id="library-ingest-keywords-label",
                    classes="library-ingest-field-label",
                    markup=False,
                )
                yield self._form_field(
                    state.form.keywords,
                    placeholder="comma-separated",
                    id="library-ingest-keywords",
                    classes="library-ingest-field",
                )
        # Always mounted with a minimum row, preserving the 2026-07 UAT
        # fix for Start jumping when an empty gate collapsed. Longer
        # recovery/consent copy must wrap (TASK-32663); a fixed one-row
        # height hid its ending at compact widths. The screen updates
        # the text in place, keeping form fields and focus mounted.
        # (task-2140) Always mounted, display-managed: the conditional
        # compose reintroduced the round-3 empty-Recent bug class -- a
        # text-only pre-flight applies via the NON-structural in-place
        # path, which never mounts a conditionally-composed canvas-level
        # element (PDF selections rendered the line, plain text never),
        # and after Clear the stale line survived. The in-place updater
        # owns its content and visibility.
        # TASK-15702: the decision and its consequences are docked together
        # so a long preflight never separates the forecast from Start. Once
        # a submission clears the form, hide this blank gate and give the
        # activity receipt the viewport instead.
        with Vertical(id="library-ingest-commit-bar") as commit_bar:
            commit_bar.display = bool(state.form.path.strip() or not state.queue_rows)
            commit_summary = Static(
                state.commit_summary_line,
                id="library-ingest-commit-summary",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            commit_summary.display = bool(state.commit_summary_line)
            yield commit_summary
            start_quiet_line = Static(
                state.start_quiet_line,
                id="library-ingest-start-quiet-line",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            start_quiet_line.set_class(
                state.start_confirm_armed, "-ingest-start-confirm"
            )
            yield start_quiet_line
            analysis_hint = Static(
                state.analysis_hint_line,
                id="library-ingest-analysis-hint",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            analysis_hint.display = bool(state.analysis_hint_line)
            yield analysis_hint
            external_status = Static(
                self.external_status,
                id="library-external-prepare-status",
                classes="library-ingest-quiet-line",
                markup=False,
            )
            external_status.display = bool(self.external_status)
            yield external_status
            external_cancel = Button(
                "Cancel import preparation",
                id="library-external-prepare-cancel",
                classes="library-canvas-action",
                compact=True,
            )
            external_cancel.display = self.external_busy
            yield external_cancel
            yield Button(
                state.start_label,
                id="library-ingest-start",
                classes="library-canvas-action",
                compact=True,
                disabled=not state.start_enabled or self.external_busy,
            )
        yield Static(
            state.queue_heading,
            id="library-ingest-queue-heading",
            classes="destination-section",
            markup=False,
        )
        # Queue block lives in its own render-from-state child so registry
        # job ticks recompose ONLY it (task-2042).
        yield LibraryIngestQueuePanel(state, id="library-ingest-queue-panel")
        # (task-3313) "Retry this batch": re-stages the last submission's
        # source + options + metadata into the form. Lives with the queue's
        # outcome area but deliberately OUTSIDE the recomposing queue panel
        # -- always mounted, display-managed by the screen's dynamic-region
        # updater (never conditionally composed, the four-incident lesson),
        # so it keeps object identity across job ticks.
        retry_last = Button(
            library_ingest_retry_label(state.retry_confirm_armed),
            id="library-ingest-retry-last",
            classes="library-canvas-action",
            compact=True,
        )
        retry_last.display = state.show_retry_last
        yield retry_last
        # (task-3304, MI-08) Fold indicator, task-1623 convention: docked
        # chrome (a docked child of a scroll container never scrolls with
        # the content), always mounted, display-managed by
        # ``sync_fold_hint`` -- never conditionally composed, per the
        # canvas's in-place-update discipline.
        fold_hint = Static(
            INGEST_FOLD_HINT_COPY,
            id="library-ingest-fold-hint",
            markup=False,
        )
        fold_hint.display = False
        yield fold_hint

    def on_mount(self) -> None:
        """Settle the fold indicator once first layout has real sizes."""
        self.call_after_refresh(self.sync_fold_hint)

    def on_descendant_focus(self, event: DescendantFocus) -> None:
        """Reveal keyboard targets above the docked commit bar and fold hint."""
        if event.widget.has_focus:
            if event.widget is self._restoring_focus_of:
                # A rebuild handing focus back keeps the scroll it restored.
                self._restoring_focus_of = None
                self.call_after_refresh(self._remember_focus_row)
                return
            self._focus_parked = None
            # Textual's containment check ignores docks. A control under
            # either dock can otherwise bypass automatic focus scrolling.
            self.scroll_to_widget(event.widget, animate=False, immediate=True)
            # Earlier focus scrolling may still be queued for this refresh.
            # Resolve the current target again after layout, never the old one.
            self.call_after_refresh(self._reveal_focused_control)

    def on_show(self) -> None:
        """Populate DB-backed controls once the canvas is actually visible.

        (task 11, spec §9.3 / AC 39) The chunking-template picker is
        populated OFF the mount path: mount-time DB populate is the
        documented cause of "(0)" count bugs in the Notes rebuild, so the
        fetch is scheduled from the visibility event (never ``on_mount``)
        into a worker. Re-entering the Ingest canvas remounts it, so this
        also re-queries after the user creates/renames a template
        elsewhere; within one mount the populated list survives recomposes
        off the canvas-level cache.
        """
        self._request_chunk_template_refresh()

    def _request_chunk_template_refresh(self) -> None:
        """Schedule (once per visibility) the template-list fetch worker."""
        if str(self.state.ingest_backend).strip().lower() == "server":
            return

        try:
            self.run_worker(
                self._fetch_chunk_templates(),
                group="library-ingest-chunk-templates",
                exclusive=True,
            )
        except Exception:
            # A worker-scheduling failure must never break the canvas.
            return

    def invalidate_chunk_templates(self) -> None:
        """Forget saved names and refresh the mounted local picker in place."""
        self._chunk_template_names = []
        if self.is_mounted:
            self._request_chunk_template_refresh()

    def on_chunking_templates_changed(self, event) -> None:
        """Consume the app's local record-ID/version-only invalidation."""
        event.stop()
        self.invalidate_chunk_templates()

    async def _fetch_chunk_templates(self) -> None:
        """Query the live chunking-template names via the scope service.

        Reaches for the app's ``rag_admin_scope_service`` (local mode) and
        degrades quietly -- a missing service, a policy denial, or a store
        error leaves the picker at its "None (manual settings)" default
        rather than breaking the ingest form. Applies the fetched names to
        the LIVE select in place (``set_options``); recomposes re-read the
        cache at compose time, so no structural update is needed.
        """
        service = getattr(self.app, "rag_admin_scope_service", None)
        list_templates = getattr(service, "list_templates", None)
        if not callable(list_templates):
            return
        try:
            records = await list_templates(mode="local")
        except Exception:
            return
        names: list[str] = []
        for record in records or []:
            name = str((record or {}).get("name") or "").strip()
            # (task 4, auto-selection §4.3/AC 14; Qodo #4) A legacy row
            # holding the reserved sentinel name (created before the
            # reservation) is flagged shadowed by the listing and must NOT
            # appear as a second option with the Auto sentinel's value.
            # The match is case-insensitive on the whole word AND honors
            # the listing's ``name_reserved`` decoration: "Auto"/"AUTO"
            # render indistinguishably from the built-in Auto option.
            if (
                name
                and name.lower() != INGEST_CHUNK_TEMPLATE_AUTO_VALUE
                and (record or {}).get("name_reserved") is not True
                and name not in names
            ):
                names.append(name)
        self._chunk_template_names = names
        try:
            picker = self.query_one(f"#{INGEST_CHUNK_TEMPLATE_PICKER_ID}", Select)
        except NoMatches:
            return  # server mode (or mid-recompose): the cache has it
        options = [
            (INGEST_CHUNK_TEMPLATE_NONE_LABEL, INGEST_CHUNK_TEMPLATE_NONE_VALUE),
            (INGEST_CHUNK_TEMPLATE_AUTO_LABEL, INGEST_CHUNK_TEMPLATE_AUTO_VALUE),
            *[(escape_markup(name), name) for name in names],
        ]
        # Textual 8 set_options always resets selection. A saved Lab recipe
        # refresh must not replace an existing user's ingest choice/default.
        selected = picker.value
        if selected in {value for _label, value in options}:
            with picker.prevent(Select.Changed):
                picker.set_options(options)
                picker.value = selected
        else:
            self._reported_option_values[("generic", INGEST_CHUNK_TEMPLATE_FIELD)] = (
                INGEST_CHUNK_TEMPLATE_NONE_VALUE
            )
            picker.set_options(options)

    def on_resize(self, _event: Any) -> None:
        """Re-derive the fold and reveal current focus after viewport layout."""
        self.sync_fold_hint()
        self.call_after_refresh(self._reveal_focused_control)

    def watch_virtual_size(self) -> None:
        """Reveal retained focus after preflight or queue content moved it."""
        if self.is_running:
            self.call_after_refresh(self._reveal_focused_control_if_moved)

    def sync_fold_hint(self) -> None:
        """Show the fold indicator only while the canvas content overflows.

        (task-3304, MI-08) Mirrors Settings' task-1623 fold row: sizes are
        read from the laid-out container, so callers route through
        ``call_after_refresh`` when a recompose is in flight. Safe to call
        any time; a missing hint (mid-recompose) degrades silently.
        """
        try:
            hint = self.query_one("#library-ingest-fold-hint", Static)
        except NoMatches:
            return
        hint.display = self.virtual_size.height > self.container_size.height

    @on(Button.Pressed, "#library-ingest-open-rag-settings")
    def _handle_open_rag_settings(self, event: Button.Pressed) -> None:
        """Jump directly to Settings ▸ Library & RAG from an indexing notice (WF3-01)."""
        event.stop()
        from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
        from tldw_chatbook.state.settings_config_models import SettingsCategoryId

        self.post_message(
            NavigateToScreen(
                "settings", {"category": SettingsCategoryId.LIBRARY_RAG}
            )
        )

    @on(Button.Pressed, ".ingest-preflight-copy-command")
    async def _copy_preflight_install_command(self, event: Button.Pressed) -> None:
        """Copy one warning's install command from the summary (MI-17).

        Confirm native delivery where possible and reveal the literal
        command when clipboard delivery cannot be confirmed.
        """
        event.stop()
        button_id = event.button.id or ""
        if button_id == INGEST_COPY_ALL_COMMANDS_ID:
            # (task-14822) The union of the missing extras, so a nine-warning
            # selection is one paste rather than nine.
            command = combined_install_command(self.state.warning_commands)
            if not command:
                return
        else:
            prefix = "ingest-preflight-copy-command-"
            if not button_id.startswith(prefix):
                return
            try:
                index = int(button_id[len(prefix) :])
                command = self.state.warning_commands[index]
            except (ValueError, IndexError):
                return
        from tldw_chatbook.Utils.install_clipboard import copy_install_command

        if not await copy_install_command(self, command):
            # Keep the literal command visible when terminal delivery is
            # unavailable or unacknowledged; the collapsed fold hid recovery.
            for detail in self.query(f"#{INGEST_TOOLING_FOLD_ID}"):
                if isinstance(detail, Collapsible):
                    detail.collapsed = False

    @on(Input.Changed)
    def _stop_form_field_echo(self, event: Input.Changed) -> None:
        """Keep a form field's announcement of its composed value from the screen.

        TASK-41723: an ``Input`` composed with a non-empty ``value=`` posts a
        ``Changed`` for it, always its first. The screen dropped that echo only
        while it still matched the form, so one delivered after the form
        changed read as an edit: in CI, a pre-check result's rebuild delivered
        it after Start's submit had cleared path and title, which put the
        submitted file back. Only the first message is checked: a later one
        equal to the composed value is the user's (Clear empties the path
        without a message, then the same path can be typed again).
        """
        echo = self._form_field_echoes.pop(event.input, None)
        if echo is not None and event.value == echo:
            event.stop()

    @on(Checkbox.Changed)
    @on(Select.Changed)
    @on(Input.Changed)
    @on(TextArea.Changed)
    def _handle_option_value_changed(
        self,
        event: Checkbox.Changed | Select.Changed | Input.Changed | TextArea.Changed,
    ) -> None:
        """Bubble a genuine option edit up as a message.

        Textual posts ``Changed`` when a ``Select`` mounts, and when an
        ``Input`` mounts with a non-empty ``value=``. Those announce the value
        this canvas just handed the widget, not a user edit, so they are
        dropped here: forwarding them made the screen recompose, which
        remounted the widgets, which posted again -- an unbounded recompose
        cycle that pinned the UI at 100% CPU for every pdf/audio/ebook
        pre-flight (task-673). Comparing against the last value we rendered
        *or* forwarded (rather than a "still mounting" flag) keeps this free
        of event-ordering assumptions, and still lets a user return a field
        to its original value: the previous edit updated the record.
        """
        widget = getattr(
            event,
            "text_area",
            getattr(
                event,
                "checkbox",
                getattr(event, "select", getattr(event, "input", None)),
            ),
        )
        if widget is None:
            return
        widget_id = widget.id
        if not widget_id or not widget_id.startswith("opt-"):
            return
        parts = widget_id.split("-")
        if len(parts) < 3 or parts[0] != "opt":
            return
        group = parts[1]
        name = "-".join(parts[2:])
        if name == "reset":
            return
        # A reset may supersede an already queued Changed; a recompose may
        # replace its sender entirely. Neither old event owns the current form.
        if not widget.is_attached or self not in widget.ancestors:
            return
        if self.query_one(f"#{widget_id}") is not widget:
            return
        key = (group, name)
        value = widget.text if isinstance(widget, TextArea) else event.value
        if not isinstance(widget, TextArea) and value != widget.value:
            return
        if (
            key in self._reported_option_values
            and self._reported_option_values[key] == value
        ):
            return
        self._reported_option_values[key] = value
        self.post_message(
            self.OptionValueChanged(group, name, value, source_widget=widget)
        )

    @on(Collapsible.Expanded)
    @on(Collapsible.Collapsed)
    def _handle_option_panel_toggled(
        self,
        event: Collapsible.Expanded | Collapsible.Collapsed,
    ) -> None:
        """Parse a type-group panel id and bubble expand/collapse up as a message."""
        collapsible = event.collapsible
        widget_id = collapsible.id
        if not widget_id or not widget_id.startswith("type-group-"):
            return
        group = widget_id[len("type-group-") :]
        self.post_message(
            self.OptionPanelToggled(
                group, expanded=isinstance(event, Collapsible.Expanded)
            )
        )

    @on(Button.Pressed, "#opt-audio_video-install-parakeet-v2")
    def _request_parakeet_v2_install(self, event: Button.Pressed) -> None:
        """Request explicit install confirmation from the owning screen."""
        event.stop()
        self.post_message(self.ParakeetInstallRequested())

    @on(Button.Pressed, "#library-external-prepare-cancel")
    def _request_external_preparation_cancel(self, event: Button.Pressed) -> None:
        """Bubble explicit cancellation to the owning screen."""

        event.stop()
        self.post_message(self.ExternalPreparationCancelRequested())

    @on(Button.Pressed, ".library-ingest-directory-browse")
    def _request_directory_browse(self, event: Button.Pressed) -> None:
        """Bubble an adjacent directory picker request to the screen."""

        event.stop()
        button_id = event.button.id or ""
        suffix = "-browse"
        if not button_id.startswith("opt-") or not button_id.endswith(suffix):
            return
        group, separator, name = button_id[4 : -len(suffix)].partition("-")
        if separator and group and name:
            self.post_message(self.DirectoryBrowseRequested(group, name))

    @on(Button.Pressed, "#opt-audio_video-choose-transcribe-cpp-gguf")
    def _request_transcribe_cpp_gguf(self, event: Button.Pressed) -> None:
        """Request the shared local-GGUF picker from the owning screen."""
        event.stop()
        self.post_message(self.TranscribeCppGGUFRequested())
