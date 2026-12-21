"""Console agent controller.

Extracted out of `ChatScreen` (wave-4 console decomposition, task 3): the
agent runtime's screen-side cluster -- the lazily-built `ConsoleAgentBridge`
handle, the Agent rail section's text derivation, the sub-agent drill-in
cycle, the "View full log" target/probe/loader, the fleet auto-open
override, the conversation-browser's `[N Sub-Agents]` badge-count cache, and
the resume-time TOOL-marker re-derivation.

The binding rule this file follows is stated canonically in
`ConsoleDictationController.__init__`'s docstring (`dictation.py`); the
construction itself lives in `Console_Modules/wiring.py` (wave-4 task 1),
not in `ChatScreen.__init__`.

Moved from `ChatScreen`, thirteen methods byte-for-byte plus one split:

- `_ensure_console_agent_bridge`, `_console_agent_section_lines`,
  `_console_agent_fleet_summary_line`, `_capture_run_log_selection`,
  `_console_agent_full_log_available`, `_open_console_agent_run_log_viewer`,
  `_load_console_agent_run_log`, `_show_console_agent_run_log_modal`,
  `_toggle_console_agent_drilldown_from_subagents_click`,
  `_apply_fleet_agent_section_auto_open`,
  `_console_subagent_counts_refresh_needed`,
  `_console_subagent_counts_for_rows`, `_inject_resume_agent_markers`.
- `_console_agent_section_payload` -- the non-DOM half of
  `_sync_console_agent_section`. See that method's own docstring below.

Four bodies are NOT byte-for-byte, each for a reason the binding rule
already names:

1. `_load_console_agent_run_log` lost its `@work(thread=True)` decorator.
   Textual's decorator asserts `isinstance(self, DOMNode)` (`textual/
   _work_decorator.py`), and a controller is deliberately not one, so the
   dispatch moved to its caller as an explicit `run_worker(...)`. It runs
   on a thread through `view_workers.run_log_read_to_end`, in the group
   `run-log-viewer`, so quit can wait for its read (TASK-49264).
2. ...and its `self.app.call_from_thread(...)` became
   `self._screen.app.call_from_thread(...)`, reaching the canonical owning
   `App` bridge without adding a controller-local alias.
3. `_show_console_agent_run_log_modal`'s `self.app.push_screen(...)`
   became `self.push_screen(...)`, same reason (and the same shape
   `ConsoleMessageController` already uses).
4. `_console_subagent_counts_refresh_needed` imports its two module-level
   constants (`CONSOLE_ACTIVE_RUN_STATUSES`, `CONSOLE_SUBAGENT_COUNTS_
   CACHE_TTL_SECONDS`) inside the method body. They still live in
   `chat_screen.py` -- `Tests/UI/test_console_native_chat_flow_send.py` imports
   the first from there -- and a module-level import here would be a cycle
   that fails for real: `chat_screen.py` imports `Console_Modules.wiring`
   at line 89, which imports this module, and both constants are defined
   at line 587+, so a cold `import chat_screen` would find them missing.

**Zero DOM.** No `query_one`/`query`/`mount` traffic reaches through
`screen` here, matching every other controller (TASK-41959's fleet reveal
acts only on the section and rail body the screen hands it). That is what
keeps `_sync_console_agent_section` on `ChatScreen`: its second half is nine
`query_one` calls against the mounted rail. Only its first half -- deriving
the seven-field payload, the part that reads the bridge, the run store, the
rail state and the full-log probe -- moved, as `_console_agent_section_
payload`. The screen's own method is now the equality guard plus the DOM
writes, and `_console_agent_section_last` (that guard's memo, and nothing
else's) stayed with it.

`ChatScreen` keeps exactly ONE one-line delegation, under its original
private name: `_ensure_console_agent_bridge`. Three test files replace it
on the screen instance (`Tests/Chat/test_change_turn_tracking.py` x2,
`Tests/Chat/test_console_agent_swap.py`) to steer five screen-level
consumers that are not part of this cluster -- the chat controller's
construction and its core-state sync, the conversation browser's badge
counts, and the Change Review opener -- so the screen must keep answering
to that name for those patches to keep working.

Every other moved method left no residue: their screen-side callers
(`compose_content`, `_toggle_console_rail_section`, `_with_console_
conversation_browser_state`, `on_click`, `on_button_pressed`) now reach
`self._agent.<name>()` directly, the same shape those methods already use
for `self._workspace`/`self._session`, and the ~30 test call sites were
repointed with them. That is deliberate: `chat_screen.py` is under a
method-count ratchet (`Tests/Architecture/test_screen_size_ratchet.py`),
and a delegation table of six pure forwards would have spent the whole of
this extraction's method-count gain on re-exporting names with one caller
each -- 599 methods against a 598 ceiling, versus 591 with them gone.

One narrowing worth stating plainly: a test that replaces `screen.
_ensure_console_agent_bridge` on the instance still steers every SCREEN-side
consumer (they call the delegation), but no longer steers this controller's
own internal bridge lookups, which call this class's method directly. Every
such site in the suite today drives screen-owned code
(`Tests/Chat/test_change_turn_tracking.py`, `Tests/Chat/test_console_agent_
swap.py`), so nothing regressed; a future test that needs to stub the
bridge for the rail itself should set `screen._console_agent_bridge`
instead, which is what `Tests/UI/test_console_agent_rail.py` already does
(and which still works, via the read-write proxy on the screen).

`ChatScreen` keeps three read-write proxy properties for the cluster state
its own non-agent code still touches -- `_console_agent_bridge` (read by
`_build_console_inspector_state`), `_console_agent_drilldown_run_id` (read
by `compose_content`, cleared by `on_button_pressed`'s Back branch and by
`ConsoleSessionController`/`ConsoleWorkspaceController` through their own
same-named proxies) and `_agent_section_user_dismissed_while_busy` (written
by `_toggle_console_rail_section`). Each is read-WRITE: all three were
plain assignable attributes at baseline, and the suite assigns two of them
20+ times. The cluster's other six attributes have no proxy at all.

`_console_agent_runtime_enabled` is deliberately NOT part of this cluster,
despite matching on name. It is a four-line `[console] agent_runtime`
config read whose only two callers are the screen's own chat-controller
construction and core-state sync; it touches no agent state, and its
identical twin two lines below it in `chat_screen.py`
(`_console_native_tool_calls_enabled`, same shape, same consumers) is not
name-matched and would have been split away from it. See the task-3 report
for the full per-method verdict table.

PR2b Task 4 (supervisor fleet, spec `Docs/superpowers/specs/2026-08-08-
supervisor-agent-fleet-design.md` section 7) retired one method from the
list above and added its replacement: `_toggle_console_agent_drilldown_
from_subagents_click` (the "click the joined sub-agents line to cycle to
the next run" affordance) is GONE, replaced by `_drill_into_console_agent_
subagent(row_id)` -- a specific row (posted via `ConsoleInspectorSection.
RowActivated`, caught by the screen) now resolves directly to its own run,
rather than stepping through every run one click at a time. The three new
row-building methods (`_console_agent_fleet_rows`,
`_console_agent_fleet_section_state`, and the resolver
`_console_agent_drilldown_target_run_id`) feed the `ConsoleInspectorSection`
component (Task 3) that now renders inside the Agent rail section's body,
replacing the old single joined-string Static. `_console_agent_section_
lines` itself is UNCHANGED in shape (still a 3-tuple; still directly unit
tested by `Tests/UI/test_console_agent_rail.py`/`test_console_agent_
controller.py`) -- only its hard `[:60]` slice was retired (the component
now owns width truncation via CSS ellipsis) -- but its third element (the
old joined sub-agents string) is no longer painted into the DOM by
`_console_agent_section_payload`; the fleet rows are derived independently,
straight from `ConsoleAgentBridge.fleet_snapshot`/`historical_snapshot`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import partial
from typing import Any, Dict, Iterable, TYPE_CHECKING

import re
import time
from types import SimpleNamespace
from time import monotonic as _run_log_clock

from loguru import logger
from textual.geometry import Size
from textual.message_pump import NoActiveAppError

from ...Agents.agent_models import (
    AGENT_KIND_PRIMARY,
    STEP_TOOL_CALL,
    TERMINAL_RUN_STATUSES,
)
from ...Chat.cost_display import format_token_count
from ...Chat.console_chat_models import (
    CONSOLE_LIBRARY_SEARCHING_COPY,
    ConsoleMessageRole,
    console_pending_round_copy_for,
)
from ...Chat.console_glyphs import STATUS_GLYPHS
from ...Widgets.Console.console_agent_steering_bar import (
    STEERING_STATE_HIDDEN,
    ConsoleAgentSteeringState,
)
from ...Widgets.Console.console_inspector_section import (
    ConsoleInspectorSection,
    ConsoleInspectorSectionState,
    InspectorSectionRow,
)
from textual.worker import get_current_worker

from ...Widgets.Console.console_transcript import CONSOLE_GENERATING_PLACEHOLDER

#: TASK-33620.15: while a run is active the badge counts are re-queried at
#: most this often (each query is a storage-admitted AgentRunsDB read on the
#: UI thread); the run's first sync still refreshes at once.
CONSOLE_SUBAGENT_COUNTS_ACTIVE_REFRESH_SECONDS = 1.0

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ...Agents.fleet_coordinator import FleetHandle
    from ...Chat.console_agent_bridge import AgentLiveSnapshot, SubAgentSummary
    from ...Chat.console_chat_models import ConsoleChatMessage
    from ...Chat.console_rail_state import ConsoleRailState
    from ..Screens.chat_screen import ChatScreen

#: Status glyph, shared by the text-only overview builder
#: (`_console_agent_section_lines`) and the fleet row/summary builders
#: below -- one vocabulary, one place (agent.py:354/:457-463 in the PR2b
#: seam map). Unknown/future statuses fall back to "●" wherever this is
#: consulted via `.get(status, "●")`.
#: TASK-32334: the fleet's status glyphs moved to the shared Console
#: vocabulary (``Chat/console_glyphs.STATUS_GLYPHS``) so every rail section
#: renders statuses with one glyph language. Same keys, same marks; the
#: shared map additionally covers "blocked" (Environment/Tasks rows).
_AGENT_STATUS_GLYPHS: Dict[str, str] = dict(STATUS_GLYPHS)
_SUBAGENT_COUNTS_ROW_SET_CACHE_LIMIT = 16

#: TASK-31429: the rail's Agent status line ("Agent: running · step 3",
#: "Sub-agent · done") carries its run status as the first word after the
#: prefix; that word selects the line's `$ds-status-*` colour class.
_AGENT_STATUS_LINE_RE = re.compile(r"^(?:Agent:|Sub-agent ·)\s*([a-z-]+)")


def console_agent_status_state(status_line: str) -> str:
    """Return the run status a rail status line carries, or "" to stay uncoloured.

    Only the statuses in ``_AGENT_STATUS_GLYPHS`` are colour-worthy; "idle",
    "unavailable", and anything unrecognised return "".

    Args:
        status_line: The rendered Agent-section status text, e.g.
            ``"Agent: running · step 3"`` or ``"Sub-agent · done"``.

    Returns:
        The status word (``"running"``, ``"done"``, ``"stuck"``, ``"error"``,
        ``"cancelled"``) when it should be coloured, otherwise ``""``.
    """
    match = _AGENT_STATUS_LINE_RE.match(status_line or "")
    status = match.group(1) if match else ""
    return status if status in _AGENT_STATUS_GLYPHS else ""


def apply_console_agent_status_state(widget: Any, status_line: str) -> None:
    """Swap ``widget``'s ``console-agent-section-status-<state>`` class to match.

    Exactly one state class (or none) is present after the call; the base
    classes are left alone.

    Args:
        widget: The status-line widget (any object exposing Textual's
            ``update_classes(mapping)``), normally the
            ``#console-agent-section-status`` Static.
        status_line: The rendered status text the widget shows; see
            :func:`console_agent_status_state` for the accepted shapes.
    """
    state = console_agent_status_state(status_line)
    # TASK-36571: one restyle for the swap, not one per changed class.
    widget.update_classes(
        {
            f"console-agent-section-status-{status}": status == state
            for status in _AGENT_STATUS_GLYPHS
        }
    )


#: The ``ConsoleInspectorSection.section_id`` the fleet mini-section is
#: constructed with (``left_rail.py``'s ``compose()``) and the id
#: ``chat_screen.py``'s ``RowActivated`` handler matches against -- one
#: constant so the two sides can never drift apart.
CONSOLE_AGENT_FLEET_SECTION_ID = "agent-fleet"

#: TASK-41959: Environment landings this soon after the fleet reveal may redo
#: it. The window covers the opening's PR-and-checks tier, which lands after
#: the local tier: one `gh pr view`, bounded per call by
#: `Workspaces/environment_status._GH_TIMEOUT_SECONDS` (5.0) but measured at
#: up to about 12 s end to end (the `_pending_ack_tiers` note in
#: `environment.py`). Do not shrink it to the 5 s call timeout. A landing that
#: leaves the fleet in view scrolls nothing and spends nothing; at most this
#: many replays scroll, and nothing replays after the window.
FLEET_REVEAL_REPLAY_SECONDS = 15.0
FLEET_REVEAL_REPLAY_LIMIT = 2
#: A reveal's layout wait does not count the attempts made while paints are
#: held, since nothing is laid out then. `hold_paints` ends a hold within 1 s;
#: past twice that the attempts count again, so a hold that never ends cannot
#: keep the reveal waiting.
FLEET_REVEAL_PAINT_HOLD_CAP_SECONDS = 2.0
#: Read at call time, so a test can move the clock.
_fleet_reveal_clock = time.monotonic


from tldw_chatbook.Widgets.Console.console_bounded_section import (
    _updates_held as _paints_held,
)


@dataclass(frozen=True)
class _FleetReveal:
    """One owed fleet reveal: what to show, and what must not have moved."""

    section: Any
    body: Any
    token: int
    gestures: int
    #: The body's inner scroll areas and their offsets at the opening.
    inner: tuple[tuple[Any, float], ...]
    offset: float
    viewport: Size
    deadline: float
    replays_left: int
    #: Whether a scroll by this reveal spends a replay (the opening's does not).
    spends: bool = False


@dataclass
class _FleetResizeReplay:
    """The viewport replay and newest Environment landing received during it."""

    reveal: _FleetReveal
    landing: tuple[ConsoleInspectorSection, ConsoleInspectorSection] | None = None


def _automatic_work_pause_notice(reason: str, *, results_saved: bool = True) -> str:
    """Explain body-free pause codes beside the existing history action."""
    limits = {
        "generation_budget": "turn limit",
        "child_launch_budget": "agent limit",
        "model_call_budget": "call limit",
        "tokens_budget": "token limit",
        "output_tokens_budget": "reply limit",
        "wall_budget": "time limit",
        "autowake_disabled": "auto off",
    }
    review = {
        "usage_unknown": "usage unclear",
        "interrupted_work": "work may have run",
        "completion_unrecorded": "work may have run",
        "legacy_lineage": "earlier work",
        "history_unavailable": "history error",
        "clock_unknown": "time unclear",
        "clock_reversed": "time unclear",
    }
    explanation = limits.get(reason) or review.get(reason, "review needed")
    next_step = "Send a message to continue"
    if reason == "compaction_ask":  # TASK-33621.80: compacting lets it go on.
        explanation, next_step = "context limit", "Run /compact to continue"
    elif reason == "history_unavailable":
        next_step = "Retry View all runs"
    elif reason not in limits:
        next_step = "Review View all runs"
    saved_copy = "Results saved. " if results_saved else ""
    return f"Paused: {explanation}. {saved_copy}{next_step}."


#: The "Cancel all agents" button's DOM id (PR3b Task 5) -- constructed
#: in ``left_rail.py``'s ``compose()``, matched by ``chat_screen.py``'s
#: ``@on`` selector, and written by its ``_sync_console_agent_section``
#: apply; one constant, same drift rule as the section id above. The UI
#: suite (``test_console_agent_cancel_all.py``) deliberately pins the
#: LITERAL instead, so a silent rename here still fails a test.
CONSOLE_AGENT_CANCEL_ALL_ID = "console-agent-cancel-all"

#: Leading glyph for the turn-activity line's tool state. Same glyph the
#: transcript's completed TOOL markers use (``format_agent_step_marker``),
#: so "what is running now" and "what ran" read as one vocabulary.
CONSOLE_TURN_ACTIVITY_TOOL_GLYPH = "⚙"
#: The turn-activity line's between-tools state: the loop has handed the
#: last tool result back to the model and is waiting on the next round.
#: There is no step kind for "a model call started" (``STEP_MODEL`` is
#: emitted AFTER the round returns, carrying its text), so this is derived
#: from "the last primary step is not a tool call", not from an event.
CONSOLE_TURN_ACTIVITY_THINKING = "Thinking…"
#: task-32344: the turn-activity line's PRE-PROVIDER state. The send has
#: been accepted but the first provider call has not happened yet, because
#: the run is still composing this turn's tool surface (MCP catalog, local
#: tools, and the lazily-bootstrapped Personal Context profile tools).
#: There is no step to name -- there is no run yet -- so this state comes
#: from the bridge's own setup mark, not from ``steps``.
CONSOLE_TURN_ACTIVITY_SETUP = "Connecting tools…"
#: task-32345: a primary tool call is parked awaiting the user's approval
#: decision (an MCP/skill approval round is outstanding for the viewed
#: session -- ``ConsoleChatController.has_pending_approval_round``). Takes
#: priority over every other state: a card waiting on the user is the most
#: important thing to tell them, more than a stale tool name or sub-agent
#: noise.
CONSOLE_TURN_ACTIVITY_WAITING_APPROVAL = "Waiting for your approval"
#: Separator between the state and its elapsed segment.
CONSOLE_TURN_ACTIVITY_SEPARATOR = " · "
#: task-31386: a primary tool call that has run at least this long offers
#: the "abandon call" affordance next to the activity line.
CONSOLE_TURN_ACTIVITY_ABANDON_AFTER_SECONDS = 5.0
#: The Textual action that affordance runs (a `ChatScreen` action).
CONSOLE_TURN_ACTIVITY_ABANDON_ACTION = "screen.abandon_console_tool_call"

__all__ = [
    "ConsoleAgentController",
    "CONSOLE_AGENT_FLEET_SECTION_ID",
    "CONSOLE_TURN_ACTIVITY_ABANDON_ACTION",
    "CONSOLE_TURN_ACTIVITY_ABANDON_AFTER_SECONDS",
    "CONSOLE_TURN_ACTIVITY_SEPARATOR",
    "CONSOLE_TURN_ACTIVITY_SETUP",
    "CONSOLE_TURN_ACTIVITY_THINKING",
    "CONSOLE_TURN_ACTIVITY_TOOL_GLYPH",
    "CONSOLE_TURN_ACTIVITY_WAITING_APPROVAL",
    "console_turn_activity_text",
]


def _format_fleet_elapsed(seconds: float | None) -> str:
    """Format an already-computed duration as ``"Ns"``/``"Nm Ss"``/``"<1s"``.

    Mirrors ``Library.library_ingest_state._format_elapsed``'s exact
    grammar, but takes a precomputed duration instead of two raw
    endpoints. Live rows use monotonic timestamps; historical rows use
    approximate saved timestamp spans. Each caller computes its duration
    before reaching this shared formatter.

    Args:
        seconds: The duration to format, or ``None``/negative when there is
            no usable base (mirrors ``_format_elapsed``'s own "no usable
            base -> claiming a duration would be a lie" reasoning).

    Returns:
        ``""`` when ``seconds`` is ``None`` or negative -- the caller omits
        the segment; ``"<1s"`` under one second; otherwise ``"Ns"`` under a
        minute, or ``"Nm Ss"`` at or above a minute.
    """
    if seconds is None or seconds < 0:
        return ""
    if seconds < 1:
        return "<1s"
    total_seconds = int(round(seconds))
    if total_seconds < 60:
        return f"{total_seconds}s"
    minutes, secs = divmod(total_seconds, 60)
    return f"{minutes}m {secs}s"


def _fleet_turn_activity(children: Sequence[Any], *, now: float) -> str:
    """task-31386: the line for a primary that is waiting on its children.

    Args:
        children: The RUNNING sub-agents' own live snapshots (duck-typed:
            a ``steps`` sequence), as the parent's ``subagents`` summary
            lists them.
        now: ``time.monotonic()`` reading for this poll tick.

    Returns:
        ``"N sub-agent(s) · ⚙ <tool> · <elapsed>"`` naming the child tool
        that has run longest, ``"N sub-agent(s) working"`` when no child is
        inside a tool call, or ``""`` when nothing is running.
    """
    # Every running child counts, even one whose run has not attached or
    # published a step yet (its entry is None); only children WITH a live
    # feed can name a tool.
    count = len(children)
    if not count:
        return ""
    label = f"{count} sub-agent{'s' if count != 1 else ''}"
    tool_steps = []
    for child in children:
        if child is None:
            continue
        steps = tuple(getattr(child, "steps", ()) or ())
        last = steps[-1] if steps else None
        if last is not None and getattr(last, "kind", "") == STEP_TOOL_CALL:
            tool_steps.append(last)
    if not tool_steps:
        return f"{label} working"
    longest = min(
        tool_steps,
        key=lambda step: (
            step.started_at if getattr(step, "started_at", None) is not None else now
        ),
    )
    line = f"{label}{CONSOLE_TURN_ACTIVITY_SEPARATOR}{CONSOLE_TURN_ACTIVITY_TOOL_GLYPH} {longest.text}"
    started_at = getattr(longest, "started_at", None)
    elapsed = _format_fleet_elapsed(max(0.0, now - started_at)) if started_at is not None else ""
    return f"{line}{CONSOLE_TURN_ACTIVITY_SEPARATOR}{elapsed}" if elapsed else line


def console_turn_activity_abandon_action(snapshot: Any, *, now: float) -> str:
    """task-31386: the action to offer next to the line, or ``""``.

    Only the PRIMARY's own in-flight tool call qualifies, and only once it
    has run ``CONSOLE_TURN_ACTIVITY_ABANDON_AFTER_SECONDS``; a child's call
    (its own run, its own budget) and the model's thinking never do.

    Args:
        snapshot: The conversation's ``AgentLiveSnapshot`` (duck-typed).
        now: ``time.monotonic()`` reading for this poll tick.

    Returns:
        ``CONSOLE_TURN_ACTIVITY_ABANDON_ACTION`` or ``""``.
    """
    if getattr(snapshot, "status", "idle") != "running":
        return ""
    steps = tuple(getattr(snapshot, "steps", ()) or ())
    step = next(
        (s for s in reversed(steps) if getattr(s, "agent_kind", "") == AGENT_KIND_PRIMARY),
        None,
    )
    if step is None or step.kind != STEP_TOOL_CALL:
        return ""
    started_at = getattr(step, "started_at", None)
    if started_at is None or now - started_at < CONSOLE_TURN_ACTIVITY_ABANDON_AFTER_SECONDS:
        return ""
    return CONSOLE_TURN_ACTIVITY_ABANDON_ACTION


def console_turn_activity_text(
    snapshot: Any,
    *,
    now: float,
    children: Sequence[Any] = (),
    pending_approval: bool = False,
    pending_copy: str = "",
    turn_started_at: float | None = None,
    self_hosted: bool = False,
    reply_streaming: bool = False,
) -> str:
    """Return the live activity line for one in-flight Console turn.

    **Live-only, by construction.** There is no resumed counterpart and
    there must never be one: this line reports what an agent is doing
    RIGHT NOW, and a finished turn's transcript already carries the TOOL
    markers that say what it did. (Same "live rendering has no resumed
    twin" note ``format_todo_marker`` carries -- unlike
    ``format_agent_step_marker``, which is deliberately shared by the live
    and resume paths so both render byte-identical text.)

    The seven states. All but the first two and the tool-call write (read
    from the call's live usage) are derived from the primary agent's most
    recent step:

    ===========================  ==========================================
    situation                    line
    ===========================  ==========================================
    pre-provider setup           ``Connecting tools… · <elapsed>``
    interrupt round pending      ``Waiting for your <approval|answer|
                                 confirmation> · <elapsed>`` (by kind)
    a tool is running            ``⚙ <tool> · <elapsed>``
    model writing a tool call    ``Writing <tool>… · <elapsed> · <size>``
    between tools / after one    ``Thinking… · <elapsed>``
    running, no primary step     ``Generating…`` (today's copy, unchanged)
    turn ended (any non-running) ``""`` -- the caller renders nothing
    ===========================  ==========================================

    task-32344: the ``setup`` state is the window between "send accepted"
    and "provider called", which the first send of a process pays in full
    (tool catalogs plus the lazy Personal Context bootstrap) and which
    used to render as a blank assistant row for its whole duration.

    task-32345: the approval-pending state is a LEADING branch, checked
    right after the running-status gate and before the tool/thinking
    derivation below -- a card waiting on the user outranks whatever the
    primary's last step happened to be (a stale tool name, or a fleet of
    sub-agents still nominally "working"). Its elapsed segment reuses the
    same ``step.started_at`` base the tool/thinking states use, so the
    clock does not reset just because the label changed.

    Sub-agent steps are skipped, not merely deprioritised: a child's work
    belongs to the Agent rail's fleet rows, never to the primary assistant
    row. This is a real path, not a defensive one -- ``ConsoleAgentBridge.
    on_step`` routes a SUB-AGENT step whose run id is empty into the
    PRIMARY run's own live feed (its documented "no run attributed"
    fallback), so ``snapshot.steps[-1]`` can genuinely belong to a child.

    Quiet catalog tools (``find_tools``/``load_tools``) DO appear here.
    ``_QUIET_STEP_TOOLS`` keeps them out of the permanent, append-only TOOL
    markers, where a discovery round would be lasting clutter; this line is
    ephemeral and exists precisely so no working moment looks frozen, and
    suppressing them would restore a silent gap for the whole round.

    ``STEP_MODEL``'s summary is never shown. It carries the raw model turn
    text -- mid-turn that is the tool-call fence itself -- so the state, not
    the summary, is what the user sees.

    task-31386: during a fleet turn the primary is between tools while its
    children work, which used to read as ``Thinking…``; with ``children``
    (the running sub-agents' own live snapshots) that state renders their
    count and longest-running tool instead. A primary tool call still wins.

    Args:
        snapshot: The conversation's ``AgentLiveSnapshot`` (duck-typed:
            ``status`` plus a ``steps`` sequence).
        now: ``time.monotonic()`` reading for this poll tick, injected so
            the elapsed segment is testable without sleeping.
        children: Live snapshots of the RUNNING sub-agents, if any.
        pending_approval: Whether an approval-like round is outstanding for
            this session (``ConsoleChatController.has_pending_approval_
            round``) -- never inferred from a tool name.
        turn_started_at: TASK-34100.5 -- when the view first saw this
            turn running; the elapsed base before any call usage exists.
        self_hosted: Whether the session's provider is self-hosted; only
            then does a long first-token wait add the cold-load hint.
        reply_streaming: Review A-F6 -- with nothing published, whether the
            viewed transcript already streams a real answer (no wait copy).
        pending_copy: Qodo #4 -- the waiting label for the KIND of round
            actually outstanding (``console_chat_models.console_pending_
            round_copy_for``): "Waiting for your answer" for an ask_user
            question, "Waiting for your confirmation" for a skill-install/
            skill-script/worktree-merge confirm. Empty (the default, and
            every pre-existing caller) keeps the approval wording, which is
            what this line said for all five kinds before.

    Returns:
        The line to render, or ``""`` when nothing is live.
    """
    if getattr(snapshot, "status", "idle") == "setup":
        # No steps exist yet -- the run has not started -- so the elapsed
        # segment times from the setup mark, or is omitted when there is
        # none (`_format_fleet_elapsed`'s "no usable base" rule).
        started_at = getattr(snapshot, "setup_started_at", None)
        elapsed = (
            _format_fleet_elapsed(max(0.0, now - started_at))
            if started_at is not None
            else ""
        )
        return (
            f"{CONSOLE_TURN_ACTIVITY_SETUP}{CONSOLE_TURN_ACTIVITY_SEPARATOR}{elapsed}"
            if elapsed
            else CONSOLE_TURN_ACTIVITY_SETUP
        )
    if getattr(snapshot, "status", "idle") != "running":
        if turn_started_at is None or getattr(snapshot, "status", "idle") != "idle":
            return ""
        # TASK-34100.5: nothing published for this conversation yet (its
        # first send) -- still time the wait from when the view saw it run.
        snapshot = SimpleNamespace(status="running", steps=(), turn_usage=None)
    step = next(
        (
            candidate
            for candidate in reversed(tuple(getattr(snapshot, "steps", ()) or ()))
            if getattr(candidate, "agent_kind", "") == AGENT_KIND_PRIMARY
        ),
        None,
    )
    if pending_approval:
        started_at = getattr(step, "started_at", None) if step is not None else None
        elapsed = (
            _format_fleet_elapsed(max(0.0, now - started_at))
            if started_at is not None
            else ""
        )
        label = pending_copy or CONSOLE_TURN_ACTIVITY_WAITING_APPROVAL
        return (
            f"{label}{CONSOLE_TURN_ACTIVITY_SEPARATOR}{elapsed}" if elapsed else label
        )
    usage = getattr(snapshot, "turn_usage", None)
    writing = _tool_call_writing_segments(usage)
    if writing and (step is None or step.kind != STEP_TOOL_CALL):
        # TASK-47845: the model is streaming a tool call's arguments.
        started_at = getattr(usage, "started_at", None)
        elapsed = (
            _format_fleet_elapsed(max(0.0, now - started_at))
            if started_at is not None
            else ""
        )
        return CONSOLE_TURN_ACTIVITY_SEPARATOR.join(
            segment for segment in (writing[0], elapsed, writing[1]) if segment
        )
    if step is None or step.kind != STEP_TOOL_CALL:
        fleet = _fleet_turn_activity(children, now=now)
        if fleet:
            return fleet
    if usage is None and turn_started_at is not None:
        usage = SimpleNamespace(
            started_at=turn_started_at, output_tokens=0, source="local"
        )
    usage_label = _live_usage_label(usage)
    if step is None:
        label = CONSOLE_GENERATING_PLACEHOLDER
        started_at = getattr(usage, "started_at", None)
        waited = max(0.0, now - started_at) if started_at is not None else None
        elapsed = _format_fleet_elapsed(waited) if waited is not None else ""
        output = getattr(usage, "output_tokens", 0)
        if (
            waited is not None
            and waited >= _FIRST_TOKEN_HINT_AFTER_SECONDS
            and (type(output) is not int or output < _FIRST_TOKEN_MIN_OUTPUT)
            and not reply_streaming
        ):
            # TASK-34100.5 AC#5: the answer has not started (a cold local
            # model still processing the prompt streams at most a stray
            # delta) -- say so; a self-hosted model gets the cold-load hint.
            # The line rides the reply's one-line header (64 cells at
            # 120x40), so it stays short; the composer's Stop ends the wait.
            return CONSOLE_TURN_ACTIVITY_SEPARATOR.join(
                segment
                for segment in (
                    CONSOLE_TURN_ACTIVITY_FIRST_TOKEN,
                    elapsed,
                    _FIRST_TOKEN_HINT if self_hosted else "",
                )
                if segment
            )
        segments = (label, elapsed, usage_label)
        return CONSOLE_TURN_ACTIVITY_SEPARATOR.join(
            segment for segment in segments if segment
        )
    if step.kind == STEP_TOOL_CALL:
        # `AgentLiveStep.text` for a tool-call step IS the tool name:
        # `agent_runtime` adds every STEP_TOOL_CALL with `tool_name=` and
        # neither `summary` nor `result`, and `_summarize`'s precedence
        # (summary or result or tool_name or kind) therefore lands on it.
        label = f"{CONSOLE_TURN_ACTIVITY_TOOL_GLYPH} {step.text}"
    else:
        label = CONSOLE_TURN_ACTIVITY_THINKING
    started_at = getattr(step, "started_at", None)
    elapsed = (
        _format_fleet_elapsed(max(0.0, now - started_at))
        if started_at is not None
        else ""
    )
    segments = (label, elapsed, usage_label if step.kind != STEP_TOOL_CALL else "")
    return CONSOLE_TURN_ACTIVITY_SEPARATOR.join(
        segment for segment in segments if segment
    )


def project_held_tool_slots(screen: Any, count: int) -> None:
    """Show how many tool slots unproven cleanups hold (TASK-41307)."""
    from textual.css.query import QueryError
    from ...Widgets.Console.console_status_chips import ConsoleStatusChips

    try:
        screen.query_one("#console-status-chips", ConsoleStatusChips).sync_held_slots(
            count
        )
    except QueryError:
        pass


def project_console_run_feedback(screen: Any, copy: str) -> None:
    """Paint resident run feedback without configuration or authority reads."""
    from textual.css.query import QueryError
    from ...Widgets.Console.console_status_chips import ConsoleStatusChips

    try:
        screen.query_one("#console-status-chips", ConsoleStatusChips).sync_run_chip(
            bool(copy), copy
        )
    except QueryError:
        pass


def console_send_activity_copy(
    run_state: Any,
    *,
    snapshot: Any = None,
    reply_started: bool = False,
    reply_phase: str = "",
) -> str:
    """Project current send feedback without implying remote receipt."""
    status = getattr(run_state.status, "value", run_state.status)
    if status == "validating":
        # TASK-33620.15.41: the automatic Library search -- and, on an
        # embedding profile, the Library's first-use runtime build ahead of
        # it (seconds to tens of seconds) -- is the one preparation wait the
        # user is told about by name (TASK-33621.20). Every other
        # preparation step reads "Sending…".
        if getattr(run_state, "visible_copy", "") == CONSOLE_LIBRARY_SEARCHING_COPY:
            return CONSOLE_LIBRARY_SEARCHING_COPY
        return "Sending…"
    if status in {"retrying", "checking_citations"}:
        return run_state.visible_copy or status
    if status != "streaming":
        return ""
    if getattr(snapshot, "status", None) == "setup":
        return CONSOLE_TURN_ACTIVITY_SETUP
    step = next(
        (
            item
            for item in reversed(tuple(getattr(snapshot, "steps", ()) or ()))
            if getattr(item, "agent_kind", "") == AGENT_KIND_PRIMARY
        ),
        None,
    )
    if (
        getattr(snapshot, "status", None) == "running"
        and getattr(step, "kind", None) == STEP_TOOL_CALL
    ):
        return f"{CONSOLE_TURN_ACTIVITY_TOOL_GLYPH} {step.text}"
    writing = _tool_call_writing_segments(getattr(snapshot, "turn_usage", None))
    if writing:
        return CONSOLE_TURN_ACTIVITY_SEPARATOR.join(writing)
    if reply_phase == "thinking":
        return "Thinking…"  # TASK-47855: not "Streaming reply…" yet
    return "Streaming reply…" if reply_started else "Waiting for reply…"


def _resume_persisted_parents(
    store_accessor: Any,
    messages: Sequence[ConsoleChatMessage],
    anchored_blocks: Sequence[tuple[str | None, Any]],
) -> dict[str, str | None]:
    """Persisted id -> parent id over the resumed conversation's whole tree.

    ``inject_resume_agent_markers`` reads it only for an off-path anchor, to
    find where that run's branch left the active path (TASK-34100.3.1 review
    r2 F2), so the tree is read only when some anchor is off the path, and
    then without copying its nodes (code review item 4). Any failure returns
    ``{}``: placement then treats the branch point as unknown and hides the
    NULL run next to it, as before.
    """
    on_path = {message.persisted_message_id for message in messages}
    if not any(anchor and anchor not in on_path for anchor, _block in anchored_blocks):
        return {}
    try:
        store = store_accessor()
        native_id = next(
            message.id for message in messages if message.role is not ConsoleMessageRole.TOOL
        )
        return store.persisted_parents_for_session(store.session_id_for_message(native_id))
    except Exception as error:  # noqa: BLE001 -- resume must not die on this
        logger.debug("Resume marker placement has no conversation tree: {}", type(error).__name__)
        return {}


def _viewed_provider_is_self_hosted(controller: Any, session_id: Any) -> bool:
    """Whether the viewed session's provider is self-hosted (review A-F6)."""
    store = getattr(controller, "store", None)
    read = getattr(store, "session_settings", None)
    if not callable(read) or not session_id:
        return False
    try:
        provider = getattr(read(session_id), "provider", None)
    except Exception:  # noqa: BLE001 -- the hint is optional copy
        return False
    from tldw_chatbook.Chat.provider_readiness import is_self_hosted_provider

    return is_self_hosted_provider(provider)


def _viewed_reply_is_streaming(controller: Any, session_id: Any) -> bool:
    """Whether the viewed transcript already streams a real answer (A-F6).

    Read only when the bridge published nothing for the turn, so the view
    has no output count: the newest assistant row must be streaming and
    hold the published path's floor (``_FIRST_TOKEN_MIN_OUTPUT`` tokens,
    ~4 characters each, whitespace ignored -- a stray delta is not one).
    Thinking counts as the answer under way (review round 2, R2-F2): it
    streams into the row's thinking envelope while the row stays
    ``pending`` with no content, and the published path counts it too.
    """
    store = getattr(controller, "store", None)
    read = getattr(store, "read_only_messages_for_session", None)
    if not callable(read) or not session_id:
        return False
    try:
        messages = read(session_id)
    except Exception:  # noqa: BLE001 -- the wait copy is optional
        return False
    for message in reversed(messages):
        if getattr(message, "role", None) is ConsoleMessageRole.ASSISTANT:
            status = getattr(message, "status", "")
            text = "".join(str(getattr(message, "content", "") or "").split())
            blocks = getattr(getattr(message, "thinking", None), "blocks", ()) or ()
            thought = "".join(
                "".join(str(getattr(block, "text", "") or "").split())
                for block in blocks
            )
            floor = _FIRST_TOKEN_MIN_OUTPUT * 4
            return (status == "streaming" and len(text) >= floor) or (
                status in ("pending", "streaming") and len(thought) >= floor
            )
    return False


def _memoized_reply_is_streaming(owner: Any, controller: Any, session_id: Any) -> bool:
    """``_viewed_reply_is_streaming``, read again only when the transcript moved.

    The 0.2s tick asks on every pass and the read copies the whole session,
    so the answer is kept per (store, session, display revision): most
    transcript-visible store changes advance that revision (TASK-41313). A
    ~3 s time bucket re-reads it anyway, like the transcript gate's forced
    pass, for the changes that do not (a resumed attempt, an empty chunk).
    """
    try:
        store = controller.store
        revision = store.display_projection_revision(session_id)
        key = (id(store), session_id, revision, int(time.monotonic() // 3))
    except Exception:  # noqa: BLE001 - store double or unknown session: no memo
        return _viewed_reply_is_streaming(controller, session_id)
    memo = getattr(owner, "_console_reply_streaming_memo", None)
    if memo is None or memo[0] != key:
        memo = (key, _viewed_reply_is_streaming(controller, session_id))
        vars(owner)["_console_reply_streaming_memo"] = memo
    return memo[1]


#: TASK-34100.5 AC#5: the first-token wait copy and when it replaces
#: "Generating…" (a warm model answers well inside this).
_FIRST_TOKEN_HINT_AFTER_SECONDS = 15.0
#: Live run (llama.cpp, CPU, 4.4k-token prompt, 2026-10-03): stray deltas
#: during prompt processing read "~1-2 local output tok" for 3+ minutes.
_FIRST_TOKEN_MIN_OUTPUT = 8
CONSOLE_TURN_ACTIVITY_FIRST_TOKEN = "Waiting for a reply"
#: Live at 120x40 the header fits ~58 cells of activity (review round 1).
_FIRST_TOKEN_HINT = "model may be loading"


def _tool_call_writing_segments(usage: Any) -> tuple[str, str] | None:
    """``("Writing <tool>…", "<size>")`` while a tool call streams (TASK-47845).

    The name is model output not yet checked against the catalog: it renders
    literally, collapsed to one short line.
    """
    size = getattr(usage, "tool_call_bytes", None)
    name = getattr(usage, "tool_name", "")
    if type(size) is not int or not isinstance(name, str):
        return None
    from ...Utils.Utils import format_size_bytes

    name = " ".join(name.split())[:48] or "a tool call"
    return f"Writing {name}…", format_size_bytes(size)


def _live_usage_label(usage: Any) -> str:
    """Format one published current-call scalar with explicit provenance."""
    if usage is None:
        return ""
    output_tokens = getattr(usage, "output_tokens", None)
    source = getattr(usage, "source", None)
    if type(output_tokens) is not int or output_tokens <= 0:
        return ""
    if source == "provider":
        return f"{output_tokens} provider output tok"
    if source == "local":
        return f"~{output_tokens} local output tok"
    return ""


def _fleet_row_from_handle(
    handle: "FleetHandle",
    *,
    now: float,
    live_snapshot: AgentLiveSnapshot | None = None,
) -> InspectorSectionRow:
    """Build one fleet row from a LIVE ``FleetCoordinator`` handle.

    ``row_id`` is the handle's own ``handle_id`` -- stable across the
    handle's whole life (reserved once, never reassigned), unlike its
    ``run_id`` (empty until ``attach_run`` fires a moment later). Using a
    value that can CHANGE mid-flight as the row's structural identity would
    make ``ConsoleInspectorSection``'s structural key see a different row
    the instant the run attaches, forcing an avoidable recompose right when
    the row becomes genuinely interesting.

    ``clickable`` requires a non-empty ``run_id`` -- there is nothing to
    drill into yet for a handle whose run hasn't attached.

    ``cancellable`` (PR2b Task 5) is true only while ``status`` is still
    live (not in ``TERMINAL_RUN_STATUSES``) -- a finished/errored/cancelled
    child has nothing left to cooperatively stop, and offering the gesture
    for a stale row would just make ``AgentService.cancel_subagent`` no-op
    silently on press.

    While the child is active, ``live_snapshot.turn_usage`` may append the
    current model call's output-token scalar. That live value clears at the
    call boundary and is separate from final budget accounting.
    ``handle.total_tokens`` remains 0 (and omitted) until ``FleetCoordinator.
    finish()`` records the child's final ``RunOutcome.total_tokens`` spend.
    """
    status = handle.status or "running"
    glyph = _AGENT_STATUS_GLYPHS.get(status, "●")
    name = handle.agent or "sub-agent"
    primary = f"{glyph} {name}"
    if handle.started_at:
        end = handle.finished_at if handle.finished_at is not None else now
        elapsed = _format_fleet_elapsed(max(0.0, end - handle.started_at))
        if elapsed:
            primary = f"{primary} · {elapsed}"
    target = (
        f"{handle.resolved_provider} · {handle.resolved_model}"
        if handle.resolved_provider and handle.resolved_model
        else "Target unavailable"
    )
    detail = (handle.error or handle.result or handle.task or "").strip()
    secondary = f"{target} · {detail}" if detail else target
    usage_segment = ""
    if status not in TERMINAL_RUN_STATUSES:
        usage_segment = _live_usage_label(getattr(live_snapshot, "turn_usage", None))
        if usage_segment:
            secondary = f"{secondary} · {usage_segment}" if secondary else usage_segment
    if handle.total_tokens:
        token_segment = _budget_token_label(handle.total_tokens)
        secondary = f"{secondary} · {token_segment}" if secondary else token_segment
    # PR3b Task 3 (spec §6 latency honesty): a posted steering entry is
    # QUEUED until the child's next drain boundary consumes it, and the
    # row says so. `queued_steering` is computed onto every coordinator
    # copy from the mailbox itself (never stored on the live handle), so
    # this figure can never disagree with what the drain would deliver;
    # it defaults 0 for the historical/fallback row sources, which never
    # reach this builder anyway. Terminal rows drop the segment (Qodo
    # audit minor batch): a finished/errored/cancelled child never drains
    # its mailbox again, so "steering queued (N)" on such a row is a
    # delivery promise the app can no longer keep -- the mailbox copy
    # still reports the count, which is exactly why the gate lives here.
    queued_steering = int(getattr(handle, "queued_steering", 0) or 0)
    if queued_steering and status not in TERMINAL_RUN_STATUSES:
        steering_segment = f"steering queued ({queued_steering})"
        secondary = (
            f"{secondary} · {steering_segment}" if secondary else steering_segment
        )
    unread = int(getattr(handle, "undelivered_steering", 0) or 0)
    if unread and status in TERMINAL_RUN_STATUSES:
        recovery = (
            "ask supervisor to resume"
            if getattr(handle, "can_resume", False)
            else "cannot resume"
        )
        segment = f"steering unread ({unread}); {recovery}"
        secondary = f"{secondary} · {segment}" if secondary else segment
    return InspectorSectionRow(
        row_id=handle.handle_id,
        primary_text=primary,
        leading_marker=glyph,  # TASK-34675: the agent's name stays literal
        secondary_text=secondary,
        wrap_secondary=True,
        status=status,
        clickable=bool(handle.run_id),
        cancellable=status not in TERMINAL_RUN_STATUSES,
    )


def _budget_token_label(budget_tokens: int | None) -> str:
    """Keep unknown run-budget usage distinct from zero."""
    if budget_tokens is None:
        return "Budget unavailable"
    return f"{format_token_count(budget_tokens)} budget tok"


def _fleet_row_from_summary(
    summary: "SubAgentSummary", index: int
) -> InspectorSectionRow:
    """Build one fleet row from a HISTORICAL/resumed ``SubAgentSummary``.

    Saved timestamp spans are approximate: later bookkeeping may update
    ``updated_at``. Only terminal rows with valid endpoints show a ~ span.

    ``row_id`` prefers ``run_id`` (populated for every REAL resumed row by
    ``ConsoleAgentBridge._derive_historical_snapshot``), falling back to
    ``handle_id`` and then a synthetic, index-based id only for a bare test
    double that constructs a ``SubAgentSummary`` with neither -- keeps the
    row's structural identity non-empty and unique even then.
    """
    status = summary.status or "running"
    glyph = _AGENT_STATUS_GLYPHS.get(status, "●")
    row_id = summary.run_id or summary.handle_id or f"idx-{index}"
    elapsed = ""
    if status in TERMINAL_RUN_STATUSES and summary.created_at and summary.updated_at:
        try:
            start = datetime.fromisoformat(summary.created_at)
            end = datetime.fromisoformat(summary.updated_at)
            start = start if start.tzinfo else start.replace(tzinfo=UTC)
            end = end if end.tzinfo else end.replace(tzinfo=UTC)
            elapsed = _format_fleet_elapsed((end - start).total_seconds())
        except (TypeError, ValueError, OverflowError):
            pass
    primary = (
        f"{glyph} ~{elapsed} · {summary.text}" if elapsed else f"{glyph} {summary.text}"
    )
    budget = _budget_token_label(summary.budget_tokens)
    target = (
        f"{summary.resolved_provider} · {summary.resolved_model}"
        if summary.resolved_provider and summary.resolved_model
        else "Target unavailable"
    )
    detail = f"{summary.detail} · {budget}" if summary.detail else budget
    secondary = f"{target} · {detail}"
    return InspectorSectionRow(
        row_id=row_id,
        primary_text=primary.strip(),
        leading_marker=glyph,  # TASK-34675: the saved text stays literal
        secondary_text=secondary,
        wrap_secondary=True,
        status=status,
        clickable=bool(summary.run_id),
    )


def _fleet_row_from_record(record: dict) -> InspectorSectionRow:
    """Build one fleet row from a raw ``AgentRunsDB`` run dict.

    Last-resort fallback for a bridge stub that implements only
    ``subagent_runs`` (no ``historical_snapshot``) -- see
    ``_console_agent_fleet_rows``'s docstring for the full precedence.
    ``row_id`` is the record's own permanent id, so this is always
    clickable when it has one.
    """
    from ...Chat.console_agent_bridge import ConsoleAgentBridge

    return _fleet_row_from_summary(
        ConsoleAgentBridge.historical_subagent_summary(record), 0
    )


class ConsoleAgentController:
    """Owns the Console agent runtime's screen-side state and behaviour.

    See this module's docstring for the map of what moved, what stayed, and
    why.
    """

    def __init__(
        self,
        screen: "ChatScreen",
        *,
        app_instance: Any,
        chat_store_accessor: Callable[[], Any],
        provider_gateway_accessor: Callable[[], Any],
        native_tool_calls_enabled_accessor: Callable[[], Any],
        current_rail_conversation_id: Callable[[], str | None],
        current_rail_state_accessor: Callable[[], "ConsoleRailState"],
        chat_controller_accessor: Callable[[], Any],
        sync_native_console_chat_ui_accessor: Callable[[], Any],
        reveal_agent_detail: Callable[[], None],
        current_agent_section_open_accessor: Callable[[], bool] | None = None,
    ) -> None:
        """Wire the agent controller. Built in `Console_Modules/wiring.py`.

        The binding rule is stated canonically in
        `ConsoleDictationController.__init__`'s docstring. As it applies
        here:

        1. **Framework services** (`run_worker`, `push_screen`) are live-read
           from the screen via `@property` below, never snapshotted.
        2. **`app_instance`** is the one justified snapshot: it never
           changes identity over this controller's life, and
           `_ensure_console_agent_bridge` only ever `getattr`s off it.
        3. Every **app-level dependency** is a named keyword-only callable,
           wired at the call site as a late-binding lambda -- never a bound
           method, which would freeze the current target and stop observing
           a later `monkeypatch.setattr`. The pre-existing suite patches
           `_current_console_rail_conversation_id` on `screen._character`
           and `_current_console_rail_state` on the screen (both in
           `Tests/UI/test_console_agent_rail.py`), so this is load-bearing,
           not ceremony.

        Args:
            screen: The Console screen this controller belongs to. Held for
                the framework-service properties only; no DOM is reached
                through it.
            app_instance: The `TldwCli` app. Snapshot (see above).
            chat_store_accessor: `ChatScreen._ensure_console_chat_store`,
                called to hand the bridge its store.
            provider_gateway_accessor:
                `ChatScreen._ensure_console_provider_gateway`, same.
            native_tool_calls_enabled_accessor: Returns the screen's
                `_console_native_tool_calls_enabled` **method object** --
                the bridge takes it as a callable and calls it later, so
                this accessor must not call it here.
            current_rail_conversation_id: Returns the conversation id the
                rail is currently showing, or `None`.
            current_rail_state_accessor: `ChatScreen._current_console_rail_
                state`, for the Agent section's own open/collapsed state.
            chat_controller_accessor: Reads the screen's
                `_console_chat_controller` attribute (`getattr`-safe: the
                fleet line is reachable on a screen that has never built
                one).
            reveal_agent_detail: Reveal the Context rail and Agent section
                after choosing a historical run in the Inspector.
            sync_native_console_chat_ui_accessor: Returns the screen's
                `_sync_native_console_chat_ui` **method object**, handed
                straight to `run_worker` by the drill-in toggle.
            current_agent_section_open_accessor: `ChatScreen._current_
                console_agent_section_open`: the Agent section's open state
                without the whole rail state (TASK-36571.1). Without it the
                section reads ``current_rail_state_accessor().agent_open``.
        """
        self._reveal_agent_detail = reveal_agent_detail
        self._screen = screen
        self.app_instance = app_instance
        self._chat_store_accessor = chat_store_accessor
        self._provider_gateway_accessor = provider_gateway_accessor
        self._native_tool_calls_enabled_accessor = native_tool_calls_enabled_accessor
        self._current_rail_conversation_id = current_rail_conversation_id
        self._current_rail_state_accessor = current_rail_state_accessor
        self._current_agent_section_open_accessor = current_agent_section_open_accessor
        self._chat_controller_accessor = chat_controller_accessor
        self._sync_native_console_chat_ui_accessor = (
            sync_native_console_chat_ui_accessor
        )

        # -- Moved state (was `ChatScreen.__init__`) ------------------------
        #: The lazily-built `ConsoleAgentBridge` is a PROPERTY over the
        #: app-owned `ConsoleRuntime` (task-15860 lifetime landing) -- it has
        #: no `__init__` slot, because a fresh screen's `None` would shadow
        #: the surviving runtime's live bridge. Still read-write through the
        #: screen's proxy of the same name
        #: (`Tests/UI/test_console_agent_rail.py` replaces it on the screen
        #: 10 times); the write now lands on the runtime.
        #: The sub-agent run currently drilled into, and the conversation
        #: that drill-in is scoped to. Both proxied read-write on the screen.
        self._console_agent_drilldown_run_id: str | None = None
        self._console_agent_drilldown_conversation_id: str | None = None
        #: TASK-41959: the fleet section and rail body, when the section
        #: opened behind a closed rail and so lost its own reveal.
        self._fleet_reveal_owed: tuple[ConsoleInspectorSection, Any] | None = None
        #: The reveal that ran, while a landing may still redo it.
        self._fleet_replay: _FleetReveal | None = None
        self._fleet_resize_replay: _FleetResizeReplay | None = None
        #: Bumped by every stand-down; a reveal in flight checks it.
        self._fleet_reveal_token = 0
        #: `_console_agent_full_log_available`'s probe cache -- the resolved
        #: target run id and the answer for it. No reader outside this
        #: cluster, so no screen proxy.
        self._console_agent_full_log_cache_run_id: str | None = None
        self._console_agent_full_log_cache_available: bool = False
        self._console_agent_full_log_cache_bridge: Any = None
        self._console_agent_full_log_cache_selection: tuple | None = None
        self._console_agent_full_log_probe_generation = 0
        self._console_agent_full_log_probe_pending: int | None = None
        self._console_agent_full_log_probe_worker: Any = None
        #: TASK-34100.5 AC#5: when this view first saw the viewed session's
        #: run active -- the elapsed base while the bridge has published no
        #: usage yet (a just-created conversation's first send).
        self._console_turn_seen_active: tuple[Any, float] | None = None
        self._console_agent_full_log_retry_at = 0.0
        #: The batched `[N Sub-Agents]` badge-count cache and its two
        #: invalidation keys. Also cluster-private.
        self._console_subagent_counts_cache: Dict[str, int] = {}
        self._console_subagent_counts_cache_row_ids: frozenset = frozenset()
        self._console_subagent_counts_cache_at: float = 0.0
        #: Whether that cache was filled while a run was active (TASK-33620.15).
        self._console_subagent_counts_cache_during_run = False
        self._console_subagent_counts_read: dict[frozenset[str], dict[str, Any]] = {}
        self._console_subagent_counts_read_owner: tuple[Any, Any] | None = None
        #: TASK-36571.1 review: the last count read's (bridge, rows, row ids),
        #: which ``_renew_due_subagent_counts`` re-reads once it ages.
        self._console_subagent_counts_last: tuple[Any, tuple, frozenset] | None = None
        self._console_historical_read: dict[str, Any] | None = None
        #: ``(owner, snapshot)`` a superseded same-owner re-read carried, for
        #: the next re-key to keep showing (TASK-39044).
        self._console_historical_kept: tuple[tuple, Any] | None = None
        self._historical_reads_held = False  # TASK-33620.15.1 input reads.
        #: TASK-33620.15.1.1: the drilled sub-agent run reads one poll tick
        #: made, as ``(bridge, run_id, record)``; None outside a tick.
        self._tick_drill_reads: list[tuple[Any, str, Any]] | None = None
        #: TASK-915: sticky suppression of the fleet force-open for the rest
        #: of THIS busy window. Written by the screen's own `_toggle_console_
        #: rail_section`, so it is proxied read-write there.
        self._agent_section_user_dismissed_while_busy = False

    # -- Framework services (live-read via `@property`) --------------------

    @property
    def run_worker(self) -> Any:
        """`Screen.run_worker`, bound. See `__init__`'s docstring for why
        this is a property rather than a value snapshotted once."""
        return self._screen.run_worker

    @property
    def push_screen(self) -> Any:
        """`Screen.app.push_screen`, bound. See `__init__`'s docstring."""
        return self._screen.app.push_screen

    # -- Named constructor dependencies -------------------------------------
    #
    # Each property below is a thin wrapper around a stored callable, kept
    # under the SAME name the original `ChatScreen` method/attribute used --
    # which is what lets the method bodies further down be byte-for-byte
    # copies of the pre-extraction source.

    @property
    def _ensure_console_chat_store(self) -> Any:
        """`ChatScreen._ensure_console_chat_store`, reached by name."""
        return self._chat_store_accessor

    @property
    def _ensure_console_provider_gateway(self) -> Any:
        """`ChatScreen._ensure_console_provider_gateway`, reached by name."""
        return self._provider_gateway_accessor

    @property
    def _console_native_tool_calls_enabled(self) -> Any:
        """The screen's `_console_native_tool_calls_enabled` method object.

        Handed to `ConsoleAgentBridge` as a callable it stores and calls
        later, so this returns the method rather than its result -- the
        same "bare-attribute READ, not a call" shape
        `ConsolePromptsController` documents for
        `open_console_provider_recovery_accessor`.
        """
        return self._native_tool_calls_enabled_accessor()

    @property
    def _current_console_rail_conversation_id(self) -> Any:
        """The character controller's rail-conversation accessor, by name."""
        return self._current_rail_conversation_id

    @property
    def _current_console_rail_state(self) -> Any:
        """`ChatScreen._current_console_rail_state`, by name."""
        return self._current_rail_state_accessor

    @property
    def _console_chat_controller(self) -> Any:
        """The screen's current `ConsoleChatController`, or `None`."""
        return self._chat_controller_accessor()

    @property
    def _sync_native_console_chat_ui(self) -> Any:
        """The screen's `_sync_native_console_chat_ui` method object.

        Handed straight to `run_worker` (not called here) by the drill-in
        toggle, exactly as the pre-move body did.
        """
        return self._sync_native_console_chat_ui_accessor()

    # -- Moved methods -------------------------------------------------------

    def _console_runtime(self) -> Any:
        """Return the app-owned `ConsoleRuntime` (task-15860).

        Resolved through the SCREEN's own memoised accessor whenever it has
        one, so this controller and its screen can never end up holding two
        different runtimes.
        """
        screen = self._screen
        resolver = getattr(screen, "_console_runtime", None)
        if callable(resolver):
            return resolver()
        from tldw_chatbook.Chat.console_runtime import ensure_console_runtime

        return ensure_console_runtime(self.app_instance, view=screen)

    def _agent_runs_reads_closed(self) -> bool:
        """Whether this view's Console is closing (TASK-42426).

        Quit approval's `begin_dispose` sets the runtime's `_disposed` first
        (`_dispose_owned` sets it otherwise, before its first await), and
        `_shutdown_console_runtime` marks the view tearing down before it
        drains the view's workers, on every exit route. The runtime then
        retires the AgentRuns file while the view stays live, so a fresh
        finite read started by a render would race that retirement. Reads
        already in flight are not affected. This reads the screen's
        already-resolved runtime; every caller resolves it to obtain the
        bridge. ADR-225 needs no amendment: this is a per-view admission
        fence on the runtime's existing latch.
        """
        screen = self._screen
        if getattr(screen, "_console_chat_tearing_down", False) is True:
            return True
        resolver = getattr(screen, "_console_runtime", None)
        runtime = resolver() if callable(resolver) else None
        return getattr(runtime, "_disposed", False) is True

    @property
    def _console_agent_bridge(self) -> Any:
        """The runtime's Console agent bridge, or `None`."""
        return self._console_runtime().agent_bridge

    @_console_agent_bridge.setter
    def _console_agent_bridge(self, value: Any) -> None:
        self._console_runtime().set_agent_bridge(value)

    def _ensure_console_agent_bridge(self) -> Any:
        """Return the native Console agent bridge, creating it lazily.

        Returns ``None`` (no agent runtime) when there is no durable
        ChaChaNotes DB to key the sibling ``AgentRunsDB`` file off of (e.g. an
        in-memory test harness) -- callers use the provider-direct Console
        stream in that case regardless of the config gate.

        task-15860 Task 1 (pure ownership move): the bridge, its
        ``AgentRunsDB`` and the ``register_fleet_attention`` fan-out
        registration that must sit next to construction are now built by
        the app-owned ``ConsoleRuntime`` (``Chat/console_runtime.py``).
        This method keeps its name -- three test files replace it on the
        screen instance, see this module's docstring -- and its caching.
        The store and gateway go over as CALLABLES so the runtime can keep
        the original ordering: the durable-DB probe still runs before
        either of them is touched.
        """
        if self._console_agent_bridge is not None:
            return self._console_agent_bridge
        self._console_runtime().ensure_agent_bridge(
            store_factory=self._ensure_console_chat_store,
            provider_gateway_factory=self._ensure_console_provider_gateway,
            skills_service=getattr(self.app_instance, "skills_scope_service", None),
            native_tools_enabled_factory=(
                lambda: self._console_native_tool_calls_enabled
            ),
        )
        return self._console_agent_bridge

    def console_run_feedback_copy(self, run_state: Any) -> str:
        """Read only resident viewed-session messages and current bridge activity."""
        if getattr(run_state.status, "value", run_state.status) != "streaming":
            return console_send_activity_copy(run_state)
        controller = self._console_chat_controller
        store = getattr(controller, "store", None)
        session_id = getattr(store, "active_session_id", None)
        runtime = getattr(self._screen, "_console_runtime_ref", None)
        bridge = getattr(runtime, "agent_bridge", None)
        read = getattr(bridge, "live_snapshot", None)
        snapshot = (
            read(self._current_console_rail_conversation_id() or "")
            if callable(read)
            else None
        )
        read_phase = getattr(store, "live_reply_phase", None)
        phase = read_phase(session_id) if callable(read_phase) and session_id else ""
        return console_send_activity_copy(
            run_state, snapshot=snapshot, reply_started=bool(phase), reply_phase=phase
        )

    def console_turn_activity(self) -> str:
        """The viewed session's live turn-activity line, or ``""``.

        Read once per 0.2s Console poll tick and handed to
        ``ConsoleTranscript.apply_turn_activity``. **No new timer**: during
        an agent turn the viewed run's status is in
        ``CONSOLE_ACTIVE_RUN_STATUSES``, which is exactly the condition
        ``_start_console_transcript_sync_timer`` keeps its 0.2s tick alive
        for, so the line already repaints for free while a turn is in
        flight -- and never repaints when nothing is (task-15664 AC#2).

        That same status check is the FIRST gate here, deliberately. The
        bridge's published snapshot is per-conversation and only a terminal
        publish clears it, so a run that died without one would otherwise
        leave ``status="running"`` behind and let this line tick forever on
        an idle transcript. ``run_state`` is the read-only facade for the
        VIEWED session only, so it is also what keeps another session's
        in-flight turn from writing onto this one's row.

        Every bridge attribute is reached through ``getattr`` for the same
        reason the rail's own reads are: several suites drive this cluster
        with a bare bridge double that implements only part of the surface.

        Returns:
            The rendered line, or ``""`` when no live turn owns this view.
        """
        # Imported in-body for the cycle this module's docstring documents:
        # `chat_screen` imports `Console_Modules.wiring`, which imports this
        # module, and the constant is defined further down that file.
        from ..Screens.chat_screen import CONSOLE_ACTIVE_RUN_STATUSES

        controller = self._console_chat_controller
        run_state = getattr(controller, "run_state", None) if controller else None
        # getattr/vars: partial gate doubles call this unbound (see below).
        if run_state is None or run_state.status not in CONSOLE_ACTIVE_RUN_STATUSES:
            vars(self)["_console_turn_seen_active"] = None
            return ""
        viewed = getattr(getattr(controller, "store", None), "active_session_id", None)
        seen = getattr(self, "_console_turn_seen_active", None)
        if seen is None or seen[0] != viewed:
            seen = vars(self)["_console_turn_seen_active"] = (viewed, time.monotonic())
        bridge = self._console_agent_bridge
        if bridge is None:
            return ""
        conversation_id = self._current_console_rail_conversation_id() or ""
        read_snapshot = getattr(bridge, "live_snapshot", None)
        if read_snapshot is None:
            return ""
        snapshot = read_snapshot(conversation_id)
        # task-31386: a running child's steps live in its OWN run feed
        # (`live_run_snapshot`, the one live source of a working child's
        # steps); `getattr` because bare bridge doubles lack it.
        read_run = getattr(bridge, "live_run_snapshot", None)
        children = [
            (
                read_run(conversation_id, summary.run_id)
                if read_run is not None and getattr(summary, "run_id", "")
                else None
            )
            for summary in (getattr(snapshot, "subagents", ()) or ())
            if getattr(summary, "status", "") == "running"
        ]
        # task-32345: the pending flag comes ONLY from the controller's own
        # round registry, never inferred from a tool name -- `getattr`
        # because `_GateController` (and other partial doubles) expose a
        # bare `SimpleNamespace(run_state=...)`, not the real controller.
        has_pending = getattr(controller, "has_pending_approval_round", None)
        pending_approval = False
        pending_copy = ""
        if has_pending is not None:
            store = getattr(controller, "store", None)
            session_id = getattr(store, "active_session_id", None) if store else None
            pending_approval = bool(has_pending(session_id or ""))
            if pending_approval:
                # Qodo #4: which kind is waiting decides the wording -- a
                # question card asked for an answer, not an approval. Same
                # late-bound, double-tolerant lookup as the flag above.
                pending_copy = console_pending_round_copy_for(
                    controller, session_id or ""
                )
        now = time.monotonic()
        return console_turn_activity_text(
            snapshot,
            now=now,
            children=children,
            pending_approval=pending_approval,
            pending_copy=pending_copy,
            turn_started_at=seen[1],
            self_hosted=_viewed_provider_is_self_hosted(controller, viewed),
            reply_streaming=(
                getattr(snapshot, "status", "idle") == "idle"
                and now - seen[1] >= _FIRST_TOKEN_HINT_AFTER_SECONDS
                and _memoized_reply_is_streaming(self, controller, viewed)
            ),
        )

    def sync_unproven_cleanup(self, transcript: Any, messages: Any = ()) -> int:
        """Push Release rows for unproven tool cleanups (TASK-40716, TASK-41307).

        Returns:
            The tool slots unproven cleanups still hold, for the status line.
        """
        controller = self._console_chat_controller
        capacity = getattr(
            getattr(controller, "_hooks_v2_runtime", None), "_execution_capacity", None
        )
        rows, held = {}, 0
        if getattr(controller, "run_terminal_rows", None) or (
            capacity is not None and capacity.retained()
        ):
            from tldw_chatbook.Chat.console_unproven_cleanup import (
                unproven_cleanup_rows,
                unreleased_slot_count,
            )

            rows = unproven_cleanup_rows(controller, messages)
            held = unreleased_slot_count(controller)
        transcript.set_unproven_cleanup_rows(rows)
        return held

    def open_held_tool_slots(self) -> None:
        """List every held tool slot with Release (TASK-41307)."""
        from functools import partial

        from tldw_chatbook.Chat.console_unproven_cleanup import (
            held_tool_slots,
            release_held_tool_slot,
        )
        from tldw_chatbook.Widgets.Console.console_held_tool_slots import (
            ConsoleHeldToolSlotsModal,
        )

        controller = self._console_chat_controller
        if controller is None:
            return
        self.push_screen(
            ConsoleHeldToolSlotsModal(
                held_tool_slots(controller), partial(release_held_tool_slot, controller)
            ),
            callback=lambda _result: self.resync_held_tool_slots(),
        )

    def resync_held_tool_slots(self) -> None:
        """Repaint the held-slots segment and Release rows after a release.

        Forced: abandoning a record changes nothing the TASK-34958 transcript
        gate reads, so an ordinary pass would skip it while the Console idles.
        """
        self.run_worker(
            self._screen._sync_native_console_transcript(force=True),
            exclusive=True,
            group="console-held-slots",
        )

    def release_unproven_tool_slot(self, message_id: str) -> bool:
        """Return only the tool slot; the tool's workspace stays held."""
        from tldw_chatbook.Chat.console_unproven_cleanup import (
            release_unproven_tool_slot,
        )

        controller = self._console_chat_controller
        return controller is not None and release_unproven_tool_slot(
            controller, message_id
        )

    def console_turn_activity_abandon_action(self) -> str:
        """task-31386: the "abandon call" action for the live line, or ``""``.

        Same guards as ``console_turn_activity``: no active run, no bridge
        or no snapshot reader means no affordance.

        Returns:
            ``CONSOLE_TURN_ACTIVITY_ABANDON_ACTION`` while the primary's
            tool call has run long enough, else ``""``.
        """
        from ..Screens.chat_screen import CONSOLE_ACTIVE_RUN_STATUSES

        controller = self._console_chat_controller
        run_state = getattr(controller, "run_state", None) if controller else None
        if run_state is None or run_state.status not in CONSOLE_ACTIVE_RUN_STATUSES:
            return ""
        bridge = self._console_agent_bridge
        read_snapshot = getattr(bridge, "live_snapshot", None) if bridge else None
        if read_snapshot is None:
            return ""
        conversation_id = self._current_console_rail_conversation_id() or ""
        action = console_turn_activity_abandon_action(
            read_snapshot(conversation_id), now=time.monotonic()
        )
        if not action:
            return ""
        # Only a call the service registered through its timeout wrapper
        # can be abandoned; a definitive-after-start tool (or a call with
        # no timeout) runs outside it and must not advertise the action.
        from tldw_chatbook.Agents.agent_service import inflight_tool_call

        find_run = getattr(bridge, "live_primary_run_id", None)
        run_id = find_run(conversation_id) if find_run is not None else None
        return action if run_id and inflight_tool_call(run_id) is not None else ""

    def _console_agent_section_lines(self) -> tuple[str, str, str]:
        """Return the Agent rail's (status, steps, sub-agents) line text.

        Reads the live in-memory run snapshot (or, when drilled into one
        sub-agent, that run's durable record) via the Console agent bridge --
        the same bridge whose ``AgentRunsDB`` backs resume re-derivation, so
        this always reflects the latest known state without any extra event
        plumbing: every 0.2s poll tick reads this (with the fleet rows) as a
        projection input and re-renders the rail on the tick it changes
        (``config_sync._projection_inputs``, TASK-33620.15.1).

        Finding B: none of this text is escaped -- every string returned
        here is rendered into a ``markup=False`` Static (see the compose
        block below), so escaping would be a second guard stacked on top
        of ``markup=False`` and would render literal backslashes (e.g.
        ``fetch [docs]`` -> ``fetch \\[docs]``). Contrast with the
        conversation-browser badge label (``format_console_conversation_
        row_label``), which renders through ``Text.from_markup`` and must
        stay escaped.

        Finding C: a drill-in is scoped to the conversation active when
        the user drilled in. Every call here re-checks that scope --
        catching any switch path that doesn't itself clear the drill-down
        -- and falls back to the overview on a mismatch rather than show
        a foreign conversation's sub-agent detail.

        Gate Finding 2 (agent-runtime live gate): the top-level overview
        line used to read only ``bridge.live_snapshot`` -- an in-memory,
        per-process cache that starts empty every new bridge instance, so
        it showed "Agent: idle" for a resumed conversation right after an
        app restart even though the drill-in and the conversation-row
        badge both correctly re-derived from ``AgentRunsDB``. An idle live
        snapshot now falls back to ``bridge.historical_snapshot`` (cached
        by the bridge itself, so this does not add a DB hit per 0.2s poll
        tick) -- a live/in-process run always reports non-"idle" and keeps
        precedence over the fallback.
        """
        bridge = self._ensure_console_agent_bridge()
        conversation_id = self._current_console_rail_conversation_id() or ""
        if bridge is None:
            return ("Agent: unavailable", "", "")
        if conversation_id != self._console_agent_drilldown_conversation_id:
            # The active conversation/session changed since the drill-in
            # (tab switch, Ctrl+K switcher, saved-conversation resume,
            # workspace switch, ...) -- this self-heals even for a switch
            # path that doesn't explicitly clear the drill-down itself.
            self._console_agent_drilldown_run_id = None
            self._console_agent_drilldown_conversation_id = conversation_id
        drill = self._console_agent_drilldown_run_id
        if drill:
            record = self._drilled_run_record(bridge, drill)
            if record is not None and record.get("conversation_id") == conversation_id:
                # Finding A (review round 2): this used to slice the raw
                # `summary`/`result` field to a hardcoded 80 characters,
                # bypassing `_summarize_persisted_step` entirely -- so a
                # drilled-in sub-agent's step text neither respected the
                # user-configurable display cap (TASK-870) nor got the
                # word-boundary truncation affordance every other render
                # path shares. Route through the same helper the top-level
                # overview's persisted/resumed steps already use (see
                # `ConsoleAgentBridge._derive_historical_snapshot`).
                from tldw_chatbook.Chat.console_agent_bridge import ConsoleAgentBridge

                steps = "\n".join(
                    f"{s.get('kind')}: "
                    f"{ConsoleAgentBridge._summarize_persisted_step(s)}"
                    for s in record.get("steps", [])
                )
                if not steps:
                    # PR3a-1 Task 6b (audit F1): a run's steps reach
                    # `AgentRunsDB` in ONE write, when the run ends
                    # (`AgentService._persist`), so this record is
                    # step-less for the whole time a child is actually
                    # working -- and a fleet child now keeps working after
                    # the turn that spawned it returned, so that is no
                    # longer a sub-second window. The bridge's own per-run
                    # live slot is the only source for it; read it here
                    # rather than render an empty drill-in for a child
                    # visibly listed as running. Only when the record has
                    # nothing: the DB row is COMPLETE once written, while
                    # the live slot keeps only the last few steps.
                    # `getattr` tolerates the bare bridge doubles several
                    # tests in this module use.
                    live_run_snapshot = getattr(bridge, "live_run_snapshot", None)
                    live_run = (
                        live_run_snapshot(conversation_id, drill)
                        if live_run_snapshot is not None
                        else None
                    )
                    if live_run is not None:
                        steps = "\n".join(f"{s.kind}: {s.text}" for s in live_run.steps)
                # PR3b Task 4: a resumed sub-agent (send_to_agent to a
                # finished child starts a NEW run seeded with its retained
                # transcript) carries its lineage in the header. The run
                # row's `resumed_from_run_id` flows here for free (the
                # bridge reads SELECT * row dicts); `.get(...) or ""`
                # keeps pre-v11 rows (key absent or NULL) byte-identical.
                resumed_from = str(record.get("resumed_from_run_id") or "")
                header = f"Sub-agent · {record.get('status')}"
                if resumed_from:
                    header += f" · resumed from {resumed_from}"
                accounting = (
                    f"This run: {_budget_token_label(record.get('budget_tokens'))}"
                )
                chain = record.get("continuation_budget")
                if chain is not None:
                    chain_label = _budget_token_label(chain["budget_tokens"])
                    if chain["complete"]:
                        accounting += (
                            f"\nChain: {chain_label} across {chain['run_count']} runs"
                        )
                    else:
                        accounting += (
                            f"\nChain: {chain_label} recorded (partial; "
                            f"{chain['recorded_run_count']}/{chain['run_count']} runs)"
                        )
                steps = f"{accounting}\n{steps}" if steps else accounting
                return (
                    f"{header} (Back)",
                    steps,
                    str(record.get("task") or ""),
                )
            # The drilled-into run vanished, or (defensive re-check) its
            # recorded conversation_id no longer matches the one now
            # active -- fall back to the live snapshot instead of showing
            # a stale/foreign drill-in view.
            self._console_agent_drilldown_run_id = None
        snapshot = bridge.live_snapshot(conversation_id)
        if snapshot.status == "idle":
            # Finding 2 (Plan-B agent-runtime gate): this bridge instance
            # has never run this conversation in-process -- most likely a
            # resumed conversation right after an app restart, since
            # ``live_snapshot`` is an in-memory-only, per-process cache
            # that starts empty every new instance. Fall back to
            # AgentRunsDB so the summary reflects history immediately
            # instead of showing "Agent: idle" until the next live run.
            # A live run already in progress/finished in this process
            # always reports a non-"idle" status above and keeps
            # precedence -- this fallback is only ever consulted when
            # there is nothing live to show. ``getattr`` tolerates a bare
            # test double that only implements ``live_snapshot``.
            historical = getattr(bridge, "historical_snapshot", None)
            if historical is not None:
                snapshot = self._presentation_historical_snapshot(bridge, conversation_id)
        status = f"Agent: {snapshot.status}"
        if snapshot.status == "running":
            status = f"Agent: running · step {snapshot.step}"
        # Finding A (review round 2): `s.text` is already truncated to the
        # user-configurable cap by whichever bridge helper built this
        # snapshot (`_summarize` for a live step, `_summarize_persisted_
        # step` for a resumed/historical one) -- re-slicing to a hardcoded
        # 80 here silently overrode any configured value above 80 with no
        # visible effect, defeating the whole point of that setting.
        steps = "\n".join(f"· {s.text}" for s in snapshot.steps)
        # PR2b Task 4: the hard `[:60]` slice this used to apply is retired
        # -- the joined string this builds is no longer painted into any
        # DOM Static (the mounted rail now renders per-row widgets via
        # `_console_agent_fleet_section_state`, which owns its own CSS
        # ellipsis truncation instead of a fixed character cap). This
        # method's return shape stays a 3-tuple for its existing direct
        # callers/tests (`Tests/UI/test_console_agent_rail.py`/
        # `test_console_agent_controller.py`), just un-truncated.
        subagents = "\n".join(
            f"{_AGENT_STATUS_GLYPHS.get(s.status, '●')} {s.text}"
            for s in snapshot.subagents
        )
        return (status, steps, subagents)

    def _console_agent_fleet_summary_line(self) -> str:
        """Return the Agent rail's fleet summary line (parallel-agents spec §6).

        Sourced from ``ConsoleChatController.fleet_summary_counts`` (other
        running / other pending-approval sessions, relative to the active
        one). Copy is VERBATIM per spec §6 -- no singular/plural grammar
        handling, so ``"1 other agents running, ..."`` is intentional, not a
        bug. Returns ``""`` when both counts are zero; the caller hides the
        fleet Static in that case (absent, not present-but-blank) so it
        never crowds the rail with an empty line.
        """
        controller = getattr(self, "_console_chat_controller", None)
        if controller is None:
            return ""
        running, pending = controller.fleet_summary_counts()
        if running + pending <= 0:
            return ""
        return f"{running} other agents running, {pending} waiting for approval."

    def _attached_run_log_bridge(self) -> Any:
        """Read only this screen's attached runtime; never initialize or reattach.

        None once the Console is closing, so quit's drain is not followed by a
        fresh run-log read (`_agent_runs_reads_closed`'s fence, TASK-49264).
        """
        runtime = getattr(self._screen, "_console_runtime_ref", None)
        if (
            runtime is None
            or getattr(self._screen, "_console_chat_tearing_down", False) is True
            or getattr(runtime, "_disposed", False) is True
        ):
            return None
        return runtime.agent_bridge

    def _capture_run_log_selection(self, bridge: Any) -> tuple:
        """Snapshot UI selection and process-local turn identity without I/O."""
        conversation_id = self._current_console_rail_conversation_id() or ""
        token_reader = getattr(bridge, "run_log_target_token", None)
        token = token_reader(conversation_id) if token_reader else (None, None)
        return (conversation_id, self._console_agent_drilldown_run_id, token)

    def _console_agent_full_log_available(self, *, allow_probe: bool = True) -> bool:
        """Return the cache; resolve metadata and scan logs only in a worker."""
        if not allow_probe:
            return self._console_agent_full_log_cache_available
        worker = self._console_agent_full_log_probe_worker
        if (
            self._console_agent_full_log_probe_pending
            == self._console_agent_full_log_probe_generation
            and worker is not None
            and (worker.is_cancelled or worker.is_finished)
        ):
            # A queued worker may be cancelled before its function can settle itself.
            self._console_agent_full_log_probe_pending = None
            self._console_agent_full_log_probe_worker = None
            self._console_agent_full_log_retry_at = 0.0
        bridge = self._attached_run_log_bridge()
        if bridge is None:
            return False
        selection = self._capture_run_log_selection(bridge)
        if (
            selection == self._console_agent_full_log_cache_selection
            and bridge is self._console_agent_full_log_cache_bridge
            and (
                self._console_agent_full_log_cache_available
                or self._console_agent_full_log_probe_pending
                == self._console_agent_full_log_probe_generation
                or _run_log_clock() < self._console_agent_full_log_retry_at
            )
        ):
            return self._console_agent_full_log_cache_available
        self._console_agent_full_log_cache_selection = selection
        self._console_agent_full_log_cache_run_id = None
        self._console_agent_full_log_cache_bridge = bridge
        self._console_agent_full_log_cache_available = False
        self._console_agent_full_log_probe_generation += 1
        if selection[0] and bridge is not None:
            self._console_agent_full_log_probe_pending = (
                self._console_agent_full_log_probe_generation
            )
            from .view_workers import run_log_read_to_end

            self._console_agent_full_log_probe_worker = self.run_worker(
                partial(
                    run_log_read_to_end,
                    self._probe_console_agent_run_log,
                    bridge,
                    selection,
                    self._console_agent_full_log_probe_generation,
                ),
                exclusive=True,
                group="run-log-availability",
            )
        return False

    def _run_log_target_matches(self, bridge: Any, selection: tuple) -> bool:
        return (
            self._screen.is_mounted
            and self._attached_run_log_bridge() is bridge
            and self._capture_run_log_selection(bridge) == selection
        )

    def _probe_console_agent_run_log(
        self, bridge: Any, selection: tuple, generation: int
    ) -> None:
        worker = get_current_worker()
        run_id = None
        try:
            from .run_log_probe_scope import finite_stock_probe

            def read():
                nonlocal run_id
                if worker.is_cancelled:  # Cancelled while still queued.
                    return False
                run_id = bridge.resolve_run_log_target(selection[0], selection[1])
                return bool(
                    run_id
                    and not worker.is_cancelled
                    and bridge.run_log_available(
                        run_id, cancelled=lambda: worker.is_cancelled
                    )
                )

            available = finite_stock_probe(bridge, read)
        except Exception as error:  # noqa: BLE001 - optional log reads fail closed.
            logger.error("Run-log availability failed ({})", type(error).__name__)
            available = False
        if worker.is_cancelled:
            available = None
        try:
            self._screen.app.call_from_thread(
                self._publish_console_agent_log_availability,
                bridge,
                selection,
                run_id,
                generation,
                available,
            )
        except RuntimeError:
            return

    def _publish_console_agent_log_availability(
        self,
        bridge: Any,
        selection: tuple,
        run_id: str | None,
        generation: int,
        available: bool | None,
    ) -> None:
        if generation != self._console_agent_full_log_probe_generation:
            return
        # Always settle this generation, even after selection changed while collapsed.
        self._console_agent_full_log_probe_pending = None
        self._console_agent_full_log_probe_worker = None
        self._console_agent_full_log_retry_at = 0.0
        if available is None or not self._run_log_target_matches(bridge, selection):
            return
        self._console_agent_full_log_retry_at = _run_log_clock() + 1.0
        self._console_agent_full_log_cache_run_id = run_id
        self._console_agent_full_log_cache_available = available
        self._screen._sync_console_agent_section()

    def _open_console_agent_run_log_viewer(self) -> None:
        """Resolve the captured selection and load its first page off-thread."""
        bridge = self._attached_run_log_bridge()
        if bridge is None:
            return
        selection = self._capture_run_log_selection(bridge)
        if not selection[0]:
            return
        from .view_workers import run_log_read_to_end

        self.run_worker(
            partial(
                run_log_read_to_end, self._load_console_agent_run_log, bridge, selection
            ),
            group="run-log-viewer",
            name="_load_console_agent_run_log",
        )

    def _load_console_agent_run_log(self, bridge: Any, selection: tuple) -> None:
        """Read target metadata and the first bounded page in the same worker."""
        worker = get_current_worker()
        if worker.is_cancelled:  # Cancelled while still queued.
            return
        try:
            run_id = bridge.resolve_run_log_target(selection[0], selection[1])
            if not run_id or worker.is_cancelled:
                return
            page = bridge.load_run_log_page(run_id)
        except Exception as error:  # noqa: BLE001 - optional log reads fail closed.
            logger.error("Run-log initial page unavailable ({})", type(error).__name__)
            return
        if (
            worker.is_cancelled
            or page is None
            or (not page.slices and page.next_cursor is None)
        ):
            return
        try:
            self._screen.app.call_from_thread(
                self._show_console_agent_run_log_modal, bridge, selection, run_id, page
            )
        except RuntimeError:
            return

    def _show_console_agent_run_log_modal(
        self,
        bridge: Any,
        selection: tuple,
        run_id: str,
        page: Any,
    ) -> None:
        """Publish and guard the modal using only the captured UI selection."""
        from ...Widgets.Console.console_run_log_modal import ConsoleRunLogModal

        if not self._run_log_target_matches(bridge, selection):
            return
        self.push_screen(
            ConsoleRunLogModal(
                run_id=run_id,
                first_page=page,
                page_loader=lambda cursor: bridge.load_run_log_page(
                    run_id, cursor=cursor
                ),
                target_is_current=lambda: self._run_log_target_matches(
                    bridge, selection
                ),
            )
        )

    def _progress_owner_id(self) -> str | None:
        """Resolve the opaque progress owner independently of persistence."""
        controller = self._console_chat_controller
        if controller is None:
            return None
        session_id = controller.store.active_session_id
        return controller.store.progress_owner_id(session_id) if session_id else None

    def progress_state(self) -> tuple[int, dict[str, int]]:
        """Body-free active and navigation counts from one runtime snapshot."""
        bridge = self._ensure_console_agent_bridge()
        read_counts = getattr(bridge, "progress_counts", None)
        counts = read_counts() if callable(read_counts) else {}
        controller = self._console_chat_controller
        session_id = (
            controller.store.active_session_id if controller is not None else None
        )
        return counts.get(session_id, 0), counts

    def open_fleet_progress(self) -> None:
        """Bind this inspection to the exact inbox, never a replacement owner."""
        from ...Agents.fleet_messages import MessageError, ProgressMessage
        from ...Widgets.Console.console_agent_progress_modal import (
            ConsoleAgentProgressModal,
        )

        bridge = self._ensure_console_agent_bridge()
        controller = self._console_chat_controller
        if controller is None:
            return
        native = controller.store
        native_session_id = native.active_session_id
        conversation_id = (
            native.progress_owner_id(native_session_id) if native_session_id else None
        )
        store = None
        inbox = None

        def prepare() -> None:
            nonlocal inbox, store
            store = getattr(bridge, "message_store", None)
            native.prepare_progress_inbox(native_session_id, message_store=store)
            with native.progress_owner_scope(
                native_session_id, message_store=store
            ) as owner:
                if owner != conversation_id:
                    raise MessageError("unavailable")
                inbox = store.get_inbox(owner) if store and owner else None

        def require_current_owner() -> None:
            if (
                inbox is None
                or not self._screen.is_mounted
                or self._console_chat_controller is None
                or self._console_chat_controller.store is not native
                or native.active_session_id != native_session_id
                or self._progress_owner_id() != conversation_id
                or store.get_inbox(conversation_id) is not inbox
            ):
                raise MessageError("unavailable")

        def load() -> tuple[ProgressMessage, ...]:
            require_current_owner()
            return inbox.snapshot()

        def discard(ids: Sequence[str]) -> int:
            require_current_owner()
            return inbox.discard(ids)

        if conversation_id:
            self.push_screen(
                ConsoleAgentProgressModal(
                    conversation_id=conversation_id,
                    load=load,
                    discard=discard,
                    prepare=prepare,
                )
            )

    def open_fleet_history(self) -> None:
        """Open conversation-scoped history and recheck scope on selection."""
        from ...Widgets.Console.console_agent_history_modal import (
            ConsoleAgentHistoryModal,
        )

        bridge = self._ensure_console_agent_bridge()
        conversation_id = self._current_console_rail_conversation_id()
        if bridge is None or not conversation_id:
            return

        def selected(run_id: str | None) -> None:
            if (
                self._screen.is_mounted
                and run_id
                and self._current_console_rail_conversation_id() == conversation_id
            ):
                record = bridge.subagent_run(run_id)
                if (
                    record
                    and record.get("agent_kind") == "subagent"
                    and record.get("conversation_id") == conversation_id
                ):
                    self._reveal_agent_detail()
                    self._drill_into_console_agent_subagent(run_id)

        self.push_screen(
            ConsoleAgentHistoryModal(
                load_page=partial(bridge.subagent_history_page, conversation_id)
            ),
            selected,
        )

    def _console_agent_section_payload(
        self,
    ) -> tuple[
        str,
        str,
        ConsoleInspectorSectionState,
        str,
        bool,
        bool,
        bool,
        ConsoleAgentSteeringState,
        bool,
    ]:
        """Derive everything the mounted Agent rail should be showing.

        TASK-251: equality-guarded against the last successfully-applied
        payload -- the 0.2s tick called this unconditionally, forcing three
        ``Static.update()`` calls plus a style write per tick even when
        nothing agent-related had changed.

        Fix round 2 (parallel-agents spec §6 live-smoke finding): also
        tracks and applies the Agent section's own open/collapsed state
        (header chevron + body ``display``). Compose-time already applies
        ``_apply_fleet_agent_section_auto_open`` once at mount, but that is
        a one-shot snapshot -- a background session's run starting or
        ending *after* mount (the overwhelmingly common case) must reopen
        or release the section on this same periodic sync, or the fleet
        line would only ever be reachable for whichever fleet state
        happened to exist at the moment the screen was first composed.

        TASK-870: also tracks the "View full log" affordance's visibility
        (``_console_agent_full_log_available``) -- present only while a run
        log actually exists for whatever run the section is currently
        showing (AC#6/#7).

        Wave-4 task 3: this is the non-DOM half of the screen's
        ``_sync_console_agent_section``, which kept the equality guard
        itself (``_console_agent_section_last``, compared against what this
        returns) and the nine ``query_one`` writes -- controllers own no
        DOM. Every paragraph above still describes what is derived here;
        only the "applies"/"tracks" half of each is now the screen's. The
        ordering constraint the third paragraph records -- probe the
        full-log affordance only once ``section_open`` is known -- lives
        here too, which is why the derivation moved as one piece rather
        than as seven accessors the screen would have had to sequence.

        PR2b Task 4: the third element used to be the joined, ``[:60]``-
        sliced sub-agents STRING that painted straight into a single
        Static. It is now a ``ConsoleInspectorSectionState`` (rows +
        header summary) for the ``ConsoleInspectorSection`` component that
        replaced that Static -- derived independently, by
        ``_console_agent_fleet_section_state``, from the SAME live/
        historical bridge sources, not from ``_console_agent_section_
        lines``'s own (still-3-tuple, still separately tested) text. Both
        this method's callers already compared the whole payload with
        ``==``; ``ConsoleInspectorSectionState`` is a frozen dataclass of
        immutable fields, so the equality guard keeps working unchanged.

        Returns:
            ``(status_line, steps_text, fleet_section_state, fleet_line,
            back_visible, section_open, full_log_visible, steering_state,
            cancel_all_visible)`` -- the exact tuple the screen compares
            against its last applied payload. ``steering_state`` (PR3b
            Task 3) is the drill-in steering bar's
            ``ConsoleAgentSteeringState`` -- a frozen dataclass, so the
            payload's ``==`` equality guard keeps working unchanged, the
            same argument PR2b Task 4 recorded for
            ``ConsoleInspectorSectionState``. ``cancel_all_visible``
            (PR3b Task 5) is the "Cancel all agents" affordance's
            visibility -- extending THIS payload rather than adding a
            second equality guard, per Task 3's landing note.
        """
        status_line, steps_text, _subagents_text = self._console_agent_section_lines()
        fleet_section_state = self._console_agent_fleet_section_state()
        fleet_line = self._console_agent_fleet_summary_line()
        back_visible = bool(self._console_agent_drilldown_run_id)
        try:
            # TASK-36571.1: the open state alone. The whole rail state built
            # the Inspector state (and, first in each projection, the whole
            # workspace context) for this one flag.
            read_open = self._current_agent_section_open_accessor
            section_open = (
                read_open()
                if read_open is not None
                else self._current_console_rail_state().agent_open
            )
        except (AttributeError, NoActiveAppError):
            # A bare/unmounted screen (several tests construct
            # `ChatScreen(app)` directly with no active Textual app
            # context -- e.g. `test_console_provider_selection_carries_
            # active_session_system_prompt`) has no real rail width to
            # derive responsive state from: `_console_rail_available_
            # columns` reads `self.size`, which raises here rather than
            # returning `None` (`Screen.size` needs `self.app`). Same
            # guard idiom `_provider_readiness_app_config` already uses
            # for this exact failure mode. Fall back to the persisted
            # default (collapsed) -- the Statics-only updates below are
            # still worth applying even when the section's own open state
            # cannot be derived.
            section_open = False
        # Finding D: never probe disk/DB for the full-log affordance while
        # the section is collapsed -- `section_open` must be known first.
        full_log_visible = self._console_agent_full_log_available(
            allow_probe=section_open
        )
        return (
            status_line,
            steps_text,
            fleet_section_state,
            fleet_line,
            back_visible,
            section_open,
            full_log_visible,
            # Derived AFTER `_console_agent_section_lines` above, which
            # self-heals a stale drill-in scope first (Finding C) -- though
            # the derivation re-checks the scope itself defensively.
            self._console_agent_steering_state(),
            self._console_agent_cancel_all_visible(),
        )

    # -- PR2b Task 4: the fleet mini-section (states 1/2, spec §7) ---------

    def _console_agent_fleet_rows(self) -> tuple[InspectorSectionRow, ...]:
        """Build one row per sub-agent for the ``ConsoleInspectorSection``.

        Three sources, tried in order, matching the same live-over-
        historical precedence ``_console_agent_section_lines`` already
        uses:

        1. ``bridge.fleet_snapshot(conversation_id)`` (PR2b Task 1): the
           REAL, live ``FleetCoordinator`` handles for a run in flight in
           THIS process -- real per-child status, plus ``started_at``/
           ``finished_at`` (monotonic floats), which is the only source
           that can render an "elapsed" segment.
        2. The exact standard bridge's process-owned setup or bound running
           primary snapshot, including a meaningful empty child list.
        3. ``bridge.historical_snapshot(conversation_id).subagents``: the
           durable fallback for a resumed or terminal conversation. Exact file-backed
           bridges share a finite owned projection with the overview; cold
           reads defer instead of admitting database work on the UI thread.
        4. ``bridge.subagent_runs(conversation_id)``: a last-resort raw-
           record fallback for a bridge stub that implements only the
           oldest surface (no ``historical_snapshot``) -- several test
           doubles in ``Tests/UI/test_console_agent_rail.py`` predate
           Task 1-3 and only carry this method.

        ``getattr`` guards every optional method the same way
        ``_capture_run_log_selection`` already does for
        ``latest_primary_run_id`` -- a bare test double implementing only
        part of the bridge surface must degrade to "no rows", never raise.

        Returns:
            Rows in source order (fleet-reservation order, or
            ``AgentRunsDB.list_runs``' newest-first order for the two
            fallback tiers) -- empty when there is no bridge, no active
            conversation, or no sub-agent has ever run for it.
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            self.release_historical_presentation()
            return ()
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id:
            state = self._console_historical_read
            if state is not None and (
                state["key"][0] is not bridge
                or state["key"]
                != self._historical_presentation_key(bridge, conversation_id)
            ):
                self.release_historical_presentation()
            return ()
        fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
        handles = fleet_snapshot(conversation_id) if fleet_snapshot is not None else []
        if handles:
            now = time.monotonic()
            live_run_snapshot = getattr(bridge, "live_run_snapshot", None)
            return tuple(
                _fleet_row_from_handle(
                    handle,
                    now=now,
                    live_snapshot=(
                        live_run_snapshot(conversation_id, handle.run_id)
                        if live_run_snapshot is not None and handle.run_id
                        else None
                    ),
                )
                for handle in handles
            )
        from ...Chat.console_agent_bridge import ConsoleAgentBridge
        from ...DB.AgentRuns_DB import AgentRunsDB

        database = getattr(bridge, "_db", None)
        if (
            type(bridge) is ConsoleAgentBridge
            and type(database) is AgentRunsDB
            and not database.is_memory_db
        ):
            live = bridge.live_snapshot(conversation_id)
            established = (
                live.status == "setup"
                and bridge._setup_started_at.get(conversation_id) is not None
            ) or (
                live.status == "running"
                and bool(bridge.live_primary_run_id(conversation_id))
            )
            if established:
                # Empty is meaningful for this actual process-owned turn.
                # Previous durable children must not overlay current setup.
                return tuple(
                    _fleet_row_from_summary(summary, index)
                    for index, summary in enumerate(live.subagents)
                )
        historical_snapshot = getattr(bridge, "historical_snapshot", None)
        if historical_snapshot is not None:
            return tuple(
                _fleet_row_from_summary(summary, index)
                for index, summary in enumerate(
                    self._presentation_historical_snapshot(
                        bridge, conversation_id
                    ).subagents
                )
            )
        subagent_runs = getattr(bridge, "subagent_runs", None)
        if subagent_runs is None:
            return ()
        return tuple(
            _fleet_row_from_record(record) for record in subagent_runs(conversation_id)
        )


    def _console_agent_fleet_token_total(self) -> int:
        """Sum the active conversation's LIVE fleet's run-budget counters.

        PR2b Task 5 (cost rollup): the aggregate the Console cost ticker
        reaches for -- feeds ``build_cost_snapshot``'s ``fleet_tokens``
        keyword (see ``chat_screen.py``'s ``_build_console_cost_state``).
        Sums ``FleetHandle.total_tokens`` directly off
        ``bridge.fleet_snapshot(conversation_id)`` -- the SAME live source
        ``_console_agent_fleet_rows`` reads for its live tier, so the
        aggregate here and each row's own token segment can never disagree.
        A still-running handle's ``total_tokens`` is 0 (see
        ``_fleet_row_from_handle``'s docstring), so it naturally contributes
        nothing until it finishes -- no separate "only count terminal rows"
        filter is needed.

        Returns 0 -- never raises -- when there is no bridge, no active
        conversation, or (the common historical/resumed case) no LIVE
        fleet for it: this deliberately does NOT fall back to the
        historical/DB-derived tiers `_console_agent_fleet_rows` also reads.
        Durable budget counters are for run inspection; feeding them back
        here would duplicate usage already attached through ProviderUsage.
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return 0
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id:
            return 0
        fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
        if fleet_snapshot is None:
            return 0
        return sum(handle.total_tokens for handle in fleet_snapshot(conversation_id))

    def _cancel_console_agent_fleet_row(self, row_id: str) -> bool:
        """Cooperatively cancel a LIVE fleet row's child (PR2b Task 5).

        ``row_id`` is the row's structural identity as built by
        ``_fleet_row_from_handle`` -- the ``FleetCoordinator`` handle id --
        so this reaches ``ConsoleAgentBridge.cancel_subagent`` with NO
        resolution step, unlike drill-in's ``_console_agent_drilldown_
        target_run_id`` (which must also accept a historical row's run id).
        A historical/fallback row is never cancellable (``_fleet_row_from_
        summary``/``_fleet_row_from_record`` leave ``cancellable`` at its
        ``False`` default), so in practice ``row_id`` reaching this method
        is always a live handle id.

        Routes through ``ConsoleAgentBridge.cancel_subagent`` ->
        ``AgentService.cancel_subagent`` -> the SAME ``_cancel_fleet_
        handles`` cooperative-cancel + approval-revoke path
        ``_settle_fleet`` already uses at end of turn (PR 2a's guarantee
        that cancelling a child revokes its pending approval cards) -- no
        second cancellation mechanism.

        Returns:
            Whether the handle was live and the cancel request was
            actually issued -- ``False`` for no bridge, no active
            conversation, or an unknown/already-terminal handle.
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return False
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id or not row_id:
            return False
        cancel_subagent = getattr(bridge, "cancel_subagent", None)
        if cancel_subagent is None:
            return False
        return bool(cancel_subagent(conversation_id, row_id))

    def _console_agent_cancel_all_visible(self) -> bool:
        """Whether the "Cancel all agents" affordance should be offered.

        PR3b Task 5: visible exactly while the conversation has at least
        one LIVE child -- read from ``bridge.fleet_snapshot``, the SAME
        live source the fleet rows and the steering-bar visibility read,
        so the three surfaces can never disagree about whether live work
        exists. A fleet of finished children (rows still on screen) hides
        it: offering a kill switch for work that already ended would be
        a lie.

        Returns:
            ``True`` only with a bridge, an active conversation, and a
            live (non-terminal) handle in its fleet snapshot; ``False``
            -- never raises -- otherwise.
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return False
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id:
            return False
        fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
        if fleet_snapshot is None:
            return False
        return any(
            handle.status not in TERMINAL_RUN_STATUSES
            for handle in fleet_snapshot(conversation_id)
        )

    def _cancel_all_console_agents(self) -> int:
        """Cancel every live child of the active conversation (PR3b Task 5).

        The exact shape of ``_cancel_console_agent_fleet_row`` above, for
        the same reasons: ``getattr`` guards degrade a bare test double
        to "nothing cancelled", never a raise, and no enumeration happens
        here -- ``ConsoleAgentBridge.cancel_all_subagents`` owns the
        owner walk and delegates each handle to the existing per-handle
        revocation path (no second mechanism).

        Returns:
            The number of children actually cancelled -- 0 for no
            bridge, no active conversation, or an idle fleet.
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return 0
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id:
            return 0
        cancel_all = getattr(bridge, "cancel_all_subagents", None)
        if cancel_all is None:
            return 0
        return int(cancel_all(conversation_id))

    def _console_agent_steering_state(self) -> ConsoleAgentSteeringState:
        """Derive the drill-in steering bar's state (PR3b Task 3).

        Visible ONLY while drilled into a LIVE child (spec §1's owner
        pin: the panel watches/steers, never launches) -- never a
        finished/historical child, never the overview. The drill-in
        target (``_console_agent_drilldown_run_id``, a RUN id) is matched
        against the live fleet snapshot in both vocabularies, the same
        pair ``_console_agent_drilldown_target_run_id`` accepts; the
        state then carries the matched handle's HANDLE id as the steering
        target -- the mailbox's own key, the panel rows' identity, and
        the vocabulary ``ConsoleAgentBridge.steer_subagent`` resolves
        first.

        ``queued`` is the handle copy's ``queued_steering`` -- computed
        from the coordinator's mailbox at snapshot time (PR3b Task 1), so
        the bar's "steering queued (N)" line can never disagree with what
        the child's next drain would actually deliver.

        Returns:
            The bar's ``ConsoleAgentSteeringState``; the hidden state --
            never raises -- when not drilled in, the drill-in is scoped to
            another conversation, there is no bridge/fleet surface, the
            target cannot be found among live handles, or it has gone
            terminal.
        """
        drill = self._console_agent_drilldown_run_id
        if not drill:
            return STEERING_STATE_HIDDEN
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return STEERING_STATE_HIDDEN
        conversation_id = self._current_console_rail_conversation_id() or ""
        if (
            not conversation_id
            or conversation_id != self._console_agent_drilldown_conversation_id
        ):
            return STEERING_STATE_HIDDEN
        fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
        if fleet_snapshot is None:
            return STEERING_STATE_HIDDEN
        for handle in fleet_snapshot(conversation_id):
            if drill not in (handle.run_id, handle.handle_id):
                continue
            if handle.status in TERMINAL_RUN_STATUSES:
                return STEERING_STATE_HIDDEN
            return ConsoleAgentSteeringState(
                visible=True,
                target_id=handle.handle_id,
                queued=int(getattr(handle, "queued_steering", 0) or 0),
            )
        return STEERING_STATE_HIDDEN

    def _steer_console_agent_drilldown_child(self, target_id: str, text: str) -> bool:
        """Route one validated steering submit to the bridge (PR3b Task 3).

        The exact shape of ``_cancel_console_agent_fleet_row`` above, for
        the same reasons: ``getattr`` guards degrade a bare test double to
        "no", never a raise, and no resolution happens here --
        ``ConsoleAgentBridge.steer_subagent`` owns both id vocabularies
        and the boundary validation (the bar already refused
        empty/oversize drafts with its own copy before posting).

        Args:
            target_id: The steering target the bar's submit message
                carried (the drilled-in child's handle id).
            text: The stripped steering text.

        Returns:
            Whether the entry was actually queued -- ``False`` for no
            bridge, no active conversation, an empty target, or a bridge
            refusal (unknown/terminal target, invalid text).
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return False
        conversation_id = self._current_console_rail_conversation_id() or ""
        if not conversation_id or not target_id:
            return False
        steer_subagent = getattr(bridge, "steer_subagent", None)
        if steer_subagent is None:
            return False
        return bool(steer_subagent(conversation_id, target_id, str(text or "")))

    def _console_agent_fleet_section_state(self) -> ConsoleInspectorSectionState:
        """Build the fleet mini-section's rows + header summary (states 1/2).

        Returns an empty state (no rows, no summary) while drilled into a
        specific sub-agent: the drilled-in status/steps Statics already
        show that one child's own detail (state 3, unchanged -- see
        ``_console_agent_section_lines``), so the aggregate fleet list
        would be redundant right beside it. ``_sync_console_agent_section``
        hides the mounted section entirely when both rows and summary are empty,
        via the same visibility toggle the Back/View-full-log buttons
        already use.

        The header shows ``"N working, M done"``, prefixed with individual
        glyphs only for four or fewer rows (spec §7 state 1). "Working"
        is ``status not in TERMINAL_RUN_STATUSES`` (i.e. still
        ``"running"``; every other status this codebase's fleet vocabulary
        uses -- ``done``/``error``/``stuck``/``cancelled`` -- is terminal
        per ``SubAgentSummary.status``'s own docstring), "done" is
        everything else. With no current rows, a real history provider keeps
        a "Run history" entry available for the selected conversation.
        """
        if self._console_agent_drilldown_run_id:
            return ConsoleInspectorSectionState(rows=(), summary="")
        controller = self._console_chat_controller
        wake = getattr(controller, "fleet_wake", None)
        pause_read = getattr(wake, "pause_reason", None)
        conversation_id = self._current_console_rail_conversation_id()
        pause_reason = (
            pause_read(conversation_id)
            if conversation_id and callable(pause_read)
            else None
        )
        rows = (
            ()
            if pause_reason == "history_unavailable"
            else self._console_agent_fleet_rows()
        )
        if pause_reason:
            return ConsoleInspectorSectionState(
                rows=rows,
                summary="Paused",
                notice=_automatic_work_pause_notice(
                    pause_reason,
                    results_saved=(
                        pause_reason != "history_unavailable"
                        or wake.has_pending(conversation_id)
                    ),
                ),
            )
        if not rows:
            bridge = self._ensure_console_agent_bridge()
            has_history_picker = bool(
                self._current_console_rail_conversation_id()
                and callable(getattr(bridge, "subagent_history_page", None))
            )
            return ConsoleInspectorSectionState(
                rows=(), summary="Run history" if has_history_picker else ""
            )
        working = sum(1 for row in rows if row.status not in TERMINAL_RUN_STATUSES)
        done = len(rows) - working
        glyphs = "".join(_AGENT_STATUS_GLYPHS.get(row.status, "●") for row in rows)
        summary = f"{glyphs} {working} working, {done} done"
        if len(rows) > 4:
            summary = f"{working} working, {done} done"
        return ConsoleInspectorSectionState(rows=rows, summary=summary)

    def _console_agent_drilldown_target_run_id(self, row_id: str) -> str | None:
        """Resolve a clicked fleet row's id to the run id to drill into.

        ``row_id`` may be either a live ``FleetCoordinator`` handle id (the
        identity ``_fleet_row_from_handle`` stamps on a LIVE row -- stable
        across a handle's life even before ``attach_run`` gives it a real
        run id) or an ``AgentRunsDB`` run id directly (every historical/
        fallback row's identity). Both are tried, matching whichever
        source actually built the row -- the caller does not have to know
        which one that was.

        Returns:
            The run id to drill into, or ``None`` when ``row_id`` cannot be
            resolved to a run belonging to the ACTIVE conversation (a stale
            click after the fleet already cleared, a handle whose run
            hasn't attached yet, or a foreign/unknown id).
        """
        if not row_id:
            return None
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return None
        conversation_id = self._current_console_rail_conversation_id() or ""
        fleet_snapshot = getattr(bridge, "fleet_snapshot", None)
        if fleet_snapshot is not None:
            for handle in fleet_snapshot(conversation_id):
                if handle.handle_id == row_id:
                    return handle.run_id or None
        record = bridge.subagent_run(row_id)
        if record is not None and record.get("conversation_id") == conversation_id:
            return row_id
        return None

    def _drill_into_console_agent_subagent(self, row_id: str) -> None:
        """Drill into ONE specific sub-agent row's transcript (TASK-4).

        Replaces the old cycling toggle (``_toggle_console_agent_drilldown_
        from_subagents_click``, which stepped through every sub-agent run
        one click at a time, newest first, then back to the overview): the
        row the user actually clicked now resolves directly to its own run
        via ``_console_agent_drilldown_target_run_id``, whichever source
        built it. The dedicated Back button (unchanged) always returns to
        the overview directly.

        No-ops when the row cannot be resolved to a run belonging to the
        active conversation -- the rail simply stays on whatever it was
        already showing, the same defensive posture the old cycling method
        had for an empty run list.
        """
        target_run_id = self._console_agent_drilldown_target_run_id(row_id)
        if not target_run_id:
            return
        conversation_id = self._current_console_rail_conversation_id() or ""
        self._console_agent_drilldown_run_id = target_run_id
        self._console_agent_drilldown_conversation_id = conversation_id
        self.run_worker(
            self._sync_native_console_chat_ui,
            exclusive=True,
            group="console-sync",
        )

    def open_fleet_section_for_rows(
        self, fleet_section: ConsoleInspectorSection, body: Any
    ) -> None:
        """Open the Inspector's fleet section for a busy window's first rows.

        TASK-41959. Behind a closed rail the section's ``scroll_on_expand``
        reveal scrolls nothing, and the section sits below the Sources tray,
        Library search and Scope row. The section is kept here and revealed
        by ``reveal_fleet_after_rail_auto_open`` when the Inspector next opens
        itself while sub-agents are running.

        Args:
            fleet_section: The mounted ``#console-agent-section-subagents``.
            body: The rail's scrolling body, ``#console-inspector-rail-body``.
        """
        hidden = any(
            node.display is False for node in fleet_section.ancestors_with_self
        )
        self._fleet_reveal_owed = (fleet_section, body) if hidden else None
        fleet_section.set_open(True)

    def cancel_fleet_reveal(self) -> None:
        """Stand the fleet reveal down for good: the user acted in the rail."""
        self._fleet_reveal_token += 1
        self._fleet_reveal_owed = None
        self._fleet_replay = None
        self._fleet_resize_replay = None

    def reveal_fleet_after_rail_auto_open(self, rail_state: ConsoleRailState) -> None:
        """Scroll the fleet section into view when the Inspector opens itself.

        Runs at the screen's rail-becomes-visible seam. Any time the Inspector
        opens itself while sub-agents are running -- the fleet's own opening,
        a launch's, or the one when the user closes the Context rail in a
        window too narrow for both -- the owed reveal runs once, because the
        rail opened without being asked. A rail the user opened
        (``preferred_right_open``) keeps its scroll: the owed reveal is
        dropped, not replayed.

        Args:
            rail_state: The state that just made the rail visible.
        """
        owed, self._fleet_reveal_owed = self._fleet_reveal_owed, None
        if owed is None or rail_state.preferred_right_open:
            return
        section, body = owed
        self._fleet_reveal_token += 1
        self._fleet_resize_replay = None
        self._schedule_fleet_reveal(
            _FleetReveal(
                section=section,
                body=body,
                token=self._fleet_reveal_token,
                gestures=body.user_gestures,
                inner=body.inner_scroll_state(),
                offset=body.scroll_y,
                viewport=body.content_region.size,
                deadline=_fleet_reveal_clock() + FLEET_REVEAL_REPLAY_SECONDS,
                replays_left=FLEET_REVEAL_REPLAY_LIMIT,
            )
        )

    def replay_fleet_reveal(
        self,
        environment_section: ConsoleInspectorSection,
        tasks_section: ConsoleInspectorSection,
    ) -> None:
        """Redo the reveal after one of the opening's Environment landings.

        Opening the rail starts the Environment fetch: its local tier, then
        the PR and its checks, grow the sections above and pushed the fleet's
        rows and "View all runs" back below the fold. A landing within
        ``FLEET_REVEAL_REPLAY_SECONDS`` of the reveal redoes it, and only while
        the rail is open, still the one that opened itself, and the user has
        done nothing in it. Landings that change nothing (the poll, a focus
        regain, a TTL re-land) find the fleet in view and spend nothing; at
        most ``FLEET_REVEAL_REPLAY_LIMIT`` replays scroll.

        Args:
            environment_section: The landed Environment section.
            tasks_section: The landed Tasks section. Both queued any rebuild
                with ``call_next``, so the reveal waits behind them.
        """
        resize = self._fleet_resize_replay
        if resize is not None:
            resize.landing = environment_section, tasks_section
            return
        replay = self._take_fleet_replay()
        if replay is not None:
            environment_section.call_next(
                tasks_section.call_next,
                self._schedule_fleet_reveal,
                replace(replay, spends=True),
            )

    def replay_fleet_reveal_after_resize(self, body: Any) -> None:
        """Recover a clipped reveal when its Inspector viewport shrinks."""
        replay = self._fleet_replay
        if (
            replay is None
            or replay.body is not body
            or not replay.section.is_attached
            or body not in replay.section.ancestors
        ):
            return
        window = body.content_region
        section = replay.section.region
        if (
            not window
            or not section
            or (
                window.width >= replay.viewport.width
                and window.height >= replay.viewport.height
            )
            or window.contains_region(section.crop_size(window.size))
        ):
            return
        replay = self._take_fleet_replay()
        if replay is not None:
            resize = _FleetResizeReplay(replace(replay, spends=True))
            self._fleet_resize_replay = resize
            body.call_next(self._schedule_fleet_reveal, resize.reveal)

    def _take_fleet_replay(self) -> _FleetReveal | None:
        replay, self._fleet_replay = self._fleet_replay, None
        rail_state = self._screen._last_console_rail_state
        if (
            replay is None
            or replay.replays_left < 1
            or _fleet_reveal_clock() > replay.deadline
            or rail_state is None
            or not rail_state.right_open
            or rail_state.preferred_right_open
            or not self._fleet_reveal_current(replay)
        ):
            return None
        return replay

    def _fleet_reveal_current(self, reveal: _FleetReveal) -> bool:
        """Whether ``reveal`` may still scroll.

        It may not once it was cancelled or superseded, the sub-agents
        finished, the user acted in the rail body, or an offset moved: the
        body's own from the one the reveal knows, or a scroll area's inside
        it (the user scrolled). A reveal that may not scroll arms no replay,
        so the stand-down is for good.
        """
        return (
            reveal.token == self._fleet_reveal_token
            and self._screen._console_fleet_rows_present
            and reveal.body.user_gestures == reveal.gestures
            and reveal.body.scroll_y == reveal.offset
            and not reveal.body.inner_scrolled_since(reveal.inner)
        )

    def _schedule_fleet_reveal(self, reveal: _FleetReveal) -> None:
        """Scroll the section into view once the opened rail has laid it out.

        Queued behind any rebuild the section has (the opening's held one,
        TASK-37000), then after the refresh that lays it out. The offset the
        scroll leaves is what a later landing compares against.
        """
        section, body = reveal.section, reveal.body
        armed = False
        # Real time, not `_fleet_reveal_clock`: a hold ends in wall-clock time,
        # and the frozen test clock would never reach the cap.
        hold_cap = time.monotonic() + FLEET_REVEAL_PAINT_HOLD_CAP_SECONDS

        def finish_resize() -> (
            tuple[ConsoleInspectorSection, ConsoleInspectorSection] | None
        ):
            resize = self._fleet_resize_replay
            if resize is not None and resize.reveal is reveal:
                self._fleet_resize_replay = None
                return resize.landing
            return None

        def arm(replays_left: int, viewport: Size, offset: float) -> None:
            # Once per reveal: `scroll_to_widget` hands `on_complete` to every
            # scrolling ancestor, and a late duplicate re-armed a replay a
            # landing had already used. Nor after a cancel: the opening's
            # late `on_complete` must not re-arm a stood-down reveal.
            nonlocal armed
            if armed:
                return
            armed = True
            landing = finish_resize()
            armed_reveal = replace(
                reveal, offset=offset, viewport=viewport, replays_left=replays_left
            )
            if self._fleet_reveal_current(armed_reveal):
                self._fleet_replay = armed_reveal
                if landing is not None:
                    # Keep the original section rebuild barriers and shared budget.
                    self.replay_fleet_reveal(*landing)
                else:
                    # The resize may have landed before Textual completed the scroll.
                    self.replay_fleet_reveal_after_resize(body)

        def run(attempts: int) -> None:
            if not self._fleet_reveal_current(reveal) or (
                reveal.spends and _fleet_reveal_clock() > reveal.deadline
            ):
                finish_resize()
                return
            # Wait for the layout. With no region yet it has not reached the
            # section: the normal case when a landing arrived while the rail
            # was hidden, since the opening rebuilds inside `batch_update`,
            # where `Screen._on_idle` runs after-refresh callbacks without a
            # layout. While the rail still re-fits its caps, a long Sources
            # list is about to shrink and move the section up. Attempts made
            # while paints are held (wide windows spent 15 of 20 that way)
            # do not count, up to `FLEET_REVEAL_PAINT_HOLD_CAP_SECONDS`.
            if attempts > 1:
                if _paints_held(section.app) and time.monotonic() < hold_cap:
                    # While paints are held, even an existing region can
                    # predate the Environment repaint. Pace the wait with a
                    # timer, then queue behind the paint after release.
                    section.set_timer(
                        0.02, lambda: section.call_after_refresh(run, attempts)
                    )
                    return
                if not section.region or body.layout_settling():
                    section.call_after_refresh(run, attempts - 1)
                    return
            if not section.region:
                finish_resize()
                return  # never laid out (the rail closed again): nothing to show
            # A section taller than the body is in view once its top part
            # fills the window: that is all `scroll_visible` would show.
            window = body.content_region
            if window.contains_region(section.region.crop_size(window.size)):
                arm(reveal.replays_left, window.size, body.scroll_y)
                return
            spent = reveal.replays_left - (1 if reveal.spends else 0)
            # Minimal scroll, not `top=True`: the rail's first layouts still
            # move the rows above (a scrollbar narrows it, the tray's cap
            # re-fits), and a header pinned to the top was pushed out.
            # Bind completion to our own immediate offset, before other events.
            offset = body.scroll_y
            section.scroll_visible(
                animate=False,
                immediate=True,
                on_complete=lambda: arm(spent, window.size, offset),
            )
            offset = body.scroll_y

        # ponytail: a fixed 20-refresh bound; a reveal that never lays out
        # just stops.
        section.call_next(section.call_after_refresh, run, 20)

    def _apply_fleet_agent_section_auto_open(
        self, rail_state: ConsoleRailState
    ) -> ConsoleRailState:
        """Force the Agent rail section open while the fleet has anything to report.

        Parallel-agents spec §6, fix round 2 (live-smoke finding): the Agent
        section's persisted preference defaults collapsed (``agent_open=
        False``, see ``ConsoleRailPreferences``) and nothing previously
        reopened it, so its BODY -- the status/step/sub-agent detail for
        the viewed session's own run -- stayed ``display: none`` even
        while another session was running or parked on an approval.
        Scrolling the rail only ever reached the still-collapsed header;
        that detail was unreachable regardless of scroll position.

        TASK-1140 (UAT F1, fix round 1): ``#console-agent-fleet-summary``
        itself no longer lives inside this section's body -- it is now a
        pinned, non-scrolling sibling of the rail's own header (see the
        compose block a few hundred lines up), painted unconditionally
        whenever the fleet has anything to report, independent of this
        section's open/collapsed state. This method's force-open still
        matters for the Agent section's OWN contextual detail (status/
        steps/sub-agents for whichever conversation is viewed), just not
        for fleet-line visibility anymore.

        Mirrors ``_apply_pending_launch_inspector_auto_open``: an ephemeral
        override applied to the RENDERED rail state only, never written back
        to the persisted preference, so a user's own explicit collapse still
        takes effect the moment the fleet goes quiet (``fleet_summary_
        counts()`` returns to ``(0, 0)``). Uses ``_console_agent_fleet_
        summary_line()`` -- the exact same non-empty-string signal the
        pinned fleet Static's own ``display`` toggles on -- so "must render
        the section open" and "has a line to show" can never disagree.

        TASK-915: fix round 3 (live-smoke finding). Round 2's force was a
        one-shot-per-rendered-state override, but the 0.2s sync tick
        recomputes it every time the agent-section payload changes (e.g. a
        second background run starting/finishing) -- so a manual collapse
        while the fleet was busy held only until the NEXT such change, then
        got silently re-forced open. `_toggle_console_rail_section` now sets
        `_agent_section_user_dismissed_while_busy` when the user closes this
        section with a non-empty fleet line; honoured here so the force
        stays suppressed for the rest of THIS busy window. Still never
        touches the persisted preference -- only the transient flag and the
        returned dataclass change.
        """
        agent_open = self._fleet_agent_section_open(rail_state.agent_open)
        if agent_open == rail_state.agent_open:
            return rail_state
        return replace(rail_state, agent_open=agent_open)

    def _fleet_agent_section_open(self, agent_open: bool) -> bool:
        """The Agent section's rendered open state given its stored preference.

        ``_apply_fleet_agent_section_auto_open``'s rule on the flag alone
        (TASK-36571.1), so the Agent section's own sync need not build the
        whole rail state to learn it.

        Args:
            agent_open: The stored preference's ``agent_open``.

        Returns:
            True when the section renders open.
        """
        fleet_line = self._console_agent_fleet_summary_line()
        if not fleet_line:
            # Fleet is quiet: release any sticky dismissal so the NEXT busy
            # window auto-opens again (TASK-915 AC2).
            self._agent_section_user_dismissed_while_busy = False
            return agent_open
        if agent_open:
            return True
        return not self._agent_section_user_dismissed_while_busy

    def _console_subagent_counts_refresh_needed(self, row_ids: frozenset) -> bool:
        """Decide whether the sub-agent badge-count cache needs a DB round trip.

        Finding A: refreshing on every 0.2s poll tick would re-issue the
        batched count query up to 5x/second even when nothing sub-agent
        related changed. This gates the refresh to three cheap-to-check
        conditions instead of refreshing unconditionally:

        1. The visible conversation row set changed (a rebuild) -- new
           rows may need counts we have never cached.
        2. A run is actively streaming/validating/retrying for this
           screen -- a just-spawned sub-agent's count should show up
           promptly rather than wait out the full TTL. The run's first sync
           refreshes, then at most once per
           ``CONSOLE_SUBAGENT_COUNTS_ACTIVE_REFRESH_SECONDS``, and the first
           idle sync after it once more (TASK-33620.15).
        3. The cache has aged past ``CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS``
           -- a fallback bound covering counts that changed from a
           different Console session/tab or a resumed run, where neither
           of the above two signals fires on this screen.

        Args:
            row_ids: The conversation ids of the currently visible browser
                rows (deduplicated, blanks excluded).

        Returns:
            ``True`` when the cache should be rebuilt from the DB.
        """
        # Imported in-body, not at module scope: both constants still
        # live in `chat_screen.py`, which imports this module's package at
        # import time and defines them well after that -- see this module's
        # docstring.
        from ..Screens.chat_screen import (
            CONSOLE_ACTIVE_RUN_STATUSES,
            CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS,
        )

        if row_ids != self._console_subagent_counts_cache_row_ids:
            return True
        age = time.monotonic() - self._console_subagent_counts_cache_at
        if self._console_run_active(CONSOLE_ACTIVE_RUN_STATUSES):
            # TASK-33620.15: the run's first sync refreshes, then at most once
            # a second -- not every sync (the 0.2 s tick plus each event).
            return (
                not self._console_subagent_counts_cache_during_run
                or age >= CONSOLE_SUBAGENT_COUNTS_ACTIVE_REFRESH_SECONDS
            )
        # The first idle sync after a run refreshes once: its last counts can
        # be up to a second old. Then the next active sync is a new run's first.
        return (
            self._console_subagent_counts_cache_during_run
            or age >= CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS
        )

    def _console_run_active(self, active_statuses: Iterable[Any]) -> bool:
        """Whether the viewed session's run is in one of ``active_statuses``."""
        controller = self._console_chat_controller
        return controller is not None and controller.run_state.status in active_statuses

    def _console_subagent_counts_for_rows(
        self,
        bridge: Any | None,
        rows: Iterable[Any],
    ) -> Dict[str, int]:
        """Return ``conversation_id -> sub-agent count`` for browser rows.

        Finding A: previously called ``bridge.subagent_count(cid)`` once
        per row (a fresh sqlite connection per call) on every poll tick --
        up to ~75 queries/tick. Replaced with one batched
        ``bridge.subagent_counts(...)`` call, gated by
        ``_console_subagent_counts_refresh_needed`` so it isn't reissued
        unconditionally every tick either.

        Args:
            bridge: The Console agent bridge, or ``None`` when the agent
                runtime is unavailable (e.g. in-memory test harness).
            rows: The conversation-browser input rows currently visible.

        Returns:
            Mapping of ``conversation_id -> count``; conversations with
            zero sub-agent runs are simply absent (see
            ``AgentRunsDB.count_subagents_by_conversation``).
        """
        if bridge is None:
            return {}
        rows = tuple(rows)
        row_ids = frozenset(
            cid for row in rows if (cid := getattr(row, "conversation_id", None))
        )
        self._console_subagent_counts_last = (bridge, rows, row_ids)
        from ...DB.AgentRuns_DB import AgentRunsDB

        database = getattr(bridge, "_db", None)
        if type(database) is AgentRunsDB and not database.is_memory_db:
            if self._agent_runs_reads_closed():
                state = self._console_subagent_counts_read.get(row_ids)
                return state["values"] if state is not None else {}
            authority = getattr(self.app_instance, "chachanotes_db", None)
            query, query_definition, query_key, stock_query = (
                self._subagent_count_query(bridge, database)
            )
            key = (
                bridge,
                row_ids,
                self._subagent_count_live_token(
                    bridge, row_ids, stock_query=stock_query
                ),
                authority,
                query_key,
                database,
            )
            owner = self._console_subagent_counts_read_owner
            if owner is None or owner[0] is not bridge or owner[1] is not authority:
                self._console_subagent_counts_read.clear()
                self._console_subagent_counts_read_owner = (bridge, authority)
            state = self._console_subagent_counts_read.get(row_ids)
            if state is None or state["key"] != key:
                state = {
                    "key": key,
                    "values": {},
                    "pending": False,
                    "at": 0.0,
                    "database": authority,
                    "query": query,
                    # Keep the original function/Code/namespace alive while its
                    # identity IDs participate in the pending input key.
                    "query_definition": query_definition,
                    "stock_query": stock_query,
                }
                self._console_subagent_counts_read[row_ids] = state
                # Browser and workspace projections may alternate subsets.
                # Keep their pending owners rather than cancelling each other;
                # this small process-local memo contains only IDs and counts.
                while (
                    len(self._console_subagent_counts_read)
                    > _SUBAGENT_COUNTS_ROW_SET_CACHE_LIMIT
                ):
                    self._console_subagent_counts_read.pop(
                        next(iter(self._console_subagent_counts_read))
                    )
            # Live run/child/owner tokens invalidate immediately; unchanged
            # display counts share the existing two-second observation window.
            from ..Screens.chat_screen import (
                CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS,
            )

            ttl = CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS
            if (
                row_ids
                and not state["pending"]
                and (not state["at"] or time.monotonic() - state["at"] >= ttl)
            ):
                state["pending"] = True
                self.run_worker(
                    self._load_subagent_counts(bridge, database, state),
                    exclusive=False,
                    group="console-subagent-counts",
                )
            return state["values"]
        if self._console_subagent_counts_refresh_needed(row_ids):
            from ..Screens.chat_screen import CONSOLE_ACTIVE_RUN_STATUSES

            self._console_subagent_counts_cache = (
                bridge.subagent_counts(list(row_ids)) if row_ids else {}
            )
            self._console_subagent_counts_cache_row_ids = row_ids
            self._console_subagent_counts_cache_at = time.monotonic()
            self._console_subagent_counts_cache_during_run = self._console_run_active(
                CONSOLE_ACTIVE_RUN_STATUSES
            )
        return self._console_subagent_counts_cache

    def release_historical_presentation(self) -> None:
        """Drop the historical read and the rows kept for its re-key (TASK-39044)."""
        self._console_historical_read = None
        self._console_historical_kept = None

    @staticmethod
    def _historical_owner(key: tuple) -> tuple:
        """The key's owner and chat fields: all but the config and live status."""
        return key[:3] + key[4:9]

    def _renew_due_subagent_counts(self) -> None:
        """Re-read the last count read's rows once that read is due, as a build would.

        TASK-36571.1 review: idle, the Console's syncs built the workspace
        context, and each build's ``_console_subagent_counts_for_rows`` call
        re-read aged counts (the off-loop read publishes a change). The
        cheaper reads that replaced those builds call this instead. It checks
        the read's own TTL rule first, so fresh counts cost no live-token pass.
        """
        last = self._console_subagent_counts_last
        if last is None or not last[2] or last[0] is not self._console_agent_bridge:
            return
        bridge, rows, row_ids = last
        state = self._console_subagent_counts_read.get(row_ids)
        if state is None:
            due = self._console_subagent_counts_refresh_needed(row_ids)
        else:
            from ..Screens.chat_screen import CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS

            due = not state["pending"] and (
                not state["at"]
                or time.monotonic() - state["at"]
                >= CONSOLE_SUBAGENT_COUNTS_CACHE_TTL_SECONDS
            )
        if due:
            self._console_subagent_counts_for_rows(bridge, rows)

    def _historical_presentation_key(self, bridge: Any, conversation_id: str) -> tuple:
        """Capture only process-local source and display ownership identities."""
        from tldw_chatbook import config

        store = getattr(self._screen, "_console_chat_store", None)
        session_id = getattr(store, "active_session_id", None)
        owner = (
            next((item for item in store.sessions() if item.id == session_id), None)
            if store is not None
            else None
        )
        live = bridge.live_snapshot(conversation_id)
        return (
            bridge,
            bridge._db,
            getattr(self.app_instance, "chachanotes_db", None),
            config.current_config_identity(),
            store,
            session_id,
            getattr(owner, "workspace_id", None),
            conversation_id,
            bridge.run_log_target_token(conversation_id),
            live.status,
            tuple((child.run_id, child.status) for child in live.subagents),
        )


    @contextmanager
    def tick_reads_shared(self) -> Iterator[None]:
        """Read the drilled sub-agent run once for one synchronous poll tick.

        TASK-33620.15.1.1: the config-sync cadence reads the rail's section
        lines as a projection input on every tick, and a tick that projects
        computes them again to render them. While drilled into a sub-agent
        each computation read that run's durable record, so a projecting
        tick read it twice. The tick (``config_sync.project_console_tick``)
        runs both inside this scope, which hands the render the durable
        record the input read, so the lines it renders come from the record
        the cadence recorded. Only that record is shared: the live-slot
        fallback (``live_run_snapshot``, used while the record has no steps
        yet) is still read on each computation, and the next tick
        re-projects whatever moved. Nothing awaits inside a tick; outside
        one, every computation reads the record afresh, as before.
        """
        if self._tick_drill_reads is not None:  # The outer tick owns them.
            yield
            return
        self._tick_drill_reads = []
        try:
            yield
        finally:
            self._tick_drill_reads = None

    def _drilled_run_record(self, bridge: Any, run_id: str) -> Any:
        """``bridge.subagent_run(run_id)``, read once per poll tick."""
        reads = self._tick_drill_reads
        if reads is None:
            return bridge.subagent_run(run_id)
        for owner, read_id, record in reads:
            if owner is bridge and read_id == run_id:
                return record
        record = bridge.subagent_run(run_id)
        reads.append((bridge, run_id, record))
        return record

    @contextmanager
    def historical_reads_held(self) -> Iterator[None]:
        """Read the rail's presentation without starting a cold historical read.

        For the config-sync cadence's input read (TASK-33620.15.1): the
        projection after it starts that read, as before the cadence, so the
        read's publication (the fleet sync and the Environment refresh it
        nudges) does not run ahead of a deferred projection's replay.
        """
        self._historical_reads_held = True
        try:
            yield
        finally:
            self._historical_reads_held = False

    def _presentation_historical_snapshot(
        self, bridge: Any, conversation_id: str
    ) -> Any:
        """Share one finite historical read across rail and fleet presentation."""
        from ...Chat.console_agent_bridge import AgentLiveSnapshot, ConsoleAgentBridge
        from ...DB.AgentRuns_DB import AgentRunsDB

        database = getattr(bridge, "_db", None)
        if (
            type(bridge) is not ConsoleAgentBridge
            or type(database) is not AgentRunsDB
            or database.is_memory_db
        ):
            self.release_historical_presentation()
            return bridge.historical_snapshot(conversation_id)
        key = self._historical_presentation_key(bridge, conversation_id)
        state = self._console_historical_read
        if self._agent_runs_reads_closed():
            same = state is not None and self._historical_owner(
                state["key"]
            ) == self._historical_owner(key)
            return (same and (state["value"] or state.get("stale"))) or (
                AgentLiveSnapshot()
            )
        if self._historical_reads_held:
            current = state is not None and state["key"] == key
            return (current and state["value"]) or AgentLiveSnapshot()
        if state is None or state["key"] != key:
            # TASK-39044: a re-read for the same owner and chat (a config
            # write or a child's status change re-keys it) keeps showing the
            # last rows until it lands. Blank rows reset the fleet flags, so
            # a collapsed Agents section reopened and the rail scrolled.
            owner = self._historical_owner(key)
            stale = None
            if state is not None and self._historical_owner(state["key"]) == owner:
                stale = state["value"] or state.get("stale")
            kept, self._console_historical_kept = self._console_historical_kept, None
            if stale is None and kept is not None and kept[0] == owner:
                stale = kept[1]
            state = {"key": key, "value": None, "pending": False, "stale": stale}
            self._console_historical_read = state
        if state["value"] is None and not state["pending"]:
            state["pending"] = True
            state["worker"] = self.run_worker(
                self._load_historical_presentation(
                    bridge, database, conversation_id, state
                ),
                exclusive=False,
                group="console-agent-history",
            )
        return state["value"] or state.get("stale") or AgentLiveSnapshot()


    async def _load_historical_presentation(
        self, bridge: Any, database: Any, conversation_id: str, state: dict
    ) -> None:
        """Retire the captured callback before any current-owner publication."""
        import asyncio

        from ...DB.base_db import run_owned_db_call

        try:
            operation = run_owned_db_call(
                database,
                bridge._derive_historical_snapshot,
                conversation_id,
                database=database,
            )
            try:
                worker = asyncio.create_task(operation)
            except BaseException:
                # A factory may issue this exact coroutine before raising.
                # Do not cancel its Task: the original to_thread callback must
                # physically retire before the defining owner returns its error.
                issued = tuple(
                    task for task in asyncio.all_tasks(asyncio.get_running_loop())
                    if task.get_coro() is operation
                )
                if not issued:
                    operation.close()
                for task in issued:
                    while not task.done():
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            continue
                        except BaseException:  # noqa: BLE001 - preserve the original factory error after its issued work settles.
                            break
                    if not task.cancelled():
                        task.exception()
                raise
            try:
                try:
                    value = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    while not worker.done():
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            continue
                        except Exception:  # noqa: BLE001 - retain cancellation identity.
                            break
                    if not worker.cancelled():
                        worker.exception()
                    raise
                current_key = self._historical_presentation_key(bridge, conversation_id)
                same_owner = (
                    self._console_agent_bridge is bridge
                    and (self._current_console_rail_conversation_id() or "")
                    == conversation_id
                )
                if (
                    self._console_historical_read is not state
                    or not same_owner
                    or state["key"] != current_key
                ):
                    if self._console_historical_read is state:
                        self._console_historical_read = None
                        # The key moved during this read (a config write, or
                        # a live or child status change): the next re-key
                        # still shows these rows (TASK-39044).
                        if same_owner and self._historical_owner(
                            state["key"]
                        ) == self._historical_owner(current_key):
                            self._console_historical_kept = (
                                self._historical_owner(current_key),
                                value,
                            )
                            # Nothing else is bound to ask again: request
                            # the sync that re-keys and re-reads.
                            repaint = getattr(
                                self._screen, "_request_console_agent_fleet_sync", None
                            )
                            if callable(repaint):
                                repaint()
                    return
                state["value"] = value
            except asyncio.CancelledError:
                if self._console_historical_read is state:
                    self.release_historical_presentation()
                raise
            except Exception:  # noqa: BLE001 - failed historical reads remain retryable.
                return
        finally:
            state["pending"] = False
        from ...Chat.console_agent_bridge import AgentLiveSnapshot

        if value == AgentLiveSnapshot() and not state.get("stale"):
            return
        repaint = getattr(self._screen, "_request_console_agent_fleet_sync", None)
        if callable(repaint):
            repaint()
        else:
            self.run_worker(self._sync_native_console_chat_ui, exclusive=False)


    @staticmethod
    def _subagent_count_query(bridge: Any, database: Any) -> tuple:
        """Capture one selected callable and its disposable semantic identity."""
        import inspect
        from types import FunctionType, MethodType

        from ...Chat.console_agent_bridge import _SUBAGENT_BADGE_COUNT_CALLBACK
        from ...DB.AgentRuns_DB import _CONVERSATION_SUBAGENT_COUNT_CALLBACK

        def definition_current(receiver, record):
            owner, name, function, code, namespace, lookup, dictionary = record
            return (
                type(receiver) is owner
                and inspect.getattr_static(owner, "__getattribute__") is lookup
                and inspect.getattr_static(owner, "__dict__") is dictionary
                and inspect.getattr_static(owner, "__getattr__", None) is None
                and inspect.getattr_static(receiver, name, None) is function
                and function.__code__ is code
                and function.__globals__ is namespace
            )

        def bound_current(method, receiver, record):
            return (
                type(method) is MethodType
                and method.__self__ is receiver
                and method.__func__ is record[2]
            )

        bridge_record = _SUBAGENT_BADGE_COUNT_CALLBACK
        database_record = _CONVERSATION_SUBAGENT_COUNT_CALLBACK
        bridge_stock = definition_current(bridge, bridge_record)
        bridge_query = bridge.subagent_counts
        bridge_stock = bridge_stock and bound_current(
            bridge_query, bridge, bridge_record
        )
        database_stock = definition_current(database, database_record)
        query = (
            database.count_subagents_by_conversation if bridge_stock else bridge_query
        )
        stock = (
            bridge_stock
            and database_stock
            and bound_current(query, database, database_record)
        )
        if type(query) is MethodType:
            receiver, function = query.__self__, query.__func__
        elif type(query) is FunctionType:
            receiver, function = None, query
        else:
            # Preserve arbitrary callable ABI without probing its properties.
            receiver = query
            function = inspect.getattr_static(type(query), "__call__", None)
        code = function.__code__ if type(function) is FunctionType else None
        namespace = function.__globals__ if type(function) is FunctionType else None
        definition = receiver, function, code, namespace
        return query, definition, tuple(id(item) for item in definition), stock


    @staticmethod
    def _subagent_count_live_token(
        bridge: Any, row_ids: frozenset[str], *, stock_query: bool = False
    ) -> tuple:
        """Read process-local run/child identities without database work."""
        import inspect
        from types import MethodType

        from ...Chat.console_agent_bridge import (
            _SUBAGENT_BADGE_LIVE_CALLBACKS,
            ConsoleAgentBridge,
        )

        lookup, dictionary, callbacks = _SUBAGENT_BADGE_LIVE_CALLBACKS
        stock = (
            type(bridge) is ConsoleAgentBridge
            and inspect.getattr_static(ConsoleAgentBridge, "__getattribute__") is lookup
            and inspect.getattr_static(ConsoleAgentBridge, "__dict__") is dictionary
            and inspect.getattr_static(ConsoleAgentBridge, "__getattr__", None) is None
            and all(
                inspect.getattr_static(bridge, name, None) is function
                and function.__code__ is code
                and function.__globals__ is namespace
                for name, function, code, namespace in callbacks
            )
        )
        snapshot = getattr(bridge, "live_snapshot", None)
        target = getattr(bridge, "run_log_target_token", None)
        stock = stock and all(
            type(method) is MethodType
            and method.__self__ is bridge
            and method.__func__ is record[1]
            for method, record in zip((snapshot, target), callbacks)
        )
        # Primary turn/run publication cannot change the sub-agent-only count.
        # Custom callbacks keep their preceding primary-token contract.
        if stock and stock_query:
            target = None
        return tuple(
            (
                cid,
                target(cid) if callable(target) else None,
                tuple(
                    (getattr(child, "run_id", None), getattr(child, "handle_id", None))
                    for child in getattr(snapshot(cid), "subagents", ())
                )
                if callable(snapshot)
                else (),
            )
            for cid in sorted(row_ids)
        )


    async def _load_subagent_counts(
        self, bridge: Any, database: Any, state: dict
    ) -> None:
        """Retire a finite worker read before publishing to its exact input owner."""
        import asyncio

        from ...DB.base_db import run_owned_db_call

        operation = run_owned_db_call(
            database,
            state["query"],
            list(state["key"][1]),
        )
        try:
            if state.get("stock_query", False):
                # The stock finite worker owns its callback until the native
                # connection retires; cancellation must not detach that read.
                worker = asyncio.Task(operation)
                try:
                    values = await asyncio.shield(worker)
                except asyncio.CancelledError:
                    while not worker.done():
                        try:
                            await asyncio.shield(worker)
                        except asyncio.CancelledError:
                            continue
                        except Exception:  # noqa: BLE001 - cancellation wins.
                            break
                    if not worker.cancelled():
                        worker.exception()
                    raise
            else:
                values = await operation
        except Exception:  # noqa: BLE001 - counts remain retryable.
            return
        finally:
            if self._console_subagent_counts_read.get(state["key"][1]) is state:
                state["pending"] = False
        if self._console_subagent_counts_read.get(state["key"][1]) is not state:
            return
        if (
            self._console_agent_bridge is not bridge
            or bridge._db is not database
            or getattr(self.app_instance, "chachanotes_db", None)
            is not state["database"]
        ):
            return
        try:
            _query, _definition, query_key, stock_query = self._subagent_count_query(
                bridge, database
            )
        except Exception:  # noqa: BLE001 - changed custom getter remains retryable.
            return
        if state["key"] != (
            bridge,
            state["key"][1],
            self._subagent_count_live_token(
                bridge, state["key"][1], stock_query=stock_query
            ),
            getattr(self.app_instance, "chachanotes_db", None),
            query_key,
            database,
        ):
            return
        changed = state["values"] != values
        state["values"] = values
        state["at"] = time.monotonic()
        if changed:
            self.run_worker(
                self._sync_native_console_chat_ui_accessor(),
                exclusive=False,
                group="console-subagent-count-publication",
            )


    def _inject_resume_agent_markers(
        self,
        messages: list[ConsoleChatMessage],
        conversation_id: str,
    ) -> list[ConsoleChatMessage]:
        """Re-derive and interleave TOOL markers from ``AgentRunsDB`` on resume.

        Plan-B final-review Medium-1: the rail already re-derives from
        ``AgentRunsDB`` on resume (``_console_agent_section_lines`` ->
        ``bridge.historical_snapshot``, and the ``[N Sub-Agents]`` badge);
        the inline transcript TOOL markers did not, since
        ``_console_messages_from_conversation_tree`` only ever reads
        persisted ChaChaNotes rows, where markers never land
        (``ConsoleAgentBridge._append_marker`` uses ``persist=False`` so
        agent activity survives a restart without being written into the
        conversation itself).

        Task 3: ``resume_marker_block_groups`` pairs each primary run's
        block with the ``assistant_message_id`` of the reply it produced,
        and ``inject_resume_agent_markers`` anchors placement to that id
        against ``messages``'s own ``persisted_message_id``s -- a run
        whose reply isn't on the active path (edited/regenerated onto
        another branch) has its block hidden rather than misattributed to
        a different reply. A run with no recorded id (a blocked attempt, a
        crash) is placed in its own turn, between the replies of the
        id-anchored runs listed around it (TASK-34100.3.1 AC#4); only NULL
        runs listed before every id-anchored one keep the ordinal fallback.
        Local-command blocks go apart, placed by their anchor alone.
        ``messages`` is the caller's already-active-path transcript
        (``_console_messages_from_conversation_tree`` walks the active
        thread only); the whole tree's parents are read only when an anchor
        is off the path (``_resume_persisted_parents``). See ``inject_
        resume_agent_markers`` for the full placement/idempotency contract,
        and ``resume_marker_block_groups`` for how each run's marker block
        and anchor id are derived.

        Returns ``messages`` unchanged when there is no durable agent
        bridge available (e.g. an in-memory test harness, matching
        ``_ensure_console_agent_bridge``'s own fallback).
        """
        bridge = self._ensure_console_agent_bridge()
        if bridge is None:
            return messages
        from tldw_chatbook.Chat.console_agent_bridge import inject_resume_agent_markers
        from tldw_chatbook.Provider_Contract.thinking_blocks import ThinkingEnvelope

        thinking_rounds_by_owner = {
            message.persisted_message_id or message.id: frozenset(
                block.round_ordinal for block in message.thinking.blocks
            )
            for message in messages
            if message.role is ConsoleMessageRole.ASSISTANT
            and isinstance(message.thinking, ThinkingEnvelope)
        }

        # The (anchor_id, block) pairs inject_resume_agent_markers expects;
        # local commands go apart, so they never claim or bound a reply
        # (TASK-34100.3.1 review r1).
        groups = bridge.resume_marker_block_groups(
            conversation_id,
            thinking_round_ordinals_by_assistant_message_id=thinking_rounds_by_owner,
        )
        return inject_resume_agent_markers(
            messages,
            groups.primary,
            local_command_blocks=groups.local,
            persisted_parents=_resume_persisted_parents(
                getattr(self, "_ensure_console_chat_store", None), messages, groups.primary
            ),
            answering_null_runs=groups.answering_null_runs,
        )
