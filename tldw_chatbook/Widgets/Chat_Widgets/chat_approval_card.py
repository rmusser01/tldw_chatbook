"""Inline chat approval card: the live Phase-5 MCP batch-approval flow
(task-5).

``set_batch``/``ApprovalDecided`` is the UI half of the Console MCP
tool-call approval round-trip: ``ConsoleChatController.
request_mcp_approvals`` (worker thread) pushes a pending batch into
``ChatScreen.chat_state.task_resume_state.pending_approval`` via
``app.call_from_thread``, which flows down through ``sync_task_resume_state``
-> ``ChatTaskCards.sync_state`` -> this card's ``set_batch``. The user's
decisions travel back up as an ``ApprovalDecided`` message that
``ChatScreen`` forwards to ``ConsoleChatController.resolve_pending_approval``
(UI thread), which releases the worker thread's wait.

Every method here stays synchronous end-to-end: ``ChatScreen.
set_task_resume_state``/``sync_task_resume_state`` and ``ChatTaskCards.
sync_state`` are plain sync calls, so ``set_batch`` cannot ``await``
anything either -- see its own docstring for how row remounts stay
collision-safe without awaiting ``remove_children()``.

(task-914: this card used to also carry a legacy single-approval API --
``set_approval``/``#approval-single-body`` with "Allow once"/"Deny"
buttons -- for the pre-task-649 ``Chat_Window_Enhanced`` composition.
That composition was fully retired in task-649, which deleted its last
caller and its dedicated pinning suite (``Tests/UI/test_chat_approvals_
and_resume.py``) without also removing the now-orphaned widget code;
``set_batch`` is the sole production entry point today.)
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
import re
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from rich.cells import cell_len
from rich.text import Text
from textual import events
from textual.events import Key, Resize
from textual.widgets._select import SelectOverlay

if TYPE_CHECKING:
    from tldw_chatbook.UI.Console_Modules.approval_controls import ApprovalDraft
    from tldw_chatbook.UI.Console_Modules.approval_details import (
        ApprovalDetailsController,
        ApprovalDetailsPage,
        DetailsIdentity,
    )
    from tldw_chatbook.Chat.approval_presentation import (
        ApprovalBatchView,
        ApprovalRowView,
    )


from tldw_chatbook.Utils.input_validation import escape_markup as escape
from textual import on
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Button, Collapsible, Input, Select, Static, TextArea

from tldw_chatbook.Utils.input_validation import MAX_APPROVAL_DENIAL_REASON_CHARS
from tldw_chatbook.MCP.redaction import redact_mapping
from tldw_chatbook.Tools.raw_cli_executor import MAX_RAW_COMMAND_BYTES

_COMPACT_APPROVAL_CLASS = "approval-compact"
_APPROVE_ONCE_LABEL = "Approve once"
_DENY_LABEL = "Deny"
_RAW_APPROVE_ONCE_LABEL = "Run once"
_FAST_APPROVE_CLASS = "approval-row-fast-approve"
_FAST_DENY_CLASS = "approval-row-fast-deny"
_FAST_APPROVE_TOOLTIP = "Approve once and resume immediately (skips Select + Submit)."
_FAST_DENY_TOOLTIP = "Deny and resume immediately (skips Select + Submit)."

#: Per-row decision options, in display order. Values are the exact
#: decision strings `MCPToolProvider._apply_verdict` consumes.
#:
#: task-32278: the labels are what the CLOSED `Select` paints, and it does
#: not ellipsize -- `SelectCurrent` is `height: auto` with a wrapping
#: `Static#label`, so an over-long label grew the control instead
#: ("Approve for session" rendered as "Approve for", "Always allow this
#: exact input" wrapped to four lines). They are kept short here and the
#: scope each one carries is spelled out on the row's own line instead --
#: see `DECISION_SCOPE_COPY`. Budget: `.approval-row-decision`'s width
#: minus 8 cells of Textual chrome (see the stylesheet rule).
_DECISION_OPTIONS: list[tuple[str, str]] = [
    ("Once", "approve_once"),
    ("This session", "approve_session"),
    # TASK-26012: persists an allow scoped to EXACTLY the arguments shown
    # on this card (AC#3: the rule is created from what the user read);
    # the same tool with different arguments still asks.
    ("Always · these args", "allow_matching"),
    ("Always", "always_allow"),
    (_DENY_LABEL, "deny"),
]

#: task-32278 AC#2: what the highlighted decision actually commits the user
#: to, and where a remembered one is undone. Rendered under each row's
#: controls and re-rendered on every `Select.Changed`, because the labels
#: above are far too short to carry it. Keyed by decision VALUE, so a row
#: with a narrowed option set needs no separate table.
DECISION_SCOPE_COPY: dict[str, str] = {
    "approve_once": "This call only.",
    "approve_session": "Every call to this tool until Chatbook exits.",
    "allow_matching": (
        "Remembered for exactly these arguments. Remove it under "
        "MCP ▸ Tools ▸ this tool."
    ),
    "always_allow": "Remembered for this tool. Change it under MCP ▸ Permissions.",
    "deny": "This call only; the model is told not to retry.",
}
_DEFAULT_DECISION = "approve_once"
_RAW_SHELL_SERVER_KEY = "local:__local__"
_RAW_SHELL_TOOL_NAME = "shell_exec"
_RAW_SHELL_DECISION_OPTIONS: list[tuple[str, str]] = [
    (_RAW_APPROVE_ONCE_LABEL, "approve_once"),
    ("All shell · session", "approve_session"),
    (_DENY_LABEL, "deny"),
]
_RAW_SHELL_COPY_LIMIT = 2048


def _is_raw_shell_row(call: Mapping[str, Any]) -> bool:
    """Return whether a row is the reserved model raw-shell capability."""
    return (
        call.get("server_key") == _RAW_SHELL_SERVER_KEY
        and call.get("tool_name") == _RAW_SHELL_TOOL_NAME
    )


_EFFECT_LABELS: dict[str, str] = {
    "private_read": "may read private local data",
    "mutates_local": "may modify local data",
    "network": "may access the network",
    "llm_spend": "may incur LLM usage costs",
}


def format_approval_effects(entry: Mapping[str, Any]) -> str:
    """Render code-owned effects for an approval row without inspecting args."""
    effects = entry.get("effects")
    if not isinstance(effects, (list, tuple)):
        return ""
    labels = [
        _EFFECT_LABELS[str(effect)]
        for effect in effects
        if str(effect) in _EFFECT_LABELS
    ]
    return f"Effects: {'; '.join(labels)}" if labels else ""


def _options_for_row(call: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Decision options for one row, honoring an optional ``options`` key.

    Rows that omit ``options`` (every MCP row) get the full set, so MCP
    behavior is unchanged. A row may narrow it -- built-in tools offer
    only the session-scoped choices in P1, because persistent decisions
    for them cannot yet be undone in the UI. Unknown values are dropped,
    and an empty result falls back to the full set rather than rendering
    an unusable empty ``Select``.
    """
    if "_captured_options" in call:
        return [
            (label, decision)
            for label, decision in (
                ("Allow once", "approve_once"),
                ("Allow until exit", "approve_session"),
                ("Remember inputs", "allow_matching"),
                ("Always allow tool", "always_allow"),
                ("Deny", "deny"),
            )
            if decision in call["_captured_options"]
        ]
    if _is_raw_shell_row(call):
        return _RAW_SHELL_DECISION_OPTIONS
    requested = call.get("options") if isinstance(call, Mapping) else None
    if not isinstance(requested, (list, tuple)) or not requested:
        return _DECISION_OPTIONS
    wanted = set(requested)
    narrowed = [pair for pair in _DECISION_OPTIONS if pair[1] in wanted]
    return narrowed or _DECISION_OPTIONS


def _default_decision_for_row(
    call: Mapping[str, Any], row_values: Sequence[str]
) -> str:
    """Choose Deny for raw shell and preserve Approve once everywhere else."""
    preferred = "deny" if _is_raw_shell_row(call) else _DEFAULT_DECISION
    return preferred if preferred in row_values else row_values[0]


def _bounded_text(value: Any, byte_limit: int) -> str:
    """Return a UTF-8-safe bounded string for one optional approval field."""
    text = value if isinstance(value, str) else str(value or "")
    encoded = text.encode("utf-8")
    if len(encoded) <= byte_limit:
        return text
    return encoded[:byte_limit].decode("utf-8", errors="ignore")


def _raw_shell_metadata(entry: Mapping[str, Any]) -> str:
    """Render the validated shell selector, directory, and timeout literally."""
    arguments = entry.get("arguments")
    args = arguments if isinstance(arguments, Mapping) else {}
    return (
        f"Shell: {args.get('shell', 'auto')}\n"
        f"Directory: {args.get('initial_directory', '')}\n"
        f"Timeout: {args.get('timeout_seconds', '')} seconds"
    )


#: Reason-badge suffixes appended to a row's header line.
_REASON_SUFFIXES: dict[str, str] = {
    "config_changed": " (definition changed)",
    "risk_floored": " (high risk)",
}

#: task-32278 AC#3: why this row is asking. Fleet-UX expert review F5/F7
#: (task-1234, item g) first put this on the header as a TOOLTIP -- a
#: hover-only explanation of "(high risk)", which on a terminal is no
#: explanation at all, and which said "reads" for a `write_file` call too.
#: It is a visible row line now, and `config_changed` (whose badge names a
#: fact but not what to do about it) gets one as well.
_REASON_COPY: dict[str, str] = {
    "risk_floored": "High risk: this tool reads local data and always asks first.",
    "config_changed": (
        "Definition changed since you last allowed it; review the arguments."
    ),
}

#: The `risk_floored` variant for a tool whose code-owned effects declare a
#: local mutation. Same floor, opposite blast radius.
_RISK_FLOORED_MUTATES_COPY = (
    "High risk: this tool changes local data and always asks first."
)


def format_approval_reason(entry: Mapping[str, Any]) -> str:
    """Return the visible explanation for a row's reason badge, or ``""``.

    Args:
        entry: One collapsed pending-call entry (see
            ``_collapse_pending_calls``).

    Returns:
        The sentence explaining ``entry``'s reason code -- the mutation
        wording when a risk-floored tool's ``effects`` declare
        ``mutates_local`` -- or ``""`` when the code carries no explanation
        (no reason at all, or a plain ``ask``).
    """
    reason = str(entry.get("reason", "") or "")
    if reason == "risk_floored":
        effects = entry.get("effects")
        if isinstance(effects, (list, tuple)) and any(
            str(effect) == "mutates_local" for effect in effects
        ):
            return _RISK_FLOORED_MUTATES_COPY
    return _REASON_COPY.get(reason, "")


#: TASK-1231/F3 AC2: appended (in addition to any `_REASON_SUFFIXES` badge)
#: when the row's `path_precheck_failed` flag is set -- a file tool
#: (read_file/list_directory/write_file) whose path argument will be
#: rejected by the roots check regardless of the user's decision. This is
#: a WARNING, never a gate: the row still offers every normal decision and
#: the user can still approve it (it will then fail with the same
#: recovery-route error `validate_path_multi` raises at dispatch).
_PATH_PRECHECK_SUFFIX = " -- path outside allowed folders; will fail even if approved"

#: TASK-1845: needs-decision was a border + 10% tint with no text change, so
#: the state vanished in monochrome. PRODUCT.md: "colour must never be the
#: only carrier of meaning."
NEEDS_DECISION_PREFIX = "needs decision · "


def _coerce_timeout_total(timeout_seconds: float | None) -> int:
    """Return `timeout_seconds` as a whole-second count, or 0 when unarmed.

    Shared by `format_approval_deadline` (render) and `ChatApprovalCard.
    set_batch`/`_render_deadline` (arm and tick) so both agree on what
    counts as "no deadline" (non-numeric, None, or <= 0) and use `ceil`
    rather than truncation -- a countdown armed for 90s must still read
    "1:30" the instant it is armed, not "1:29" from the microseconds of
    call overhead between capturing `time.monotonic()` and this render.
    """
    try:
        value = float(timeout_seconds or 0)
    except (TypeError, ValueError):
        return 0
    return math.ceil(value) if value > 0 else 0


def format_approval_deadline(timeout_seconds: float | None) -> str:
    """Return the countdown copy for an armed approval deadline.

    TASK-1844: `set_batch` accepted `timeout_seconds` and never read it,
    while its own docstring claimed the value was "surfaced on the card".
    The controller arms a 120s auto-deny, so a clock the user could not see
    was making the decision for them. TASK-32288: the card now re-renders
    this every second from a locally tracked deadline -- see
    `ChatApprovalCard._render_deadline`.

    Args:
        timeout_seconds: The round's approval timeout (or remaining
            seconds, mid-countdown), or None/0 when no deadline is armed.

    Returns:
        "Auto-denies in M:SS", or "" when nothing is armed -- say nothing
        rather than invent a number.
    """
    total = _coerce_timeout_total(timeout_seconds)
    if total <= 0:
        return ""
    return f"Auto-denies in {total // 60}:{total % 60:02d}"


def _collapse_pending_calls(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group ``calls`` into one row per addressable verdict, first-seen order.

    Rows are keyed by ``call_id`` when the call has one, so two reads of two
    different files are two decisions -- the user can allow ``spec.md`` and
    refuse ``secrets.md``. Tools are how an agent reaches the outside world,
    so per-target granularity is the point of the gate.

    Calls with NO ``call_id`` still collapse by ``llm_name``, and that is
    deliberate rather than a leftover: the fence path builds ToolCalls
    without ids (``agent_runtime.parse_tool_call``), so the runtime can only
    apply a NAME-keyed verdict to them. Splitting those into separate rows
    would offer the user a decision the runtime cannot honour -- the row
    would say "deny this one" and every same-name call would stop.

    Each entry carries ``count`` (for the "×N" suffix) and ``all_arguments``
    (every grouped call's arguments, so a count never conceals a target).
    ADR-090 (task 5): each entry also carries the group's first non-empty
    ``rationale`` (the row's advisory context line) and ``description``
    (the tool definition's own text, for the external summarizer).
    """
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for call in calls:
        # Key by the per-call id when the runtime can address it; otherwise
        # by name, which is the only verdict key that reaches such a call.
        call_id = str(call.get("call_id", "") or "")
        name = call_id or str(call.get("llm_name", ""))
        if name not in grouped:
            entry = dict(call)
            entry["count"] = 1
            # TASK-1845: keep EVERY call's arguments, not just the first.
            # Grouping by name is the verdict contract and stays; hiding the
            # other calls' targets behind the count was the hazard -- three
            # reads of three different files rendered as one, so the user
            # approved three things having seen one.
            entry["all_arguments"] = [call.get("arguments")]
            # ADR-090 (task 5): seed the group's advisory-context slots so
            # every entry carries them; the fill-in below lets the first
            # NON-EMPTY value win even when it arrives on a later call.
            entry.setdefault("rationale", "")
            entry.setdefault("description", "")
            grouped[name] = entry
            order.append(name)
        else:
            grouped[name]["count"] += 1
            grouped[name].setdefault("all_arguments", []).append(call.get("arguments"))
        # ADR-090 (task 5): first non-empty wins -- a blank rationale on an
        # earlier call must not mask a real reason stated on a later one.
        if call.get("rationale") and not grouped[name].get("rationale"):
            grouped[name]["rationale"] = str(call.get("rationale"))
        if call.get("description") and not grouped[name].get("description"):
            grouped[name]["description"] = str(call.get("description"))
    return [grouped[name] for name in order]


def _format_row_header(entry: Mapping[str, Any]) -> str:
    """Return one row's header line: ``"server · tool"`` (+ ×N, + badges).

    Badge order: the reason badge (``config_changed``/``risk_floored``)
    first, then the roots pre-flight warning (TASK-1231/F3 AC2) last --
    a row can carry both (e.g. a high-risk `write_file` call whose path is
    ALSO outside every allowed root), and the pre-flight warning is the
    more actionable of the two, so it reads last/closest to the reader's
    eye rather than being buried before another badge.
    """
    server_label = str(entry.get("server_label", "") or "")
    tool_name = str(entry.get("tool_name", "") or entry.get("llm_name", "") or "")
    header = f"{server_label} · {tool_name}" if server_label else tool_name
    count = int(entry.get("count", 1) or 1)
    if count > 1:
        header += f" ×{count}"
    header += _REASON_SUFFIXES.get(str(entry.get("reason", "") or ""), "")
    if entry.get("path_precheck_failed"):
        header += _PATH_PRECHECK_SUFFIX
    return header


# ---------------------------------------------------------------------------
# Shared display helpers (ADR-090). These lived in a dedicated module
# (``tldw_chatbook.Chat.approval_display``) earlier in this PR; that module
# pushed the ``_ui_ready`` module census one over its never-rises ratchet
# (ADR-097 / TASK-23029), so they are folded back into this -- already
# mount-leg-resident -- module, their original pre-PR home. The public
# names stay importable from here for the summarizer service and the
# pending-row producers.
# ---------------------------------------------------------------------------

#: ADR-090: display cap for one advisory line (tail-biased).
RATIONALE_DISPLAY_CAP = 240
CONTEXT_LABEL = "Model context:"
SUMMARY_LABEL = "Summary:"

#: ADR-090 (Qodo review #7): single named cap for tool-description capture
#: at the three pending-row producers (MCP, local, builtin) and the
#: summarizer prompt -- one constant so the egress bound cannot drift
#: between tool owners.
TOOL_DESCRIPTION_CAPTURE_CAP = 300

_ARGS_SUMMARY_LIMIT = 80

#: TASK-695: per-VALUE budget inside the summary above. Without it a single
#: bulk argument (a `write_file` body, a pasted document) consumes the whole
#: line and every other argument -- including the destination the decision
#: turns on -- is clipped away. Sized so a typical path survives intact
#: while a payload is obviously abbreviated.
_ARGS_VALUE_LIMIT = 34

#: Floor for a shared value budget: below this a value is all ellipsis and
#: tells the reader nothing, so it is better to overflow the line cap (which
#: clips the tail) than to render every argument as noise.
_ARGS_MIN_VALUE_LIMIT = 10

#: TASK-695: argument names that say WHERE a call acts. Matched as whole
#: tokens (see `_is_destination_key`), so `profile` is not a file and
#: `urinal` is not a URL.
_DESTINATION_TOKENS: frozenset[str] = frozenset(
    {
        "path",
        "paths",
        "filepath",
        "file",
        "files",
        "filename",
        "dir",
        "dirs",
        "directory",
        "folder",
        "dest",
        "destination",
        "target",
        "output",
        "out",
        "src",
        "source",
        "input",
        "url",
        "uri",
        "endpoint",
        "host",
        "hostname",
        "cmd",
        "command",
        "script",
    }
)


def _snake_case(key: Any) -> str:
    """Return ``key`` lowercased with camelCase split into ``_`` tokens.

    Takes ``Any``, not ``str``: these keys come straight from model output,
    where a malformed payload can carry a non-string key. `re.sub` raises
    TypeError on one, which used to take down the whole approval row -- an
    approval the user cannot answer, blocking the run until the auto-deny
    fires. Coerced here, at the boundary.

    Args:
        key: One argument name from a tool call, of any type.

    Returns:
        The key as a lowercase, ``_``-separated string.
    """
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(key)).lower()


def _is_destination_key(key: Any) -> bool:
    """Whether ``key`` names WHERE a call acts, rather than what it carries.

    TASK-695: these are the arguments an approval decision actually turns
    on -- the file being written, the URL being fetched, the command being
    run. They are hoisted ahead of bulk payloads so a large ``content`` can
    never push the destination off the end of the summary.

    Args:
        key: One argument name from the model's tool call. Any type -- see
            `_snake_case` for why this is not narrowed to ``str``.

    Returns:
        True when the name looks like a destination/target.
    """
    # Matched on TOKENS, not substrings: `profile` contains "file" and
    # `urinal` contains "uri", and a false positive reorders the line so the
    # real destination lands later in a budget-limited summary -- the exact
    # failure this hoisting exists to prevent.
    tokens = {
        token
        for token in re.split(r"[^a-z0-9]+|(?<=[a-z])(?=[0-9])", _snake_case(key))
        if token
    }
    return bool(tokens & _DESTINATION_TOKENS)


def summarize_arguments(arguments: Mapping[str, Any] | None) -> str:
    """Return ONE payload as a compact, ``markup=False``-safe summary.

    TASK-695: the summary used to be one ``json.dumps`` blob clipped at
    ``_ARGS_SUMMARY_LIMIT``, and ``json.dumps`` preserves the model's key
    order -- so a ``write_file`` emitting ``content`` before ``file_path``
    showed 67 characters of file body and truncated the destination out of
    view. The card asked "may I write this?" without showing where.

    Two changes fix that without raising the global cap (which would only
    move the cliff): destination-like keys are rendered FIRST, and every
    value gets its own budget so one bulk payload cannot consume the line.

    Secret-looking values (``api_key``, ``token``, ``password``, ...) are
    redacted before rendering -- redaction parity with every other MCP
    display/log boundary (see ``tldw_chatbook.MCP.redaction``'s module
    docstring); the approval card is the one place a raw secret argument
    was still reaching the screen unredacted. Redaction runs BEFORE the
    reordering and clipping below, so neither can expose a secret.
    """
    try:
        redacted = redact_mapping(dict(arguments or {}))
    except Exception:  # noqa: BLE001 -- a bad arg must never crash rendering
        return str(arguments or {})[:_ARGS_SUMMARY_LIMIT]
    if not redacted:
        return "{}"

    # Destinations first, each group keeping the model's own order so a call
    # with several paths still reads in the order it was made.
    ordered = sorted(redacted.items(), key=lambda kv: not _is_destination_key(kv[0]))

    def _render(value: Any, budget: int) -> str:
        try:
            text = json.dumps(value, default=str, separators=(",", ":"))
        except Exception:  # noqa: BLE001
            text = json.dumps(str(value))
        if len(text) > budget:
            return text[: max(1, budget - 1)] + "…"
        return text

    # Destinations are rendered first and at the full per-value budget; what
    # they leave is split evenly among the remaining arguments. Without the
    # split, the second bulk argument still starves everything after it --
    # a fixed per-value cap only moves the cliff along by one key.
    destinations = [kv for kv in ordered if _is_destination_key(kv[0])]
    payloads = [kv for kv in ordered if not _is_destination_key(kv[0])]
    overhead = sum(len(json.dumps(str(key))) + 2 for key, _ in ordered) + 2
    spent = sum(len(_render(v, _ARGS_VALUE_LIMIT)) for _, v in destinations)
    share = _ARGS_VALUE_LIMIT
    if payloads:
        remaining = _ARGS_SUMMARY_LIMIT - overhead - spent
        share = max(
            _ARGS_MIN_VALUE_LIMIT, min(_ARGS_VALUE_LIMIT, remaining // len(payloads))
        )

    parts = [
        f"{json.dumps(str(key))}:"
        f"{_render(value, _ARGS_VALUE_LIMIT if _is_destination_key(key) else share)}"
        for key, value in ordered
    ]
    text = "{" + ",".join(parts) + "}"
    if len(text) > _ARGS_SUMMARY_LIMIT:
        return text[: _ARGS_SUMMARY_LIMIT - 1] + "…"
    return text


def summarize_row_arguments(entry: Mapping[str, Any]) -> str:
    """Return the summary for one COLLAPSED row -- every call's arguments.

    TASK-1845: a row that says "x3" must show all three targets or the count
    is concealing the decision, so each grouped call's payload is rendered on
    its own line and capped independently (one long payload cannot push the
    others off screen). Redaction applies to every line, not just the first.

    Takes the collapsed ENTRY, not an arguments mapping. The two shapes were
    once distinguished by sniffing for an ``all_arguments`` key inside the
    arguments themselves, which both mis-fires on a tool that genuinely has
    an argument by that name and -- as shipped -- silently did nothing,
    because the render site passed the first call's arguments and the branch
    never ran.
    """
    sets = entry.get("all_arguments")
    if not sets:
        # Not a collapsed entry (or a row with no arguments at all): fall
        # back to the single payload so a caller can never render nothing.
        return summarize_arguments(entry.get("arguments"))
    rendered = [summarize_arguments(payload) for payload in sets]
    # De-duplicate identical payloads while preserving order: N identical
    # calls are one decision with one target, and repeating it N times
    # would bury a genuinely different target further down.
    seen: set[str] = set()
    unique = [r for r in rendered if not (r in seen or seen.add(r))]
    return "\n".join(unique)


# Historical underscore names this module's own code and the existing
# suites import.
_summarize_arguments = summarize_arguments
_summarize_row_arguments = summarize_row_arguments


def format_context_line(text: object, cap: int = RATIONALE_DISPLAY_CAP) -> str:
    """Tail-biased display clip for one advisory context/summary line.

    Args:
        text: Raw advisory text (model rationale or summarizer output).
        cap: Maximum rendered length including the ellipsis.

    Returns:
        The clipped line, or "" for blank/absent input.
    """
    from tldw_chatbook.Agents.agent_models import normalize_rationale

    return normalize_rationale(text, cap=cap)


def _captured_scope_copy(row: ApprovalRowView, decision: str) -> str:
    from tldw_chatbook.Chat.approval_presentation import scope_copy

    return scope_copy(row, decision)


_TARGET_PREVIEW_COUNT = 3
_TARGET_PREVIEW_CHARS = 512


def _captured_row_header(row: ApprovalRowView, entry: Mapping[str, Any]) -> str:
    """Bound the preview by complete identifiers; Details retains every target."""
    owner = row.authority
    if owner.provider_kind == "raw_shell":
        target = "Command shown below"
    else:
        shown = []
        remaining_chars = _TARGET_PREVIEW_CHARS
        for value in row.targets[:_TARGET_PREVIEW_COUNT]:
            if len(value) > remaining_chars:
                break
            shown.append(value)
            remaining_chars -= len(value)
        target = " · ".join(shown)
        omitted = len(row.targets) - len(shown)
        if omitted:
            noun = "target" if omitted == 1 else "targets"
            continuation = (
                f"{omitted} more {noun} in Details"
                if shown
                else f"{omitted} {noun} omitted from preview; complete {noun} in Details"
            )
            target = f"{target} · {continuation}" if target else continuation
    warning = _PATH_PRECHECK_SUFFIX if entry.get("path_precheck_failed") else ""
    header = f"{row.action_label} · {target}\nProfile: {owner.profile_label} · {owner.location_label}{warning}"
    if owner.has_saved_inputs:
        header += "\nSaved input rules did not authorize this request. Review inputs in Details."
    return f"{header}\n{row.proposal}" if row.proposal else header


class ApprovalSummary(Static):
    """Neutral keyboard landing; Enter cannot reach the Console composer."""

    can_focus = True

    def on_key(self, event: Key) -> None:
        if event.key == "enter":
            event.stop()
            event.prevent_default()


class ApprovalChoice(Select):
    """Distinguish actual overlay selection from programmatic defaults."""

    class Deliberate(Message):
        def __init__(self, select: ApprovalChoice, generation: int) -> None:
            self.select = select
            self.generation = generation
            super().__init__()

    def __init__(
        self,
        *args: Any,
        generation: int = 0,
        row: ApprovalRowView | None = None,
        **kwargs: Any,
    ) -> None:
        self.explanations = {}
        if row:
            temporary = (
                "All commands in this chat until Disarm or exit"
                if row.authority.grant_domain == "console_chat"
                else f"All chats using {row.authority.profile_label} until exit"
            )
            self.explanations = {
                "approve_once": f"Allow once · {row.call_count} calls"
                if row.call_count > 1
                else "Allow once · this request only",
                "approve_session": "Allow until exit · " + temporary,
                "allow_matching": "Remember these inputs · exact matches only",
                "always_allow": "Always allow this tool · any inputs",
                "deny": "Deny this request · tell the agent to skip it",
            }
        self.batch_generation = generation
        super().__init__(*args, **kwargs)

    def _setup_options_renderables(self) -> None:
        """Explain expanded choices while keeping the closed label compact."""
        super()._setup_options_renderables()
        overlay = self.query_one(SelectOverlay)
        for index, (_, choice) in enumerate(self._options):
            if choice in self.explanations:
                overlay.replace_option_prompt_at_index(
                    index, Text(self.explanations[choice])
                )

    @on(SelectOverlay.UpdateSelection)
    def _update_selection(self, event: SelectOverlay.UpdateSelection) -> None:
        super()._update_selection(event)
        self.post_message(self.Deliberate(self, self.batch_generation))


class ApprovalActionButton(Button):
    """Keep approval input bound to the batch shown when it started."""

    class Pressed(Button.Pressed, namespace="button"):
        def __init__(self, button: ApprovalActionButton) -> None:
            self.batch_generation = button.batch_generation
            self.details_identity = button.details_identity
            self.details_page_index = button.details_page_index
            super().__init__(button)

    def __init__(self, *args: Any, generation: int = 0, **kwargs: Any) -> None:
        self.batch_generation = generation
        self._mouse_down_owner: tuple[int, int] | None = None
        self.details_identity: DetailsIdentity | None = None
        self.details_page_index = 0
        super().__init__(*args, **kwargs)

    def post_message(self, message: Message) -> bool:
        if isinstance(message, events.MouseDown):
            self._mouse_down_owner = (
                None if self.is_disabled else (self.batch_generation, message.button)
            )
        elif isinstance(message, events.Click):
            # Textual pairs events by widget identity. A reused button can
            # change batches while a click is pending or the mouse is held.
            owner = self._mouse_down_owner
            if owner is not None and owner[1] == message.button:
                message._approval_pointer_owner = owner
                self._mouse_down_owner = None
        elif type(message) is Button.Pressed and message.button is self:
            message = self.Pressed(self)
        return super().post_message(message)

    def on_click(self, event: events.Click) -> None:
        if getattr(event, "_approval_pointer_owner", None) != (
            self.batch_generation,
            event.button,
        ):
            event.prevent_default()
            event.stop()


class ChatApprovalCard(Container):
    """Inline approval card for privileged agent actions."""

    #: TASK-1846: `.ds-approval-card` is the design system's approval
    #: treatment (thick border in the approval-required colour, 12% tint) and
    #: it was applied by NOTHING -- `#chat-approval-card` had no rules at all,
    #: so the card asking permission for an agent to reach the outside world
    #: rendered as ordinary body text. This is the surface's whole visual
    #: identity; it belongs on the class, not on each mount site.
    DEFAULT_CLASSES = "ds-approval-card"

    def first_focus_widget_id(self) -> str:
        """Return the id the keyboard should land on when this card is reached.

        TASK-1845. Every row is pre-armed to ``_DEFAULT_DECISION``
        ("approve_once") because a blank Select breaks ``allow_blank=False``
        and the bulk-assign path. That default is fine; landing the keyboard
        on the COMMIT control was not. Both review entry points focused
        ``#approval-submit``, so the documented route -- jump to the card,
        press Enter -- granted a tool access to a call the user had not read.

        Tools are how an agent reaches the outside world, so this card is the
        egress boundary; arriving on it should present a choice, not a
        pre-signed one.

        Returns:
            The row's decision Select when there is one to decide, else the
            card's own container id -- never the Submit button.
        """
        if self._batch_phase == "finishing":
            return "chat-approval-card"
        if self._details_buttons:
            return next(iter(self._details_buttons)).id
        try:
            selects = self.query(".approval-row-decision")
        except Exception:
            return "chat-approval-card"
        for select in selects:
            if select.id:
                return select.id
        return "chat-approval-card"

    def focus_first_decision(self) -> None:
        """Move focus to this card's first undecided control.

        The single seam both review entry points use, so a third caller
        cannot reintroduce a focus target that commits on Enter.
        """
        if self._batch_phase == "finishing":
            self.focus()
            return
        if self._details_buttons:
            next(iter(self._details_buttons)).focus()
            return
        try:
            selects = list(self.query(".approval-row-decision"))
        except Exception:
            selects = []
        for select in selects:
            if not select.disabled and select.can_focus:
                select.focus()
                return
        # No rows to decide (card shown for a batch that has since resolved):
        # focus the card itself rather than an action button.
        try:
            self.focus()
        except Exception:
            pass

    class ApprovalDecided(Message):
        """Posted when the user submits per-row decisions for a pending batch.

        ``round_id`` (Task 9 fix round 1) is the id ``ConsoleChatController.
        request_mcp_approvals`` stamped onto the batch payload this card
        was built from (see ``set_batch``) -- ``ConsoleChatController.
        resolve_pending_approval`` uses it to resolve THIS exact round,
        never "whichever session happens to be active" (an async-message
        misattribution hazard fixed alongside this: `ApprovalDecided` can
        be delivered after a `switch_session` already moved the active
        session elsewhere). ``None`` when no round id was supplied (e.g.
        a test constructing this message directly).
        """

        def __init__(
            self,
            decisions: dict[str, str],
            *,
            round_id: str | None = None,
            denial_reasons: Mapping[str, object] | None = None,
        ) -> None:
            from tldw_chatbook.Agents.approval_provenance import ApprovalDecisions

            self.decisions = ApprovalDecisions(decisions, denial_reasons=denial_reasons)
            self.round_id = round_id
            super().__init__()

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize batch state before mount to avoid AttributeError in pre-mount calls."""
        super().__init__(*args, **kwargs)
        # Batch approval state (initialized here, not in on_mount, so pre-mount
        # calls like set_batch() or on_button_pressed() don't AttributeError).
        self._details_identity: DetailsIdentity | None = None
        self._review_keys: list[ApprovalActionButton] = []
        self._active_keys: ApprovalActionButton | None = None
        self._details_buttons: dict[ApprovalActionButton, ApprovalRowView] = {}
        self._details_page_index = 0
        self._details_area: TextArea | None = None
        self._rows_area: Vertical | None = None
        self._details_opener: ApprovalActionButton | None = None
        self._details: ApprovalDetailsController | None = None
        self._information_ready = False
        self._view_retired = False
        self._presentation_state: dict[str, Any] | None = None
        self._restore_details_scroll: tuple[float, float] | None = None
        self._batch_view: ApprovalBatchView | None = None
        self._draft: ApprovalDraft | None = None
        self._presentation_revision: int | None = None
        self._raw_reviewed: set[int] = set()
        self._options_open = False
        self._options_opener: ApprovalActionButton | None = None
        self._batch_row_counts: list[int] = []
        self._bulk_count = 0
        self._bulk_once_available = False
        self._batch_rows: list[Vertical] = []
        self._batch_base_headers: list[str] = []
        self._batch_generation = 0
        self._batch_submitted = False
        self._batch_names: list[str] = []
        self._batch_selects: list[Select] = []
        self._batch_reason_inputs: list[Input] = []
        self._batch_legal_values: list[list[str]] = []
        #: task-32278: each row's scope line, index-parallel to
        #: `_batch_selects`; re-rendered from
        #: `DECISION_SCOPE_COPY` on every `Select.Changed`.
        self._batch_scope_statics: list[Static] = []
        #: task-32282: index-parallel to `_batch_selects` -- whether that row
        #: is the reserved raw-shell row (`_is_raw_shell_row`).
        self._batch_is_raw_shell: list[bool] = []
        #: The current batch's fast-approval buttons (task-1234 review
        #: round 1), if any -- membership-guards `on_button_pressed`
        #: against a stale press the same way `_on_batch_row_select_
        #: changed` guards `self._batch_selects`. See `_submit_fast_
        #: decision`'s docstring for why this guard exists.
        self._batch_fast_buttons: list[Button] = []
        #: The currently-rendered batch's round id (Task 9 fix round 1),
        #: echoed back unchanged in `ApprovalDecided` on submit. `None`
        #: whenever no batch (or a caller that predates round ids) is
        #: showing.
        self._batch_round_id: str | None = None
        self._batch_phase = "approval"
        self._batch_calls_snapshot: list[dict[str, Any]] = []
        #: ADR-332 (task 5): the current batch's advisory summary (payload
        #: carriage on ``set_batch``, patchable in place via ``set_summary``
        #: for a matching round), re-rendered by ``_render_summary_line``.
        self._batch_summary: str | None = None
        #: TASK-32288: the current round's absolute deadline, a LOCAL
        #: `time.monotonic()` timestamp captured once in `set_batch` -- this
        #: card has no access to the controller's own auto-deny clock, so it
        #: counts down its own copy instead. `None` while no deadline is
        #: armed.
        self._deadline_at: float | None = None
        #: TASK-32288: the interval driving `_tick_deadline`, or `None` when
        #: no deadline is armed / the card is hidden -- `_stop_deadline_
        #: timer` is the only place that clears it, so a batch clear or
        #: re-arm can never leave a previous round's interval running.
        self._deadline_timer: Timer | None = None
        #: TASK-35028: the countdown copy `_render_deadline` last wrote into
        #: `#approval-deadline`, so the 1 s tick compares one string instead
        #: of repainting the height:auto row when M:SS has not moved.
        self._last_deadline_text: str | None = None
        # task-17500: the initial hide is CONSTRUCTION state, never deferred
        # mount work. This used to live in `on_mount` (`self.display =
        # False` plus a `call_after_refresh(_hide_batch_body)` for the batch
        # body) -- and on a real terminal the fresh Console screen's first
        # paint takes longer than the screen's 0.05s mount sync, so the
        # deferred hide landed AFTER `set_batch` had rendered a headless
        # round's card and unrendered it: the "Approval required"-and-
        # nothing-else pane the close-out live pass reproduced on both
        # headless paths. A hide applied here cannot race anything; the
        # batch body gets the same treatment in `compose`.
        self.display = False

    def compose(self) -> ComposeResult:
        yield Static("Approval required", id="approval-title")
        yield ApprovalSummary("", id="approval-request-summary", markup=False)
        yield Static(
            "Choices apply when you press Apply",
            id="approval-choices-hint",
            markup=False,
        )
        # TASK-1844: the countdown lives beside the title, not buried in a
        # row -- it applies to the whole batch and it decides for the user.
        deadline = Static("", id="approval-deadline", markup=False)
        deadline.display = False
        yield deadline
        # ADR-332 (task 5): the batch-level advisory summary line, built
        # hidden like the deadline above (task-17500 pattern -- see
        # __init__). markup=True because the dim/italic styling requires
        # markup; the payload text goes through rich's ``escape()`` before
        # it lands here, so brackets in model output cannot inject tags.
        summary = Static("", id="approval-summary", markup=True)
        summary.display = False
        yield summary
        # task-17500: built hidden, like the deadline above -- see __init__.
        batch_body = Container(id="approval-batch-body")
        batch_body.display = False
        with batch_body:
            with Vertical(id="approval-batch-rows"):
                panel = Vertical(id="approval-details-panel")
                panel.display = False
                with panel:
                    yield Static("", id="approval-details-status", markup=False)
                    yield TextArea(
                        "",
                        id="approval-details-page",
                        read_only=True,
                        soft_wrap=True,
                        compact=True,
                    )
                    with Horizontal(id="approval-details-navigation"):
                        for label, name in (
                            ("Previous", "previous"),
                            ("Next", "next"),
                            ("Close", "close"),
                        ):
                            button = ApprovalActionButton(
                                label, id=f"approval-details-{name}", compact=True
                            )
                            button.display = False
                            yield button
            yield Horizontal(id="approval-single-actions")
            yield Static("", id="approval-count-scope-summary", markup=False)
            with Horizontal(id="approval-batch-actions"):
                yield ApprovalActionButton(
                    "More options",
                    id="approval-more-options-batch",
                    classes="approval-more-options",
                )
                yield ApprovalActionButton(
                    "Allow all once",
                    id="approval-approve-all",
                    tooltip="Set every pending tool call's decision to Approve once.",
                )
                yield ApprovalActionButton(
                    "Apply",
                    id="approval-submit",
                    variant="primary",
                    tooltip="Apply each row's selected decision and resume the run.",
                )
                yield ApprovalActionButton(
                    "Deny all",
                    id="approval-deny-all",
                    tooltip="Set every pending tool call's decision to Deny.",
                )

    def _new_details_opener(
        self, key: str, generation: int, index: int
    ) -> list[Horizontal]:
        if self._batch_view is None or self._batch_phase == "finishing":
            return []
        row = next(
            (row for row in self._batch_view.rows if row.verdict_key == key), None
        )
        if row is None:
            return []
        opener = ApprovalActionButton(
            "Details",
            generation=generation,
            id=f"approval-details-open-{generation}-{index}",
            compact=True,
            classes="approval-details-open",
        )
        self._details_buttons[opener] = row
        keys = ApprovalActionButton(
            "Keys",
            id=f"approval-keys-{generation}-{index}",
            generation=generation,
            compact=True,
            tooltip="Enter keyboard review mode",
        )
        self._review_keys.append(keys)
        controls = [opener, keys]
        if row.authority.grant_domain == "profile":
            controls.append(
                ApprovalActionButton(
                    "Grants",
                    id=f"approval-grants-{generation}-{index}",
                    generation=generation,
                    compact=True,
                    tooltip="Review or revoke in MCP",
                )
            )
        return [Horizontal(*controls, classes="approval-review-tools")]

    def _current_details_identity(self) -> DetailsIdentity | None:
        identity = self._details_identity
        if (
            identity is None
            or self._batch_submitted
            or self._batch_view is None
            or self._view_retired
            or not self.is_attached
        ):
            return None
        if identity[:3] != (
            self._batch_round_id,
            self._presentation_revision or self._batch_view.revision,
            self._batch_generation,
        ):
            return None
        return identity

    def _open_details(
        self, opener: ApprovalActionButton, *, scroll_into_view: bool = True
    ) -> None:
        if self._batch_view is None or self._batch_round_id is None:
            return
        if self._details is None:
            from tldw_chatbook.UI.Console_Modules.approval_details import (
                ApprovalDetailsController,
            )

            self._details = ApprovalDetailsController(
                current_identity=lambda: self._current_details_identity(),
                spawn_worker=lambda work: self.run_worker(
                    work,
                    thread=True,
                    exclusive=True,
                    group="approval-details",
                    exit_on_error=False,
                ),
                post_page=lambda identity, page: self.app.call_from_thread(
                    self._details.deliver_page, identity, page
                ),
                paint_page=lambda page: self._paint_details_page(page),
                paint_loading=lambda: self._paint_details_loading(),
            )
        row = self._details_buttons[opener]
        self._details_opener = opener
        self._details_area = self.query_one("#approval-details-page", TextArea)
        self._details_page_index = 0
        self._details_identity = (
            self._batch_round_id,
            self._presentation_revision or self._batch_view.revision,
            self._batch_generation,
            row.verdict_key,
        )
        for button in self.query("#approval-details-navigation Button"):
            button.batch_generation = self._batch_generation
            button.details_identity = self._details_identity
            button.details_page_index = 0
            button.display = True
        self.query_one("#approval-details-panel").display = True
        if scroll_into_view:
            self.query_one("#approval-details-panel").scroll_visible()
        self._details.open(
            row,
            round_id=self._details_identity[0],
            revision=self._details_identity[1],
            generation=self._details_identity[2],
        )

    def _paint_details_loading(self) -> None:
        self.query_one("#approval-details-status", Static).update("Preparing details")
        self.query_one("#approval-details-page", TextArea).load_text("")
        for name in ("previous", "next"):
            self.query_one(f"#approval-details-{name}", Button).disabled = True

    def _paint_details_page(self, page: ApprovalDetailsPage) -> None:
        self._details_page_index = page.index
        for button in self.query("#approval-details-navigation Button"):
            button.details_identity = self._details_identity
            button.details_page_index = page.index
        area = self.query_one("#approval-details-page", TextArea)
        loaded_without_width = area.size.width == 0
        area.load_text(page.text)
        if self._restore_details_scroll is not None:
            x, y = self._restore_details_scroll
            self._restore_details_scroll = None
            identity = self._current_details_identity()
            generation = self._batch_generation
            state = self._presentation_state
            # A same-row/page reopen has the same identity but cancels this request.
            cancel = self._details._cancel

            def restore() -> None:
                if (
                    identity is not None
                    and identity == self._current_details_identity()
                    and generation == self._batch_generation
                    and page.index == self._details_page_index
                    and page.index == self._details._requested
                    and not cancel.is_set()
                    and area is self._details_area
                    and area.is_attached
                    and state is self._presentation_state
                    and (state is None or not state.get("retired"))
                ):
                    if loaded_without_width and area.size.width > 0:
                        # A fast page may beat Resize; rewrap this bounded capture
                        # at its real width before restoring the saved offset.
                        area.load_text(page.text)
                    area.scroll_to(x, y, animate=False, immediate=True)

            area.call_after_refresh(restore)
            self._restore_rows_scroll()
        continuation = (
            " · More content available" if page.has_more else " · End of arguments"
        )
        self.query_one("#approval-details-status", Static).update(
            f"Page {page.index + 1}{continuation}"
        )
        self.query_one("#approval-details-previous", Button).disabled = page.index == 0
        self.query_one("#approval-details-next", Button).disabled = not page.has_more

    def _close_details(self, *, restore_focus: bool = False) -> None:
        if self._details is not None:
            self._details.close()
        self._details_identity = None
        self._restore_details_scroll = None
        for button in self.query("#approval-details-navigation Button"):
            button.display = False
        try:
            self.query_one("#approval-details-panel").display = False
            self.query_one("#approval-details-page", TextArea).load_text("")
        except NoMatches:
            pass
        opener = self._details_opener
        self._details_opener = None
        if restore_focus:
            if (
                opener in self._details_buttons
                and opener.is_mounted
                and not opener.disabled
            ):
                opener.focus()
            else:
                self.focus_first_decision()

    def _defer_decisions(self, mounts: list[Any]) -> None:
        """Enable decisions only after this generation's facts mount and lay out."""
        generation = self._batch_generation
        controls = [*self._batch_fast_buttons, *self._batch_selects]
        controls.extend(self.query_one("#approval-batch-actions").query(Button))
        disabled = [(control, control.disabled) for control in controls]
        for control, _ in disabled:
            control.disabled = True

        def ready() -> None:
            if (
                generation != self._batch_generation
                or self._batch_submitted
                or self._view_retired
                or not self.is_attached
                or (
                    self._presentation_state is not None
                    and self._presentation_state.get("retired")
                )
            ):
                return
            self._information_ready = True
            for control, was_disabled in disabled:
                control.disabled = was_disabled
            self._restore_presentation()
            self._sync_control_layout()

        async def after_mount() -> None:
            for mount in mounts:
                await mount
            if generation == self._batch_generation and not self._view_retired:
                self.call_after_refresh(ready)

        self.run_worker(after_mount, group="approval-layout", exclusive=True)

    def _presentation_identity(self) -> tuple[str, str, str, int] | None:
        view = self._batch_view
        return (
            (view.session_id, view.run_id, view.round_id, view.revision)
            if view
            else None
        )

    def _save_presentation(self) -> None:
        state = self._presentation_state
        if (
            state is None
            or state.get("retired")
            or self._batch_submitted
            or not self._batch_view
            or not self._information_ready
        ):
            return
        area = self._details_area
        state.update(
            identity=self._presentation_identity(),
            draft=self._draft.snapshot() if self._draft else {},
            raw_reviewed=[self._batch_names[index] for index in self._raw_reviewed],
            options_open=self._options_open,
            details_key=self._details_identity[3] if self._details_identity else None,
            details_page=self._details_page_index,
            details_scroll=(area.scroll_x, area.scroll_y) if area else (0, 0),
            scroll=(self._rows_area.scroll_x, self._rows_area.scroll_y)
            if self._rows_area
            else (0, 0),
        )

    def _restore_presentation(self) -> None:
        state = self._presentation_state
        if not state or state.get("retired"):
            return
        if state.get("identity") != self._presentation_identity():
            state.clear()
            return
        if self._draft:
            self._draft.restore(state.get("draft", {}))
            choices = self._draft.snapshot()["choices"]
            for name, select in zip(
                self._batch_names, self._batch_selects, strict=False
            ):
                select.value = choices[name]
        self._raw_reviewed = {
            index
            for index, name in enumerate(self._batch_names)
            if name in state.get("raw_reviewed", [])
        }
        self._set_options_open(bool(state.get("options_open")))
        key = state.get("details_key")
        opener = next(
            (
                button
                for button, row in self._details_buttons.items()
                if row.verdict_key == key
            ),
            None,
        )
        if opener is not None:
            self._open_details(opener, scroll_into_view=False)
            self._restore_details_scroll = state.get("details_scroll", (0, 0))
            self._details.request_page(state.get("details_page", 0))
        else:
            self._restore_rows_scroll()

    def _restore_rows_scroll(self) -> None:
        state = self._presentation_state
        rows = self._rows_area
        generation = self._batch_generation

        def restore() -> None:
            if (
                rows is not None
                and rows.is_attached
                and not self._view_retired
                and generation == self._batch_generation
                and state is self._presentation_state
                and state is not None
                and not state.get("retired")
            ):
                rows.scroll_to(
                    *state.get("scroll", (0, 0)), animate=False, immediate=True
                )

        if rows is not None:
            rows.call_after_refresh(restore)

    def on_unmount(self) -> None:
        """Retain scalar presentation, then retire all detached preparation."""
        self._save_presentation()
        self._view_retired = True
        self._information_ready = False
        if self._details is not None:
            self._details.close()
        self._details_identity = None
        self._details_opener = None
        self._details_buttons.clear()
        self._review_keys.clear()
        self._active_keys = None
        self._details_area = None
        self._rows_area = None
        self._batch_view = None
        self._draft = None
        self._batch_calls_snapshot = []
        self._presentation_state = None
        self._options_opener = None
        self._restore_details_scroll = None
        self._stop_deadline_timer()

    def on_resize(self, event: Resize) -> None:
        """Reflow existing decision controls when the card changes size.

        Args:
            event: Textual's notification that the card's size changed.

        """
        self._sync_control_layout()

    def _sync_control_layout(self) -> None:
        # A hidden card lays out nothing; flipping its compact class would
        # restyle its whole subtree at every 34/35-row shell crossing (TASK-39132
        # hotfix). ``set_batch``'s ``ready()`` reflows the card once it shows.
        if not self.display or not self._batch_view:
            return
        try:
            actions = self.query_one("#approval-batch-actions", Horizontal)
        except NoMatches:
            return
        width = self.content_size.width
        count_summary = self.query_one("#approval-count-scope-summary", Static)
        fallback = False
        for button_id, label, short_label in (
            (
                "approval-approve-all",
                f"Allow all {self._bulk_count} once"
                if self._bulk_once_available
                else "Review individually",
                "Allow all once"
                if self._bulk_once_available
                else "Review individually",
            ),
            ("approval-deny-all", f"Deny all {self._bulk_count}", "Deny all"),
        ):
            button = actions.query_one(f"#{button_id}", Button)
            too_long = (
                button.display
                and width > 0
                and cell_len(label) + 2 + button.styles.gutter.width > width
            )
            button.label = short_label if too_long else label
            fallback = fallback or too_long
        submit = actions.query_one("#approval-submit", Button)
        if self.has_class("approval-single") and self._batch_selects:
            labels = {
                "approve_once": "Allow once",
                "approve_session": "Until Chatbook exits",
                "allow_matching": "Remember these inputs",
                "always_allow": "Remember this tool",
                "deny": "Deny",
            }
            submit.label = Text(
                "Apply " + labels.get(str(self._batch_selects[0].value), "decisions")
            )
        else:
            submit.label = "Apply decisions"
        text = (
            (
                f"Allow once: all {self._bulk_count} calls. Deny all: {self._bulk_count} calls."
                if self._bulk_once_available
                else f"Review each call. Deny all: {self._bulk_count} calls."
            )
            if fallback
            else ""
        )
        if not self.has_class("approval-single") and self._batch_selects:
            self._sync_batch_apply(submit)
            if self._draft:
                decisions = self._draft.summary(compact=True)
            else:
                allowed = sum(
                    count
                    for count, select in zip(
                        self._batch_row_counts, self._batch_selects, strict=False
                    )
                    if select.value != "deny"
                )
                scopes = " ".join(
                    dict.fromkeys(
                        DECISION_SCOPE_COPY.get(str(select.value), "")
                        for select in self._batch_selects
                    )
                )
                decisions = (
                    f"Allow {allowed} · Deny {self._bulk_count - allowed}. {scopes}"
                )
            text = f"{text}\n{decisions}" if text else decisions
        count_summary.update(text)
        count_summary.display = bool(text)
        buttons = [button for button in actions.query(Button) if button.display]
        row_buttons = [button for button in self._batch_fast_buttons if button.display]

        def required(controls: list[Button]) -> int:
            return sum(
                button.get_content_width(self.content_size, self.app.size)
                + button.styles.gutter.width
                + button.styles.margin.width
                for button in controls
            )

        stacked = width > 0 and width < max(required(buttons), required(row_buttons))
        self.set_class(stacked, "approval-stacked")
        self._apply_compact(stacked, buttons)

    def _apply_compact(self, stacked: bool, buttons: Iterable[Button]) -> None:
        """Compact when stacked or when the Console shell is ``-console-compact``."""
        compact = stacked or any(
            node.has_class("-console-compact") for node in self.ancestors
        )
        self.set_class(compact, _COMPACT_APPROVAL_CLASS)
        for button in buttons:
            button.compact = compact
        for select in self._batch_selects:
            select.compact = compact

    def _can_apply_batch(self) -> bool:
        if self._draft is not None:
            return self._draft.can_apply()
        return True

    def _sync_batch_apply(self, submit: Button) -> None:
        can_apply = self._can_apply_batch()
        if self._draft is not None or any(self._batch_is_raw_shell):
            submit.disabled = (
                not self._information_ready
                or self._batch_submitted
                or self._batch_phase == "finishing"
                or not can_apply
            )
        if self._options_open:
            hint = "Choices apply when you press Apply"
            if not can_apply:
                hint = (
                    "Review required. Select each shell choice, even to keep Deny."
                    if any(self._batch_is_raw_shell)
                    else "Review required. Select the remaining decisions."
                )
            if self._draft and (pending := self._draft.pending_reviews()):
                hint += f" {len(pending)} pending · row {pending[0] + 1}."
            self.query_one("#approval-choices-hint", Static).update(hint)

    # -- batch-approval API (task-5) -----------------------------------------

    def set_batch(
        self,
        calls: list[dict[str, Any]],
        *,
        timeout_seconds: float,
        round_id: str | None = None,
        phase: str = "approval",
        summary: str | None = None,
        view: ApprovalBatchView | None = None,
        presentation_revision: int | None = None,
        presentation_state: dict[str, Any] | None = None,
    ) -> None:
        """Render one row per unique ``llm_name`` in ``calls``.

        Synchronous throughout -- see the module docstring for why this
        cannot ``await``. Repeated resume-state syncs for one unchanged,
        identified round preserve its mounted controls. After the first
        ordinary one-row round is mounted, later ordinary rows with the same
        detail shape reuse its non-committing widgets; the Select and fast
        buttons remain generation-scoped. Other changed rounds, calls, or phases
        prune old rows via a fire-and-forget
        ``remove_children()`` (Textual 8.2.7 defers the actual detachment
        to the next event-loop tick -- see ``Widget.remove_children``'s
        ``AwaitRemove``/``App._prune``), while every new row gets an id
        tagged with a fresh, monotonically increasing generation number.
        That makes a still-pruning previous batch's ids structurally
        unable to collide with the incoming batch's ids, without this
        method ever needing to await the removal.

        Args:
            calls: This turn's pending tool calls.
            timeout_seconds: The round's configured approval timeout,
                surfaced on the card.
            round_id: The round's unique id (Task 9 fix round 1), stashed
                and echoed back verbatim in ``ApprovalDecided`` on submit
                so ``ConsoleChatController.resolve_pending_approval`` can
                resolve THIS exact round rather than guessing from
                whichever session happens to be active when the decision
                is delivered.
            summary: ADR-332 advisory batch summary carried by the
                payload, re-rendered on every remount.

        Raises:
            NoMatches: When the card's composed containers are not attached
                yet. Raised BEFORE any state is touched (task-17500): the
                production caller (``sync_task_resume_state``) swallows
                ``QueryError`` with no retry, so a ``set_batch`` that
                mutated ``display`` first would strand a visible,
                title-only card -- the same user-visible state as the
                mount-ordering bug, through a different writer.
        """
        normalized_phase = "finishing" if phase == "finishing" else "approval"
        if (
            round_id is not None
            and round_id == self._batch_round_id
            and normalized_phase == self._batch_phase
            and presentation_revision == self._presentation_revision
            and (
                (self._batch_view is not None and view is self._batch_view)
                or (
                    self._batch_view is None
                    and (view is None or normalized_phase == "finishing")
                    and calls == self._batch_calls_snapshot
                )
            )
        ):
            return

        # task-17500: all-or-nothing -- resolve every container this method
        # writes to before mutating anything, including the round-id stash.
        title = self.query_one("#approval-title", Static)
        batch_body = self.query_one("#approval-batch-body")
        rows_container = self.query_one("#approval-batch-rows", Vertical)
        single_actions = self.query_one("#approval-single-actions", Horizontal)
        batch_actions = self.query_one("#approval-batch-actions", Horizontal)
        self._save_presentation()
        self._rows_area = rows_container
        self._presentation_state = presentation_state
        self._information_ready = False
        self._close_details()
        self._review_keys = []
        self._active_keys = None
        self._details_buttons = {}
        self._batch_view = view if normalized_phase != "finishing" else None
        self._draft = None
        if self._batch_view is not None:
            from tldw_chatbook.UI.Console_Modules.approval_controls import ApprovalDraft

            self._draft = ApprovalDraft(view)
        self._presentation_revision = presentation_revision
        for selector in (
            "#approval-request-summary",
            "#approval-single-actions",
            "#approval-more-options-batch",
        ):
            self.query_one(selector).display = self._batch_view is not None
        for selector in ("#approval-choices-hint", "#approval-count-scope-summary"):
            self.query_one(selector).display = False
        self.remove_class(
            "approval-single", "approval-batch", "approval-compact", "approval-stacked"
        )
        self.query_one("#approval-approve-all").display = True
        self._raw_reviewed = set()
        self._options_open = False
        self._options_opener = None
        self.remove_class("approval-options-open")
        self.query_one("#approval-submit").display = True
        self._batch_generation += 1
        generation = self._batch_generation
        self._batch_submitted = False
        self._batch_round_id = round_id
        self._batch_phase = normalized_phase
        self._batch_calls_snapshot = (
            [] if self._batch_view is not None else deepcopy(calls)
        )
        finishing = self._batch_phase == "finishing"
        # A finishing card is status, not a decision form. Keep the existing
        # card container as its keyboard inspection target while every
        # decision control is disabled.
        self.can_focus = finishing
        title_text = (
            "Finishing — Stop will not cancel" if finishing else "Approval required"
        )
        if title.content != title_text:
            title.update(title_text)
        # ADR-332 (task 5): stash the payload-carried summary so any remount
        # re-renders it (a live `set_summary` patch is for THIS mount only).
        self._batch_summary = format_context_line(summary) if summary else None
        # TASK-1844/32288: surface the deadline AND keep it ticking -- see
        # `_render_deadline`'s docstring for why the remaining time is a
        # LOCAL `time.monotonic()` computation rather than a read-back of
        # the controller's own auto-deny clock. Every call that reaches
        # here (the unchanged-round guard above already returned for a mere
        # re-sync) is either a genuinely new/changed round or a clear, so
        # re-arming unconditionally is correct.
        try:
            deadline_static = self.query_one("#approval-deadline", Static)
        except NoMatches:
            deadline_static = None
        if deadline_static is not None:
            self._stop_deadline_timer()
            total = _coerce_timeout_total(timeout_seconds) if calls else 0
            self._deadline_at = time.monotonic() + total if total > 0 else None
            self._render_deadline(deadline_static)
        self._render_summary_line()
        if not calls:
            self.display = False
            self.can_focus = False
            batch_body.display = False
            self._batch_rows = []
            self._batch_base_headers = []
            self._batch_names = []
            self._batch_selects = []
            self._batch_reason_inputs = []
            self._batch_legal_values = []
            self._batch_scope_statics = []
            self._batch_fast_buttons = []
            self._batch_is_raw_shell = []
            return

        self.display = True
        batch_body.display = True
        # Hidden, the card skipped the shell's compact flips (TASK-39132
        # hotfix); take the class now, before the first frame and before the
        # controls below read it. ``ready()`` re-measures ``stacked``.
        if self._batch_view:
            self._apply_compact(False, batch_actions.query(Button))
        # task-1234 review round 1: a submit-shaped control (Submit, or
        # either fast button) disables itself right after a press to close
        # the double-submit window -- see `_disable_batch_submit_controls`.
        # A NEW batch must start every submitting control re-enabled,
        # otherwise a round whose PREDECESSOR was resolved via Submit would
        # render with a permanently-disabled Submit button.
        for button_id in (
            "#approval-more-options-batch",
            "#approval-approve-all",
            "#approval-submit",
            "#approval-deny-all",
        ):
            try:
                button = self.query_one(button_id, ApprovalActionButton)
                button.batch_generation = generation
                button.disabled = finishing
            except NoMatches:
                pass

        grouped = _collapse_pending_calls(calls)
        self._batch_row_counts = [int(entry.get("count", 1)) for entry in grouped]
        captured = (
            {row.verdict_key: row for row in view.rows} if self._batch_view else {}
        )
        for entry in grouped:
            key = str(entry.get("call_id", "") or entry.get("llm_name", ""))
            if key in captured:
                entry["_captured_options"] = captured[key].legal_decisions
        single_actions.remove_children()
        # Main also accepts older payloads without captured owner facts.
        # They retain the inline Select and staged Submit contract.
        enhanced = self._batch_view is not None
        single_call = len(calls) == 1 if enhanced else len(grouped) == 1
        if enhanced:
            self._prepare_actions(view, single_call)
        else:
            self._information_ready = True
            for selector, label in (
                ("#approval-approve-all", "Approve all"),
                ("#approval-submit", "Submit"),
                ("#approval-deny-all", "Deny all"),
            ):
                self.query_one(selector, Button).label = label
            if (
                single_call
                and not _is_raw_shell_row(grouped[0])
                and not rows_container.query(".approval-review-tools")
                and self._update_mounted_single_row(
                    grouped[0],
                    rows_container=rows_container,
                    generation=generation,
                    finishing=finishing,
                )
            ):
                return
        single_row = single_call
        base_headers = []
        names: list[str] = []
        selects: list[Select] = []
        reason_inputs: list[Input] = []
        legal_values: list[list[str]] = []
        rows: list[Vertical] = []
        scope_statics: list[Static] = []
        fast_buttons: list[Button] = []
        is_raw_shell: list[bool] = []
        for index, entry in enumerate(grouped):
            # The verdict key must match what the RUNTIME looks up, and it
            # looks up `call_id` first, then name. Emitting the name here
            # while grouping rows per call would give the user a per-call
            # decision the runtime then applies to every same-name call.
            names.append(str(entry.get("call_id", "") or entry.get("llm_name", "")))
            row_options = _options_for_row(entry)
            row_values = [value for _label, value in row_options]
            default_value = (
                _default_decision_for_row(entry, row_values)
                if row_values
                else "unavailable"
            )
            select = ApprovalChoice(
                row_options or [("No available decision", "unavailable")],
                generation=generation,
                row=captured.get(names[-1]),
                value=default_value,
                allow_blank=False,
                id=f"approval-row-decision-{generation}-{index}",
                classes="approval-row-decision",
                compact=self.has_class(_COMPACT_APPROVAL_CLASS),
            )
            select.disabled = finishing or not row_values
            selects.append(select)
            reason_input = self._new_reason_input(finishing=finishing)
            reason_inputs.append(reason_input)
            legal_values.append(row_values)
            base_header = (
                _captured_row_header(captured[names[-1]], entry)
                if names[-1] in captured
                else _format_row_header(entry)
            )
            base_headers.append(base_header)
            is_raw_shell.append(_is_raw_shell_row(entry))
            header_static = Static(
                base_header,
                markup=False,
                classes="approval-row-header",
            )
            # task-32278 AC#3: the badge's explanation is a line on the row,
            # directly under the header it explains, not a hover tooltip.
            reason_copy = format_approval_reason(entry)
            reason_children: list[Any] = (
                [
                    Static(
                        reason_copy,
                        markup=False,
                        classes="approval-row-reason",
                    )
                ]
                if reason_copy
                else []
            )
            # TASK-1846 AC#2: the controls are FIXED width (27 + 14 + 14 =
            # 55 cells), so sharing one line with the text left the arguments
            # 10 cells on an 80-column terminal -- `{"path":"~/` of
            # `{"path":"~/notes/secrets.md"}`. Since TASK-1861 the card offers
            # one decision per TARGET, so telling those apart IS the row's
            # job. Header, arguments and controls each get their own full
            # width line.
            #
            # Keeping the header BESIDE the controls was tried and is wrong:
            # in the Console's ~52-cell chat pane those fixed cells starve
            # the header to ONE cell, which wraps to nine lines and pushes the
            # arguments out of the card entirely -- worse than the layout it
            # replaced. Only a real terminal showed that; every mounted-widget
            # measurement at 80/120/212 looked fine.
            #
            # task-32278 added two more full-width lines to the same stack:
            # the reason line (under the header it explains) and the scope
            # line (under the controls it annotates).
            select.display = not enhanced
            control_children: list[Any] = [select]
            detail_children: list[Any]
            if _is_raw_shell_row(entry):
                full_command = entry.get("full_command")
                if not isinstance(full_command, str):
                    arguments = entry.get("arguments")
                    args = arguments if isinstance(arguments, Mapping) else {}
                    full_command = str(args.get("command", "") or "")
                detail_children = [
                    Static(
                        "Complete command:",
                        markup=False,
                        classes="approval-row-raw-label",
                    ),
                    TextArea(
                        _bounded_text(full_command, MAX_RAW_COMMAND_BYTES),
                        read_only=True,
                        show_line_numbers=False,
                        classes="approval-row-full-command",
                    ),
                    Static(
                        _raw_shell_metadata(entry),
                        markup=False,
                        classes="approval-row-raw-metadata",
                    ),
                    Static(
                        "DANGER: "
                        + _bounded_text(entry.get("warning"), _RAW_SHELL_COPY_LIMIT),
                        markup=False,
                        classes="approval-row-raw-warning",
                    ),
                    Static(
                        "Session scope: "
                        + _bounded_text(
                            entry.get("scope_notice"), _RAW_SHELL_COPY_LIMIT
                        ),
                        markup=False,
                        classes="approval-row-raw-scope",
                    ),
                ]
            else:
                args_preview = Static(
                    "" if names[-1] in captured else _summarize_row_arguments(entry),
                    markup=False,
                    classes="approval-row-args",
                )
                # Captured headers already show safe request facts. Originals are
                # serialized only by the Details worker; keep the reuse slot empty.
                args_preview.display = names[-1] not in captured
                detail_children = [args_preview]
            effect_copy = format_approval_effects(entry)
            if effect_copy:
                detail_children.append(
                    Static(
                        effect_copy,
                        markup=False,
                        classes="approval-row-effects",
                    )
                )
            # ADR-332 (task 5): the row's advisory context line, directly
            # below the details it annotates. markup=True because the
            # dim/italic styling requires markup; ``escape()`` neutralizes
            # bracket injection in the model-authored text. Rendered only
            # when the collapsed entry carries a non-empty rationale.
            context = format_context_line(entry.get("rationale"))
            if context:
                detail_children.append(
                    Static(
                        f"[dim italic]{CONTEXT_LABEL} {escape(context)}[/dim italic]",
                        markup=True,
                        id=f"approval-context-{generation}-{index}",
                    )
                )
            if single_row:
                fast_approve = ApprovalActionButton(
                    (
                        "Allow once"
                        if enhanced
                        else _RAW_APPROVE_ONCE_LABEL
                        if _is_raw_shell_row(entry)
                        else _APPROVE_ONCE_LABEL
                    ),
                    generation=generation,
                    id=f"approval-fast-approve-{generation}-{index}",
                    variant="primary",
                    compact=True,
                    classes=_FAST_APPROVE_CLASS,
                    tooltip=_FAST_APPROVE_TOOLTIP,
                )
                fast_deny = ApprovalActionButton(
                    _DENY_LABEL,
                    generation=generation,
                    id=f"approval-fast-deny-{generation}-{index}",
                    compact=True,
                    classes=_FAST_DENY_CLASS,
                    tooltip=_FAST_DENY_TOOLTIP,
                )
                fast_buttons.extend((fast_approve, fast_deny))
                fast_approve.disabled = finishing or "approve_once" not in row_values
                fast_deny.disabled = finishing or "deny" not in row_values
                more = ApprovalActionButton(
                    "More options",
                    generation=generation,
                    id=f"approval-more-options-{generation}",
                    compact=True,
                    classes="approval-more-options",
                )
                more.disabled = finishing
                if enhanced:
                    fast_buttons.append(more)
                else:
                    control_children.extend(fast_buttons)
            # One authoritative current-consent line precedes request previews.
            scope_static = Static(
                _captured_scope_copy(captured[names[-1]], default_value)
                if names[-1] in captured
                else DECISION_SCOPE_COPY.get(default_value, ""),
                markup=False,
                classes="approval-row-scope",
            )
            scope_statics.append(scope_static)
            withheld_scope = Static(
                captured[names[-1]].withheld_scope_copy
                if names[-1] in captured
                else "",
                markup=False,
                classes="approval-row-withheld-scope w-fill h-auto",
            )
            withheld_scope.display = False
            scope_children = (
                () if entry.get("scope_notice") and not enhanced else (scope_static,)
            )
            rows.append(
                Vertical(
                    header_static,
                    *scope_children,
                    *reason_children,
                    *detail_children,
                    *self._new_details_opener(names[-1], generation, index),
                    Horizontal(
                        *control_children,
                        classes="approval-row-controls",
                    ),
                    withheld_scope,
                    self._instructions_panel(reason_input, generation, index)
                    if enhanced
                    else Collapsible(
                        reason_input,
                        title="Reason if denied (optional)",
                        classes="deny-reason",
                    ),
                    id=f"approval-row-{generation}-{index}",
                    classes="approval-row",
                )
            )
        self._batch_names = names
        self._batch_selects = selects
        self._batch_reason_inputs = reason_inputs
        self._batch_legal_values = legal_values
        self._batch_scope_statics = scope_statics
        self._batch_base_headers = base_headers
        self._batch_rows = rows
        if enhanced and not single_call:
            fast_buttons.extend(
                (
                    self.query_one(
                        "#approval-more-options-batch", ApprovalActionButton
                    ),
                    self.query_one("#approval-approve-all", ApprovalActionButton),
                )
            )
        self._batch_fast_buttons = fast_buttons
        self._batch_is_raw_shell = is_raw_shell

        mounts = []
        if enhanced and single_call:
            mounts.append(single_actions.mount(*fast_buttons))
        rows_container.remove_children(".approval-row")
        if rows:
            mounts.append(rows_container.mount(*rows, before="#approval-details-panel"))
        if enhanced:
            self._defer_decisions(mounts)

    @staticmethod
    def _instructions_panel(field: Input, generation: int, index: int) -> Collapsible:
        discard = ApprovalActionButton(
            "Discard instructions",
            compact=True,
            generation=generation,
            id=f"approval-discard-{generation}-{index}",
            disabled=field.disabled,
        )
        discard.display = False
        return Collapsible(
            field,
            discard,
            title="Add instructions if denied",
            collapsed=True,
            classes="deny-reason",
        )

    @staticmethod
    def _new_reason_input(*, finishing: bool) -> Input:
        field = Input(
            placeholder="Sent to the agent only on denial",
            max_length=MAX_APPROVAL_DENIAL_REASON_CHARS,
            classes="form-input approval-row-denial-reason",
            tooltip="Optional user-authored reason sent to the model for this denied call.",
        )
        field.disabled = finishing
        return field

    @on(Collapsible.Toggled, ".deny-reason")
    def _show_discard_instructions(self, event: Collapsible.Toggled) -> None:
        """Reserve the same controls before and after the first typed character."""
        for button in event.control.query(ApprovalActionButton):
            button.display = not event.control.collapsed

    @on(Input.Changed, ".approval-row-denial-reason")
    def _show_denial_effect(self, event: Input.Changed) -> None:
        """Keep the destination visible after typing hides the placeholder."""
        if (
            not self._batch_view
            or event.input not in self._batch_reason_inputs
            or self._batch_submitted
        ):
            return
        panel = next(
            parent
            for parent in event.input.ancestors
            if isinstance(parent, Collapsible)
        )
        sending = bool(event.value.strip())
        panel.title = (
            "Send to agent if denied" if sending else "Add instructions if denied"
        )
        if self.has_class("approval-single"):
            for button in self._batch_fast_buttons:
                if button.has_class(_FAST_DENY_CLASS):
                    button.label = "Deny and send" if sending else _DENY_LABEL
                    self._sync_control_layout()
                    break

    def _denial_reasons(self) -> dict[str, str]:
        return {
            name: field.value
            for name, field in zip(
                self._batch_names, self._batch_reason_inputs, strict=True
            )
        }

    def _render_deadline(self, label: Static) -> None:
        """Render the countdown and keep it ticking while a deadline is armed.

        TASK-32288: re-renders `label` from `self._deadline_at` (this card's
        own local monotonic deadline -- never a value read back from the
        controller's clock), then arms a one-shot-per-round 1s interval to
        call itself again via `_tick_deadline`. Idempotent: called once from
        `set_batch` to arm/paint immediately, and once a second thereafter
        by the interval it starts.

        Args:
            label: The `#approval-deadline` Static.
        """
        if self._deadline_at is None:
            self._stop_deadline_timer()
            if self._last_deadline_text != "":
                self._last_deadline_text = ""
                label.update("")
            label.display = False
            return
        remaining = max(0.0, self._deadline_at - time.monotonic())
        text = format_approval_deadline(remaining)
        # TASK-35028: the tick fires once a second but the M:SS copy only
        # moves once a second; #approval-deadline is height:auto, so an
        # unchanged tick costs a compare instead of a repaint + layout.
        if text != self._last_deadline_text:
            self._last_deadline_text = text
            label.update(text)
        label.display = bool(text)
        if not text:
            # Reached (or already past) zero: stop, don't arm another tick.
            self._deadline_at = None
            self._stop_deadline_timer()
        elif self._deadline_timer is None:
            self._deadline_timer = self.set_interval(1.0, self._tick_deadline)

    def _tick_deadline(self) -> None:
        """One second of the armed countdown -- re-render, or stop if gone."""
        try:
            label = self.query_one("#approval-deadline", Static)
        except NoMatches:
            self._stop_deadline_timer()
            return
        self._render_deadline(label)

    def _stop_deadline_timer(self) -> None:
        """Stop this round's countdown interval, if one is running."""
        if self._deadline_timer is not None:
            self._deadline_timer.stop()
            self._deadline_timer = None

    def _prepare_actions(self, view: ApprovalBatchView, single_call: bool) -> None:
        """Present only the gestures supported by the captured request."""
        self.set_class(single_call, "approval-single")
        self.set_class(not single_call, "approval-batch")
        self.query_one("#approval-submit").display = False
        self.query_one("#approval-more-options-batch").display = not single_call
        self.query_one("#approval-approve-all").display = not single_call
        from tldw_chatbook.Chat.approval_presentation import batch_actions

        self._bulk_count = view.call_count
        self._request_text = (
            "Review the proposed action"
            if single_call
            else f"{view.call_count} requests · {batch_actions(view)}"
        )
        self.query_one("#approval-request-summary", Static).update(self._request_text)
        self._bulk_once_available = view.bulk_once
        self.query_one("#approval-deny-all", Button).disabled = not view.bulk_deny
        self.query_one("#approval-approve-all", Button).tooltip = (
            "Allow every call once."
            if view.bulk_once
            else "Review individual choices without submitting."
        )

    def _update_mounted_single_row(
        self,
        entry: Mapping[str, Any],
        *,
        rows_container: Vertical,
        generation: int,
        finishing: bool,
    ) -> bool:
        """Update the existing same-shape ordinary row, if one is mounted."""
        rows = [
            child
            for child in rows_container.children
            if isinstance(child, Vertical) and child.has_class("approval-row")
        ]
        if len(rows) != 1:
            return False
        row = rows[0]
        if not row.is_mounted or row.query(".approval-row-full-command"):
            return False

        try:
            header = row.query_one(".approval-row-header", Static)
            args = row.query_one(".approval-row-args", Static)
            row.query_one(".approval-row-decision", Select)
            # task-32278: always present on a row this method built, so a
            # row without one is a shape it does not own -- rebuild instead.
            scope_static = row.query_one(".approval-row-scope", Static)
        except NoMatches:
            return False
        controls = [
            child
            for child in row.children
            if isinstance(child, Horizontal)
            and child.has_class("approval-row-controls")
        ]
        if not controls:
            return False
        effect_widgets = list(row.query(".approval-row-effects"))
        reason_widgets = list(row.query(".approval-row-reason"))
        context_widgets = [
            widget
            for widget in row.query(Static)
            if (widget.id or "").startswith("approval-context-")
        ]

        effect_copy = format_approval_effects(entry)
        reason_copy = format_approval_reason(entry)
        context = format_context_line(entry.get("rationale"))
        if (
            bool(effect_copy) != (len(effect_widgets) == 1)
            or bool(reason_copy) != (len(reason_widgets) == 1)
            or bool(context) != (len(context_widgets) == 1)
        ):
            return False

        row_options = _options_for_row(entry)
        row_values = [value for _label, value in row_options]
        select = Select(
            row_options,
            value=_default_decision_for_row(entry, row_values),
            allow_blank=False,
            id=f"approval-row-decision-{generation}-0",
            classes="approval-row-decision",
        )
        select.disabled = finishing
        base_header = _format_row_header(entry)
        header.update(base_header)
        args.update(_summarize_row_arguments(entry))
        if effect_widgets:
            effect_widgets[0].update(effect_copy)
        if reason_widgets:
            reason_widgets[0].update(reason_copy)
        scope_static.update(DECISION_SCOPE_COPY.get(str(select.value), ""))
        if context_widgets:
            context_widgets[0].update(
                f"[dim italic]{CONTEXT_LABEL} {escape(context)}[/dim italic]"
            )
        row.remove_class("needs-decision")

        fast_approve = ApprovalActionButton(
            _APPROVE_ONCE_LABEL,
            generation=generation,
            id=f"approval-fast-approve-{generation}-0",
            variant="success",
            compact=True,
            classes=_FAST_APPROVE_CLASS,
            tooltip=_FAST_APPROVE_TOOLTIP,
        )
        fast_deny = ApprovalActionButton(
            _DENY_LABEL,
            generation=generation,
            id=f"approval-fast-deny-{generation}-0",
            variant="error",
            compact=True,
            classes=_FAST_DENY_CLASS,
            tooltip=_FAST_DENY_TOOLTIP,
        )
        fast_approve.disabled = finishing or "approve_once" not in row_values
        fast_deny.disabled = finishing or "deny" not in row_values
        replacement_controls = Horizontal(
            select,
            fast_approve,
            fast_deny,
            classes="approval-row-controls",
        )
        for old_controls in controls:
            old_controls.remove()
        self._batch_fast_buttons = [fast_approve, fast_deny]
        # task-32278: `mount` appends by default, which would leave the scope
        # line ABOVE the controls it annotates on every reused row.
        row.mount(replacement_controls, before=scope_static)

        self._batch_names = [str(entry.get("call_id", "") or entry.get("llm_name", ""))]
        self._batch_selects = [select]
        for old_details in row.query(".deny-reason"):
            old_details.remove()
        reason_input = self._new_reason_input(finishing=finishing)
        row.mount(
            Collapsible(
                reason_input,
                title="Reason if denied (optional)",
                collapsed=True,
                classes="deny-reason",
            )
        )
        self._batch_reason_inputs = [reason_input]
        self._batch_legal_values = [row_values]
        self._batch_rows = [row]
        self._batch_scope_statics = [scope_static]
        # This reuse path is never taken for a raw-shell row -- `set_batch`
        # only calls it when `not _is_raw_shell_row(grouped[0])` -- so the
        # flag is always False here.
        self._batch_is_raw_shell = [False]
        self._batch_base_headers = [base_header]
        return True

    def _render_summary_line(self) -> None:
        """Render the batch-level advisory summary line (ADR-090).

        Plain, dim/italic, visually subordinate to every machine-owned
        field; hidden entirely when there is nothing to show.
        """
        try:
            summary = self.query_one("#approval-summary", Static)
        except NoMatches:
            return
        text = self._batch_summary or ""
        if text:
            summary.update(f"[dim italic]{SUMMARY_LABEL} {escape(text)}[/dim italic]")
            summary.display = True
        else:
            summary.update("")
            summary.display = False

    def set_summary(self, round_id: str | None, text: str) -> None:
        """Patch ONLY the batch summary line for a matching round (ADR-090).

        Guarded by the card's current round id -- a late result from a
        prior round must never land on the current card -- and never
        re-runs ``set_batch``, so per-row Selects and in-progress decisions
        are untouched.

        Args:
            round_id: The approval round the summary belongs to; dropped
                unless it equals this card's current round id.
            text: The advisory summary text; clipped and control-stripped
                by ``format_context_line`` before rendering.
        """
        if round_id is None or self._batch_round_id != round_id:
            return
        self._batch_summary = format_context_line(text)
        self._render_summary_line()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        button_id = event.button.id or ""
        if not isinstance(event, ApprovalActionButton.Pressed):
            return
        event.stop()
        if (
            event.batch_generation != self._batch_generation
            or self not in event.button.ancestors
            or self._batch_submitted
            or self._batch_phase == "finishing"
            or not self._batch_names
        ):
            return
        if not self._batch_view and button_id in (
            "approval-approve-all",
            "approval-deny-all",
        ):
            self._set_all_batch_decisions(
                ("approve_once", "approve_session")
                if button_id == "approval-approve-all"
                else ("deny",)
            )
            return
        if button_id.startswith("approval-discard-"):
            panel = next(
                parent
                for parent in event.button.ancestors
                if isinstance(parent, Collapsible)
            )
            field = panel.query_one(Input)
            if field in self._batch_reason_inputs:
                field.value = ""
                panel.collapsed = True
                panel.children[0].focus()
        elif button_id.startswith("approval-keys-"):
            if event.button in self._review_keys and self._information_ready:
                self._enter_review(self._review_keys.index(event.button))
        elif button_id.startswith("approval-grants-"):
            from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen

            if self._view_retired or not self._information_ready:
                return
            self._save_presentation()
            self.post_message(NavigateToScreen("mcp", {"mode": "permissions"}))
        elif button_id.startswith("approval-details-open-"):
            if event.button in self._details_buttons:
                self._open_details(event.button)
        elif button_id.startswith("approval-details-"):
            if (
                self._current_details_identity() is None
                or event.details_identity != self._current_details_identity()
                or event.details_page_index != self._details_page_index
            ):
                return
            if button_id == "approval-details-close":
                self._close_details(restore_focus=True)
            elif button_id == "approval-details-previous":
                self._details.request_page(max(0, self._details_page_index - 1))
            elif button_id == "approval-details-next":
                self._details.request_page(self._details_page_index + 1)
        elif button_id == "approval-approve-all":
            event.stop()
            if self._bulk_once_available:
                self._commit_bulk("approve_once")
            else:
                self._set_options_open(True, event.button)
                pending = self._draft.pending_reviews() if self._draft else []
                choice = next(
                    (
                        self._batch_selects[i]
                        for i in pending
                        if not self._batch_selects[i].disabled
                    ),
                    next(
                        (
                            select
                            for select in self._batch_selects
                            if not select.disabled
                        ),
                        None,
                    ),
                )
                if choice is not None:
                    choice.focus()
        elif button_id == "approval-deny-all":
            event.stop()
            self._commit_bulk("deny")
        elif button_id.startswith("approval-more-options-"):
            if event.button in self._batch_fast_buttons:
                self._set_options_open(not self._options_open, event.button)
        elif button_id == "approval-submit":
            event.stop()
            self._submit_batch_decisions()
        elif button_id.startswith("approval-fast-approve-"):
            event.stop()
            # task-1234 review round 1: membership-guard against a STALE
            # button -- see `_submit_fast_decision`'s docstring for the
            # race this closes. `event.button` (not the id string) so this
            # matches by widget identity, the same way `_on_batch_row_
            # select_changed` guards `self._batch_selects`.
            if event.button in self._batch_fast_buttons:
                self._submit_fast_decision("approve_once")
        elif button_id.startswith("approval-fast-deny-"):
            event.stop()
            if event.button in self._batch_fast_buttons:
                self._submit_fast_decision("deny")

    def _enter_review(self, index: int) -> None:
        """Arm printable commands only on an explicitly selected Keys button."""
        button = self._review_keys[index]
        self._active_keys = button
        button.focus()
        single = self.has_class("approval-single")
        choices = self._batch_legal_values[index]
        hints = []
        if single and "approve_once" in choices:
            hints.append("a Allow once")
        if single and "deny" in choices:
            hints.append("d Deny")
        if not single:
            hints.append(f"↑↓ {index + 1}/{len(self._review_keys)}")
            if self._draft and self._draft.pending_reviews():
                hints.append("n Next pending")
        hints.extend(["i Details", "m Options", "e Instructions", "Esc Back"])
        self.query_one("#approval-request-summary", Static).update(" · ".join(hints))

    def _leave_review(self) -> None:
        self._active_keys = None
        self.query_one("#approval-request-summary", Static).update(self._request_text)

    def on_descendant_blur(self, event: events.DescendantBlur) -> None:
        if event.widget is self._active_keys:
            self._leave_review()

    def _review_command(self, key: str) -> bool:
        button = self._active_keys
        if (
            button is None
            or self.screen is not self.app.screen
            or not button.has_focus
            or button not in self._review_keys
            or button.batch_generation != self._batch_generation
            or self._batch_submitted
            or self._view_retired
            or not self._information_ready
        ):
            return False
        index = self._review_keys.index(button)
        if key in ("up", "down"):
            step = 1 if key == "down" else -1
            self._enter_review((index + step) % len(self._review_keys))
        elif key == "n" and self._draft and (pending := self._draft.pending_reviews()):
            self._enter_review(next((i for i in pending if i > index), pending[0]))
        elif key in ("a", "d") and self.has_class("approval-single"):
            self._leave_review()
            self._submit_fast_decision("approve_once" if key == "a" else "deny")
        elif key == "m":
            self._leave_review()
            self._set_options_open(True, button)
            self._batch_selects[index].focus()
        elif key == "i":
            self._leave_review()
            self._open_details(list(self._details_buttons)[index])
        elif key == "e":
            self._leave_review()
            field = self._batch_reason_inputs[index]
            panel = next(
                parent for parent in field.ancestors if isinstance(parent, Collapsible)
            )
            panel.collapsed = False

            def focus_instructions() -> None:
                if (
                    field in self._batch_reason_inputs
                    and field.is_mounted
                    and not self._batch_submitted
                ):
                    field.focus()

            self.call_after_refresh(focus_instructions)
        elif key == "escape":
            self._leave_review()
        else:
            return False
        return True

    def on_key(self, event: Key) -> None:
        if (
            self._batch_view
            and event.key == "escape"
            and self.app.focused in self._batch_reason_inputs
        ):
            field = self.app.focused
            panel = next(
                parent for parent in field.ancestors if isinstance(parent, Collapsible)
            )
            panel.collapsed = True
            panel.children[0].focus()
            event.stop()
            event.prevent_default()
            return
        if self._review_command(event.key):
            event.stop()
            event.prevent_default()
            return
        if event.key == "escape" and self._details_identity is not None:
            event.stop()
            event.prevent_default()
            self._close_details(restore_focus=True)
            return
        if event.key == "escape" and self._options_open:
            event.stop()
            event.prevent_default()
            self._set_options_open(False)
            opener = self._options_opener
            if (
                opener in self._batch_fast_buttons
                and opener.batch_generation == self._batch_generation
                and opener.is_mounted
                and not self._batch_submitted
                and self._batch_phase != "finishing"
            ):
                opener.focus()
            else:
                self.focus_first_decision()

    def _set_options_open(
        self, opened: bool, opener: ApprovalActionButton | None = None
    ) -> None:
        """Expose staged scopes without changing a choice or deliberate-review state."""
        if opener is not None:
            self._options_opener = opener
        self._options_open = opened
        self.set_class(opened, "approval-options-open")
        for select in self._batch_selects:
            select.display = opened
        for withheld_scope in self.query(".approval-row-withheld-scope"):
            withheld_scope.display = opened and bool(withheld_scope.content)
        self.query_one("#approval-submit").display = opened
        if not self.has_class("approval-single"):
            self.query_one("#approval-approve-all").display = not opened
            self.query_one("#approval-choices-hint").display = opened
        self._sync_control_layout()

    def _commit_bulk(self, decision: str) -> None:
        if not self._information_ready or self._view_retired or not self.is_attached:
            return
        if decision == "approve_once" and (
            any(self._batch_is_raw_shell)
            or any(decision not in values for values in self._batch_legal_values)
            or (self._batch_view is not None and not self._batch_view.bulk_once)
        ):
            return
        if any(decision not in values for values in self._batch_legal_values):
            return
        for index, (name, select) in enumerate(
            zip(self._batch_names, self._batch_selects, strict=False)
        ):
            select.value = decision
            self._raw_reviewed.add(index)
            if self._draft:
                self._draft.stage(name, decision, deliberate=True)
        self._submit_batch_decisions()

    @on(ApprovalChoice.Deliberate)
    def _review_choice(self, event: ApprovalChoice.Deliberate) -> None:
        if (
            event.generation != self._batch_generation
            or not self._information_ready
            or event.select not in self._batch_selects
            or self._batch_submitted
            or self._batch_phase == "finishing"
        ):
            return
        index = self._batch_selects.index(event.select)
        self._raw_reviewed.add(index)
        if self._draft:
            self._draft.stage(
                self._batch_names[index], str(event.select.value), deliberate=True
            )
        if self._options_open and not self.has_class("approval-single"):
            self._sync_control_layout()

    def _mark_row_needs_decision(self, row: Vertical, base_header: str) -> None:
        """Flag ``row`` as needing an explicit decision -- class AND text.

        TASK-1845: colour is never the only carrier of state, so the
        ``needs-decision`` CSS class (border/tint) is paired with a
        ``NEEDS_DECISION_PREFIX`` on the header Static itself.
        """
        row.add_class("needs-decision")
        try:
            header = row.query_one(".approval-row-header", Static)
        except NoMatches:
            return
        header.update(f"{NEEDS_DECISION_PREFIX}{base_header}")

    def _clear_row_needs_decision(self, row: Vertical, base_header: str) -> None:
        """Clear a needs-decision flag -- class AND text -- back to normal."""
        row.remove_class("needs-decision")
        try:
            header = row.query_one(".approval-row-header", Static)
        except NoMatches:
            return
        header.update(base_header)

    def _set_all_batch_decisions(self, candidates: tuple[str, ...]) -> None:
        """Bulk-set every row to the first of ``candidates`` that row legally offers.

        A narrowed row (task-5's per-row ``options``) may not offer every
        bulk target -- assigning a value outside a ``Select``'s own option
        list raises Textual's ``InvalidSelectValueError``. ``candidates`` is
        a preference order (e.g. "Approve all" prefers ``approve_once``,
        falling back to ``approve_session`` -- both are approvals, so
        falling back between them is honest); a row that legally offers
        none of ``candidates`` is left on its current value rather than
        crashing or silently doing nothing useful.

        task-32282: the raw-shell row is a second, deliberate reason to
        skip -- its options legally INCLUDE ``approve_once`` (it is a real
        per-call choice), so the legality check alone would happily bulk-
        approve it right along with every ordinary row, defeating its
        Deny-by-default posture (`_default_decision_for_row`). "Approve
        all" must never move it off Deny; only an explicit per-row choice
        (or "Deny all", which the row already legally offers) may.

        A row left untouched this way is otherwise visually identical to a
        row nobody has looked at yet, so it gets `_mark_row_needs_decision`
        -- a ``needs-decision`` class on its row container AND a text
        prefix on its header (TASK-1845: colour is never the only carrier
        of state). A row that DOES receive a bulk value has both cleared,
        so a stale flag from an earlier bulk press (e.g. "Approve all"
        skipped it, then "Deny all" successfully set it) never lingers.
        """
        for select, legal_values, row, is_raw_shell, base_header in zip(
            self._batch_selects,
            self._batch_legal_values,
            self._batch_rows,
            self._batch_is_raw_shell,
            self._batch_base_headers,
        ):
            applied = False
            if not (is_raw_shell and "approve_once" in candidates):
                for candidate in candidates:
                    if candidate in legal_values:
                        select.value = candidate
                        applied = True
                        break
            if applied:
                self._clear_row_needs_decision(row, base_header)
            else:
                self._mark_row_needs_decision(row, base_header)

    @on(Select.Changed)
    def _on_batch_row_select_changed(self, event: Select.Changed) -> None:
        """Track a row's chosen decision: its draft stage and scope line.

        The only ``Select`` widgets under this card are the per-row batch
        decision selects, so no id/class scoping is needed on the
        decorator -- membership in ``self._batch_selects`` is enough to
        identify "one of our rows."
        This does not stop the event: nothing else in this widget handles
        ``Select.Changed`` today, and it must keep bubbling exactly as it
        did before this handler existed (``TldwCli.on_select_changed`` in
        ``app.py`` filters by ``select.id``, which these rows never set, so
        it already ignores them).
        """
        select = event.select
        if select not in self._batch_selects:
            return
        index = self._batch_selects.index(select)
        if not self._batch_view:
            self._clear_row_needs_decision(
                self._batch_rows[index], self._batch_base_headers[index]
            )
        if self._draft and not self._batch_submitted:
            self._draft.stage(
                self._batch_names[index], str(event.value), deliberate=False
            )
        # task-32278 AC#2: the scope line describes the CURRENT choice.
        if index < len(self._batch_scope_statics):
            self._batch_scope_statics[index].update(
                _captured_scope_copy(self._batch_view.rows[index], str(event.value))
                if self._batch_view
                else DECISION_SCOPE_COPY.get(str(event.value), "")
            )
        self._sync_control_layout()

    def _disable_batch_submit_controls(self) -> None:
        """Disable this round's submitting controls right after a press.

        task-1234 review round 1: Submit and both fast buttons each
        resolve the ENTIRE round with one press. Before this, a second
        click landing in the brief window before the round's teardown
        (the next ``set_batch``/hide) would post a SECOND ``ApprovalDecided``
        for a round that may already be resolved -- safe only incidentally,
        by whatever the controller does with a duplicate resolution, not by
        anything this widget guaranteed. Disabling immediately, rather than
        waiting on a re-render, closes that window directly. ``set_batch``
        re-enables ``#approval-submit`` (and repopulates
        ``self._batch_fast_buttons`` with fresh, enabled buttons) at the
        start of every new round, so this is never a permanent lockout.
        """
        self._batch_submitted = True
        if self._presentation_state is not None:
            self._presentation_state.clear()
            self._presentation_state["retired"] = True
        self._close_details()
        for opener in self._details_buttons:
            opener.disabled = True
        try:
            self.query_one("#approval-title", Static).update("Applying")
        except NoMatches:
            pass
        for select in self._batch_selects:
            select.disabled = True
        for reason_input in self._batch_reason_inputs:
            reason_input.disabled = True
        for button in self._batch_fast_buttons:
            button.disabled = True
        for button_id in (
            "approval-submit",
            "approval-approve-all",
            "approval-deny-all",
        ):
            try:
                self.query_one(f"#{button_id}", Button).disabled = True
            except NoMatches:
                pass

    def _submit_batch_decisions(self) -> None:
        if (
            self._batch_submitted
            or not self._information_ready
            or self._view_retired
            or not self.is_attached
            or self._batch_phase == "finishing"
            or not self._batch_names
        ):
            return
        if not self._can_apply_batch():
            return
        decisions = {
            name: select.value
            for name, select in zip(
                self._batch_names, self._batch_selects, strict=False
            )
        }
        if self._draft:
            for name, decision in decisions.items():
                self._draft.stage(name, str(decision), deliberate=False)
            decisions = self._draft.submit_map()
            if not decisions:
                return
        if any(
            str(select.value) not in legal
            for select, legal in zip(
                self._batch_selects, self._batch_legal_values, strict=False
            )
        ):
            return
        self._disable_batch_submit_controls()
        self.post_message(
            self.ApprovalDecided(
                decisions,
                round_id=self._batch_round_id,
                denial_reasons=self._denial_reasons(),
            )
        )

    def _submit_fast_decision(self, decision: str) -> None:
        """Single-row fast path (task-1234/F5): resolve without touching Selects.

        Only ever reachable when ``set_batch`` rendered exactly one row
        (the fast buttons are gated on ``single_row`` there) AND the
        pressed button is still a member of ``self._batch_fast_buttons``
        (``on_button_pressed``'s guard, task-1234 review round 1) -- so
        ``self._batch_names[0]`` is unambiguously THIS round's row. Without
        that membership guard, a fire-and-forget ``remove_children()`` (see
        ``set_batch``'s docstring) leaves a stale-generation button mounted
        and clickable for one event-loop tick after a NEW batch supersedes
        it; pressing it would otherwise resolve the NEW round using
        whatever ``self._batch_names``/``self._batch_round_id`` the newer
        ``set_batch`` call just overwrote them with -- silently deciding a
        tool call the user never reviewed. ``round_id`` alone does not
        catch this: ``set_batch`` overwrites ``_batch_round_id`` wholesale
        on every call, so an old and a new round's messages are not
        distinguishable by id at this layer.

        Posts the SAME ``ApprovalDecided`` message, through the SAME
        ``round_id``, as ``_submit_batch_decisions`` -- no new resolution
        seam; ``ConsoleChatController.resolve_pending_approval`` cannot
        tell this apart from a normal Select+Submit round trip.

        Args:
            decision: The verdict to submit. Only ever ``"approve_once"``
                or ``"deny"`` (the two call sites in ``on_button_pressed``)
                -- a fast click can never grant ``"approve_session"``/
                ``"always_allow"``; those stay reachable only through the
                row's own Select + Submit.
        """
        if (
            self._batch_submitted
            or not self._information_ready
            or self._view_retired
            or not self.is_attached
            or self._batch_phase == "finishing"
            or not self._batch_names
        ):
            return
        if decision not in self._batch_legal_values[0]:
            return
        self._disable_batch_submit_controls()
        self.post_message(
            self.ApprovalDecided(
                {self._batch_names[0]: decision},
                round_id=self._batch_round_id,
                denial_reasons=self._denial_reasons(),
            )
        )
