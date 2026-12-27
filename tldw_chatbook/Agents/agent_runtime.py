"""Pure agent control loop + fence-first text tool protocol.

Intended to carry no Textual, app, DB, or I/O imports, but importing it does
not meet that today. A fresh `import tldw_chatbook.Agents.agent_runtime` loads
`textual`, `httpx` and `sqlite3` plus ~200 tldw_chatbook modules (`config`,
`DB.ChaChaNotes_DB`, `Chat` and its `__init__`, `LLM_Calls`, `RAG_Search`,
`Library`). The chains: `EPHEMERAL_ORIGIN_KEY` from
`Chat.console_project_instructions` (httpx; runs `Chat/__init__`);
provider-type imports from `Chat`; and `project_instruction_runtime` ->
`tool_catalog`. `Tests/Architecture/test_agent_runtime_import_footprint.py` pins
that set so it can only shrink; full purity is TASK-36944.10.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import deque
from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Literal

if TYPE_CHECKING:
    from .fallback_chain import FallbackRuntime

from loguru import logger

from tldw_chatbook.Provider_Contract.provider_continuation import (
    EPHEMERAL_ORIGIN_KEY,
    RUN_HOOK_CONTEXT_ORIGIN,
    ContinuationRestoreTarget,
    ContinuationCall,
    ContinuationRound,
    ContinuationResult,
    ProviderContinuationCheckpoint,
    dump_provider_continuation_json,
    transition_provider_call,
    validate_continuation_restore,
)
from tldw_chatbook.model_capabilities import (
    moonshot_model_returns_reasoning_content,
)

# ADR-097 boot ratchet: deferred off the boot path (loads on first use). The
# retry/fallback/projection helpers are loop-only dependencies, imported
# inside `_recover_model_failure`; `FallbackRuntime` appears here only as
# a string annotation on `LoopDeps.fallback`.
from .agent_models import (
    LIST_PEER_AGENTS_TOOL_NAME,
    MESSAGE_TOOL_NAMES,
    SCOPED_FOLDER_TOOL_NAMES,
    READ_AGENT_MESSAGES_TOOL_NAME,
    REPORT_TO_SUPERVISOR_TOOL_NAME,
    SEND_TO_PEER_TOOL_NAME,
    CHECK_AGENTS_TOOL_NAME,
    PluginContextText, carry_plugin_context, special_tool_session_refusal,
    DENIAL_USER_TAIL,
    DISCARD_AGENT_WORKTREE_TOOL_NAME,
    EMERGENCY_STOP_USER_TAIL,
    FENCE_TOOL_RESULT_PREFIX,
    FIND_TOOLS_NAME,
    FORK_CHAT_TOOL_NAME,
    INSTALL_SKILL_TOOL_NAME,
    MERGE_AGENT_WORKTREE_TOOL_NAME,
    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
    LOAD_TOOLS_NAME,
    LOOP_DETECTION_N,
    MAX_LOOP_PERIOD,
    NEW_CHAT_TOOL_NAME,
    RUN_CANCELLED,
    RUN_DONE,
    RUN_ERROR,
    RUN_LOG_SLICE_TOOL_NAME,
    RUN_LOG_STATS_TOOL_NAME,
    RUN_SKILL_SCRIPT_TOOL_NAME,
    RUN_STUCK,
    SEARCH_RUN_LOG_TOOL_NAME,
    SEND_TO_AGENT_TOOL_NAME,
    SKILL_FILE_TOOL_NAME,
    SPAWN_TOOL_NAME,
    STEP_ERROR,
    STEP_MODEL,
    STEP_MODEL_CANCELLED,
    STEP_MODEL_ERROR,
    STEP_MODEL_REQUEST_STARTED,
    STEP_MODEL_RESPONSE_COMPLETED,
    STEERING_SOURCE_REDIRECT,
    STEP_APPROVAL_APPROVED,
    STEP_APPROVAL_DENIED,
    STEP_APPROVAL_REQUESTED,
    STEP_APPROVAL_REVOKED,
    STEP_SPAWN,
    STEP_STEERING,
    STEP_TOOL_CALL,
    STEP_TOOL_CANCELLED,
    STEP_TOOL_EXECUTION_STARTED,
    STEP_TOOL_FAILED,
    STEP_TOOL_PROPOSED,
    STEP_TOOL_RESULT,
    STEP_TOOL_SUCCEEDED,
    STEP_TOOL_TIMED_OUT,
    TOOL_OUTCOME_BLOCKED,
    TOOL_OUTCOME_FAILED,
    TOOL_OUTCOME_SUCCESS,
    TOOL_OUTCOME_CANCELLED,
    TOOL_OUTCOME_TIMEOUT,
    TRACE_STEP_INDEX_BASE,
    WAIT_AGENTS_TOOL_NAME,
    AgentConfig,
    AgentStep,
    ContinuationEventContext,
    FinalContinuation,
    ModelTurn,
    ProviderContinuationEvent,
    RunOutcome,
    RunTerminationReason,
    SpawnAdmissionRefusal,
    SpawnAdmissionReplay,
    ToolBatchReady,
    ToolCall,
    ToolCallExecuting,
    ToolCallFinished,
    ToolLoadSelection,
    ToolProjectionAudience,
    ToolRecordProjection,
    ToolResult,
    ToolReviewDecision,
    ToolReviewValue,
    ToolSchema,
    default_tool_record_projection,
    failed_tool_record_projection,
    format_steering_message,
    normalize_rationale,
    normalize_tool_review,
    with_preamble_rationale,
)
from .project_instruction_runtime import (
    PROJECT_INSTRUCTION_ROW_KEY,
    InstructionChainPayloadState,
    InstructionDeliveryReceipt,
    build_project_instruction_deferral_rows,
)
from .run_context import use_tool_call_id


def _utc_now() -> datetime:
    """Return the UTC wall clock used to stamp durable agent steps."""
    return datetime.now(timezone.utc)


def safe_utc_timestamp(wall_clock: Callable[[], datetime]) -> str:
    """Read an injected wall clock without making step capture load-bearing."""
    try:
        value = wall_clock()
        if not isinstance(value, datetime):
            raise TypeError("wall clock must return datetime")
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("wall clock must return an aware datetime")
        return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    except Exception:  # noqa: BLE001 — timestamp capture is best-effort
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


FENCE_OPEN = "```tool_call"
_FENCE_CLOSE = "```"
_TAG_LINE_END = re.compile(r"[^\S\n]*\n")  # the parser's rule: whitespace, then LF
TAG_PADDING = re.compile(r"[^\S\r\n]*")  # StreamGate's, and the cut-off fence's:
_OPEN_TAG_END = re.compile(TAG_PADDING.pattern + r"+(?=[\r\n]|\Z)")  # then a line end
_NEXT_TAG = re.compile(re.escape(FENCE_OPEN) + _OPEN_TAG_END.pattern)
_SPACE = re.compile(r"\s*")  # what str.strip() takes from around a fence's body
_DECODER = json.JSONDecoder()

STREAM_TOOL_CALL = "tool_call"
STREAM_TEXT = "text"
STREAM_UNDECIDED = "undecided"


def _noop_provider_continuation(event: ProviderContinuationEvent) -> None:
    """Preserve legacy callers that never opt into provider continuation."""


@dataclass(frozen=True, slots=True)
class ToolBatchPreparation:
    """Typed result of preparing one complete tool-call batch."""

    status: Literal["proceed", "retry_with_context"]
    ephemeral_rows: tuple[Mapping[str, Any], ...] = ()
    delivery_receipt: InstructionDeliveryReceipt | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "ephemeral_rows", tuple(self.ephemeral_rows))
        except TypeError as error:
            raise ValueError("invalid tool batch preparation") from error
        if self.status == "proceed":
            if self.ephemeral_rows or self.delivery_receipt is not None:
                raise ValueError("proceed preparation cannot carry context")
            return
        if (
            self.status != "retry_with_context"
            or not self.ephemeral_rows
            or self.delivery_receipt is None
        ):
            raise ValueError("retry preparation requires rows and a receipt")
        row_keys = tuple(
            row.get(PROJECT_INSTRUCTION_ROW_KEY) for row in self.ephemeral_rows
        )
        if row_keys != self.delivery_receipt.row_keys or any(
            row.get(EPHEMERAL_ORIGIN_KEY) != "project_instructions"
            for row in self.ephemeral_rows
        ):
            raise ValueError("instruction receipt does not match context rows")


def parse_fenced_tool_call(text: str) -> ToolCall | None:
    """Parse a response whose FIRST non-whitespace content is a tool fence.

    Args:
        text: The full model response text to inspect.

    Returns:
        The parsed ``ToolCall`` if the leading fence is a well-formed
        ```tool_call`` block containing JSON with a string ``name`` and an
        ``arguments`` object; ``None`` for anything malformed (never
        raises).
    """
    stripped = text.lstrip()
    if not stripped.startswith(FENCE_OPEN):
        return None
    # The character right after FENCE_OPEN must end the tag line (only
    # whitespace may follow before the newline). Otherwise this is a
    # look-alike tag such as ```tool_calls or ```tool_call_schema, not a
    # real fence, and must not be parsed as a tool call.
    line = _TAG_LINE_END.match(stripped, len(FENCE_OPEN))
    return None if line is None else _close_fence(stripped, line.end())[1]


def _close_fence(text: str, start: int) -> tuple[int, ToolCall | None]:
    """Close the fence whose body starts at ``start``: ``(end, call)``.

    PR #4418 review: the body's JSON is decoded before its close is sought, so
    backticks inside a string argument (a code block being written) do not end
    the fence. ``end`` is just past the close, or -1 for a fence that never
    closes: its JSON runs out with the text (a reply cut off mid-call), or no
    close follows. ``call`` is set only for a body that is one JSON value the
    parser takes, with nothing but whitespace between it and its close.
    """
    begin = _past_space(text, start)
    # The decode stops by the next tag line's end (no JSON string holds a raw
    # line end, and a backtick outside one fails), so it reads only that far:
    # a decode error counts the lines before it, quadratic over a whole reply.
    ahead = _NEXT_TAG.search(text, begin)
    body = text[begin : ahead.end() + 1] if ahead else text[begin:]
    try:
        payload, stop = _DECODER.raw_decode(body)
    except json.JSONDecodeError as error:
        if error.msg.startswith("Unterminated string"):  # it ran out mid-string
            return -1, None
        stop = error.pos
    except (RecursionError, ValueError):  # TASK-48414: too deep; or an int too long
        stop = 0
    else:
        close = _past_space(text, begin + stop)
        if text.startswith(_FENCE_CLOSE, close):
            return close + len(_FENCE_CLOSE), _tool_call_from(payload, body[:stop])
    close = text.find(_FENCE_CLOSE, begin + stop)
    return (-1 if close == -1 else close + len(_FENCE_CLOSE)), None


def _past_space(text: str, pos: int) -> int:
    match = _SPACE.match(text, pos)  # always matches; the check is for mypy
    return match.end() if match else pos


def _tool_call_from(payload: Any, raw: str) -> ToolCall | None:
    """The call a fence body decoded to ``payload`` from ``raw`` names, or None."""
    if not isinstance(payload, dict):
        return None
    name = payload.get("name")
    args = payload.get("arguments", {})
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        return None
    raw_arguments = ""
    decoder = json.JSONDecoder()
    try:
        cursor = 1
        while cursor < len(raw):
            while cursor < len(raw) and (raw[cursor].isspace() or raw[cursor] == ","):
                cursor += 1
            if cursor >= len(raw) or raw[cursor] == "}":
                break
            key, cursor = decoder.raw_decode(raw, cursor)
            while cursor < len(raw) and raw[cursor].isspace():
                cursor += 1
            if raw[cursor] != ":":
                return None
            cursor += 1
            while cursor < len(raw) and raw[cursor].isspace():
                cursor += 1
            value_start = cursor
            _value, cursor = decoder.raw_decode(raw, cursor)
            if key == "arguments":
                raw_arguments = raw[value_start:cursor]
    except (IndexError, TypeError, ValueError):
        return None
    call_id = payload.get("call_id", "")
    if not isinstance(call_id, str):
        return None
    # ADR-332: an optional explicit rationale key; wrong-typed values are
    # ignored, never fatal -- the call itself must still parse.
    rationale = payload.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = ""
    return ToolCall(
        name=name,
        args=args,
        call_id=call_id,
        raw_arguments=raw_arguments,
        rationale=normalize_rationale(rationale),
    )


def split_visible_text_and_tool_call(text: str) -> tuple[str, ToolCall | None]:
    """Handle a disobedient mid-stream fence: visible prefix + parsed call.

    No fence, or a fence that does not parse → the full text stays visible
    and the call is None.

    A look-alike tag (```tool_calls, ```tool_call_schema, ...) that merely
    starts with FENCE_OPEN does not parse, so scan forward past it to see
    if a real fence follows later in the text.

    Args:
        text: The full model response text to inspect.

    Returns:
        A ``(visible_text, tool_call)`` tuple. If no fence is found, or a
        fence is found but does not parse, ``visible_text`` is the full
        input and ``tool_call`` is ``None``. Otherwise ``visible_text`` is
        the text preceding the fence (right-stripped) and ``tool_call`` is
        the parsed call.
    """
    for idx, _end, call in _parsed_fences(text):
        return text[:idx].rstrip(), call
    return text, None


def _parsed_fences(text: str) -> Iterator[tuple[int, int, ToolCall]]:
    """Yield ``(start, end, call)`` for each fence the parser takes, in order.

    TASK-48402/48413: one linear pass. A tag is parsed only after a tag line
    the parser takes, and its body's decode stops at the next tag's backtick
    or line end (no JSON string holds a raw line end), so no tag costs more
    than its own fence, however many fences fail to parse.
    """
    start = 0
    while (idx := text.find(FENCE_OPEN, start)) != -1:
        start = idx + len(FENCE_OPEN)
        line = _TAG_LINE_END.match(text, start)  # a tag line the parser takes
        end, call = (-1, None) if line is None else _close_fence(text, line.end())
        if call is not None:
            yield idx, end, call
            start = end


def text_beside_tool_fence(text: str) -> str:
    """The text with its parsed tool fences cut out, what surrounds them kept."""
    parts, cut = [], 0
    for idx, end, _call in _parsed_fences(text):
        parts.append(text[cut:idx].strip())
        cut = end
    parts.append(text[cut:].strip())
    return "\n\n".join(part for part in parts if part)


def strip_trailing_open_fence(text: str) -> str:
    """Drop a TRAILING unterminated tool-call fence from cut-off text.

    TASK-28227 review F4: a stream aborted mid-fence leaves ``FENCE_OPEN``
    plus partial JSON with no closing fence. Shipping that as assistant
    context baits the model into resuming the call the user just cancelled.
    Only the dangling-open case is truncated: a look-alike tag
    (```tool_call_schema in prose) has a non-line-end character after the
    tag's padding and stays; a CLOSED fence (parseable or not) stays -- the
    caller's ``split_visible_text_and_tool_call`` already decided its fate.
    PR #4418 review: a fence closes only after its JSON (``_close_fence``), so
    backticks in a cut-off call's arguments are not its close, and the scan
    runs forward, so a tag inside that call's string is not taken for it.
    """
    start = 0
    while (idx := text.find(FENCE_OPEN, start)) != -1:
        start = idx + len(FENCE_OPEN)
        if (line := _OPEN_TAG_END.match(text, start)) is None:
            continue  # a look-alike tag
        end, call = _close_fence(text, line.end())
        if end == -1:
            return text[:idx].rstrip()
        if call is not None and _TAG_LINE_END.match(text, start):  # the parser's
            start = end  # its close's backticks start no tag (TASK-48402 round 9)
    return text


def stream_prefix_verdict(prefix: str) -> str:
    """Sniff a stream's first tokens: tool_call, text, or undecided.

    Args:
        prefix: The tokens received so far from a streaming response.

    Returns:
        One of ``STREAM_TOOL_CALL``, ``STREAM_TEXT``, or
        ``STREAM_UNDECIDED`` — the latter meaning more tokens are needed
        before a verdict can be reached (e.g. the prefix could still grow
        into a look-alike fence tag).
    """
    stripped = prefix.lstrip()
    if not stripped:
        return STREAM_UNDECIDED
    if stripped.startswith(FENCE_OPEN):
        # Matching FENCE_OPEN alone is not decisive: the stream could still
        # grow into a look-alike tag like ```tool_calls or
        # ```tool_call_schema. Only a clean line boundary (whitespace then
        # newline) after FENCE_OPEN confirms a real tool-call fence.
        after = stripped[len(FENCE_OPEN) :]
        if not after:
            return STREAM_UNDECIDED
        i = 0
        while i < len(after) and after[i] in (" ", "\t"):
            i += 1
        if i == len(after):
            # Nothing but trailing spaces so far — could still become a
            # newline (tool_call) or more characters (look-alike tag).
            return STREAM_UNDECIDED
        if after[i] in ("\n", "\r"):
            return STREAM_TOOL_CALL
        return STREAM_TEXT
    if FENCE_OPEN.startswith(stripped):
        return STREAM_UNDECIDED
    return STREAM_TEXT


def render_tool_protocol(schemas: list[ToolSchema]) -> str:
    """Render the tool-protocol system-prompt section.

    Args:
        schemas: The tool schemas currently disclosed to the model.

    Returns:
        The protocol instructions plus a JSON rendering of each schema, or
        an empty string when ``schemas`` is empty (no protocol section:
        the model should answer directly).
    """
    if not schemas:
        return ""
    blocks = []
    for schema in schemas:
        blocks.append(
            json.dumps(
                {
                    "name": schema.name,
                    "description": schema.description,
                    "parameters": schema.parameters,
                },
                indent=2,
            )
        )
    tool_list = "\n".join(blocks)

    # Import inside the function on purpose: agent_runtime is a pure module
    # today (no Textual, app, DB, or I/O imports per the module docstring)
    # and P1's import-hygiene philosophy keeps prompt plumbing out of module
    # import paths that don't need it. A module-level import would also
    # pass the hygiene test; this is the more conservative choice.
    from tldw_chatbook.Internal_Prompts import render_internal_prompt

    return render_internal_prompt(
        "agents.tool_protocol",
        tool_list=tool_list,
        fence_open=FENCE_OPEN,
        fence_close=_FENCE_CLOSE,
    )


@dataclass
class LoopDeps:
    """Everything impure, injected. The loop itself stays pure."""

    call_model: Callable[[list, tuple], ModelTurn]
    invoke_tool: Callable[..., ToolResult]
    # Callable[..., ...] (not Callable[[str], ...]): the loop itself only
    # ever calls spawn(task) positionally, or spawn(task, agent=...) when
    # the model supplied a named agent (fleet spec §4). The real
    # implementation (agent_run_tools.AgentRunTools.spawn) also accepts
    # a keyword-only `allowed_tools` override, used by the skill-tool
    # dispatch path (SkillRunner.run) to narrow a spawned child's
    # allow-list -- the loop never passes THAT one and never needs to.
    spawn: Callable[..., ToolResult]
    find_tools: Callable[[str], list]
    load_schemas: Callable[[list[str], list[dict], ToolCall], ToolLoadSelection]
    should_cancel: Callable[[], bool]
    clock: Callable[[], float]
    replace_disclosed_names: Callable[[frozenset[str]], None] = lambda names: None
    call_model_with_continuation: (
        Callable[
            [list, tuple, ProviderContinuationCheckpoint | None],
            ModelTurn,
        ]
        | None
    ) = None
    on_step: Callable[[AgentStep], None] = lambda step: None
    on_trace_step: Callable[[AgentStep], None] = lambda step: None
    reserve_context_trace: Callable[[AgentStep, AgentStep], bool] | None = None
    # Optional pre-dispatch batch-review hook (P5 Task 4): the generic seam
    # the MCP approval flow (Task 6) rides on. When set, called ONCE per
    # turn with the full batch of tool calls about to be dispatched
    # (native multi-call batch, or the single fence-parsed call), BEFORE
    # any of them is invoked. Returns a name -> verdict map; "proceed"
    # (or an absent name -- a call the hook doesn't mention is presumed
    # fine) dispatches normally, anything else is treated as a refusal
    # string that is fed back to the model as that call's tool result
    # instead of invoking it. Exceptions fail closed for continuation
    # batches; legacy non-continuation batches retain their fail-open
    # behavior. ``None`` (the default) is a no-op: every call proceeds,
    # byte-identical to pre-Task-4 behavior.
    review_tool_calls: Callable[[list[ToolCall]], dict[str, ToolReviewValue]] | None = (
        None
    )
    # Restriction-only guard runs before approval exemptions; exceptions deny.
    guard_tool_calls: Callable[[list[ToolCall]], dict[str, str]] | None = None
    # Repeatable restriction: before preparation, after mutation and at dispatch.
    # Keep this separate from batch guards that execute effectful hooks.
    validate_tool_call: Callable[[ToolCall], None] = lambda call: None
    # Required v2 effects are load-bearing; legacy observers remain optional.
    # A typed blocked/not-started result refuses before any hook executes (ADR-252).
    prepare_hook_call: Callable[[ToolCall], ToolCall | ToolResult] | None = None
    accept_hook_preparation: Callable[[ToolCall], None] | None = None
    validate_hook_dispatch: Callable[[ToolCall], None] | None = None
    install_tool_checkpoint: Callable[[ToolCall, ToolResult], None] | None = None
    await_hook_checkpoints: Callable[[], tuple[dict, ...]] | None = None
    # Optional owner-authenticated exception to the review batch. A True
    # result omits only that exact call from review and approval Trace rows;
    # exceptions fail closed by keeping the call on the ordinary review path.
    is_tool_call_preauthorized: Callable[[ToolCall], bool] | None = None
    classify_one_way_door: Callable[[ToolCall], Any] | None = None  # ADR-419
    # Optional post-review/pre-dispatch observation seam. The runtime calls
    # it once with only calls whose effective review verdict is `proceed`.
    # It runs after project-instruction preparation and review, but before
    # any invocation branch. Exceptions are observational and fail open.
    before_tool_dispatch: Callable[[list[ToolCall], frozenset[str]], None] | None = None
    # Optional Task 10 whole-batch preparation. It runs once after the
    # assistant turn has entered run-local history and immediately before
    # the unchanged review hook. A retry result appends canonical deferral
    # stubs plus separate ephemeral context and returns to the model without
    # reviewing or dispatching any call in the deferred batch.
    prepare_tool_calls: Callable[[list[ToolCall]], ToolBatchPreparation] | None = None
    project_instruction_payload_state: InstructionChainPayloadState | None = None
    on_ephemeral_runtime_warning: Callable[[str, tuple[str, ...], int], None] | None = (
        None
    )
    # skill_file: the fourth runtime tool (task-3, skills-foundation). Unlike
    # a ToolProvider entry, its schema is pinned into runtime_schemas by the
    # service (never disclosure-gated) and its authorization lives on a
    # per-run SkillFileBindings object -- never config.allowed_tools. `None`
    # (the default) means the service never wired this run for skill_file at
    # all, and a call by that name falls through to the same
    # deps.invoke_tool path any other unrecognized/undisclosed name hits.
    read_skill_file: Callable[[str, str], ToolResult] | None = None
    # install_skill: the fifth runtime tool (agent-callable skill install).
    # Wired ONLY for the top-level agent (agent_kind == primary) by the
    # service; a spawned subagent never receives it. `None` (the default)
    # means the run is not wired for install_skill and a call by that name
    # falls through to the generic deps.invoke_tool path.
    install_skill: Callable[[str], ToolResult] | None = None
    # Read-only Agent Lesson promotion proposal for one Chatbook-managed
    # local skill. Primary-only and separately approval-gated by its owner.
    prepare_managed_skill_promotion: Callable[[dict], ToolResult] | None = None
    # run_skill_script: the sixth runtime tool (trust-gated script execution).
    # Unlike install_skill this is NOT agent_kind-gated -- the user chose an
    # all-agents caller scope, because the per-run confirm card and the
    # per-skill grant (not the caller's identity) are what gate each run.
    # `None` (the default) means the run is not wired for it and a call by
    # that name falls through to the generic deps.invoke_tool path.
    run_skill_script: Callable[[str, str, list[str]], ToolResult] | None = None
    # post_tool_call: run-hooks PostToolUse (the `run_skill_script` dep
    # pattern). Fired at the dispatch capture point -- immediately after the
    # run-log tool_result record, BEFORE budget truncation -- ONLY for calls
    # that actually dispatched (verdict == "proceed"); review refusals fire
    # nothing. Receives (tool_name, call_id, args, content, ok) with the
    # still-UNCAPPED content; the engine-side dep truncates to its own
    # payload budget, so this layer never knows the budget. `None` (the
    # default) is a no-op: behavior is byte-identical to pre-hooks runs.
    post_tool_call: Callable[[str, str, dict, str, bool], None] | None = None
    # fork_chat / new_chat: the chat-creation runtime tools (ADR-348).
    # Wired ONLY for the top-level agent (agent_kind == primary) by the
    # service, like install_skill above -- children never create chats in
    # v1 (sub-agents: TASK-32480). `None` (the default) means the run is
    # not wired for them and a call by either name falls through to the
    # generic deps.invoke_tool path.
    fork_chat: Callable[[dict], ToolResult] | None = None
    new_chat: Callable[[dict], ToolResult] | None = None
    # search_run_log: the seventh runtime tool (run-log query). Wired ONLY
    # for the top-level agent (agent_kind == primary), like install_skill:
    # a depth-1 child has max_subagents clamped to 0, so its "subtree" is
    # itself and its short history is already in its context -- the tool
    # would buy it nothing while widening what it can see. `None` (the
    # default) means the run is not wired for it and a call by that name
    # falls through to the generic deps.invoke_tool path.
    search_run_log: Callable[[dict], ToolResult] | None = None
    # run_log_stats: Phase 2's aggregation runtime tool (design spec §10,
    # task-1271). Wired ONLY for the top-level agent, under the SAME gate
    # as search_run_log above and for the identical reason: a spawned
    # child's own short history is already in its context, so offering it
    # a tool that computes over the run TREE's shared log would only widen
    # what a child can see -- past its parent's history, contradicting
    # spawn_subagent's "sees only the task text" isolation promise. `None`
    # (the default) means the run is not wired for it and a call by that
    # name falls through to the generic deps.invoke_tool path.
    run_log_stats: Callable[[dict], ToolResult] | None = None
    # run_log_slice: Phase 2's contiguous-range retrieval runtime tool
    # (design spec §10, task-1271). Same primary-agent-only gate and
    # rationale as run_log_stats/search_run_log immediately above. `None`
    # (the default) means the run is not wired for it and a call by that
    # name falls through to the generic deps.invoke_tool path.
    run_log_slice: Callable[[dict], ToolResult] | None = None
    # wait_agents / check_agents: the fleet runtime tools (PR2a Task 6).
    # Wired ONLY for the top-level agent of a run that actually has a
    # fleet coordinator -- same primary-only reasoning as install_skill
    # (a depth-1 child has max_subagents clamped to 0, so it has no
    # children to wait on) plus the obvious one: without a coordinator
    # there is nothing to wait on at all. `None` (the default) means the
    # run is not wired for them and a call by either name falls through
    # to the generic deps.invoke_tool path.
    #
    # Dispatched IN-LOOP beside spawn_subagent below, deliberately NOT
    # through deps.invoke_tool: that path wraps every call in
    # agent_service._call_with_timeout's per-call daemon thread, which
    # would abandon a wait at `max_tool_call_seconds` and leave the
    # children it was waiting for running unattended. wait_agents is
    # bounded by the parent's own remaining wall-clock and polls
    # should_cancel itself, which is the correct bound for a call whose
    # entire purpose is to block.
    #
    # `wait_agents` takes the requested handle ids, or None for "every
    # child of this run"; `check_agents` takes nothing.
    wait_agents: Callable[[list[str] | None], ToolResult] | None = None
    check_agents: Callable[[], ToolResult] | None = None
    # merge_agent_worktree / discard_agent_worktree: TASK-28238 phase 2
    # Task 5, the headless half of landing/discarding a worktree-isolated
    # child's work (Task 4's `isolation="worktree"` spawn). Wired under
    # the SAME `fleet_active` predicate as wait_agents/check_agents above
    # (a worktree only ever exists for a fleet-launched child) and
    # dispatched IN-LOOP beside them for the identical reason: both
    # closures gate on a user confirm callable and (for merge) run git,
    # neither of which belongs behind invoke_tool's per-call daemon-thread
    # timeout wrapper. `None` (the default) means the run is not wired for
    # them and a call by either name falls through to deps.invoke_tool.
    merge_agent_worktree: Callable[[str, str], ToolResult] | None = None
    discard_agent_worktree: Callable[[str], ToolResult] | None = None
    # send_to_agent: fleet steering, the SUPERVISOR producer (PR3b Task 2,
    # spec SS6) for the per-child mailbox drain_mailbox below consumes.
    # Wired under the exact `fleet_active` predicate as the two fields
    # above, same primary-only reasoning (depth-1: children cannot steer
    # each other). Takes (id, message) -- the id in either vocabulary,
    # resolved by the service closure -- and returns immediately: posting
    # to the locked in-memory mailbox never blocks, so dispatching it
    # in-loop beside wait_agents costs nothing and keeps all three fleet
    # tools on one path. Validation (non-empty, MAX_STEERING_CHARS) and
    # every piece of refusal copy live in the service closure, not here.
    send_to_agent: Callable[[str, str], ToolResult] | None = None
    report_to_supervisor: Callable[[dict], ToolResult] | None = None
    read_agent_messages: Callable[[dict], ToolResult] | None = None
    # drain_mailbox: fleet steering (PR3b Task 1, spec SS6). Wired ONLY for
    # a THREADED fleet child -- the service's spawn tail closes it over
    # that child's own coordinator mailbox
    # (`FleetCoordinator.drain_steering`); primaries and inline children
    # get None (a primary is steered by the user talking to it; an inline
    # child has no handle and so no mailbox). Called by the loop at the
    # single protocol-coherent point -- in the non-restoring branch,
    # immediately before each model call, AFTER the budget/cancel checks --
    # returning the queued `(source, text)` entries, which the loop appends
    # as `format_steering_message`-labeled user-role messages. Draining
    # there can never split a native `tool_calls` <-> `role:"tool"` pair
    # (every batch's results are fully appended by then via
    # `_append_tool_result`), never collides with `expand_restore_history`'s
    # slice-rewrite (the restoring branch is structurally skipped), and a
    # dead run (cancelled/stuck/exhausted) never consumes a mailbox.
    # Wrapped never-raise at the call site, the `on_step` containment rule:
    # a broken drain costs the delivery, never the run.
    drain_mailbox: Callable[[], list[tuple[str, str]]] | None = None
    # on_record: full-fidelity capture for the run log (run_log.py). Called
    # with (record_type, payload) at the two points where the COMPLETE value
    # exists -- which the step log does not carry, since `add()` truncates
    # model turns to 200 chars and tool results to 2000. Captured in the
    # loop rather than in service wrappers because the loop assembles
    # `content` for EVERY dispatch branch at one point: a wrapper around
    # deps.invoke_tool would silently miss find_tools, load_tools,
    # spawn_subagent, skill_file, install_skill and run_skill_script.
    # `None` (the default) is a no-op: behavior is byte-identical to
    # pre-run-log runs.
    on_record: Callable[[str, dict], int | None] | None = None
    continuation_context: ContinuationEventContext | None = None
    persist_provider_continuation: Callable[[ProviderContinuationEvent], None] = (
        _noop_provider_continuation
    )
    expand_provider_continuation: (
        Callable[[ProviderContinuationCheckpoint], list[dict]] | None
    ) = None
    # Appended after every pre-existing field to preserve LoopDeps' legacy
    # positional constructor slots. Unlike ``clock`` (monotonic budgets),
    # this clock supplies UTC audit timestamps.
    wall_clock: Callable[[], datetime] = _utc_now
    # Optional production-only causal dispatch seams. Appended after every
    # legacy field so positional LoopDeps callers retain their exact slots.
    invoke_tool_at_step: Callable[[ToolCall, int, str], ToolResult] | None = None
    spawn_at_step: Callable[[str, int, str | None, str | None], ToolResult] | None = (
        None
    )
    send_to_agent_at_step: Callable[[str, str, int], ToolResult] | None = None
    drain_mailbox_with_causes: (
        Callable[[], list[tuple[str, str, str | None]]] | None
    ) = None
    owner_seq_start: int = 0
    next_owner_seq: Callable[[], int] | None = None
    # Appended after every pre-existing field, per this class's convention, so
    # legacy positional LoopDeps callers keep their exact slots.
    # TASK-25901: injected so retry backoff is testable without real sleeping.
    sleep: Callable[[float], None] = time.sleep
    # ADR-110 / TASK-25902: resolved fallback chain + per-provider closure
    # builder. None (the default) means no chain is configured and no fallback
    # code runs at all.
    fallback: "FallbackRuntime | None" = None
    # TASK-28227: probe -- does the mailbox hold a redirect entry? Read-only
    # (never consumes); the loop only drains when this answers True, so plain
    # steering keeps its pre-model-call delivery point. None = no redirect
    # surface wired (every legacy caller), byte-identical behaviour.
    has_pending_redirect: Callable[[], bool] | None = None
    # The generic content-boundary seam. AgentService wires the catalog
    # registry here; the default preserves every pre-projection caller.
    project_tool_record: Callable[
        [ToolProjectionAudience, ToolCall, ToolResult | None], ToolRecordProjection
    ] = field(
        default_factory=lambda: (
            lambda _audience, call, result=None: default_tool_record_projection(
                call, result
            )
        )
    )
    # The catalog owns this signal: a tool provider cannot mark its own
    # projection as compatibility-safe and bypass the strict boundary below.
    # Appended to preserve legacy positional LoopDeps construction.
    has_tool_record_projection: Callable[[ToolCall], bool] = lambda _call: False
    # Ephemeral display copy; never changes durable trace payloads (ADR-195).
    # Append to preserve the positional constructor slots above.
    on_tool_activity: Callable[[AgentStep], None] | None = None
    list_peer_agents: Callable[[dict], ToolResult] | None = None
    send_to_peer: Callable[[dict], ToolResult] | None = None
    acknowledge_provider_continuation: (
        Callable[
            [ProviderContinuationEvent, ProviderContinuationEvent, str | None], None
        ]
        | None
    ) = None
    # Appended to preserve existing positional dependency slots. Native dispatch
    # supplies the restore call identity outside model-controlled arguments.
    search_archived_conversations: Callable[[dict], ToolResult] | None = None
    request_conversation_restore: Callable[..., ToolResult] | None = None
    # TASK-33620.1.12: the emergency stop's refusal for this run's tool calls,
    # or ``None`` while the stop is clear. AgentService reads the stop file on
    # the run's worker thread; this loop only asks, before a batch is
    # reviewed and again before each call executes. A probe that raises holds
    # the call (fail safe). ``None`` (the default) wires no stop at all.
    # Appended to preserve the positional constructor slots above.
    emergency_stop_refusal: Callable[[], str | None] | None = None
    continuation_owner_key: str | None = None


def _continuation_calls_match(
    checkpoint: ProviderContinuationCheckpoint,
    calls: list[ToolCall],
    assistant_content: str,
    assistant_message: dict | None,
) -> bool:
    """Return whether the active checkpoint's newest batch is exactly ``calls``."""
    try:
        dump_provider_continuation_json(checkpoint)
        canonical_calls = checkpoint.rounds[-1].calls
        echoed_content = (
            assistant_message.get("content") if assistant_message is not None else None
        )
        if (
            checkpoint.state != "active"
            or checkpoint.rounds[-1].assistant_content != assistant_content
            or echoed_content not in {None, assistant_content}
            or len(canonical_calls) != len(calls)
        ):
            return False
        if len({call.call_id for call in calls}) != len(calls):
            return False
        for canonical, call in zip(canonical_calls, calls):
            if (
                not call.call_id
                or not call.raw_arguments.strip()
                or canonical.call_id != call.call_id
                or canonical.name != call.name
                or canonical.state != "pending"
                or canonical.arguments != call.raw_arguments
            ):
                return False
    except Exception:
        return False
    return True


def _valid_continuation_context(
    context: ContinuationEventContext | None,
    persist: Callable[[ProviderContinuationEvent], None],
) -> bool:
    if (
        context is None
        or type(context.run_id) is not str
        or not context.run_id.strip()
        or context.agent_kind not in {"primary", "subagent", "fleet"}
        or context.durability not in {"persistent", "ephemeral"}
    ):
        return False
    if context.durability == "persistent":
        return bool(
            type(context.owner_message_id) is str
            and context.owner_message_id.strip()
            and persist is not _noop_provider_continuation
        )
    return True


def _first_final_continuation_problem(
    candidate: ProviderContinuationCheckpoint, assistant_text: str
) -> str | None:
    """Name why a first, tool-free final checkpoint is not the k3 shape.

    TASK-19170: the only legal first checkpoint on a tool-free turn is a
    versioned-kimi reasoning round whose visible content is the delivered
    text. TASK-34100.3 AC#3 splits the old single compound check so a live
    failure names which part of that shape it broke.
    """
    final_round = candidate.rounds[-1]
    if candidate.checkpoint_revision != 1:
        return "final_first_revision_invalid"
    if candidate.provider != "moonshot":
        return "final_first_provider_unsupported"
    if not moonshot_model_returns_reasoning_content(candidate.model):
        return "final_first_model_unsupported"
    if len(candidate.rounds) != 1:
        return "final_first_round_count_invalid"
    if final_round.calls:
        return "final_first_round_has_calls"
    if final_round.assistant_content != assistant_text:
        return "final_first_content_mismatch"
    return None


def _same_continuation_target(
    current: ProviderContinuationCheckpoint,
    candidate: ProviderContinuationCheckpoint,
) -> bool:
    return (
        current.provider,
        current.protocol,
        current.model,
        current.api_base_url,
        current.native_target,
    ) == (
        candidate.provider,
        candidate.protocol,
        candidate.model,
        candidate.api_base_url,
        candidate.native_target,
    )


def _valid_batch_update(
    current: ProviderContinuationCheckpoint | None,
    candidate: ProviderContinuationCheckpoint,
) -> bool:
    if current is None:
        return candidate.checkpoint_revision == 1
    return (
        _same_continuation_target(current, candidate)
        and candidate.checkpoint_revision == current.checkpoint_revision + 1
        and candidate.rounds[:-1] == current.rounds
    )


def _catalog_lines(entries: list) -> str:
    if not entries:
        return "No matching tools."
    return "\n".join(f"{e.id} — {e.name}: {e.one_line_description}" for e in entries)


def format_tool_load_selection(selection: ToolLoadSelection) -> ToolResult:
    """Render one deterministic, budget-bounded tool-load result.

    Args:
        selection: The accepted schemas and any omitted or invalid tool ids.

    Returns:
        A model-facing result. When even the detailed diagnostic would exceed
        the request budget, returns the fixed-size budget-exhaustion error.
    """
    if selection.details_omitted_for_budget:
        return ToolResult(
            ok=False,
            error=(
                "tool selection details omitted because the request budget is exhausted"
            ),
        )
    parts: list[str] = []
    if selection.accepted:
        parts.append("loaded: " + ", ".join(s.name for s in selection.accepted))
    if selection.omitted_for_budget:
        parts.append(
            "not loaded (request budget): " + ", ".join(selection.omitted_for_budget)
        )
    if selection.invalid_inputs:
        invalid = "invalid tool ids: " + ", ".join(selection.invalid_inputs)
        if not parts:
            return ToolResult(ok=False, error=invalid)
        parts.append(invalid)
    if not parts:
        return ToolResult(ok=False, error="No tool ids selected")
    return ToolResult(ok=True, content="; ".join(parts))


def _emit_record(deps: "LoopDeps", record_type: str, **payload) -> int | None:
    """Best-effort run-log capture; a failing writer never aborts a run.

    Args:
        deps: The run's injected dependencies.
        record_type: ``model``, ``tool_call``, or ``tool_result``.
        **payload: ``content``, ``tool``, ``status``, ``call_id``.

    Returns:
        The assigned record number, or ``None`` when logging is off or the
        write failed. Task 7 threads this into the truncation trailer.
    """
    if deps.on_record is None:
        return None
    try:
        return deps.on_record(record_type, payload)
    except Exception:  # noqa: BLE001 — logging is never load-bearing
        logger.opt(exception=True).warning(
            f"on_record hook raised for a {record_type} record; continuing"
        )
        return None


def _truncate_tool_result(
    content: str,
    max_chars: int,
    tool_name: str,
    record_number: int | None = None,
    *,
    total_limit: bool = False,
) -> str:
    """Bound one tool result before it enters history.

    Applied at the append seam rather than inside each tool so a tool that
    forgets to paginate cannot blow the context, and so MCP and skill
    results are covered by the same rule as built-ins.

    Args:
        content: The tool's full result text.
        max_chars: Ceiling from ``RunBudget.max_tool_result_chars``; 0 or
            negative means unlimited.
        tool_name: Named in the trailer so the model knows which call was
            cut and can re-issue it more narrowly.
        record_number: The run-log record number the untruncated result was
            captured under, or ``None`` when logging is off or the capture
            failed. When given, the trailer points at it via
            ``search_run_log`` instead of suggesting a re-issue. F7 (Qodo
            #7): may carry a truthy ``.truncated`` attribute (see
            ``run_log.RunLogRecordNumber``) reporting that the LOG ITSELF
            capped that record at ``run_log_max_record_bytes`` -- a plain
            ``int`` (every pre-existing caller, including every test that
            fabricates a bare record number) is read via ``getattr(...,
            "truncated", False)`` and always treated as "not capped", so
            this stays backward compatible.
        total_limit: Include the truncation trailer inside ``max_chars``.
            The default preserves the legacy contract where ``max_chars``
            limits the retained result prefix and the trailer is appended.

    Returns:
        ``content`` unchanged when under the cap or when unlimited. Otherwise,
        the legacy default returns the first ``max_chars`` characters plus a
        trailer; ``total_limit=True`` bounds the complete returned string.
    """
    if max_chars <= 0 or len(content) <= max_chars:
        return content
    if record_number is not None:
        # F7 (Qodo #7): a record the WRITER itself had to cap (content over
        # run_log_max_record_bytes, 1MB default) has an unrecoverable tail
        # of its own -- pointing at it as "the full result" would be a
        # second, compounding false promise on top of this history cut.
        # `getattr` defaults to False so a plain int (every record number
        # before this fix, and every record that was NOT capped) takes the
        # unconditional-recovery wording unchanged.
        if getattr(record_number, "truncated", False):
            recovery = (
                f" Record {record_number:06d} holds as much as this run's "
                f"log could store under its own per-record cap -- the "
                f"remainder was never written and cannot be recovered. "
                f"search_run_log(from_record={record_number}, "
                f"to_record={record_number}) shows exactly how much was kept."
            )
        else:
            # TASK-1250: a bare from_record/to_record call renders the SAME
            # first `max_chars` this trailer already cut -- format_results
            # windows at this run's own tool-result ceiling, so it cannot
            # show more in one call. Naming `contains=`/`offset=` here is
            # what makes the pointer actually deliver content beyond this
            # cut, instead of promising recovery a bare call can't provide.
            recovery = (
                f" The full result is recorded at record {record_number:06d} — "
                f"search_run_log(from_record={record_number}, to_record={record_number}) "
                f"renders it windowed at this same limit, so add contains=<term> to "
                f"jump straight to a match, or offset=<n> to page past it (the "
                f"rendered output states the next offset)."
            )
    else:
        recovery = (
            " Re-issue the call with a narrower query, or use the tool's "
            "offset/limit arguments to read the rest."
        )
    if isinstance(content, PluginContextText):
        return "ERROR: plugin context cannot fit whole in the tool result limit"
    full_trailer = (
        f"\n\n[truncated: {tool_name} returned {len(content)} characters.{recovery}]"
    )
    if not total_limit:
        return content[:max_chars] + full_trailer
    trailer = next(
        (
            value
            for value in (
                full_trailer,
                f"\n[truncated: {tool_name} {len(content)}]",
                "\n[truncated]",
                "[cut]",
            )
            if len(value) < max_chars
        ),
        "",
    )
    if not trailer:
        return content[:max_chars]
    return content[: max_chars - len(trailer)] + trailer


def _append_tool_result(messages: list[dict], call: ToolCall, content: str) -> None:
    """Append one tool result to history using the call's role/id shaping.

    Single source of truth for both the normal post-invoke path and the
    review-hook refusal path (P5 Task 4) so the two can never drift.

    Native protocol (``call.call_id`` set): a ``role="tool"`` message
    paired to the assistant turn's ``tool_calls`` entry by
    ``tool_call_id``. Fence protocol (``call.call_id`` unset): the
    plain-text ``"{FENCE_TOOL_RESULT_PREFIX}{name}: {content}"``
    convention, appended as a user-role message. ``FENCE_TOOL_RESULT_
    PREFIX`` is a shared constant (``agent_models``) so
    ``run_log_eviction``'s protocol-aware turn grouping matches this exact
    string rather than a copy that could drift from it.
    """
    if call.call_id:
        messages.append(
            {"role": "tool", "tool_call_id": call.call_id, "content": content}
        )
    else:
        messages.append(
            {
                "role": "user",
                "content": carry_plugin_context(
                    f"{FENCE_TOOL_RESULT_PREFIX}{call.name}: {content}", content
                ),
            }
        )


def _detect_cycle(recent) -> tuple[int, int] | None:
    """Detect a repeating tool-call cycle in the tail of ``recent``.

    Returns ``(period, repeats)`` when the last ``repeats*period`` call-keys
    are ``repeats`` consecutive copies of the trailing ``period``-block, else
    ``None``. Threshold: ``LOOP_DETECTION_N`` (3) repeats for period 1
    (backward-compatible with the prior identical-consecutive check), 2 for
    periods >= 2. Smallest period first, so a longer cycle is never
    mis-attributed to a shorter period. Pure (no I/O).
    """
    seq = list(recent)
    n = len(seq)
    for period in range(1, MAX_LOOP_PERIOD + 1):
        repeats = LOOP_DETECTION_N if period == 1 else 2
        need = repeats * period
        if n < need:
            continue
        tail = seq[-need:]
        block = tail[-period:]
        if all(tail[i] == block[i % period] for i in range(need)):
            return (period, repeats)
    return None


def _effective_review_verdict(
    call: ToolCall,
    verdicts: Mapping[str, ToolReviewValue],
    *,
    call_id: str | None = None,
) -> str:
    """Resolve one call-id verdict before the provider-name fallback."""
    return _effective_review_decision(call, verdicts, call_id=call_id).verdict


def _effective_review_decision(
    call: ToolCall,
    verdicts: Mapping[str, ToolReviewValue],
    *,
    call_id: str | None = None,
) -> ToolReviewDecision:
    """Resolve and normalize one call-id decision before the name fallback."""
    effective_call_id = call_id or call.call_id
    if effective_call_id and effective_call_id in verdicts:
        selected = verdicts[effective_call_id]
    else:
        selected = verdicts.get(call.name, "proceed")
    return normalize_tool_review(selected)


#: TASK-26002: consecutive empty turns before the run stops. Two, because one
#: empty is a blip worth retrying and a second from the same provider and model
#: means the fault is deterministic. Empty-turn retries carry no backoff
#: deliberately: the streak is capped here and bounded by max_model_turns, and
#: an empty response returns fast enough that waiting would only delay the
#: honest failure (review minor, 2026-08-31).
EMPTY_TURN_LIMIT = 2

#: TASK-26001: the one-time approach-warning and the exhaustion wrap-up ask.
#: The warning is APPENDED to the newest tool-result message -- appending to
#: the last message leaves every earlier byte identical, so the provider-side
#: prompt-cache prefix survives; a synthetic user turn would both break it and
#: put words in the user's mouth.
BUDGET_WARNING_TEMPLATE = (
    "\n\n[budget notice: this run has used over {percent}% of its {kind} "
    "budget — finish up or summarize your progress soon.]"
)
BUDGET_WRAPUP_INSTRUCTION = (
    "The run's {kind} budget is exhausted and no more tool calls are "
    "possible. In one short reply, summarize what was accomplished, what "
    "remains unfinished, and any partial results worth keeping."
)

#: A special-tool handler returns this when its dependency is not wired: the
#: call then takes the ordinary tool path, as the old ``elif`` chain fell
#: through to its ``else`` (TASK-36950.1).
ORDINARY_TOOL = object()


#: A phase function returns this to abandon the rest of the turn and start the
#: next one: the ``continue`` of the old inline ``while True`` body
#: (TASK-36950.2). ``None`` runs the next phase; a ``RunOutcome`` ends the run.
NEXT_TURN = object()


@dataclass(slots=True)
class LoopState:
    """Every variable of one ``run_agent_loop`` run, in one carrier.

    The special-tool handlers (TASK-36950.1) and the loop's phase functions
    (TASK-36950.2) take this object and read and write the run only through
    it, so a handler or a phase runs (and is tested) without the whole loop.
    ``messages`` and ``active`` are the loop's own lists, mutated in place and
    never rebound. The loop sets the per-call fields
    (``current_call_correlation``, ``display_call_arguments``,
    ``output_observer``) before each dispatch, and ``load_batch_exclusive``
    once per batch. Each "this turn" field is reassigned by the phase that
    produces it before any later phase of the same turn reads it.
    """

    config: AgentConfig
    deps: LoopDeps
    add: Callable[..., AgentStep]
    messages: list[dict]
    active: list
    spawned: int = 0
    load_batch_exclusive: bool = False
    current_call_correlation: str = ""
    display_call_arguments: dict = field(default_factory=dict)
    output_observer: Callable[[str], None] | None = None
    # --- The run (TASK-36950.2: the loop's former locals). ---
    steps: list[AgentStep] = field(default_factory=list)
    started: float = 0.0
    #: PR3b Task 4: how much of ``messages`` is protocol-coherent -- i.e. up
    #: to the LAST drain boundary (the pre-model-call point where every
    #: previous batch's results are fully appended). Every terminal return
    #: captures ``messages[:coherent_len]`` onto the outcome as
    #: ``final_messages``, so a mid-batch death (cancel inside the per-call
    #: dispatch, cycle-stuck) slices the whole split batch away instead of
    #: retaining a half-answered native ``tool_calls`` pair. Initialized to
    #: the seed history so the pre-loop terminal paths (restore validation
    #: failures) are covered too.
    coherent_len: int = 0
    #: ADR-110: the ACTIVE model-call slots. A provider switch replaces these
    #: -- never LoopDeps (TASK-25913: rebuilding deps would reset the
    #: wall-budget origin the tool clamp reads from) -- which is also what
    #: makes the switch STICKY: after a switch every subsequent turn goes to
    #: the new provider, rather than re-failing the primary per call.
    active_call_model: Callable | None = None
    active_call_model_with_continuation: Callable | None = None
    fallback_candidates: list = field(default_factory=list)
    active_provider: str = "unknown"
    budget_warning_delivered: bool = False
    #: TASK-25901: transient-failure retries used so far in THIS run. Counted
    #: per run rather than per turn: a provider failing every turn is a
    #: failing provider, and should stop the run rather than pay the budget
    #: down twice.
    model_retry_attempts: int = 0
    #: TASK-26002: CONSECUTIVE empty turns. Reset by any turn that produces
    #: text or a tool call, so two empties separated by real content are two
    #: blips rather than a deterministic fault.
    consecutive_empty_turns: int = 0
    consecutive_denials: int = 0
    model_turns: int = 0
    tool_activity_proposed: bool = False
    total_tokens: int = 0
    budget_steps: int = 0
    trace_steps: int = 0
    owner_sequence: int = 0
    continuation_checkpoint: ProviderContinuationCheckpoint | None = None
    #: TASK-34100.3: last failed persist's code (store, projection or ack);
    #: consumed by ``_continuation_error`` or ``_keep_reply_without_replay``.
    continuation_store_failure: str | None = None
    restored_calls: list[ToolCall] | None = None
    first_native_continuation_batch: bool = False
    restore_history_start: int | None = None
    recent_calls: deque = field(
        default_factory=lambda: deque(maxlen=LOOP_DETECTION_N * MAX_LOOP_PERIOD)
    )
    last_failed_tool: str = ""
    consecutive_tool_failures: int = 0
    #: TASK-33620.1.12: consecutive tool turns whose every call the emergency
    #: stop held (``_phase_emergency_stop_breaker``).
    consecutive_stop_held_turns: int = 0
    consecutive_unoffered_turns: int = 0  # TASK-47849
    unoffered_streak_names: tuple[str, ...] = ()
    #: TASK-47849 review rounds 2-5: the prose of the newest batch a request
    #: that offered no tools proposed; a stuck run or a fallback-copy reply
    #: ends on it. A call that runs, or steering, clears it.
    kept_answer: str = ""
    context_trace_reserved: bool = False
    # --- This turn. ---
    turn: ModelTurn | None = None
    calls: list[ToolCall] = field(default_factory=list)
    restoring_batch: bool = False
    ephemeral_continuation: bool = False
    model_request_step: AgentStep | None = None
    model_response_step: AgentStep | None = None
    #: Refusals before the guard, keyed by ``id(call)``: scope, then hook
    #: preparation.
    preparation_refusals: dict[int, str] = field(default_factory=dict)
    call_trace: dict[int, dict[str, AgentStep | str]] = field(default_factory=dict)
    review_calls: list[ToolCall] = field(default_factory=list)
    guard_refusals: dict[str, str] = field(default_factory=dict)
    verdicts: dict[str, ToolReviewValue] = field(default_factory=dict)
    #: This batch's calls the emergency stop held, keyed by ``id(call)``.
    stop_held: set[int] = field(default_factory=set)


def _dispatch_spawn(call: ToolCall, state: LoopState) -> Any:
    deps = state.deps
    if SPAWN_TOOL_NAME not in state.config.allowed_tools:
        # Q6: refuse before dispatch — no budget consumption,
        # no STEP_SPAWN, deps.spawn never called.
        return ToolResult(
            ok=False,
            error=f"Tool not permitted: {SPAWN_TOOL_NAME}",
            dispatch_state="not_started",
        )
    task = str(call.args.get("task", "")).strip()
    # `.get("agent") or ""` (not `.get("agent", "")`):
    # an explicit JSON `null` for "agent" arrives here as
    # Python `None`, and `str(None)` is the truthy
    # string "None" -- which would then fail unknown-
    # agent resolution with a spurious "unknown agent
    # 'None'" refusal instead of taking the no-agent
    # path.
    agent_name = str(call.args.get("agent") or "").strip()
    # Same `or ""` guard as `agent_name`: schema-valid
    # values are only "worktree" or absent, but a
    # stray JSON `null` must not become the truthy
    # string "None".
    isolation = str(call.args.get("isolation") or "").strip() or None
    # ADR-344 (Task 6): ad-hoc routing args. Same
    # `.get(...) or ""` coercion as `agent` above: an
    # explicit JSON null must not become the truthy
    # string "None". The resolver (inside deps.spawn)
    # gates them on `[agents] spawn_override_enabled`;
    # absent/blank means inherit, byte-identical to
    # before.
    override_provider = str(call.args.get("provider") or "").strip()
    override_model = str(call.args.get("model") or "").strip()
    scoped = "review_id" in call.args or "review_slot_id" in call.args
    if scoped:
        if set(call.args) != {"review_id", "review_slot_id"} or any(
            not isinstance(call.args.get(key), str) or not call.args[key].strip()
            for key in ("review_id", "review_slot_id")
        ):
            return ToolResult(
                ok=False,
                error="invalid_review_spawn",
                dispatch_state="not_started",
            )
        result = deps.spawn(
            review_id=call.args["review_id"],
            review_slot_id=call.args["review_slot_id"],
        )
        if not isinstance(result, (SpawnAdmissionRefusal, SpawnAdmissionReplay)):
            state.spawned += 1
        return result
    if not task:
        # G4: an empty task is refused with no budget
        # consumption and no STEP_SPAWN.
        return ToolResult(
            ok=False,
            error="Task description cannot be empty",
            dispatch_state="not_started",
        )
    if state.spawned >= state.config.budget.max_subagents:
        return ToolResult(
            ok=False,
            error="sub-agent budget exhausted",
            dispatch_state="not_started",
        )
    spawn_step = state.add(
        STEP_SPAWN,
        summary=(f"[{agent_name}] {task}"[:200] if agent_name else task[:200]),
        tool_name=SPAWN_TOOL_NAME,
        args=state.display_call_arguments,
    )
    if deps.spawn_at_step is not None:
        # Routing overrides ride as kwargs ONLY when
        # set (same guard as the spawn path below):
        # 4-positional-arg spawn_at_step doubles in
        # pre-existing tests never see them.
        route_kwargs: dict[str, str] = {}
        if override_provider:
            route_kwargs["provider"] = override_provider
        if override_model:
            route_kwargs["model"] = override_model
        result = deps.spawn_at_step(
            task,
            spawn_step.index,
            agent_name or None,
            isolation,
            **route_kwargs,
        )
    elif agent_name:
        # `isolation=` (and the ADR-344 routing
        # overrides) are passed only when set: many
        # unit tests build a bare `LoopDeps` with a
        # narrow single/double-arg `spawn` double
        # (no `spawn_at_step`, no `**kwargs`) that
        # never exercises them -- an unconditional
        # kwarg would break every one of them for a
        # feature they never opt into.
        extra: dict[str, object] = {}
        if isolation:
            extra["isolation"] = isolation
        if override_provider:
            extra["provider"] = override_provider
        if override_model:
            extra["model"] = override_model
        result = (
            deps.spawn(task, agent=agent_name, **extra)
            if extra
            else deps.spawn(task, agent=agent_name)
        )
    else:
        extra = {}
        if isolation:
            extra["isolation"] = isolation
        if override_provider:
            extra["provider"] = override_provider
        if override_model:
            extra["model"] = override_model
        result = deps.spawn(task, **extra) if extra else deps.spawn(task)
    # Named-agent resolution (fleet spec §4) gave
    # deps.spawn a NEW failure mode this loop-level
    # check does not pre-screen: deps.spawn can now
    # refuse a NAMED spawn for an unknown `agent`
    # (or its own budget check) after this branch
    # was already entered. This is a redundant
    # secondary bound; the service's own
    # sub_agent_spawns counter remains authoritative.
    #
    # Increment accounting differs by path:
    # - No-agent path: increment is unconditional,
    #   byte-identical to pre-task-5 behavior, including
    #   spawns whose child ran and ended non-DONE.
    # - Named path: increment only when result.ok.
    #   Any named-spawn failure (unknown agent, budget
    #   refusal before dispatch, or child ending
    #   non-DONE) skips the counter; otherwise a later
    #   VALID named spawn would be wrongly refused here
    #   before ever reaching deps.spawn's own (real)
    #   budget check.
    if not isinstance(result, SpawnAdmissionRefusal) and (
        result.ok or not agent_name
    ):
        state.spawned += 1
    return result


def _dispatch_wait_agents(call: ToolCall, state: LoopState) -> Any:
    if state.deps.wait_agents is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    # Same defensive coercion as load_tools' `ids`:
    # an unreliable local model may send one bare
    # string, a JSON null, or junk. A bare string is ONE
    # id (never char-split); anything unusable becomes
    # None, which the service reads as "every child" --
    # the same thing an omitted `ids` means, and the
    # safest reading of an ambiguous request to wait.
    raw_ids = call.args.get("ids")
    if isinstance(raw_ids, str):
        wait_ids: list[str] | None = [raw_ids]
    elif isinstance(raw_ids, list):
        # An explicitly EMPTY list is "no ids given",
        # i.e. all of them -- not "wait for nothing".
        wait_ids = [str(x) for x in raw_ids] or None
    else:
        wait_ids = None
    return state.deps.wait_agents(wait_ids)


def _dispatch_check_agents(call: ToolCall, state: LoopState) -> Any:
    if state.deps.check_agents is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.check_agents()


def _dispatch_send_to_agent(call: ToolCall, state: LoopState) -> Any:
    deps = state.deps
    if deps.send_to_agent is None:
        state.add(STEP_TOOL_CALL, tool_name=call.name, args={})
        return ToolResult(
            False,
            error="Tool not permitted: send_to_agent",
            dispatch_state="not_started",
        )
    steering_step = state.add(
        STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments
    )
    # Same defensive coercion as wait_agents' `ids`:
    # an unreliable local model may send numbers or JSON
    # nulls. Anything non-string becomes its str() form (a
    # numeric id then simply fails to resolve, and the
    # service's own refusal copy names it); a missing/null
    # value becomes "" so the service's empty-message and
    # unknown-id refusals speak, never a crash here.
    raw_target = call.args.get("id")
    raw_message = call.args.get("message")
    target = "" if raw_target is None else str(raw_target)
    message = "" if raw_message is None else str(raw_message)
    if deps.send_to_agent_at_step is not None:
        return deps.send_to_agent_at_step(target, message, steering_step.index)
    return deps.send_to_agent(target, message)


def _dispatch_merge_agent_worktree(call: ToolCall, state: LoopState) -> Any:
    if state.deps.merge_agent_worktree is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    raw_mode = call.args.get("mode")
    mode = str(raw_mode) if raw_mode else "apply"
    return state.deps.merge_agent_worktree(str(call.args.get("handle_id", "")), mode)


def _dispatch_discard_agent_worktree(call: ToolCall, state: LoopState) -> Any:
    if state.deps.discard_agent_worktree is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.discard_agent_worktree(str(call.args.get("handle_id", "")))


def _dispatch_message_tool(call: ToolCall, state: LoopState) -> Any:
    from .fleet_message_tools import refused

    deps = state.deps
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=call.args)
    callback = {
        REPORT_TO_SUPERVISOR_TOOL_NAME: deps.report_to_supervisor,
        READ_AGENT_MESSAGES_TOOL_NAME: deps.read_agent_messages,
        LIST_PEER_AGENTS_TOOL_NAME: deps.list_peer_agents,
        SEND_TO_PEER_TOOL_NAME: deps.send_to_peer,
    }.get(call.name)
    return (
        callback(call.args)
        if callback is not None
        else replace(refused(), dispatch_state="not_started")
    )


def _dispatch_find_tools(call: ToolCall, state: LoopState) -> Any:
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    entries = state.deps.find_tools(str(call.args.get("query", "")))
    return ToolResult(ok=True, content=_catalog_lines(entries))


def _dispatch_load_tools(call: ToolCall, state: LoopState) -> Any:
    deps = state.deps
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    # A bare string is one id, never a sequence of chars.
    raw_ids = call.args.get("ids")
    if isinstance(raw_ids, str):
        ids = [raw_ids]
    elif isinstance(raw_ids, list):
        ids = [str(item) for item in raw_ids]
    else:
        ids = []
    if not state.load_batch_exclusive:
        # TASK-47848: say nothing loaded, that the rest are separate, what to resend.
        others = sum(other.name != LOAD_TOOLS_NAME for other in state.calls)
        handled = (
            f" The other {others} call(s) in this batch were handled separately;"
            " see their own results."
        )
        resend = f"with ids {json.dumps(ids)}" if ids else "with the ids you need"
        error = (
            "Nothing was loaded: call load_tools alone in its own tool batch."
            f"{handled if others else ''} Next turn, call load_tools alone {resend}."
        )
        return ToolResult(ok=False, error=error, dispatch_state="not_started")
    selection = deps.load_schemas(ids, state.messages, call)
    if not isinstance(selection, ToolLoadSelection):
        selection = ToolLoadSelection(invalid_inputs=tuple(ids))
    result = format_tool_load_selection(selection)
    if selection.accepted:
        replacement = list(selection.accepted)
        replacement_names = frozenset(schema.name for schema in replacement)
        try:
            deps.replace_disclosed_names(replacement_names)
        except Exception:  # noqa: BLE001 - preserve old set
            result = ToolResult(
                ok=False,
                error="tool working-set commit failed",
            )
        else:
            state.active[:] = replacement
    return result


def _dispatch_skill_file(call: ToolCall, state: LoopState) -> Any:
    if state.deps.read_skill_file is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.read_skill_file(
        str(call.args.get("skill_name", "")),
        str(call.args.get("path", "")),
    )


def _dispatch_install_skill(call: ToolCall, state: LoopState) -> Any:
    if state.deps.install_skill is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.install_skill(str(call.args.get("url", "")))


def _dispatch_prepare_managed_skill_promotion(
    call: ToolCall, state: LoopState
) -> Any:
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    if state.deps.prepare_managed_skill_promotion is None:
        return ToolResult.blocked("Managed-skill promotion proposals are unavailable.")
    with use_tool_call_id(state.current_call_correlation):
        return state.deps.prepare_managed_skill_promotion(dict(call.args))


def _dispatch_run_skill_script(call: ToolCall, state: LoopState) -> Any:
    from .tool_output import tool_output_scope

    if state.deps.run_skill_script is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    raw_args = call.args.get("args") or []
    if not isinstance(raw_args, (list, tuple)):
        raw_args = [raw_args]
    with tool_output_scope(state.output_observer):
        return state.deps.run_skill_script(
            str(call.args.get("skill_name", "")),
            str(call.args.get("script_path", "")),
            [str(item) for item in raw_args],
        )


def _dispatch_search_archived_conversations(call: ToolCall, state: LoopState) -> Any:
    if state.deps.search_archived_conversations is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=dict(call.args))
    return state.deps.search_archived_conversations(dict(call.args))


def _dispatch_request_conversation_restore(call: ToolCall, state: LoopState) -> Any:
    if state.deps.request_conversation_restore is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=dict(call.args))
    return state.deps.request_conversation_restore(
        dict(call.args), call_id=state.current_call_correlation
    )


def _dispatch_fork_chat(call: ToolCall, state: LoopState) -> Any:
    if state.deps.fork_chat is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=dict(call.args))
    return state.deps.fork_chat(dict(call.args))


def _dispatch_new_chat(call: ToolCall, state: LoopState) -> Any:
    if state.deps.new_chat is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=dict(call.args))
    return state.deps.new_chat(dict(call.args))


def _dispatch_search_run_log(call: ToolCall, state: LoopState) -> Any:
    if state.deps.search_run_log is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.search_run_log(dict(call.args))


def _dispatch_run_log_stats(call: ToolCall, state: LoopState) -> Any:
    if state.deps.run_log_stats is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.run_log_stats(dict(call.args))


def _dispatch_run_log_slice(call: ToolCall, state: LoopState) -> Any:
    if state.deps.run_log_slice is None:
        return ORDINARY_TOOL
    state.add(STEP_TOOL_CALL, tool_name=call.name, args=state.display_call_arguments)
    return state.deps.run_log_slice(dict(call.args))


#: The runtime's special tools, dispatched by name ahead of the ordinary tool
#: path. Each handler takes ``(call, state)`` and returns the call's result,
#: or ``ORDINARY_TOOL`` when its dependency is not wired (TASK-36950.1).
SPECIAL_TOOL_HANDLERS: dict[str, Callable[[ToolCall, LoopState], Any]] = {
    SPAWN_TOOL_NAME: _dispatch_spawn,
    WAIT_AGENTS_TOOL_NAME: _dispatch_wait_agents,
    CHECK_AGENTS_TOOL_NAME: _dispatch_check_agents,
    SEND_TO_AGENT_TOOL_NAME: _dispatch_send_to_agent,
    MERGE_AGENT_WORKTREE_TOOL_NAME: _dispatch_merge_agent_worktree,
    DISCARD_AGENT_WORKTREE_TOOL_NAME: _dispatch_discard_agent_worktree,
    **dict.fromkeys(MESSAGE_TOOL_NAMES, _dispatch_message_tool),
    FIND_TOOLS_NAME: _dispatch_find_tools,
    LOAD_TOOLS_NAME: _dispatch_load_tools,
    SKILL_FILE_TOOL_NAME: _dispatch_skill_file,
    INSTALL_SKILL_TOOL_NAME: _dispatch_install_skill,
    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME: _dispatch_prepare_managed_skill_promotion,
    RUN_SKILL_SCRIPT_TOOL_NAME: _dispatch_run_skill_script,
    "search_archived_conversations": _dispatch_search_archived_conversations,
    "request_conversation_restore": _dispatch_request_conversation_restore,
    FORK_CHAT_TOOL_NAME: _dispatch_fork_chat,
    NEW_CHAT_TOOL_NAME: _dispatch_new_chat,
    SEARCH_RUN_LOG_TOOL_NAME: _dispatch_search_run_log,
    RUN_LOG_STATS_TOOL_NAME: _dispatch_run_log_stats,
    RUN_LOG_SLICE_TOOL_NAME: _dispatch_run_log_slice,
}


#: Backoff shape for transient model failures (TASK-25901). The attempt COUNT
#: is per-run config (`RunBudget.max_model_retries`); this is only the delay
#: curve.


def run_agent_loop(
    config: AgentConfig,
    initial_messages: list[dict],
    active_schemas: list,
    deps: LoopDeps,
    *,
    restore_provider_continuation: ProviderContinuationCheckpoint | None = None,
    restore_provider_target: ContinuationRestoreTarget | None = None,
    resume_provider_continuation: bool = False,
) -> RunOutcome:
    """Drive think → (tool) → observe until done / stuck / cancelled.

    Message convention (transport-independent): fence-protocol turns append
    the assistant text verbatim and tool results append as user-role
    ``Tool result for {name}: {content}`` lines; native tool-call turns
    (``call.call_id`` set) instead append the provider-shaped
    ``turn.assistant_message`` echo and pair each tool result to its call
    as a ``role="tool"`` message keyed on ``tool_call_id``.

    TASK-36950.2: this is only the driver. The run's variables live on one
    ``LoopState``; each turn runs the phase functions in order, and each
    phase's result says what happens next (``None``: the next phase;
    ``NEXT_TURN``: the next turn; a ``RunOutcome``: the run ends).

    Args:
        config: The agent's model, system prompt, allow-list, and budget
            (step count, wall-clock seconds, and — task-244 —
            provider-call/model-turn count all independently cap the run;
            task-326 adds ``max_total_tokens``, a cumulative prompt+
            completion token spend ceiling — 0 means unlimited).
        initial_messages: The starting conversation history (role/content
            dicts); not mutated in place — the loop works on a copy.
        active_schemas: Tool schemas already disclosed to the model at the
            start of the run (may be empty when disclosure is deferred to
            ``find_tools``/``load_tools``).
        deps: The injected impure callables (provider call, tool
            invocation, spawn, tool discovery/loading, cancellation
            check, clock).

    Returns:
        A ``RunOutcome`` capturing the terminal status
        (``done``/``stuck``/``cancelled``), the full step log, the final
        answer text (when done), how many sub-agents were spawned, and
        (task-326) ``total_tokens`` — the measured cumulative prompt+
        completion token spend checked against ``max_total_tokens``.
    """

    def add(kind: str, **kw) -> AgentStep:
        # Reads `state` at call time; it is bound before any step is added.
        return _add_step(state, kind, **kw)

    state = LoopState(
        config=config,
        deps=deps,
        add=add,
        messages=list(initial_messages),
        active=list(active_schemas),
    )
    state.coherent_len = len(state.messages)
    state.started = deps.clock()
    state.active_call_model = deps.call_model
    state.active_call_model_with_continuation = deps.call_model_with_continuation
    state.fallback_candidates = (
        list(deps.fallback.candidates) if deps.fallback is not None else []
    )
    state.active_provider = config.provider or "unknown"
    if deps.fallback is not None and deps.fallback.pre_tool_only:
        state.active_provider = f"{state.active_provider}/{config.model}"
    state.owner_sequence = deps.owner_seq_start
    if restore_provider_continuation is not None:
        outcome = _restore_provider_continuation(
            state,
            restore_provider_continuation,
            restore_provider_target,
            resume_provider_continuation,
        )
        if outcome is not None:
            return outcome
    while True:
        # Named here, not in a module-level table, so a test that patches a
        # phase on this module reaches the loop.
        for phase in (
            _phase_turn_start,
            _phase_model_turn,
            _phase_redirect,
            _phase_persist_tool_batch,
            _phase_settle_text_turn,
            _phase_record_model_turn,
            _phase_prepare,
            _phase_prepare_hooks,
            _phase_propose,
            _phase_guard,
            _phase_review,
            _phase_before_dispatch,
            _phase_dispatch,
            _phase_denial_breaker,
            _phase_emergency_stop_breaker,
            _phase_unoffered_tool_breaker,
        ):
            result = phase(state)
            if result is NEXT_TURN:
                break
            if result is not None:
                return result


# --- The run's step, trace and outcome helpers (TASK-36950.2) ---------------


def _claim_owner_seq(state: LoopState) -> int:
    deps = state.deps
    if deps.next_owner_seq is not None:
        return deps.next_owner_seq()
    sequence = state.owner_sequence
    state.owner_sequence += 1
    return sequence


def _add_step(
    state: LoopState, kind: str, *, counts_toward_budget: bool = True, **kw
) -> AgentStep:
    """Record one step of the run; ``state.add`` is this, bound to its run."""
    deps = state.deps
    if kind in {STEP_TOOL_CALL, STEP_TOOL_RESULT} and "call_id" not in kw:
        kw["call_id"] = state.current_call_correlation
    if not kw.get("created_at"):
        kw["created_at"] = safe_utc_timestamp(deps.wall_clock)
    if kw.get("owner_seq") is None:
        kw["owner_seq"] = _claim_owner_seq(state)
    if kw.get("tool_name") in MESSAGE_TOOL_NAMES:
        if "args" in kw:
            kw["args"] = {}
        if "result" in kw:
            kw["result"] = kw.pop("message_projection", "progress_tool_result")
        if "summary" in kw:
            kw["summary"] = "progress_tool_call"
    step = AgentStep(index=len(state.steps), kind=kind, **kw)
    state.steps.append(step)
    if counts_toward_budget:
        state.budget_steps += 1
    # The service composes incremental durability with live UI here.
    # Either callback may fail, but observation is never load-bearing
    # for the run itself.
    try:
        deps.on_step(step)
    except Exception:  # noqa: BLE001 — best-effort observation only
        pass
    return step


def _trace(
    state: LoopState, kind: str, *, display_args: dict | None = None, **kw
) -> AgentStep:
    """Capture a safe lifecycle observation outside legacy control steps."""
    deps = state.deps
    if not kw.get("created_at"):
        kw["created_at"] = safe_utc_timestamp(deps.wall_clock)
    if kw.get("owner_seq") is None:
        kw["owner_seq"] = _claim_owner_seq(state)
    step = AgentStep(index=TRACE_STEP_INDEX_BASE + state.trace_steps, kind=kind, **kw)
    state.trace_steps += 1
    try:
        deps.on_trace_step(step)
    except Exception:  # noqa: BLE001 — best-effort observation only
        pass
    if deps.on_tool_activity is not None:
        try:
            deps.on_tool_activity(replace(step, args=display_args))
        except Exception:  # noqa: BLE001, S110 — display cannot affect execution
            pass
    return step


def _loop_outcome(
    state: LoopState, status: str, *, assistant_message: dict | None = None, **kw
) -> RunOutcome:
    # Reports run spend on every terminal path; reads the state's steps/
    # spawned/total_tokens at call time.
    #
    # PR3b Task 4: every terminal return also captures the coherent
    # transcript -- `messages[:coherent_len]`, the last drain-boundary
    # prefix. RUN_DONE additionally appends the final assistant text:
    # the done-return fires BEFORE the loop's own assistant append
    # (see `_phase_record_model_turn`), so without this the
    # retained transcript would end on the user turn the model just
    # answered. Only RUN_DONE gets it -- a cancel that lands mid-way
    # through a streamed final turn (`final_text` set on
    # RUN_CANCELLED) never delivered that text as a completed turn,
    # and pretending otherwise would fabricate the child's memory.
    final_messages = [
        row
        for row in state.messages[: state.coherent_len]
        # A run hook's context is per-turn too (ADR-337 amendment 2026-11-30).
        if row.get(EPHEMERAL_ORIGIN_KEY)
        not in {"project_instructions", "hooks_v2", RUN_HOOK_CONTEXT_ORIGIN}
    ]
    if status == RUN_DONE:
        final_messages = final_messages + [
            dict(assistant_message)
            if assistant_message is not None
            else {"role": "assistant", "content": kw.get("final_text", "")}
        ]
    if status == RUN_STUCK and not kw.get("final_text"):
        kw["final_text"] = state.kept_answer  # TASK-47849: every stuck ending
    kw.setdefault(
        "termination_reason",
        {
            RUN_DONE: RunTerminationReason.DONE,
            RUN_CANCELLED: RunTerminationReason.CANCELLED,
            RUN_STUCK: RunTerminationReason.STUCK,
            RUN_ERROR: RunTerminationReason.UNKNOWN_EFFECT,
        }.get(status),
    )
    return RunOutcome(
        status,
        state.steps,
        subagents_spawned=state.spawned,
        total_tokens=state.total_tokens,
        final_messages=final_messages,
        **kw,
    )


def _continuation_error(state: LoopState, reason: str) -> RunOutcome:
    # TASK-34100.3 AC#3: the exits share one summary (TASK-42526: bar a
    # destination-refused first final), so the code-owned ``reason`` and the
    # store's precondition code name the failure. The codes ride in
    # field_states KEYS: a code as a VALUE broke Trace export.
    from tldw_chatbook.Chat.provider_continuation_diagnostics import (
        continuation_error_summary,
        continuation_reason_states,
    )

    failed_store, state.continuation_store_failure = (
        state.continuation_store_failure,
        None,
    )
    logger.warning(
        "Provider continuation stopped the run: reason={} store_failure={}",
        reason,
        failed_store or "none",
    )
    state.add(
        STEP_ERROR,
        summary=continuation_error_summary(
            reason, failed_store, first_final=state.continuation_checkpoint is None
        ),
        field_states=continuation_reason_states(reason, failed_store),
    )
    return _loop_outcome(state, RUN_ERROR)


def _emergency_stop_refusal(state: LoopState) -> str | None:
    """The emergency stop's refusal while it holds tool calls, else ``None``.

    TASK-33620.1.12 (owner decision 2026-11-23): while the stop is active an
    in-flight run's tool calls are refused, whatever provider owns the tool.
    The read is the service's (this loop does no I/O). A probe that raises, or
    answers with something other than a refusal string, holds the call: for
    an emergency stop, doubt refuses, as the send and scheduler gates do.
    """
    probe = state.deps.emergency_stop_refusal
    if probe is None:
        return None
    try:
        refusal = probe()
    except Exception:  # noqa: BLE001 -- doubt holds the call (fail safe)
        logger.warning("emergency-stop probe raised; holding the tool call")
        refusal = ""
    if refusal is None:
        return None
    if isinstance(refusal, str) and refusal:
        return refusal
    from tldw_chatbook import emergency_stop

    from . import tool_refusals

    emergency_stop.stop_state_unavailable()
    return tool_refusals.emergency_stop_unavailable_tool_refusal()


def _account_denial(
    state: LoopState,
    *,
    review: ToolReviewDecision,
    result: ToolResult | None,
    synthetic_restore: bool = False,
) -> None:
    """Update this invocation's authoritative trailing denial streak."""
    denied = False
    if not synthetic_restore and not (result is not None and result.ok):
        if result is not None:
            denied = result.approval_decision == "denied"
        elif review.verdict != "proceed":
            denied = review.approval_decision == "denied"
    state.consecutive_denials = state.consecutive_denials + 1 if denied else 0


def _reader_cycle_stuck(
    state: LoopState, call: ToolCall, result: ToolResult | None
) -> bool:
    """Evaluate reader progress only after its result and history barriers."""
    if call.name != READ_AGENT_MESSAGES_TOOL_NAME:
        return False
    from .fleet_message_tools import MessageToolResult

    if (
        isinstance(result, MessageToolResult)
        and result.ok
        and type(result.collected_count) is int
        and result.collected_count > 0
    ):
        state.recent_calls.clear()
        return False
    if _detect_cycle(state.recent_calls) is None:
        return False
    state.add(
        STEP_ERROR,
        summary="Agent stopped: repeated progress reads without making progress.",
    )
    return True


# --- Tool-record projections -------------------------------------------------


def _message_metadata(result: ToolResult | None = None) -> str:
    from .fleet_message_tools import metadata

    return metadata(result)


def _projection_opt_in(state: LoopState, call: ToolCall) -> bool | None:
    """Return the catalog-authoritative projection mode, or None on error."""
    if call.name in SCOPED_FOLDER_TOOL_NAMES:
        return True
    try:
        return bool(state.deps.has_tool_record_projection(call))
    except Exception:  # noqa: BLE001 -- an unknown mode must fail closed
        return None


def _project_record(
    state: LoopState,
    audience: ToolProjectionAudience,
    call: ToolCall,
    result: ToolResult | None = None,
) -> ToolRecordProjection:
    """Project one non-model tool consumer without ever formatting raw data."""
    if call.name in SCOPED_FOLDER_TOOL_NAMES:
        if audience == "display":
            return default_tool_record_projection(call, result)
        if audience == "cycle":
            try:
                arguments = json.dumps(call.args, sort_keys=True).encode()
            except (TypeError, ValueError):
                arguments = b""
            return ToolRecordProjection(arguments={"digest": hashlib.sha256(arguments).hexdigest()})
        label = (
            "External folder operation completed"
            if result and result.ok
            else "External folder operation did not complete"
        )
        return ToolRecordProjection(
            arguments={}, content=label, error=label, ok=result.ok if result else None
        )
    if call.name in MESSAGE_TOOL_NAMES and audience not in {
        "continuation",
        "cycle",
    }:
        return ToolRecordProjection(
            arguments={},
            content=_message_metadata(result),
            error=_message_metadata(result),
            ok=result.ok if result is not None else None,
        )
    opted_in = _projection_opt_in(state, call)
    if opted_in is None:
        return failed_tool_record_projection(call, result, "ProjectionDetectionError")
    # Existing providers preserve their former serializer behavior,
    # including Python JSON's NaN/Infinity spellings.  Strict JSON is an
    # opt-in provider contract only.
    if not opted_in:
        return default_tool_record_projection(call, result)
    try:
        projected = state.deps.project_tool_record(audience, call, result)
        if not isinstance(projected, ToolRecordProjection):
            raise TypeError("tool projection returned an invalid value")
        if (
            not isinstance(projected.content, str)
            or not isinstance(projected.error, str)
            or not isinstance(projected.error_category, str)
            or projected.ok not in {None, True, False}
        ):
            raise TypeError("tool projection contains invalid metadata")
        json.dumps(dict(projected.arguments), sort_keys=True, allow_nan=False)
        return projected
    except Exception as exc:  # noqa: BLE001 -- consumer boundaries fail closed
        return failed_tool_record_projection(
            call, result, type(exc).__name__[:64] or "ProjectionError"
        )


def _projection_arguments_json(projection: ToolRecordProjection) -> str:
    """Serialize the projection, never the original call arguments."""
    try:
        return json.dumps(dict(projection.arguments), sort_keys=True)
    except Exception:  # noqa: BLE001 -- projection metadata must remain bounded
        return "{}"


def _projection_result_content(
    projection: ToolRecordProjection, result: ToolResult
) -> str:
    """Keep the existing error-prefix contract for compatibility providers."""
    return projection.content if result.ok else f"ERROR: {projection.error}"


# --- Provider continuation ---------------------------------------------------


def _project_continuation_checkpoint(
    state: LoopState,
    checkpoint: ProviderContinuationCheckpoint,
) -> ProviderContinuationCheckpoint:
    """Remove sensitive call bodies before a checkpoint crosses durability."""
    projected_rounds: list[ContinuationRound] = []
    for round_ in checkpoint.rounds:
        changed = False
        projected_calls: list[ContinuationCall] = []
        for continuation_call in round_.calls:
            try:
                arguments = json.loads(continuation_call.arguments)
                if not isinstance(arguments, dict):
                    raise ValueError
            except Exception:
                arguments = {}
            tool_call = ToolCall(
                name=continuation_call.name,
                args=arguments,
                call_id=continuation_call.call_id,
                raw_arguments=continuation_call.arguments,
            )
            opted_in = _projection_opt_in(state, tool_call)
            if opted_in is False:
                projected_calls.append(continuation_call)
                continue
            result = None
            if continuation_call.result is not None:
                if continuation_call.state == "completed":
                    result = ToolResult(ok=True, content=continuation_call.result.value)
                else:
                    result = ToolResult(ok=False, error=continuation_call.result.value)
            projection = _project_record(state, "continuation", tool_call, result)
            safe_arguments = _projection_arguments_json(projection)
            safe_result = (
                None
                if result is None
                else ContinuationResult(
                    projection.content if result.ok else projection.error
                )
            )
            changed = changed or (
                safe_arguments != continuation_call.arguments
                or safe_result != continuation_call.result
            )
            projected_calls.append(
                replace(
                    continuation_call,
                    arguments=safe_arguments,
                    result=safe_result,
                )
            )
        assistant_content = round_.assistant_content
        if changed and projected_calls:
            assistant_content = "; ".join(
                f"Tool call recorded: {call.name}" for call in projected_calls
            )
        projected_rounds.append(
            replace(
                round_,
                assistant_content=assistant_content,
                calls=tuple(projected_calls),
            )
        )
    return replace(checkpoint, rounds=tuple(projected_rounds))


def _persist_continuation(
    state: LoopState,
    event: ProviderContinuationEvent,
    model_result: str | None = None,
) -> bool:
    deps = state.deps
    original = event
    projected = persisted = False
    try:
        if isinstance(event, ToolBatchReady):
            event = replace(
                event,
                checkpoint=_project_continuation_checkpoint(state, event.checkpoint),
            )
        elif isinstance(event, FinalContinuation):
            event = replace(
                event,
                checkpoint=_project_continuation_checkpoint(state, event.checkpoint),
            )
        projected = True
        deps.persist_provider_continuation(event)
        # Committed: a later failure must never read as "unwritten".
        persisted = True
        if deps.acknowledge_provider_continuation is not None:
            deps.acknowledge_provider_continuation(original, event, model_result)
    except Exception as exc:
        # Deferred: only a failed persist needs the code table (ADR-097).
        from tldw_chatbook.Chat.provider_continuation_diagnostics import (
            ACKNOWLEDGE_FAILED,
            PROJECTION_FAILED,
            store_failure_code,
        )

        store_failure = (
            ACKNOWLEDGE_FAILED
            if persisted
            else store_failure_code(exc)
            if projected
            else PROJECTION_FAILED
        )
        state.continuation_store_failure = store_failure
        logger.warning(
            "Provider continuation persist failed: event={} store_failure={} "
            "error_type={} cause_type={}",
            type(event).__name__,
            store_failure,
            type(exc).__name__,
            type(exc.__cause__).__name__,
        )
        return False
    return True


def _keep_reply_without_replay(state: LoopState) -> bool:
    """Decide whether a failed final checkpoint may cost only its replay.

    TASK-34100.3 AC#2: a tool-free first final checkpoint (no active
    checkpoint) only preserves reasoning for replay on the next turn, which
    the provider accepts but never requires. When the store wrote nothing,
    the reply the provider already delivered is kept as an ordinary assistant
    reply and the trace says reasoning was not preserved. A tool run's final
    checkpoint, or a failure after a commit, still fails closed.
    """
    from tldw_chatbook.Chat.provider_continuation_diagnostics import (
        UNWRITTEN_STORE_FAILURES,
        continuation_reason_states,
    )

    store_failure = state.continuation_store_failure
    if (
        state.continuation_checkpoint is not None
        or store_failure not in UNWRITTEN_STORE_FAILURES
    ):
        return False
    logger.warning(
        "Reasoning not preserved for replay: store_failure={}", store_failure
    )
    _trace(
        state,
        STEP_MODEL_ERROR,
        summary="Reasoning not preserved for replay",
        status="failed",
        field_states={
            "payload": "omitted",
            **continuation_reason_states("final_persist_failed", store_failure),
        },
        sensitivity="diagnostic",
    )
    state.continuation_store_failure = None
    return True


def _transition_call(
    state: LoopState,
    call: ToolCall,
    target: str,
    result: ContinuationResult | None = None,
    *,
    model_result: str | None = None,
) -> bool:
    checkpoint = state.continuation_checkpoint
    context = state.deps.continuation_context
    if checkpoint is None or context is None:
        return False
    revision = checkpoint.checkpoint_revision
    if target == "executing":
        event: ProviderContinuationEvent = ToolCallExecuting(
            context=context,
            call_id=call.call_id,
            expected_checkpoint_revision=revision,
        )
    else:
        if result is None:
            return False
        event = ToolCallFinished(
            context=context,
            call_id=call.call_id,
            expected_checkpoint_revision=revision,
            target_state=target,  # type: ignore[arg-type]
            result=result,
        )
    if not _persist_continuation(state, event, model_result):
        return False
    try:
        state.continuation_checkpoint = transition_provider_call(
            checkpoint,
            call_id=call.call_id,
            expected_revision=revision,
            target=target,  # type: ignore[arg-type]
            result=result,
        )
    except Exception:
        return False
    return True


def _expand_restore_history(
    state: LoopState,
    checkpoint: ProviderContinuationCheckpoint,
    live_result: tuple[ToolCall, str] | None = None,
) -> bool:
    expand = state.deps.expand_provider_continuation
    if expand is None:
        return False
    try:
        rows = expand(checkpoint)
    except Exception:
        return False
    if type(rows) is not list or any(type(row) is not dict for row in rows):
        return False
    live_contents = {
        row["tool_call_id"]: row["content"]
        for row in state.messages
        if row.get("tool_call_id") and isinstance(row.get("content"), PluginContextText)
    }
    if live_result is not None:
        live_call, live_content = live_result
        if isinstance(live_content, PluginContextText):
            live_contents[live_call.call_id] = live_content
    for index, row in enumerate(rows):
        original = live_contents.get(row.get("tool_call_id"))
        if original is not None:
            original.checked_origins()
            if row.get("content") != original:
                return False
            rows[index] = {**row, "content": original}
    if state.restore_history_start is None:
        state.restore_history_start = len(state.messages)
    if (
        rows and state.deps.continuation_owner_key
        and (checkpoint.native_target is not None or checkpoint.provider == "deepseek")
    ):
        context = state.deps.continuation_context
        if context is None or not context.owner_message_id:
            return False
        rows[0] = {**rows[0], state.deps.continuation_owner_key: context.owner_message_id}
    state.messages[state.restore_history_start :] = rows
    return True


def _restore_provider_continuation(
    state: LoopState,
    checkpoint: ProviderContinuationCheckpoint,
    target: ContinuationRestoreTarget | None,
    resume: bool,
) -> RunOutcome | None:
    """Before turn one: validate a persisted continuation and queue its pending calls."""
    deps = state.deps
    context = deps.continuation_context
    try:
        if target is None:
            raise ValueError
        validate_continuation_restore(checkpoint, target)
    except Exception:
        return _continuation_error(state, "restore_target_invalid")
    if checkpoint.state != "active" or not _valid_continuation_context(
        context, deps.persist_provider_continuation
    ):
        return _continuation_error(state, "restore_context_invalid")
    if not resume:
        state.add(
            STEP_ERROR,
            summary="Provider continuation is paused; explicit resume is required.",
        )
        return _loop_outcome(state, RUN_STUCK)
    if any(
        call.state == "executing" for round_ in checkpoint.rounds for call in round_.calls
    ):
        state.add(
            STEP_ERROR,
            summary=(
                "Provider continuation is blocked because a tool result is "
                "ambiguous; discard and retry safely."
            ),
        )
        return _loop_outcome(state, RUN_STUCK)
    if not _expand_restore_history(state, checkpoint):
        return _continuation_error(state, "restore_history_unavailable")
    state.continuation_checkpoint = checkpoint
    state.restored_calls = []
    for round_ in checkpoint.rounds:
        calls = [
            ToolCall(
                name=call.name,
                args=json.loads(call.arguments),
                call_id=call.call_id,
                raw_arguments=call.arguments,
            )
            for call in round_.calls
        ]
        for canonical, call in zip(round_.calls, calls):
            if canonical.state == "pending":
                state.restored_calls.append(call)
    return None


# --- Budgets -----------------------------------------------------------------


def _budget_fractions(state: LoopState) -> dict:
    budget = state.config.budget
    used = {}
    if budget.max_model_turns:
        used["model-turn"] = state.model_turns / budget.max_model_turns
    if budget.max_steps:
        used["step"] = state.budget_steps / budget.max_steps
    if budget.max_wall_seconds:
        used["wall-clock"] = (
            state.deps.clock() - state.started
        ) / budget.max_wall_seconds
    if budget.max_total_tokens:
        used["token"] = state.total_tokens / budget.max_total_tokens
    return used


def _exhausted(state: LoopState, kind: str) -> RunOutcome:
    """One summary call without catalog tools, then an honest RUN_STUCK.

    TASK-26001. The error step is recorded FIRST so an exhausted run stays
    distinguishable from success whatever the wrap-up does (AC#6). The
    wrap-up is one call with no catalog schemas (runtime tools stay) -- any
    tool call in its response is ignored, so it cannot loop or spawn (AC#4)
    -- and a failure inside it costs only the summary, never the termination (AC#5).
    Skipped mid-continuation: a wrap-up request without the in-flight
    checkpoint would trip provider-continuation validation.
    """
    from tldw_chatbook.Chat.local_reasoning import EXCHANGE_CONTINUATION_KEY

    deps = state.deps
    reason = {
        "step": RunTerminationReason.STEP_LIMIT,
        "model-turn": RunTerminationReason.MODEL_TURN_LIMIT,
        "wall-clock": RunTerminationReason.WALL_LIMIT,
        "token": RunTerminationReason.TOKEN_LIMIT,
    }[kind]
    state.add(STEP_ERROR, summary=f"{kind} budget exhausted")
    from .automatic_work_runtime import current_automatic_work

    automatic = current_automatic_work()
    if automatic is not None and automatic.goal is not None:
        return _loop_outcome(state, RUN_STUCK, termination_reason=reason)
    if state.continuation_checkpoint is not None or deps.should_cancel():
        return _loop_outcome(state, RUN_STUCK, termination_reason=reason)
    try:
        # The COHERENT prefix, not raw `messages`: a step-budget
        # exhaustion can land mid-batch, where raw history ends inside a
        # half-answered native tool_calls pair -- exactly the shape that
        # poisons a provider call (the fleet-continuation coherence
        # property caught this in the first implementation).
        hook_rows = (
            deps.await_hook_checkpoints()
            if deps.await_hook_checkpoints is not None
            else ()
        )
        wrap_messages = list(state.messages[: state.coherent_len])
        wrap_messages.extend(hook_rows)
        wrap_messages.append(
            {
                "role": "user",
                "content": BUDGET_WRAPUP_INSTRUCTION.format(kind=kind),
                EXCHANGE_CONTINUATION_KEY: True,
            }
        )
        wrap_turn = (
            state.active_call_model_with_continuation(wrap_messages, (), None)
            if state.active_call_model_with_continuation is not None
            else state.active_call_model(wrap_messages, ())
        )
        state.total_tokens += getattr(wrap_turn, "tokens", 0) or 0
        # TASK-48402: a fence in the wrap-up reply is a call it cannot make.
        summary_text = strip_trailing_open_fence(
            text_beside_tool_fence(str(getattr(wrap_turn, "text", "") or ""))
        )
        if summary_text and getattr(wrap_turn, "synthetic_text", False) is not True:
            return _loop_outcome(
                state, RUN_STUCK, termination_reason=reason, final_text=summary_text
            )
    except Exception:  # noqa: BLE001 -- the summary is best-effort
        _trace(
            state,
            STEP_MODEL_ERROR,
            summary="Budget wrap-up call failed; terminating without one",
            status="failed",
            field_states={"payload": "omitted"},
            sensitivity="diagnostic",
        )
    return _loop_outcome(state, RUN_STUCK, termination_reason=reason)


def _maybe_deliver_budget_warning(state: LoopState) -> None:
    """Tell the model ONCE, cache-safely, that the budget is running out.

    Only ever attaches to the newest message and only when that message is
    a tool result (native ``role:"tool"`` or the fence-protocol user-role
    result) -- appending to the last message keeps every earlier byte
    identical, so the provider prompt-cache prefix is preserved (AC#2),
    and no synthetic user turn is inserted (AC#1). When the newest message
    is not a tool result the delivery simply waits for the next iteration.
    """
    if state.budget_warning_delivered or not state.messages:
        return
    fractions = _budget_fractions(state)
    if not fractions:
        return
    kind, fraction = max(fractions.items(), key=lambda kv: kv[1])
    if fraction < state.config.budget.budget_warning_fraction:
        return
    newest = state.messages[-1]
    if not isinstance(newest, dict):
        return
    content = str(newest.get("content") or "")
    is_tool_result = newest.get("role") == "tool" or (
        newest.get("role") == "user" and content.startswith(FENCE_TOOL_RESULT_PREFIX)
    )
    if not is_tool_result:
        return
    newest["content"] = carry_plugin_context(
        content + BUDGET_WARNING_TEMPLATE.format(percent=int(fraction * 100), kind=kind),
        newest.get("content", ""),
    )
    state.budget_warning_delivered = True


# --- Turn phases (TASK-36950.2), in loop order -------------------------------


def _phase_turn_start(state: LoopState) -> RunOutcome | None:
    """Loop top: Stop, the four budgets, hook checkpoints, the budget warning."""
    deps, budget = state.deps, state.config.budget
    if deps.should_cancel():
        _trace(
            state,
            STEP_MODEL_CANCELLED,
            summary="Model request cancelled",
            status="cancelled",
            field_states={"payload": "omitted"},
            sensitivity="diagnostic",
        )
        return _loop_outcome(state, RUN_CANCELLED)
    if state.budget_steps >= budget.max_steps:
        return _exhausted(state, "step")
    if state.model_turns >= budget.max_model_turns:
        return _exhausted(state, "model-turn")
    if deps.clock() - state.started > budget.max_wall_seconds:
        return _exhausted(state, "wall-clock")
    if budget.max_total_tokens and state.total_tokens >= budget.max_total_tokens:
        return _exhausted(state, "token")
    if deps.await_hook_checkpoints is not None:
        hook_rows = deps.await_hook_checkpoints()

        existing_hook_blocks = {
            (str(row.get("content")), row["content"].checked_hook_origins())
            for row in state.messages
            if isinstance(row.get("content"), PluginContextText)
        }
        state.messages.extend(
            {**row, EPHEMERAL_ORIGIN_KEY: "hooks_v2"}
            for row in hook_rows
            if not isinstance(row.get("content"), PluginContextText)
            or (str(row["content"]), row["content"].checked_hook_origins())
            not in existing_hook_blocks
        )
        if deps.should_cancel():
            return _loop_outcome(state, RUN_CANCELLED)
    _maybe_deliver_budget_warning(state)
    return None


def _append_steering(state: LoopState, entries) -> None:
    """Append drained mailbox entries as user turns, each with its step and record."""
    from tldw_chatbook.Chat.local_reasoning import EXCHANGE_CONTINUATION_KEY

    if entries:  # TASK-47849: a correction starts fresh
        state.kept_answer, state.consecutive_unoffered_turns = "", 0
        state.unoffered_streak_names = ()
    for steer_source, steer_text, source_event_id in entries:
        # TASK-28227 AC#4: a redirect that missed its model
        # call (tool was executing) degrades to the pre-call drain,
        # but stays a PLAIN user reply -- it is a correction,
        # not injected guidance.
        steer_message = (
            steer_text
            if steer_source == STEERING_SOURCE_REDIRECT
            else format_steering_message(steer_source, steer_text)
        )
        state.messages.append(
            {
                "role": "user",
                "content": steer_message,
                EXCHANGE_CONTINUATION_KEY: True,
            }
        )
        state.add(
            STEP_STEERING,
            summary=(
                "Consumed " + steer_source
                if steer_source.startswith("peer:")
                else steer_message[:200]
            ),
            parent_event_id=source_event_id,
            source_event_id=source_event_id,
        )
        _emit_record(
            state.deps,
            "steering",
            content=(steer_source if steer_source.startswith("peer:") else steer_message),
            tool="",
            status=("consumed" if steer_source.startswith("peer:") else steer_source),
            call_id="",
        )


def _drain_steering(state: LoopState) -> None:
    """Fleet steering drain (PR3b Task 1) -- THE protocol-coherent point.

    Deliberately here and nowhere else: every previous batch's results are
    fully appended by now (via `_append_tool_result`, both protocols), the
    restoring branch is structurally skipped (so this can never collide
    with `_expand_restore_history`'s slice-rewrite), and the budget/cancel
    checks at the loop top ran first (a dead run never consumes a mailbox).
    Wrapped never-raise like `on_step`: a broken drain costs the delivery,
    never the run.
    """
    deps = state.deps
    if deps.drain_mailbox is None and deps.drain_mailbox_with_causes is None:
        return
    try:
        entries = (
            deps.drain_mailbox_with_causes()
            if deps.drain_mailbox_with_causes is not None
            else [(source, text, None) for source, text in deps.drain_mailbox()]
        )
        _append_steering(state, entries)
    except Exception:  # noqa: BLE001 — containment, like on_step
        logger.opt(exception=True).warning(
            "drain_mailbox raised; steering delivery skipped for this turn"
        )


def _reserve_context_trace(state: LoopState) -> AgentStep | None:
    """Reserve the run's one context-attached/injected trace pair, once."""
    deps = state.deps
    if state.context_trace_reserved or deps.reserve_context_trace is None:
        return None
    state.context_trace_reserved = True
    attached = AgentStep(
        index=TRACE_STEP_INDEX_BASE + state.trace_steps,
        kind="context_attached",
        created_at=safe_utc_timestamp(deps.wall_clock),
        owner_seq=_claim_owner_seq(state),
    )
    state.trace_steps += 1
    injected = AgentStep(
        index=TRACE_STEP_INDEX_BASE + state.trace_steps,
        kind="context_injected",
        created_at=attached.created_at,
        owner_seq=_claim_owner_seq(state),
        parent_step_index=attached.index,
        source_step_index=attached.index,
    )
    state.trace_steps += 1
    try:
        if deps.reserve_context_trace(attached, injected):
            return injected
    except Exception:  # noqa: BLE001 — capture is never load-bearing
        pass
    return None


def _phase_model_turn(state: LoopState) -> RunOutcome | object | None:
    """This turn's calls: a restored batch, or the drain and one model call."""
    deps = state.deps
    state.restoring_batch = state.restored_calls is not None and bool(
        state.restored_calls
    )
    state.ephemeral_continuation = False
    if state.restoring_batch:
        calls = state.restored_calls or []
        state.restored_calls = None
        state.turn = ModelTurn(tool_calls=tuple(calls))
        state.calls = calls
        return None
    state.restored_calls = None
    _drain_steering(state)
    # PR3b Task 4: THE boundary. Everything appended so far --
    # every previous batch's fully-paired results, and the
    # steering messages just delivered above -- is exactly what
    # this model call is about to see, so this is the largest
    # prefix a retained transcript may ever carry. Set AFTER the
    # drain so delivered steering is part of what a resumed child
    # remembers (it saw it), and never updated in the restoring
    # branch (whose slice-rewrite makes any mid-restore capture
    # unsafe -- a terminal return there keeps the previous
    # boundary instead).
    state.coherent_len = len(state.messages)
    context_injected_step = _reserve_context_trace(state)
    state.model_request_step = _trace(
        state,
        STEP_MODEL_REQUEST_STARTED,
        summary="Model request started",
        status="started",
        field_states={"payload": "omitted"},
        sensitivity="diagnostic",
        parent_step_index=(
            context_injected_step.index if context_injected_step else None
        ),
        source_step_index=(
            context_injected_step.index if context_injected_step else None
        ),
    )
    if deps.fallback is not None and deps.fallback.pre_tool_only:
        state.model_turns += 1
    try:
        turn = (
            state.active_call_model_with_continuation(
                state.messages,
                tuple(state.active),
                state.continuation_checkpoint,
            )
            if state.active_call_model_with_continuation is not None
            else state.active_call_model(state.messages, tuple(state.active))
        )
    except Exception as exc:
        recovered = _recover_model_failure(state, exc)
        if recovered is not None:
            return recovered
        raise
    state.turn = turn
    state.model_response_step = _trace(
        state,
        STEP_MODEL_RESPONSE_COMPLETED,
        summary="Model response completed",
        status="completed",
        field_states={"payload": "omitted"},
        sensitivity="diagnostic",
        parent_step_index=state.model_request_step.index,
    )
    if deps.fallback is None or not deps.fallback.pre_tool_only:
        state.model_turns += 1
    state.total_tokens += turn.tokens
    calls = list(turn.tool_calls)
    if calls:
        # ADR-332: native turns -- the assistant text of the same
        # turn (less any fence call in it) is the rationale for every call.
        calls = list(with_preamble_rationale(calls, text_beside_tool_fence(turn.text)))
    state.calls = calls
    return None


def _recover_model_failure(
    state: LoopState, exc: Exception
) -> RunOutcome | object | None:
    """The model call raised: retry in place, or switch provider.

    Returns ``NEXT_TURN`` to re-ask, a ``RunOutcome`` on Stop, or ``None``
    after tracing the failure, and the caller then re-raises ``exc``.
    """
    # ADR-097 boot ratchet: deferred off the boot path (loads on first use).
    from .fallback_chain import is_credit_terminal
    from tldw_chatbook.Provider_Contract import (
        ChatModelUnavailableError,
        ChatUnreadableReplyError,
    )
    from .history_projection import ProjectionError, project_history_for_protocol
    from .model_retry import (
        RetryPolicy,
        is_transient_model_error,
        retry_delay_seconds,
    )

    deps, budget = state.deps, state.config.budget
    model_request_step = state.model_request_step
    if deps.fallback is not None and deps.fallback.pre_tool_only and deps.should_cancel():
        return _loop_outcome(state, RUN_CANCELLED)
    # TASK-25901: a transient provider failure used to discard the
    # whole run along with every tool result already in it. Retry
    # in place -- deliberately NOT by rebuilding LoopDeps, which
    # would reset the wall-budget origin TASK-25913's tool clamp
    # reads from and quietly make that bound permissive.
    if (
        is_transient_model_error(exc)
        and state.model_retry_attempts < budget.max_model_retries
    ):
        # Backoff shape for transient model failures (TASK-25901); the
        # attempt COUNT is per-run config, this is only the delay curve.
        delay = retry_delay_seconds(
            state.model_retry_attempts + 1,
            exc,
            RetryPolicy(max_attempts=0, base_delay=1.0, max_delay=30.0),
        )
        remaining_wall = budget.max_wall_seconds - (deps.clock() - state.started)
        if delay <= remaining_wall:
            state.model_retry_attempts += 1
            _trace(
                state,
                STEP_MODEL_ERROR,
                summary=(
                    f"Model request failed; retry "
                    f"{state.model_retry_attempts} of "
                    f"{budget.max_model_retries} in {delay:.2f}s "
                    f"({type(exc).__name__})"
                ),
                status="failed",
                field_states={"payload": "omitted"},
                sensitivity="diagnostic",
                parent_step_index=model_request_step.index,
            )
            # Sliced so a Stop during backoff is honoured within
            # half a second instead of holding a cancelled run for
            # up to the full delay (review minor, 2026-08-31).
            slept = 0.0
            while slept < delay and not deps.should_cancel():
                step_sleep = min(0.5, delay - slept)
                deps.sleep(step_sleep)
                slept += step_sleep
            return NEXT_TURN
    # ADR-110: fallback is consulted only AFTER retry declines --
    # retries exhausted on a transient error, or a credit/quota-
    # terminal class retry cannot help with. Refused outright while
    # a provider continuation is in flight: mid-continuation
    # history is provider-specific state that cannot be projected
    # faithfully (decision 5; review I4).
    if (
        deps.fallback is not None
        and state.fallback_candidates
        and state.continuation_checkpoint is None
        and not deps.should_cancel()
        and (not deps.fallback.pre_tool_only or not state.tool_activity_proposed)
        and (
            is_transient_model_error(exc)
            or (
                deps.fallback.pre_tool_only
                and isinstance(exc, ChatModelUnavailableError)
            )
            or (not deps.fallback.pre_tool_only and is_credit_terminal(exc))
            # TASK-34100.5.2: never re-asked, but another provider may read it
            # (dev's 502 reached the chain once its retries ran out).
            or isinstance(exc, ChatUnreadableReplyError)
        )
    ):
        while state.fallback_candidates:
            candidate = state.fallback_candidates.pop(0)
            candidate_name = (
                f"{candidate.provider}/{candidate.model}"
                if candidate.model
                else candidate.provider
            )
            skip_reason = candidate.skip_reason
            if candidate.ready and deps.fallback.refuse is not None:
                skip_reason = deps.fallback.refuse(candidate)
            if not candidate.ready or skip_reason:
                _trace(
                    state,
                    STEP_MODEL_ERROR,
                    summary=(
                        f"Provider fallback skipped: "
                        f"{candidate_name} "
                        f"({skip_reason})"
                    ),
                    status="failed",
                    field_states={"payload": "omitted"},
                    sensitivity="diagnostic",
                    parent_step_index=model_request_step.index,
                )
                continue
            try:
                projected = project_history_for_protocol(
                    state.messages, native=candidate.native
                )
            except ProjectionError as projection_error:
                _trace(
                    state,
                    STEP_MODEL_ERROR,
                    summary=(
                        f"Provider fallback refused: "
                        f"{candidate.provider} (history not "
                        f"projectable: {projection_error})"
                    ),
                    status="failed",
                    field_states={"payload": "omitted"},
                    sensitivity="diagnostic",
                    parent_step_index=model_request_step.index,
                )
                continue
            new_call = deps.fallback.build(
                candidate if deps.fallback.pre_tool_only else candidate.provider
            )
            if new_call is None:
                # Review M-1: the only silent skip in the chain
                # walk -- trace it like the unready skip, or a
                # user's configured candidate vanishes without a
                # word.
                _trace(
                    state,
                    STEP_MODEL_ERROR,
                    summary=(
                        f"Provider fallback skipped: "
                        f"{candidate.provider} (could not build "
                        f"a model call for it)"
                    ),
                    status="failed",
                    field_states={"payload": "omitted"},
                    sensitivity="diagnostic",
                    parent_step_index=model_request_step.index,
                )
                continue
            # Length-preserving by construction, so coherent_len
            # and every step index stay valid; in-place so the
            # projection becomes the run's canonical history
            # (decision 4 -- the run now IS the new protocol).
            if deps.fallback.select is not None:
                deps.fallback.select(candidate)
            state.messages[:] = projected
            state.active_call_model = new_call
            state.active_call_model_with_continuation = new_call
            _trace(
                state,
                STEP_MODEL_ERROR,
                summary=(
                    f"Provider fallback: {state.active_provider} -> "
                    f"{candidate_name} "
                    f"(after {type(exc).__name__})"
                ),
                status="failed",
                field_states={"payload": "omitted"},
                sensitivity="diagnostic",
                parent_step_index=model_request_step.index,
            )
            state.active_provider = candidate_name
            return NEXT_TURN
    _trace(
        state,
        STEP_MODEL_ERROR,
        summary="Model request failed",
        status="failed",
        field_states={"payload": "omitted"},
        sensitivity="diagnostic",
        parent_step_index=model_request_step.index,
    )
    return None


def _phase_redirect(state: LoopState) -> object | None:
    """Fence-parse a text turn, then honour an active-turn redirect."""
    deps, turn = state.deps, state.turn
    if not state.calls:
        _visible, fenced = split_visible_text_and_tool_call(turn.text)
        if fenced is not None:
            # ADR-332: fence turns -- the visible text preceding the
            # fence is the fallback rationale (explicit key wins inside
            # with_preamble_rationale).
            state.calls = list(with_preamble_rationale([fenced], _visible))
    if state.calls:
        state.tool_activity_proposed = True
        # A tool call is content: it resets the empty streak even when the
        # turn carried no text, which is the ordinary shape of a model
        # deciding to call a tool (TASK-26002 AC#5). Sits AFTER the fence
        # split on purpose -- a call parsed out of fence text is as much
        # content as a native one, and fence providers (mostly local
        # inference servers) are exactly the flaky-empties population this
        # guard was written for (review I1, 2026-08-31).
        state.consecutive_empty_turns = 0
    # TASK-28227: an active-turn redirect. The service aborted the
    # in-flight model request (the transport returns early with the
    # partial), so this turn is the CUT-OFF response: keep its visible
    # text as assistant context, drop its tool calls (the user just
    # cancelled them), append the correction as a plain user message, and
    # re-ask -- via `NEXT_TURN`, never loop re-entry, so the sticky
    # fallback switch living on the state survives a redirect
    # (ADR-110). Ordering pins: Stop wins (a cancelled run never
    # redirects), and a mid-continuation turn refuses -- the entry stays
    # in the mailbox and degrades to the next pre-call drain (AC#4),
    # because rewriting a turn whose batch is durably persisted would
    # corrupt the checkpoint contract.
    if not (
        deps.has_pending_redirect is not None
        and not state.restoring_batch
        and state.continuation_checkpoint is None
        and turn.provider_continuation is None
        # Probe order matters: has_pending_redirect FIRST, so the
        # common no-redirect turn never spends an extra should_cancel
        # poll (test_fleet_stop_semantics counts those polls exactly).
        # Stop still beats redirect -- the cancel check runs whenever a
        # redirect is actually pending.
        and deps.has_pending_redirect()
        and not deps.should_cancel()
    ):
        return None
    try:
        entries = (
            deps.drain_mailbox_with_causes()
            if deps.drain_mailbox_with_causes is not None
            else [
                (source, text, None)
                for source, text in (deps.drain_mailbox() if deps.drain_mailbox else [])
            ]
        )
    except Exception:  # noqa: BLE001 -- containment, like the pre-call drain
        logger.opt(exception=True).warning(
            "redirect drain raised; classifying the turn normally"
        )
        entries = []
    if not entries:
        return None
    visible, _cut_fence = split_visible_text_and_tool_call(turn.text)
    visible = strip_trailing_open_fence(visible)
    # Review F3: the redirected model turn never reaches the
    # STEP_MODEL record (`NEXT_TURN` skips it), so without
    # this the cut partial would survive ONLY inside `messages`.
    _trace(
        state,
        STEP_STEERING,
        summary=(
            "Turn redirected by user; "
            f"{len(visible.strip())} chars of partial retained"
        ),
        status="redirected",
        sensitivity="diagnostic",
    )
    if visible.strip():
        # AC#3: the partial the user watched stream stays in
        # context; the fence (a call the user just cancelled)
        # does not, and is never executed.
        state.messages.append({"role": "assistant", "content": visible.strip()})
    _append_steering(state, entries)
    return NEXT_TURN


def _phase_persist_tool_batch(state: LoopState) -> RunOutcome | None:
    """Durably persist a tool batch's provider continuation before any dispatch."""
    deps, calls, turn = state.deps, state.calls, state.turn
    if state.restoring_batch or not calls:
        return None
    candidate = turn.provider_continuation
    if candidate is not None:
        context = deps.continuation_context
        if not _valid_continuation_context(
            context, deps.persist_provider_continuation
        ):
            return _continuation_error(state, "batch_context_invalid")
        if not _continuation_calls_match(
            candidate, calls, turn.text, turn.assistant_message
        ):
            return _continuation_error(state, "batch_calls_mismatch")
        expected_revision = (
            state.continuation_checkpoint.checkpoint_revision
            if state.continuation_checkpoint is not None
            else None
        )
        if not _valid_batch_update(state.continuation_checkpoint, candidate):
            return _continuation_error(state, "batch_revision_invalid")
        batch_event = ToolBatchReady(
            context=context,  # type: ignore[arg-type]
            checkpoint=candidate,
            expected_checkpoint_revision=expected_revision,
        )
        if not _persist_continuation(state, batch_event):
            return _continuation_error(state, "batch_persist_failed")
        state.first_native_continuation_batch = (
            state.continuation_checkpoint is None
            and (candidate.native_target is not None or candidate.provider == "deepseek")
        )
        state.continuation_checkpoint = candidate
        state.ephemeral_continuation = bool(
            context is not None and context.durability == "ephemeral"
        )
    elif state.continuation_checkpoint is not None:
        return _continuation_error(state, "batch_checkpoint_missing")
    return None


def _phase_settle_text_turn(state: LoopState) -> RunOutcome | object | None:
    """A turn without tool calls: late Stop, cut-off call, empty-turn guard,
    final continuation."""
    if state.calls:
        return None
    deps, turn, config = state.deps, state.turn, state.config
    assert turn is not None  # the model step ran before this phase
    text = strip_trailing_open_fence(turn.text or "")
    # A Stop can land while this (tool-call-free) turn was still
    # streaming. There is no further step/tool-call boundary ahead.
    if deps.should_cancel():
        _trace(
            state,
            STEP_MODEL_CANCELLED,
            summary="Model response cancelled after transport completion",
            status="cancelled",
            field_states={"payload": "omitted"},
            sensitivity="diagnostic",
            parent_step_index=state.model_response_step.index,
            source_step_index=state.model_request_step.index,
        )
        return _loop_outcome(state, RUN_CANCELLED, final_text=text)
    # TASK-48402 review round 13: a reply that ends inside a call it never
    # finished is not an answer. It almost always hit the output limit, so it
    # stops here, before anything about it is recorded, and is not retried (a
    # retry repeats the same long reply). Prose before the call is kept. The
    # summary is for the model and the run log; each consumer adds its advice.
    if text != (turn.text or ""):
        summary = (
            f"The reply from provider '{state.active_provider}' model "
            f"'{config.model}' stopped partway through a tool call, usually "
            "at its output limit, so the call did not run"
        )
        state.add(
            STEP_ERROR,
            summary=summary,
            status=RunTerminationReason.REPLY_CUT_OFF.value,  # the Console shows it
        )
        # Round 15: the run log explains the stop, as the other stops' do; the
        # cut turn itself gets no record, so its fragment stays unsearchable.
        _emit_record(deps, "error", content=summary, status=RUN_STUCK)
        return _loop_outcome(
            state,
            RUN_STUCK,
            final_text=text,
            termination_reason=RunTerminationReason.REPLY_CUT_OFF,
        )
    # TASK-26002 + review I2 (2026-08-31): an empty turn is a provider
    # fault and must be classified BEFORE anything about it is
    # persisted. Previously the state="complete" continuation branch
    # below ran first, durably recording a FinalContinuation with
    # empty content -- and the retry then re-asked with a *completed*
    # checkpoint in flight, a shape the validators were never written
    # for. Skipping persistence here also keeps blank model steps out
    # of the transcript and the run log.
    if not str(turn.text or "").strip():
        state.consecutive_empty_turns += 1
        if state.consecutive_empty_turns >= EMPTY_TURN_LIMIT:
            state.add(
                STEP_ERROR,
                summary=(
                    f"{state.consecutive_empty_turns} consecutive empty "
                    f"responses from provider "
                    f"'{state.active_provider}' model "
                    f"'{config.model}' — stopping rather than "
                    f"retrying a deterministic fault"
                ),
            )
            return _loop_outcome(state, RUN_STUCK)
        _trace(
            state,
            STEP_MODEL_ERROR,
            summary=(
                f"Empty response from '{state.active_provider}' "
                f"model '{config.model}'; retrying "
                f"({state.consecutive_empty_turns} of {EMPTY_TURN_LIMIT})"
            ),
            status="failed",
            field_states={"payload": "omitted"},
            sensitivity="diagnostic",
            parent_step_index=state.model_request_step.index,
        )
        return NEXT_TURN
    candidate = turn.provider_continuation
    if candidate is not None:
        from .agent_continuation_settlement import valid_final_update

        context = deps.continuation_context
        try:
            dump_provider_continuation_json(candidate)
        except Exception:
            return _continuation_error(state, "final_checkpoint_unserializable")
        if not _valid_continuation_context(context, deps.persist_provider_continuation):
            return _continuation_error(state, "final_context_invalid")
        if candidate.state != "complete":
            return _continuation_error(state, "final_state_not_complete")
        expected_revision = (
            state.continuation_checkpoint.checkpoint_revision
            if state.continuation_checkpoint is not None
            else None
        )
        if state.continuation_checkpoint is None:
            shape_problem = _first_final_continuation_problem(candidate, turn.text)
            if shape_problem is not None:
                return _continuation_error(state, shape_problem)
        elif not valid_final_update(state.continuation_checkpoint, candidate, turn.text):
            return _continuation_error(state, "final_update_invalid")
        final_event = FinalContinuation(
            context=context,  # type: ignore[arg-type]
            checkpoint=candidate,
            expected_checkpoint_revision=expected_revision,
            assistant_content=turn.text,
        )
        if _persist_continuation(state, final_event):
            state.continuation_checkpoint = candidate
        elif not _keep_reply_without_replay(state):
            return _continuation_error(state, "final_persist_failed")
    elif state.continuation_checkpoint is not None:
        return _continuation_error(state, "final_checkpoint_missing")
    return None


def _phase_record_model_turn(state: LoopState) -> RunOutcome | None:
    """Record the model step; a text turn ends the run done, a call turn is appended."""
    calls, turn = state.calls, state.turn
    if not state.restoring_batch:
        # A provider tool-call turn can carry raw fence/native arguments
        # in ``turn.text``. Keep the old full model record for ordinary
        # providers, but fail closed for any provider that supplied a
        # distinct log projection.
        model_log_content = turn.text
        model_step_summary = turn.text[:200]
        # Fence/native tool calls are represented in model text as well as
        # call.args.  The catalog-owned opt-in signal protects both the
        # durable model log and the persisted/displayed STEP_MODEL row,
        # even when a projector happens to return matching arguments.
        if calls and any(_projection_opt_in(state, call) is not False for call in calls):
            safe_tool_summary = "; ".join(
                f"Tool call recorded: {call.name}" for call in calls
            )
            model_log_content = safe_tool_summary
            model_step_summary = safe_tool_summary
        if any(call.name in MESSAGE_TOOL_NAMES for call in calls):
            model_log_content = "progress_tool_call"
        state.add(
            STEP_MODEL,
            summary=(
                "Ephemeral tool continuation is non-resumable."
                if state.ephemeral_continuation
                else "progress_tool_call"
                if any(c.name in MESSAGE_TOOL_NAMES for c in calls)
                else model_step_summary
            ),
            parent_step_index=state.model_response_step.index,
        )
        _emit_record(
            state.deps,
            "model",
            content=model_log_content,
            tool="",
            status="",
            call_id="",
        )
    if not calls:
        # Emptiness and cut-off calls were already classified by
        # `_phase_settle_text_turn` (review I2), so this turn has real text.
        state.consecutive_empty_turns = 0
        assert turn is not None  # a text turn always has its model turn
        kept = turn.synthetic_text and state.kept_answer  # fallback copy loses
        return _loop_outcome(
            state,
            RUN_DONE,
            final_text=kept or turn.text,
            assistant_message=None if kept else turn.assistant_message,
            console_replace_stream=bool(kept),
        )
    if not state.restoring_batch:
        assistant_row = dict(
            turn.assistant_message or {"role": "assistant", "content": turn.text}
        )
        if state.first_native_continuation_batch and state.deps.continuation_owner_key:
            context = state.deps.continuation_context
            if context is None or not context.owner_message_id:
                return _continuation_error(state, "deferred_batch_owner_missing")
            assistant_row[state.deps.continuation_owner_key] = context.owner_message_id
        state.first_native_continuation_batch = False
        state.messages.append(assistant_row)
    return None


def _phase_prepare(state: LoopState) -> RunOutcome | object | None:
    """Scope-check the batch, then project-instruction preparation (may defer it)."""
    deps, calls = state.deps, state.calls
    load_call_count = sum(call.name == LOAD_TOOLS_NAME for call in calls)
    state.load_batch_exclusive = load_call_count == 1 and len(calls) == 1
    scope_refusals: dict[int, str] = {}
    scoped_calls = []
    # TASK-33620.1.12: an active emergency stop refuses the whole batch here,
    # before preparation, hooks, the guard and the approval review, so no
    # approval card is raised for a call that could never run.
    # `_dispatch_call` asks again before each call executes.
    held = _emergency_stop_refusal(state)
    state.stop_held = {id(call) for call in calls} if held is not None else set()
    turn = state.turn
    if (
        turn is not None
        and turn.offered_tool_names == frozenset()
        and not turn.synthetic_text
    ):  # TASK-47849: kept before any call (held or not), so every stop ends on it
        kept = strip_trailing_open_fence(text_beside_tool_fence(turn.text))
        state.kept_answer = kept or state.kept_answer
    for call in calls:
        if held is not None:
            scope_refusals[id(call)] = held
            continue
        unoffered = _unoffered_refusal(state, call)
        if unoffered is not None:
            scope_refusals[id(call)] = unoffered
            continue
        try:
            deps.validate_tool_call(call)
            scoped_calls.append(call)
        except Exception:  # noqa: BLE001 - authority failures must refuse
            scope_refusals[id(call)] = "workflow task scope refused"
    state.preparation_refusals = scope_refusals

    if deps.prepare_tool_calls is None or not scoped_calls:
        return None
    preparation = ToolBatchPreparation("proceed")
    try:
        if deps.project_instruction_payload_state is not None:
            deps.project_instruction_payload_state.capture(
                state.messages, tuple(state.active), calls
            )
        preparation = deps.prepare_tool_calls(scoped_calls)
        if not isinstance(preparation, ToolBatchPreparation):
            raise TypeError("invalid tool batch preparation")
    except Exception:  # noqa: BLE001 - content-free fail-open boundary
        code = "project_instruction_preparation_failed"
        tool_names = tuple(call.name for call in calls)
        logger.warning(
            f"{code}: tool_names={tool_names!r} tool_count={len(calls)}"
        )
        if deps.on_ephemeral_runtime_warning is not None:
            try:
                deps.on_ephemeral_runtime_warning(code, tool_names, len(calls))
            except Exception:  # noqa: BLE001 - warning is best effort
                logger.warning("project_instruction_warning_callback_failed")
    if preparation.status != "retry_with_context":
        return None
    deferrals = build_project_instruction_deferral_rows(calls)
    # Deferred calls did not execute, but their protocol results must
    # settle the canonical batch before another response is admitted.
    if state.continuation_checkpoint is not None:
        for call, row in zip(calls, deferrals):
            content = row["content"]
            if not _transition_call(
                state,
                call,
                "failed",
                ContinuationResult(content),
                model_result=content,
            ):
                return _continuation_error(state, "deferral_transition_failed")
    state.messages.extend(deferrals)
    state.messages.extend(deepcopy(dict(row)) for row in preparation.ephemeral_rows)
    return NEXT_TURN


def _phase_prepare_hooks(state: LoopState) -> None:
    """Re-check scope, then let hooks prepare (or refuse) each call."""
    deps = state.deps
    hook_preparation_refusals = state.preparation_refusals

    for call in state.calls:
        try:
            deps.validate_tool_call(call)
        except Exception:  # noqa: BLE001 - authority failures must refuse
            hook_preparation_refusals[id(call)] = "workflow task scope refused"
    if deps.prepare_hook_call is None:
        return None
    prepared_calls = []
    for call in state.calls:
        if id(call) in hook_preparation_refusals:
            prepared_calls.append(call)
            continue
        try:
            deps.validate_tool_call(call)
            prepared = deps.prepare_hook_call(call)
            if not isinstance(prepared, ToolResult):
                deps.validate_tool_call(prepared)
            if isinstance(prepared, ToolResult):
                if (
                    prepared.ok
                    or prepared.outcome != TOOL_OUTCOME_BLOCKED
                    or prepared.dispatch_state != "not_started"
                    or prepared.approval_decision is not None
                    or not isinstance(prepared.error, str)
                    or not prepared.error
                ):
                    raise ValueError("invalid preparation refusal")
                # Refusal data must never equal the guard's allow verdict.
                hook_preparation_refusals[id(call)] = f"ERROR: {prepared.error}"
                prepared = call
            elif prepared.name != call.name or prepared.call_id != call.call_id:
                raise ValueError("hook changed tool identity")
        except Exception:  # noqa: BLE001 -- transformation is controlling
            prepared = call
            hook_preparation_refusals[id(prepared)] = "hook: preparation refused"
        prepared_calls.append(prepared)
    state.calls = prepared_calls
    return None


def _phase_propose(state: LoopState) -> None:
    """Give each call a unique correlation id and trace its proposal."""
    deps, calls = state.deps, state.calls
    call_trace: dict[int, dict[str, AgentStep | str]] = {}
    reserved_correlations = {call.call_id for call in calls if call.call_id}
    used_correlations: set[str] = set()
    review_calls: list[ToolCall] = []
    for position, call in enumerate(calls):
        base_correlation = call.call_id or f"turn-{state.model_turns}-call-{position}"
        correlation = base_correlation
        suffix = 1
        while correlation in used_correlations or (
            correlation in reserved_correlations and correlation != call.call_id
        ):
            correlation = f"{base_correlation}#{suffix}"
            suffix += 1
        used_correlations.add(correlation)
        proposal_step = _trace(
            state,
            STEP_TOOL_PROPOSED,
            display_args=(
                {}
                if deps.on_tool_activity is None or call.name in MESSAGE_TOOL_NAMES
                else dict(_project_record(state, "display", call).arguments)
            ),
            summary=f"{call.name} proposed",
            tool_name=call.name,
            status="proposed",
            field_states={"args": "omitted", "result": "not_available"},
            sensitivity="tool_content",
            call_id=correlation,
        )
        call_trace[id(call)] = {
            "correlation": correlation,
            "proposal": proposal_step,
        }
        review_calls.append(
            ToolCall(
                name=call.name,
                args=call.args,
                call_id=correlation,
                raw_arguments=call.raw_arguments,
            )
            if correlation != call.call_id
            else call
        )
    state.call_trace = call_trace
    state.review_calls = review_calls


def _phase_guard(state: LoopState) -> None:
    """The restriction guard, the final scope check and hook effect acceptance."""
    deps, calls, review_calls = state.deps, state.calls, state.review_calls
    guard_refusals: dict[str, str] = {
        review.call_id: state.preparation_refusals[id(call)]
        for call, review in zip(calls, review_calls)
        if id(call) in state.preparation_refusals
    }
    state.guard_refusals = guard_refusals
    guard_calls = [call for call in review_calls if call.call_id not in guard_refusals]
    if deps.guard_tool_calls is not None and guard_calls:
        try:
            guarded = deps.guard_tool_calls(guard_calls)
            for call in guard_calls:
                verdict = _effective_review_verdict(call, guarded)
                if not isinstance(verdict, str):
                    raise ValueError("invalid guard verdict")
                if verdict != "proceed":
                    guard_refusals[call.call_id] = verdict
        except Exception:  # noqa: BLE001 -- a broken restriction must deny
            logger.warning("tool guard failed; refusing batch")
            guard_refusals.update(
                {
                    call.call_id: "hook: tool guard failed; failing closed"
                    for call in guard_calls
                }
            )

    for call in review_calls:
        try:
            deps.validate_tool_call(call)
        except Exception:  # noqa: BLE001 - authority failures must refuse
            guard_refusals[call.call_id] = "workflow task scope refused"

    if deps.accept_hook_preparation is not None:
        for call, review_call in zip(calls, review_calls):
            if review_call.call_id in guard_refusals:
                continue
            try:
                deps.accept_hook_preparation(call)
            except Exception:  # noqa: BLE001 -- fail closed
                guard_refusals[review_call.call_id] = "hook: effect acceptance refused"


def _phase_review(state: LoopState) -> RunOutcome | None:
    """Pre-authorization, then the batch's one approval round trip."""
    deps, calls, call_trace = state.deps, state.calls, state.call_trace
    guard_refusals = state.guard_refusals
    preauthorized_call_ids: set[int] = set()
    if deps.is_tool_call_preauthorized is not None:
        from tldw_chatbook.MCP.one_way_door import is_one_way_door_tool_call

        for call in calls:
            try:
                if deps.is_tool_call_preauthorized(call) and not is_one_way_door_tool_call(
                    deps.classify_one_way_door, call
                ):
                    preauthorized_call_ids.add(id(call))
            except Exception:  # noqa: BLE001 - classification fails closed
                logger.warning(f"tool preauthorization classification failed: {call.name}")
    review_required_calls = [
        review_call
        for call, review_call in zip(calls, state.review_calls)
        if id(call) not in preauthorized_call_ids
        and review_call.call_id not in guard_refusals
    ]

    # P5 Task 4: optional pre-dispatch batch review, called ONCE with
    # the full batch about to be dispatched below (whichever produced
    # it -- native multi-call or the single fence-parsed call) and
    # BEFORE any of them is invoked. `deps.review_tool_calls is None`
    # (the default) short-circuits to an empty verdicts map, which
    # makes every `.get(name, "proceed")` lookup below resolve to
    # "proceed" -- the exact same dispatch path as before this hook
    # existed, so absent-hook behavior stays byte-identical.
    verdicts: dict[str, ToolReviewValue] = {}
    review_hook_failed = False
    if deps.review_tool_calls is not None and review_required_calls:
        for call in calls:
            if (
                id(call) in preauthorized_call_ids
                or str(call_trace[id(call)]["correlation"]) in guard_refusals
            ):
                continue
            trace_state = call_trace[id(call)]
            proposal_step = trace_state["proposal"]
            assert isinstance(proposal_step, AgentStep)
            request_step = _trace(
                state,
                STEP_APPROVAL_REQUESTED,
                summary=f"Approval requested for {call.name}",
                tool_name=call.name,
                status="pending",
                field_states={"args": "omitted", "result": "not_available"},
                sensitivity="tool_content",
                call_id=str(trace_state["correlation"]),
                parent_step_index=proposal_step.index,
            )
            trace_state["request"] = request_step
        try:
            verdicts = deps.review_tool_calls(review_required_calls) or {}
        except Exception:  # noqa: BLE001 — policy differs by lifecycle
            review_hook_failed = True
            # MCP-specific fail-closed policy lives in the Task 6
            # closure that builds this callable, not in this generic
            # runtime.
            if state.continuation_checkpoint is None:
                logger.opt(exception=True).warning(
                    f"review_tool_calls hook raised for batch "
                    f"{[c.name for c in review_required_calls]}; refusing recovery "
                    f"calls and preserving legacy review behavior for other tools"
                )
            verdicts = {
                str(call.call_id or call.name): "Recovery tool review failed."
                for call in review_required_calls
                if call.name
                in {"search_archived_conversations", "request_conversation_restore"}
            }

        if not (review_hook_failed and state.continuation_checkpoint is not None):
            for call in calls:
                if (
                    id(call) in preauthorized_call_ids
                    or str(call_trace[id(call)]["correlation"]) in guard_refusals
                ):
                    continue
                trace_state = call_trace[id(call)]
                proposal_step = trace_state["proposal"]
                request_step = trace_state["request"]
                assert isinstance(proposal_step, AgentStep)
                assert isinstance(request_step, AgentStep)
                review_call_id = str(trace_state["correlation"])
                verdict = _effective_review_verdict(
                    call,
                    verdicts,
                    call_id=review_call_id,
                )
                decision_step = _trace(
                    state,
                    STEP_APPROVAL_APPROVED
                    if verdict == "proceed"
                    else STEP_APPROVAL_DENIED,
                    summary=(
                        f"Approval granted for {call.name}"
                        if verdict == "proceed"
                        else f"Approval denied for {call.name}"
                    ),
                    tool_name=call.name,
                    status="approved" if verdict == "proceed" else "denied",
                    field_states={"args": "omitted", "result": "omitted"},
                    sensitivity="tool_content",
                    call_id=str(trace_state["correlation"]),
                    parent_step_index=request_step.index,
                    source_step_index=proposal_step.index,
                )
                trace_state["decision"] = decision_step

    verdicts.update(guard_refusals)
    state.verdicts = verdicts

    if review_hook_failed and state.continuation_checkpoint is not None:
        return _continuation_error(state, "review_hook_failed")
    return None


def _phase_before_dispatch(state: LoopState) -> None:
    """Show the observer the calls about to run; it can never authorize one."""
    deps = state.deps
    dispatchable_calls = [
        call
        for call in state.calls
        if _effective_review_verdict(
            call,
            state.verdicts,
            call_id=str(state.call_trace[id(call)]["correlation"]),
        )
        == "proceed"
    ]
    if deps.before_tool_dispatch is not None and dispatchable_calls:
        try:
            pure_runtime_tools = {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}
            for name, handler in (
                (SKILL_FILE_TOOL_NAME, deps.read_skill_file),
                (SEARCH_RUN_LOG_TOOL_NAME, deps.search_run_log),
                (RUN_LOG_STATS_TOOL_NAME, deps.run_log_stats),
                (RUN_LOG_SLICE_TOOL_NAME, deps.run_log_slice),
                (WAIT_AGENTS_TOOL_NAME, deps.wait_agents),
                (CHECK_AGENTS_TOOL_NAME, deps.check_agents),
                (
                    PREPARE_MANAGED_SKILL_PROMOTION_TOOL_NAME,
                    deps.prepare_managed_skill_promotion,
                ),
            ):
                if handler is not None:
                    pure_runtime_tools.add(name)
            deps.before_tool_dispatch(
                dispatchable_calls,
                frozenset(pure_runtime_tools),
            )
        except Exception:  # noqa: BLE001 -- observation cannot authorize
            logger.opt(exception=True).warning(
                "before_tool_dispatch hook raised; dispatch continuing"
            )


def _phase_dispatch(state: LoopState) -> RunOutcome | None:
    """Dispatch and settle the batch's calls in order; any call may end the run."""
    for call in state.calls:
        outcome = _dispatch_call(state, call)
        if outcome is not None:
            return outcome
    return None


def _cycle_stuck(state: LoopState, call: ToolCall) -> RunOutcome | None:
    """Loop detection: repeated identical calls (period-aware) end the run stuck."""
    cycle_projection = _project_record(state, "cycle", call)
    state.recent_calls.append(
        (call.name, _projection_arguments_json(cycle_projection))
    )
    cycle = (
        None
        if call.name == READ_AGENT_MESSAGES_TOOL_NAME
        else _detect_cycle(state.recent_calls)
    )
    if cycle is None:
        return None
    period, repeats = cycle
    # Name the offending tool(s) so the user-facing "Agent run
    # stuck: ..." copy (console_chat_controller's
    # _agent_failure_visible_copy, which surfaces this summary
    # verbatim) stays actionable instead of reading as bare
    # "N-cycle" jargon. dict.fromkeys de-dupes while preserving
    # order (a period-1 trip names the tool once, not 3x).
    names = ", ".join(
        dict.fromkeys(n for n, _ in list(state.recent_calls)[-period * repeats :])
    )
    # Log-side detail (TASK-1231/F3 AC4): the period/repeats
    # jargon that used to be the ONLY copy this trip produced is
    # kept here, at debug level, for anyone actually debugging
    # the cycle detector -- but it must never be the user-facing
    # `summary` below, which console_chat_controller surfaces
    # verbatim as "Agent run stuck: {summary}." Fleet-UX review
    # F3: "loop detected: read_file repeated in a 1-cycle (3x)"
    # reads as unexplained jargon to a first-run user.
    logger.debug(
        f"loop detected: period={period} repeats={repeats} tools={names}"
    )
    if period == 1:
        summary = (
            f"Agent stopped: it kept calling {names} with the "
            f"same arguments ({repeats} times) without making "
            "progress."
        )
    else:
        summary = (
            f"Agent stopped: it kept repeating the same "
            f"sequence of tool calls ({names}) without making "
            "progress."
        )
    state.add(STEP_ERROR, summary=summary)
    return _loop_outcome(state, RUN_STUCK)


def _dispatch_call(state: LoopState, call: ToolCall) -> RunOutcome | None:
    """One call: Stop gate, loop detection, verdict, then dispatch and settlement."""
    deps = state.deps
    state.current_call_correlation = str(state.call_trace[id(call)]["correlation"])
    display_call_projection = _project_record(state, "display", call)
    state.display_call_arguments = dict(display_call_projection.arguments)
    review_decision = _effective_review_decision(
        call,
        state.verdicts,
        call_id=state.current_call_correlation,
    )
    verdict = review_decision.verdict
    # F5 (Qodo #5, PR #1066 review): emit the tool_call record BEFORE
    # the dispatch below, not after. `call.name`/`call.args`
    # are already known here, so nothing is gained by waiting -- and
    # waiting is exactly the bug: the old placement sat at the
    # content-assembly point, which runs AFTER the tool has already
    # executed (including, for SPAWN_TOOL_NAME, after `deps.spawn`
    # has run the ENTIRE child loop inline). A crash, a kill, or an
    # indefinitely blocked tool left no durable record the call was
    # ever attempted, and a child's own records -- written during
    # the parent's still-in-progress spawn dispatch -- landed in the
    # log BEFORE the parent's own record that caused them.
    # The continuation refusal path below emits this record only
    # after its atomic Finished barrier. All dispatch paths emit it
    # here, before the side effect, and legacy refusals retain their
    # pre-existing record order.
    if deps.should_cancel():
        if deps.review_tool_calls is not None and verdict == "proceed":
            trace_state = state.call_trace[id(call)]
            decision_step = trace_state.get("decision")
            _trace(
                state,
                STEP_APPROVAL_REVOKED,
                summary=f"Approval revoked for {call.name}",
                tool_name=call.name,
                status="revoked",
                field_states={"args": "omitted", "result": "omitted"},
                sensitivity="tool_content",
                call_id=str(trace_state["correlation"]),
                parent_step_index=(
                    decision_step.index
                    if isinstance(decision_step, AgentStep)
                    else None
                ),
            )
        return _loop_outcome(state, RUN_CANCELLED)
    stuck = _cycle_stuck(state, call)
    if stuck is not None:
        return stuck

    # P5 Task 4: a non-"proceed" verdict (an absent name defaults to
    # "proceed" — the hook only reports what it wants to stop)
    # skips dispatch entirely: none of the SPAWN/find_tools/
    # load_tools/invoke_tool branches run, and the verdict
    # string itself becomes the call's tool result, same as any
    # other result content from here down.
    # Verdict lookup is PER CALL first, then by name.
    #
    # It used to be name-only, which meant same-name calls in one
    # batch shared one verdict: a turn reading two files was a single
    # yes/no, so you could not allow `spec.md` and refuse
    # `secrets.md`. Tools are how an agent reaches the outside world,
    # so per-target granularity is the point of the gate.
    #
    # The name fallback is load-bearing, not legacy politeness:
    # `MCPToolProvider.apply_batch_decisions` emits name-keyed
    # verdicts, and the fence path builds ToolCalls with NO call_id
    # at all (`parse_tool_call`), so a name-keyed verdict must still stop
    # every matching call or the MCP gate silently opens.
    from .automatic_work_runtime import current_automatic_work

    automatic = current_automatic_work()
    if automatic is not None and automatic.goal is not None:
        automatic.check()
        if not automatic.goal.permits_call(call.name):
            verdict = "Tool outside goal scope."
    if state.restoring_batch and call.name in MESSAGE_TOOL_NAMES:
        verdict = "ERROR: restored_pending"
    if verdict == "proceed":
        # TASK-33620.1.12: THE choke point for the emergency stop. Every tool
        # call of every run (built-in, local, MCP, the shell tool, sub-agent
        # spawns and the runtime's own tools) passes here on its way to
        # `_execute_call`. Asked again per call: a stop that landed while an
        # approval card was open, or while an earlier call in this batch ran,
        # still refuses this one. A call already executing is not touched.
        held = _emergency_stop_refusal(state)
        if held is not None:
            verdict = held
            state.stop_held.add(id(call))
    if state.continuation_checkpoint is not None and verdict != "proceed":
        return _settle_continuation_refusal(
            state, call, verdict, review_decision, automatic
        )
    if state.continuation_checkpoint is not None and not _transition_call(
        state, call, "executing"
    ):
        return _continuation_error(state, "executing_transition_failed")
    _emit_record(
        deps,
        "tool_call",
        content=_projection_arguments_json(_project_record(state, "log", call)),
        tool=call.name,
        status="",
        call_id=call.call_id,
    )
    if verdict != "proceed":
        # A refused call never dispatches; `result` is read only on the
        # proceed path.
        result, content, tool_outcome = None, verdict, TOOL_OUTCOME_BLOCKED
    else:
        result, content, tool_outcome = _execute_call(state, call)
    return _settle_call(
        state, call, verdict, review_decision, automatic, result, content, tool_outcome
    )


def _settle_continuation_refusal(
    state: LoopState,
    call: ToolCall,
    verdict: ToolReviewValue,
    review_decision: ToolReviewDecision,
    automatic: Any,
) -> RunOutcome | None:
    """Refuse a call mid-continuation: finish it durably, then record it."""
    deps, budget = state.deps, state.config.budget
    state.consecutive_tool_failures = 0
    refusal_result = ToolResult.blocked(verdict)
    continuation_cap = (
        min(budget.max_tool_result_chars, 16_000)
        if budget.max_tool_result_chars > 0
        else 16_000
    )
    content = _truncate_tool_result(
        verdict,
        continuation_cap,
        call.name,
        total_limit=True,
    )
    continuation_content = _truncate_tool_result(
        _project_record(state, "continuation", call, refusal_result).error,
        continuation_cap,
        call.name,
        total_limit=True,
    )
    if not _transition_call(
        state,
        call,
        "failed",
        ContinuationResult(continuation_content),
        model_result=str(content),
    ):
        return _continuation_error(state, "refusal_transition_failed")
    _emit_record(
        deps,
        "tool_call",
        content=_projection_arguments_json(_project_record(state, "log", call)),
        tool=call.name,
        status="",
        call_id=call.call_id,
    )
    _emit_record(
        deps,
        "tool_result",
        content=_project_record(state, "log", call, refusal_result).error,
        tool=call.name,
        status="refused",
        call_id=call.call_id,
    )
    state.add(
        STEP_TOOL_RESULT,
        tool_name=call.name,
        result=_project_record(state, "display", call, refusal_result).error[:2000],
        tool_outcome=TOOL_OUTCOME_BLOCKED,
    )
    if state.restoring_batch:
        if not _expand_restore_history(state, state.continuation_checkpoint):
            return _continuation_error(state, "refusal_restore_history_unavailable")
    else:
        _append_tool_result(state.messages, call, content)
    _account_denial(
        state,
        review=review_decision,
        result=None,
        synthetic_restore=(
            state.restoring_batch and verdict == "ERROR: restored_pending"
        ),
    )
    if _reader_cycle_stuck(state, call, None):
        return _loop_outcome(state, RUN_STUCK)
    if automatic is not None and automatic.goal is not None:
        return _loop_outcome(
            state,
            RUN_STUCK,
            termination_reason=(
                RunTerminationReason.EMERGENCY_STOP
                if id(call) in state.stop_held
                else RunTerminationReason.PERMISSION_REFUSED
            ),
        )
    return None


def _execute_call(state: LoopState, call: ToolCall) -> tuple[ToolResult, str, str]:
    """Run one approved call: the special-tool table, else the ordinary tool."""
    deps, config = state.deps, state.config
    trace_state = state.call_trace[id(call)]
    proposal_step = trace_state["proposal"]
    decision_step = trace_state.get("decision")
    assert isinstance(proposal_step, AgentStep)
    execution_step = _trace(
        state,
        STEP_TOOL_EXECUTION_STARTED,
        summary=f"{call.name} execution started",
        tool_name=call.name,
        status="started",
        field_states={"args": "omitted", "result": "not_available"},
        sensitivity="tool_content",
        call_id=str(trace_state["correlation"]),
        parent_step_index=(
            decision_step.index
            if isinstance(decision_step, AgentStep)
            else proposal_step.index
        ),
        source_step_index=proposal_step.index,
    )
    trace_state["execution"] = execution_step

    def publish_output(text: str, *, output_call=call, source=execution_step) -> None:
        # Separate from trace/add: partial bodies are never durable.
        projected = _project_record(
            state, "display", output_call, ToolResult(ok=True, content=text)
        )
        try:
            deps.on_tool_activity(
                replace(source, kind="tool_output", result=projected.content)
            )
        except Exception:  # noqa: BLE001, S110 — best-effort display, no body logging
            pass

    from .tool_output import tool_output_scope

    state.output_observer = publish_output if deps.on_tool_activity is not None else None
    dispatch_refused = False
    try:
        deps.validate_tool_call(call)
        if deps.validate_hook_dispatch is not None:
            deps.validate_hook_dispatch(call)
            deps.validate_tool_call(call)
    except Exception:  # noqa: BLE001 - authority failures must refuse
        dispatch_refused = True
    if dispatch_refused:
        result = ToolResult.blocked("hook: final dispatch identity refused")
    elif config.review_binding is not None and call.name not in {
        "code_review_read",
        "code_review_submit",
        "find_tools",
        "load_tools",
    }:
        result = ToolResult(ok=False, error="role_denied", dispatch_state="not_started")
    elif (blocked := special_tool_session_refusal(call.name, config)) is not None:
        result = blocked
    else:
        handler = SPECIAL_TOOL_HANDLERS.get(call.name)
        result = ORDINARY_TOOL if handler is None else handler(call, state)
    if result is ORDINARY_TOOL:
        tool_step = state.add(
            STEP_TOOL_CALL,
            tool_name=call.name,
            args=state.display_call_arguments,
        )
        with tool_output_scope(state.output_observer), use_tool_call_id(state.current_call_correlation):
            if deps.invoke_tool_at_step is not None:
                result = deps.invoke_tool_at_step(
                    call,
                    tool_step.index,
                    state.current_call_correlation,
                )
            else:
                result = deps.invoke_tool(call)
    # TASK-47849: a call that ran lets older prose go; a refusal from the
    # tool's own gate ("Tool not permitted") ran nothing.
    if result.dispatch_state != "not_started":
        state.kept_answer = ""

    tool_outcome = (
        TOOL_OUTCOME_SUCCESS
        if result.ok
        else (
            TOOL_OUTCOME_BLOCKED
            if result.outcome == TOOL_OUTCOME_BLOCKED
            else (
                result.outcome
                if result.outcome in {TOOL_OUTCOME_TIMEOUT, TOOL_OUTCOME_CANCELLED}
                else TOOL_OUTCOME_FAILED
            )
        )
    )
    content = result.content if result.ok else f"ERROR: {result.error}"
    if (
        call.name in {"code_review_read", "code_review_submit"}
        and not result.ok
        and result.content
    ):
        content = result.content
    return result, content, tool_outcome


def _settle_call(
    state: LoopState,
    call: ToolCall,
    verdict: ToolReviewValue,
    review_decision: ToolReviewDecision,
    automatic: Any,
    result: ToolResult | None,
    content: str,
    tool_outcome: str,
) -> RunOutcome | None:
    """Record, cap and append one call's result; then the per-call stop checks."""
    deps, budget = state.deps, state.config.budget
    if verdict == "proceed" and deps.install_tool_checkpoint is not None:
        deps.install_tool_checkpoint(call, result)

    if verdict == "proceed":
        trace_state = state.call_trace[id(call)]
        proposal_step = trace_state["proposal"]
        execution_step = trace_state["execution"]
        assert isinstance(proposal_step, AgentStep)
        assert isinstance(execution_step, AgentStep)
        terminal_kind = {
            TOOL_OUTCOME_SUCCESS: STEP_TOOL_SUCCEEDED,
            TOOL_OUTCOME_TIMEOUT: STEP_TOOL_TIMED_OUT,
            TOOL_OUTCOME_CANCELLED: STEP_TOOL_CANCELLED,
        }.get(tool_outcome, STEP_TOOL_FAILED)
        _trace(
            state,
            terminal_kind,
            summary=f"{call.name} {tool_outcome}",
            tool_name=call.name,
            tool_outcome=tool_outcome,
            status=tool_outcome,
            field_states={"args": "omitted", "result": "omitted"},
            sensitivity="tool_content",
            call_id=str(trace_state["correlation"]),
            parent_step_index=execution_step.index,
            source_step_index=proposal_step.index,
        )

    # tool_result capture stays HERE, after dispatch: this is the
    # first point the full result/error text exists. (The tool_call
    # record for this same call was already emitted in `_dispatch_call`,
    # BEFORE dispatch.)
    # Capture BEFORE _truncate_tool_result below: the log is the
    # lossless record, history is the capped view of it. This single
    # point covers every dispatch branch -- builtin, MCP,
    # skill, runtime tools -- plus legacy review-hook refusals. A
    # continuation refusal was already finalized and recorded by
    # `_settle_continuation_refusal`.
    # Final-review IMPORTANT 3: tool_catalog.py documents `status` as
    # "ok or error", but this used to write only "ok" (any
    # "proceed" verdict, even a dispatch that actually failed -- see
    # `content = ... f"ERROR: {result.error}"` in `_execute_call`) or
    # "refused" -- "error" was never reachable. `result` is only safe to
    # read here when verdict == "proceed": a non-"proceed" verdict
    # skips dispatch entirely, so `result` is None.
    record_result = result if verdict == "proceed" else ToolResult.blocked(verdict)
    if automatic is not None and automatic.goal is not None and verdict == "proceed":
        content = automatic.goal.observe_tool_result(call.name, call.args, content)

    display_projection = _project_record(state, "display", call, record_result)
    display_result_content = _projection_result_content(
        display_projection, record_result
    )
    if verdict != "proceed":
        display_result_content = display_projection.error
    log_projection = _project_record(state, "log", call, record_result)
    log_result_content = (
        _projection_result_content(log_projection, record_result)
        if verdict == "proceed"
        else log_projection.error
    )
    if verdict == "proceed":
        record_status = "ok" if result.ok else "error"
    else:
        record_status = "refused"
    full_content = content
    scoped = call.name in SCOPED_FOLDER_TOOL_NAMES
    hook_args = {} if scoped else call.args
    hook_content = log_result_content if scoped else full_content
    if state.continuation_checkpoint is not None:
        continuation_cap = (
            min(budget.max_tool_result_chars, 16_000)
            if budget.max_tool_result_chars > 0
            else 16_000
        )
        content = _truncate_tool_result(
            content,
            continuation_cap,
            call.name,
            total_limit=True,
        )
        continuation_projection = _project_record(
            state, "continuation", call, record_result
        )
        continuation_content = _truncate_tool_result(
            _projection_result_content(continuation_projection, record_result),
            continuation_cap,
            call.name,
            total_limit=True,
        )
        display_result_content = _truncate_tool_result(
            display_result_content,
            continuation_cap,
            call.name,
            total_limit=True,
        )
        target_state = "completed" if verdict == "proceed" and result.ok else "failed"
        if not _transition_call(
            state,
            call,
            target_state,
            ContinuationResult(str(continuation_content)),
            model_result=str(content),
        ):
            return _continuation_error(state, "result_transition_failed")
        _emit_record(
            deps,
            "tool_result",
            content=log_result_content,
            tool=call.name,
            status=record_status,
            call_id=call.call_id,
        )
        # run-hooks PostToolUse (same capture point as the record
        # above): ONLY dispatched calls fire -- the verdict guard
        # also keeps `result` safe to read (set only on the proceed
        # path). `full_content` is pre-truncation.
        if deps.post_tool_call is not None and verdict == "proceed":
            try:
                deps.post_tool_call(
                    call.name,
                    call.call_id,
                    hook_args,
                    hook_content,
                    result.ok,
                )
            except Exception as exc:  # noqa: BLE001 - dep must never break a run
                logger.warning(
                    "post_tool_call consumer raised (exception_type={})",
                    type(exc).__name__,
                )
    else:
        record_number = _emit_record(
            deps,
            "tool_result",
            content=log_result_content,
            tool=call.name,
            status=record_status,
            call_id=call.call_id,
        )
        # Same fire point on the non-continuation path: `content` is
        # still FULL here (the truncation reassignment below is what
        # caps it), and the verdict guard both excludes refusals and
        # makes `result` safe to read.
        if deps.post_tool_call is not None and verdict == "proceed":
            try:
                deps.post_tool_call(
                    call.name,
                    call.call_id,
                    hook_args,
                    hook_content,
                    result.ok,
                )
            except Exception as exc:  # noqa: BLE001 - dep must never break a run
                logger.warning(
                    "post_tool_call consumer raised (exception_type={})",
                    type(exc).__name__,
                )
        content = _truncate_tool_result(
            content,
            budget.max_tool_result_chars,
            call.name,
            record_number=record_number,
        )
        display_result_content = _truncate_tool_result(
            display_result_content,
            budget.max_tool_result_chars,
            call.name,
            record_number=record_number,
        )

    state.add(
        STEP_TOOL_RESULT,
        tool_name=call.name,
        result=display_result_content[:2000],
        tool_outcome=tool_outcome,
        **(
            {
                "message_projection": _message_metadata(
                    result if verdict == "proceed" else None
                )
            }
            if call.name in MESSAGE_TOOL_NAMES
            else {}
        ),
    )
    if state.restoring_batch and state.continuation_checkpoint is not None:
        if not _expand_restore_history(
            state, state.continuation_checkpoint, (call, content)
        ):
            return _continuation_error(state, "result_restore_history_unavailable")
    else:
        _append_tool_result(state.messages, call, content)
    if record_result.termination_reason is RunTerminationReason.CLEANUP_UNPROVEN:
        # Every run ends here: the call's resources stay held, so any
        # later call would only be refused (TASK-40716).
        state.add(STEP_ERROR, summary=f"Agent stopped: {record_result.error}.")
        return _loop_outcome(
            state, RUN_STUCK, termination_reason=RunTerminationReason.CLEANUP_UNPROVEN
        )
    if automatic is not None and automatic.goal is not None:
        reason = record_result.termination_reason
        if record_result.dispatch_state == "uncertain":
            reason = RunTerminationReason.UNKNOWN_EFFECT
        elif id(call) in state.stop_held:
            # TASK-33620.1.12: the user's stop, not a permission refusal.
            reason = RunTerminationReason.EMERGENCY_STOP
        elif verdict != "proceed" or record_result.outcome == "blocked":
            reason = RunTerminationReason.PERMISSION_REFUSED
        if reason is not None:
            return _loop_outcome(state, RUN_STUCK, termination_reason=reason)

    _account_denial(
        state,
        review=review_decision,
        result=result if verdict == "proceed" else None,
    )

    if tool_outcome == TOOL_OUTCOME_FAILED:
        state.consecutive_tool_failures = (
            state.consecutive_tool_failures + 1
            if call.name == state.last_failed_tool
            else 1
        )
        state.last_failed_tool = call.name
    else:
        state.consecutive_tool_failures = 0
    if state.consecutive_tool_failures >= LOOP_DETECTION_N:
        # The settled result is already recorded; _loop_outcome retains
        # the last coherent boundary if this splits a native batch.
        state.add(
            STEP_ERROR,
            summary=(
                f"Agent stopped: {call.name} failed "
                f"{state.consecutive_tool_failures} times in a row. "
                "Check the tool error before retrying, or use a different tool."
            ),
        )
        return _loop_outcome(state, RUN_STUCK)
    if _reader_cycle_stuck(state, call, result if verdict == "proceed" else None):
        return _loop_outcome(state, RUN_STUCK)
    return None


#: TASK-33620.1.12: consecutive tool turns the emergency stop may hold before
#: the run ends. The first held turn hands the refusal to the model: its one
#: chance to wind down in text. A second turn of held calls shows it will keep
#: asking, and every further turn would spend a model call that can run
#: nothing (a held result resets the tool-failure streak, so nothing else
#: stops it short of the run's turn budget).
EMERGENCY_STOP_HELD_TURN_LIMIT = 2


def _phase_emergency_stop_breaker(state: LoopState) -> RunOutcome | None:
    """After the batch: end the run once the stop has held K turns in a row.

    A turn counts when the stop held every one of its calls; a turn in which
    any call ran, or was refused for another reason, resets the count. Like
    the denial breaker, it acts at the completed-batch boundary (ADR-154), so
    the batch's settled replies stay in the retained history.
    """
    held = state.stop_held
    if held and all(id(call) in held for call in state.calls):
        state.consecutive_stop_held_turns += 1
    else:
        state.consecutive_stop_held_turns = 0
    if state.consecutive_stop_held_turns < EMERGENCY_STOP_HELD_TURN_LIMIT:
        return None
    state.coherent_len = len(state.messages)
    summary = (
        "Agent stopped: the emergency stop held its tool calls "
        f"{state.consecutive_stop_held_turns} turns in a row, so the run ended "
        f"without running them.{EMERGENCY_STOP_USER_TAIL}"
    )
    state.add(STEP_ERROR, summary=summary)
    _emit_record(state.deps, "error", content=summary, status=RUN_STUCK)
    return _loop_outcome(
        state, RUN_STUCK, termination_reason=RunTerminationReason.EMERGENCY_STOP
    )


def _unoffered_refusal(state: LoopState, call: ToolCall) -> str | None:
    """TASK-47849: the answer to a call of a run tool its request did not offer.

    A tool the run does not allow keeps its "Tool not permitted" refusal, and
    a request that offered load_tools keeps its load-it-first hint. ``None``
    when the turn's offer is unknown (a restored batch).
    """
    offered = None if state.turn is None else state.turn.offered_tool_names
    if (
        offered is None
        or call.name in offered
        or LOAD_TOOLS_NAME in offered
        or call.name not in state.config.allowed_tools
    ):
        return None
    if not offered:
        return (
            f"Tool not available: {call.name}. This request offered no tools, "
            "so nothing ran. Answer in plain text."
        )
    return (
        f"Tool not available: {call.name}. This request did not offer it, so "
        "nothing ran. Use only the tools this request offered."
    )


def _phase_unoffered_tool_breaker(state: LoopState) -> RunOutcome | None:
    """After the batch: a second turn of calls no request offered ends the run.

    The first such turn hands the refusal to the model, its chance to answer
    in text; a second one shows it will keep calling (TASK-47849), and an
    empty reply between them does not reset the count. Only a request that
    offered no tools at all counts; the stop names every tool the streak
    called and ends on the prose kept beside them.
    """
    turn = state.turn
    names = (
        []
        if state.stop_held or turn is None or turn.offered_tool_names != frozenset()
        else [call.name for call in state.calls if _unoffered_refusal(state, call)]
    )
    if not names:
        state.consecutive_unoffered_turns, state.unoffered_streak_names = 0, ()
        return None
    state.consecutive_unoffered_turns += 1
    state.unoffered_streak_names = tuple(
        dict.fromkeys((*state.unoffered_streak_names, *names))
    )
    if state.consecutive_unoffered_turns < EMERGENCY_STOP_HELD_TURN_LIMIT:
        return None
    state.coherent_len = len(state.messages)
    summary = (
        f"Agent stopped: the model called {', '.join(state.unoffered_streak_names)} "
        f"on {state.consecutive_unoffered_turns} turns without answering in text, "
        "but this request offered no tools, so nothing ran."
    )
    state.add(STEP_ERROR, summary=summary)
    _emit_record(state.deps, "error", content=summary, status=RUN_STUCK)
    return _loop_outcome(state, RUN_STUCK)


def _phase_denial_breaker(state: LoopState) -> RunOutcome | None:
    """After the batch: Stop, then the consecutive-denial circuit breaker."""
    budget = state.config.budget
    if state.deps.should_cancel():
        return _loop_outcome(state, RUN_CANCELLED)
    if (
        budget.denial_circuit_breaker_limit
        and state.consecutive_denials >= budget.denial_circuit_breaker_limit
    ):
        # Denial termination is the exceptional post-batch capture point:
        # every settled reply must survive. Ordinary budget/cancellation
        # stops retain the established loop-top drain boundary instead.
        state.coherent_len = len(state.messages)
        summary = (
            f"Agent stopped: {state.consecutive_denials} consecutive tool calls "
            f"were denied.{DENIAL_USER_TAIL}"
        )
        state.add(STEP_ERROR, summary=summary)
        _emit_record(state.deps, "error", content=summary, status=RUN_STUCK)
        return _loop_outcome(
            state, RUN_STUCK, denial_count=state.consecutive_denials
        )
    return None
