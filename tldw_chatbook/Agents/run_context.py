"""The dispatching run actor, bound around a run's tool-facing work.

Two bindings exist, both established by ``AgentService`` and readable through
``current_run_actor()``/``current_run_id()``. They are not redundant: they cover
different THREADS, because the work they guard runs in different places.

1. **Per-invocation** (PR2a Task 5, ``_make_invoke_tool``) -- bound around
   each ``ToolProvider.invoke``, so the permission gates can find this
   run's own approval stamps when a tool executes. It must be established
   inside the callable handed to ``_call_with_timeout``, because that
   helper runs the tool on a fresh per-call daemon thread which does NOT
   inherit the caller's context; a binding set on the loop thread would
   simply be invisible there.

2. **Loop-wide** (PR2a Task 7, around ``run_agent_loop`` in ``_run_one``)
   -- bound for the whole run, on the loop thread. The per-invocation
   binding above cannot cover this: the two things that ARM HUMAN
   APPROVAL CARDS run on the loop thread rather than inside a provider
   invoke -- ``review_tool_calls`` (one batch-approval round trip per
   turn) and the in-loop runtime tools, of which ``run_skill_script``
   raises a confirm card of its own. Both record ``current_run_id()`` at
   arm time so a cancelled child's card can be revoked without touching a
   live sibling's, and neither can be handed the id as a parameter (the
   approval bridge is a pre-bound partial shared with
   ``MCPToolProvider.approval_callback``; the runtime-tool closures are
   built one layer below any run identity). One binding there covers both
   -- and every future loop-thread consumer -- with no signature churn.

The two nest harmlessly: the inner binding sets the same actor the outer one
holds, on a different thread.

WHY A ContextVar AT ALL (PR2a Task 5). Both permission gates key this
turn's verdict stamps by ``(run_id, tool_name)`` instead of by tool name
alone, so that concurrent sub-agent runs sharing ONE gate instance cannot
clear or overwrite each other's verdicts. The WRITE side gets its run id
explicitly: the review hook is a callable ``AgentService`` wires per run,
so ``run_id`` is just a parameter (see ``AgentService.review_tool_calls``).

The READ side cannot. A stamp is consumed inside ``ToolProvider.invoke``
(``BuiltinToolProvider.invoke`` -> ``BuiltinToolGate.check``,
``MCPToolProvider.invoke`` -> ``stamped_decision``,
``LocalToolProvider.invoke`` -> ``_verdict_for``), and that method's
signature is a Protocol (``tool_catalog.ToolProvider``) implemented by
every provider and called generically by
``ToolCatalogRegistry.invoke_by_name``; widening it would touch every
provider and hundreds of call sites for a value only three of them want.
So the run actor rides a ``ContextVar`` that ``AgentService`` binds around
each invocation instead -- the same shape, and for the same reason, as
``Tools/workspace_file_roots.run_workspace``, which already binds THIS
run's workspace around ``BuiltinToolProvider.invoke``'s tool execution.

Why either binding is sound under concurrency: each is reset in its own
``finally``, so nested inline runs unwind LIFO on one thread, and a run on
its own thread (PR2a Task 6, ON by default since Task 6.5) simply sets its
own value in its own context -- siblings never see each other's.

``current_run_id()`` returns ``""`` outside any agent run -- e.g. a direct
``provider.invoke()`` from the MCP workbench's Test Tool. That is a
distinct key no review hook ever writes, so such a caller finds no stamp
and falls through to the provider's own gate, which is exactly what it did
before this module existed.

Only the standard library loads at module import. This is consumed by ``tool_catalog`` and
the providers, which are all deliberately dependency-light.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal


#: task-31382: a sub-agent display label is cut here so a card title or a
#: marker header stays one line. Shared by the label's one producer
#: (``subagent_display_label``) and both of its renderers.
SUBAGENT_LABEL_MAX_CHARS = 40


def clean_subagent_label(text: str | None) -> str:
    """Return ``text`` as one bounded, single-line, terminal-safe label.

    Newlines and control characters become spaces, runs of whitespace
    collapse, and anything past ``SUBAGENT_LABEL_MAX_CHARS`` is cut with an
    ellipsis. The empty string means "no label".

    Args:
        text: The raw label, or None.

    Returns:
        The cleaned label, possibly empty.
    """
    flattened = "".join(
        char if char.isprintable() else " " for char in str(text or "")
    )
    cleaned = " ".join(flattened.split())
    if len(cleaned) > SUBAGENT_LABEL_MAX_CHARS:
        return cleaned[: SUBAGENT_LABEL_MAX_CHARS - 1].rstrip() + "…"
    return cleaned


@dataclass(frozen=True, slots=True)
class CurrentRunActor:
    """Attribution for the primary or subagent invoking a provider tool.

    Args:
        kind: Whether the actor is the primary run or a spawned sub-agent.
        run_id: The acting run's id.
        parent_run_id: The spawning run's id for a sub-agent, else None.
        label: task-31382: a display label for a sub-agent (the named
            agent's name, else a short form of its task) so surfaces that
            attribute a run's work to the user -- the ask_user card and
            marker first -- can name WHICH child. None for the primary and
            for callers that never set it.
    """

    kind: Literal["primary", "subagent"]
    run_id: str
    parent_run_id: str | None
    label: str | None = None


_CURRENT_RUN_ACTOR: ContextVar[CurrentRunActor | None] = ContextVar(
    "tldw_agent_run_actor", default=None
)
_CURRENT_TOOL_CALL_ID: ContextVar[str] = ContextVar(
    "tldw_agent_tool_call_id", default=""
)
_WORKFLOW_PREPARATION = ContextVar("native_workflow_preparation", default=None)
_AGENT_SOURCE_ISSUANCE = ContextVar("console_agent_sources", default=None)


def current_run_actor() -> CurrentRunActor | None:
    """Return the actor bound to this tool thread, if any.

    Returns:
        Exact bound actor, or ``None`` outside an agent run.
    """
    return _CURRENT_RUN_ACTOR.get()


def current_run_id() -> str:
    """The run id whose tool call is executing here.

    Returns:
        The bound run id, or ``""`` when no agent run bound one on this
        thread (a direct provider call outside any run). Never raises.
    """
    actor = current_run_actor()
    return actor.run_id if actor is not None else ""


def current_tool_call_id() -> str:
    """Return the native id of the tool call currently being dispatched."""
    return _CURRENT_TOOL_CALL_ID.get()


@contextmanager
def use_run_actor(actor: CurrentRunActor) -> Iterator[None]:
    """Bind exact provider-call attribution for the duration of a block.

    Args:
        actor: Non-empty primary or subagent attribution to bind.

    Yields:
        None while the actor is bound on the current context.

    Raises:
        ValueError: If ``actor`` is not a valid non-empty attribution.
    """
    if not isinstance(actor, CurrentRunActor) or not actor.run_id:
        raise ValueError("a non-empty CurrentRunActor is required")
    token = _CURRENT_RUN_ACTOR.set(actor)
    try:
        yield
    finally:
        _CURRENT_RUN_ACTOR.reset(token)


@contextmanager
def use_run_id(run_id: str) -> Iterator[None]:
    """Bind ``run_id`` as the dispatching run for the duration of the block.

    Args:
        run_id: The run whose tool call is about to execute. A falsy value
            binds ``""`` (the no-run key), never ``None``.

    Yields:
        None. The previous binding is restored on exit, including on an
        exception, so nested inline runs on one thread unwind correctly.
    """
    actor = CurrentRunActor("primary", run_id, None) if run_id else None
    token = _CURRENT_RUN_ACTOR.set(actor)
    try:
        yield
    finally:
        _CURRENT_RUN_ACTOR.reset(token)


@contextmanager
def use_tool_call_id(call_id: str) -> Iterator[None]:
    """Bind one tool-call id without changing its run attribution."""
    token = _CURRENT_TOOL_CALL_ID.set(str(call_id or ""))
    try:
        yield
    finally:
        _CURRENT_TOOL_CALL_ID.reset(token)


@contextmanager
def bind_workflow_preparation(prepared: object) -> Iterator[None]:
    """Bind the original preparation for the duration of its source scope."""
    token = _WORKFLOW_PREPARATION.set(prepared)
    try:
        yield
    finally:
        _WORKFLOW_PREPARATION.reset(token)


def current_workflow_preparation(controller=None):
    prepared = _WORKFLOW_PREPARATION.get()
    if (
        prepared is None
        or controller is not None
        and prepared.controller is not controller
    ):
        return None
    return prepared


def current_planning_preparation(controller=None):
    """Return only the original current native planning producer, not a flag."""
    prepared = current_workflow_preparation(controller)
    if prepared is None:
        return None

    from .workflow_phase import registered_planning_preparation

    return registered_planning_preparation(prepared)


@contextmanager
def issuing_agent_sources(controller: object) -> Iterator[None]:
    """Keep live provenance outside copied configuration and prompt identities."""
    import asyncio

    with ExitStack() as stack:
        holder = [controller, asyncio.current_task(), stack, None]
        token = _AGENT_SOURCE_ISSUANCE.set(holder)
        try:
            yield
        finally:
            _AGENT_SOURCE_ISSUANCE.reset(token)


def current_agent_sources(controller: object | None = None) -> Any | None:
    holder = _AGENT_SOURCE_ISSUANCE.get()
    if holder is None or controller is not None and holder[0] is not controller:
        prepared = current_workflow_preparation(controller)
        if prepared is not None:
            return prepared.source
        return None
    return holder[3]


def current_agent_source_issuance() -> list[Any] | None:
    """Return the active holder for the Console source preparation callback."""
    return _AGENT_SOURCE_ISSUANCE.get()


_MODEL_RUN_CANCELLATION: ContextVar[tuple[str, str, Callable[[], bool]] | None] = (
    ContextVar("model_run_cancellation", default=None)
)


@contextmanager
def use_model_run_cancellation(predicate: Callable[[], bool]) -> Iterator[None]:
    """Carry the native rejection probe and reset its context token on exit.

    Args:
        predicate: The current native run's unchanged LoopDeps.should_cancel.

    Yields:
        None while the exact actor and predicate are bound to this context.

    Raises:
        ValueError: The native actor or callable predicate is missing or invalid.
    """
    actor = current_run_actor()
    if (
        actor is None
        or type(actor.run_id) is not str
        or not actor.run_id
        or type(actor.kind) is not str
        or actor.kind not in {"primary", "subagent"}
        or not callable(predicate)
    ):
        raise ValueError("model_run_cancellation_unavailable")
    token = _MODEL_RUN_CANCELLATION.set((actor.run_id, actor.kind, predicate))
    try:
        yield
    finally:
        _MODEL_RUN_CANCELLATION.reset(token)


def current_model_run_cancellation() -> tuple[str, str, Callable[[], bool]] | None:
    """Return the rejection probe belonging to the exact current native actor.

    Returns:
        The run ID, kind and original callable; None only for unbound legacy use.

    Raises:
        ValueError: Native state is partial, invalid, noncallable or mismatched.
    """
    actor = current_run_actor()
    bound = _MODEL_RUN_CANCELLATION.get()
    if actor is None and bound is None:
        return None
    if (
        actor is None
        or type(actor.run_id) is not str
        or not actor.run_id
        or type(actor.kind) is not str
        or actor.kind not in {"primary", "subagent"}
        or type(bound) is not tuple
        or len(bound) != 3
        or type(bound[0]) is not str
        or type(bound[1]) is not str
        or not callable(bound[2])
        or (actor.run_id, actor.kind) != bound[:2]
    ):
        raise ValueError("model_run_cancellation_unavailable")
    return bound


_READ_DESTINATION: ContextVar[tuple[str, str] | None] = ContextVar(
    "read_destination", default=None
)


def current_read_destination() -> tuple[str, str] | None:
    """The issuing agent's resolved provider and endpoint, if known."""
    return _READ_DESTINATION.get()


@contextmanager
def use_read_destination(destination: tuple[str, str] | None) -> Iterator[None]:
    token = _READ_DESTINATION.set(destination)
    try:
        yield
    finally:
        _READ_DESTINATION.reset(token)
