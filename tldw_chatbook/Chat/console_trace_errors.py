"""Leaf home for the trace-persistence error contract (ADR-097 boot ratchet).

``TraceCallPersistenceError`` was defined in ``console_trace_service``, which
eagerly imports the whole trace stack (final-values, provenance, redaction,
models, repository, semantic revision, transaction observer). Three
boot-resident modules (``console_chat_controller``, ``console_provider_
gateway``, ``console_turn_preparation``) import ONLY this exception from it,
which pulled the entire family onto the boot path. Housing the exception (and
its reservation-status alias) in this dependency-free leaf lets those callers
keep their compile-time import while the trace stack loads on first actual
trace use. ``console_trace_service`` re-exports both names, so existing
``from console_trace_service import TraceCallPersistenceError`` callers keep
working with the SAME class object (identity preserved for except clauses).
"""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

TraceCallReservationStatus: TypeAlias = Literal[
    "not_established", "established", "unknown"
]


class TraceCallPersistenceError(RuntimeError):
    """A content-free pre-dispatch trace write failure."""

    def __init__(
        self,
        *,
        boundary: object | None = None,
        reservation_status: TraceCallReservationStatus | None = None,
        history_trimmed: int = 0,
    ) -> None:
        super().__init__("Provider call trace persistence failed.")
        self.boundary = boundary
        self.reservation_status = reservation_status
        #: TASK-45922: how many messages the refused request's safety window
        #: left out (0 when none). The planner cannot record a request that
        #: drops history it recorded, so the card names the trim.
        self.history_trimmed = history_trimmed


class TraceSurfaceChangeRefused(ValueError):
    """A surface fence refused construction before any call was reserved."""

    def __init__(self, *, kind: str | None = None, prefix: int | None = None) -> None:
        super().__init__("unsupported_surface_change")
        #: TASK-45922: the planner's refusal kind (``count_or_span`` or
        #: ``sequence_gap``) and how many leading surface entries still
        #: matched; None when the refusal did not say.
        self.kind = kind
        self.prefix = prefix


def trimmed_history(error: BaseException, request: Any) -> int:
    """How many messages a refused request's safety window left out.

    TASK-45922: only a front drop counts. The planner refused the request as
    ``count_or_span``, and nothing past its leading system and memory rows
    still matched, so the change starts at the oldest history row. Those rows
    are surface entries only on a ``distinct_roles`` wire; a single-preamble
    wire sends them as the system message. Any other refusal, even of a
    trimmed request, keeps the generic trace card.

    Args:
        error: The reservation failure.
        request: The ``PreparedProviderRequest`` it refused.

    Returns:
        The request's dropped message count, or 0.
    """
    if (
        type(error) is not TraceSurfaceChangeRefused
        or error.kind != "count_or_span"
        or error.prefix is None
    ):
        return 0
    leading = (
        len(request.semantic.system) + len(request.semantic.memory)
        if request.wire_style == "distinct_roles"
        else 0
    )
    return request.dropped_messages if error.prefix <= leading else 0


class TraceReservationRefused(ValueError):
    """The reservation transaction refused a call and rolled it back.

    TASK-33621.6: like ``TraceSurfaceChangeRefused``, this type survives
    only a successful rollback (a failed rollback or commit surfaces as a
    database error instead), so it proves no call was reserved. The code is
    the code-owned refusal reason, e.g. ``trace_tool_chain_unavailable``.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)


class TraceReservationUnconfirmed(TraceCallPersistenceError):
    """Capture On cannot retry a call whose reservation outcome is unknown.

    TASK-33621.6: the call never entered the provider adapter, so this is
    not an unknown delivery, but nothing proves no reservation exists. Only
    an explicit Capture Off send (or Cancel) may continue.
    """

    def __init__(self) -> None:
        super().__init__(reservation_status="unknown")
