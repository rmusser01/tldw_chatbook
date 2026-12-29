"""Pick the next provider when the primary one will not recover.

ADR-110. Retry (TASK-25901) covers a provider that will be back in seconds;
this covers one that will not -- it is out of credit, or it has failed every
retry. The two compose: the chain is only consulted after retries are exhausted
or on a credit/quota-terminal class.

Resolution is separated from switching so the interesting decisions -- which
candidates are usable, in what order, and which failures earn a fallback at all
-- are testable without a provider, a network, or a run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent_routing import SpawnTarget

from tldw_chatbook.Provider_Contract import ChatAPIError

from .native_tools import provider_supports_native_tools

#: Money/quota is gone. Retrying cannot fix it and neither can waiting, so the
#: chain is consulted immediately rather than after the retry budget.
#: 402 is the explicit "payment required"; 403 in practice carries quota
#: exhaustion for several providers alongside genuine permission errors --
#: falling back on it costs one wasted attempt at worst, and the alternative is
#: stalling a run on a plan that has run out.
_CREDIT_TERMINAL_STATUS = frozenset({402, 403})


@dataclass(frozen=True)
class FallbackCandidate:
    """One entry in a resolved chain."""

    provider: str
    #: Whether the TARGET speaks native tool-calls. Carried here because the
    #: switch needs it to know which way to project the history (ADR-110).
    native: bool
    ready: bool
    skip_reason: str = ""
    model: str = ""
    index: int = 0
    target: SpawnTarget | None = None


@dataclass(frozen=True)
class FallbackRuntime:
    """What the loop needs to execute a switch (ADR-110, loop-owned).

    The LOOP owns the switch -- composition with retry, stickiness, projection
    of its own ``messages``, and the trace step -- because only the loop can
    make the switch sticky and adopt the projected history as canonical. The
    service supplies the impure halves: the resolved chain and a builder that
    returns a per-provider model-call closure (or None when one cannot be
    built). Built only when a chain is configured, so an unconfigured run
    carries ``deps.fallback = None`` and executes byte-identical code.
    """

    candidates: tuple[FallbackCandidate, ...]
    build: Callable[[str | FallbackCandidate], Callable | None]
    pre_tool_only: bool = False
    select: Callable[[FallbackCandidate], None] | None = None
    #: Why a READY candidate may not run now ("" when it may); a refused one
    #: is skipped visibly, like an unready one (TASK-42556, TASK-42564).
    refuse: Callable[[FallbackCandidate], str] | None = None


def is_credit_terminal(exc: BaseException) -> bool:
    """Whether ``exc`` means this provider is out of money or quota.

    Deliberately narrow. A 429 is retry's job, and 401/400 are the user's to
    fix -- handing those to another provider hides a problem the user needs to
    see rather than solving one.
    """
    if not isinstance(exc, ChatAPIError):
        return False
    status = getattr(exc, "status_code", None)
    return isinstance(status, int) and status in _CREDIT_TERMINAL_STATUS


def resolve_fallback_chain(
    configured: Iterable[object] | None,
    primary: str,
    is_ready: Callable[[str], bool],
    *,
    cooldown_registry: object | None = None,
) -> list[FallbackCandidate]:
    """Resolve the configured chain into ordered, readiness-tagged candidates.

    Unready candidates are RETAINED in the result rather than filtered out, so
    the caller can report that a configured provider was skipped and why. A
    user who lists a provider they never set up should learn that, not silently
    get a shorter chain than they believe they configured (AC#3).

    Args:
        configured: The user's ordered provider list, as configured.
        primary: The provider that just failed; never a fallback for itself.
        is_ready: Readiness probe, injected so this stays testable and so a
            broken probe cannot take the run down.
        cooldown_registry: Optional ``RouteCooldownRegistry`` to skip routes
            currently in 429/503/auth cooldown.

    Returns:
        Candidates in configured order, duplicates collapsed.
    """
    if not configured:
        return []

    seen: set[str] = set()
    candidates: list[FallbackCandidate] = []
    primary_key = str(primary or "").strip().lower()

    for raw in configured:
        if not isinstance(raw, str):
            continue
        provider = raw.strip()
        if not provider:
            continue
        key = provider.lower()
        if key == primary_key or key in seen:
            continue
        seen.add(key)

        cooling_check = getattr(cooldown_registry, "is_cooling_down", None)
        ready_check = getattr(cooldown_registry, "is_ready", None)
        if (callable(cooling_check) and bool(cooling_check(provider))) or (
            callable(ready_check) and not bool(ready_check(provider))
        ):
            candidates.append(
                FallbackCandidate(
                    provider=provider,
                    native=provider_supports_native_tools(provider),
                    ready=False,
                    skip_reason="route cooling down",
                )
            )
            continue

        try:
            ready = bool(is_ready(provider))
            reason = "" if ready else "not configured"
        except Exception as exc:  # noqa: BLE001 -- a probe must not end a run
            ready = False
            reason = f"readiness check failed ({type(exc).__name__})"

        candidates.append(
            FallbackCandidate(
                provider=provider,
                native=provider_supports_native_tools(provider),
                ready=ready,
                skip_reason=reason,
            )
        )
    return candidates
