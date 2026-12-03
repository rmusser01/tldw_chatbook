"""Execution core for local `recurring_question` automation definitions.

Composes two already-hardened Library seams -- `run_library_rag_search`
(retrieval) and `generate_library_rag_answer` (contained, citation-grounded
generation) -- with `recurring_question_scope`'s normalizer, and classifies
the pair of results into an `ExecutionOutcome` mirroring the server's
`classify_rag_response` vocabulary (`finding`/`no_match`/`degraded` x
`synthesized`/`evidence_only`/`none`). No new retrieval or generation
machinery lives here.

Continuity (TASK-38577, ADR-368): a run that reaches generation first
injects `build_continuity_block`'s bounded history of the definition's own
earlier outputs (plus scratch run-state) as the answer service's
`prior_context` -- read-only, best-effort, and `None` on a first run, so
the request is byte-identical to a stateless one until history exists.

Monitor mode (TASK-38578, ADR-368 B3): when the definition's reserved
`monitor.enabled` run state is set, the monitor gate sits between the
retrieval and the generation call -- one retrieval, whose results are
either skipped (unchanged digest: a `skip_reason="no_change"` outcome,
zero model calls, and never the continuity build's thread hop) or
answered normally after the new digest is stored. The gate fails open:
any error reading/comparing/storing the state logs and runs normally,
and a retrieval seam that raises outright degrades through the normal
`retrieval_failed` vocabulary instead of crashing the run.

This module is imported lazily, inside the spawned run coroutine (Task 4's
`AutomationDefinitionHandler`), never at that handler module's top level --
the two Library seams it imports are heavier than the boot-census ratchet
(ADR-097) allows a handler-module import to carry.

Score-filter decision (`finding_policy` preset `high_confidence_only`):
`LibraryRagResultRow.score` exists, but it is not a single comparable
"confidence" number on its own -- it sits on different scales depending on
`row.score_kind` (a plain vector cosine similarity, an RRF-fused rank score,
or an unbounded reranker score; see `Library/library_rag_score_kinds.py`,
which exists specifically to stop code from banding a fused ~0.02 the way a
cosine similarity of 0.5 would band). The post-filter therefore resolves
each row's comparable similarity via `library_rag_similarity_input(...)` and
keeps it when that similarity is `>= LIBRARY_RAG_MATCH_STRONG_THRESHOLD` --
the same threshold the evidence panel bands "match: strong" on. A row with
no comparable similarity at all (a reranked row, or an FTS-leg-only hybrid
row) resolves to `None` and is KEPT rather than dropped: dropping it would
assert a confidence judgement about a number the row does not carry, which
is exactly the invented claim the score-kind machinery exists to prevent.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from loguru import logger

from ..config import coerce_int_setting, get_cli_setting
from ..Utils.timestamps import utc_now_iso
from .recurring_question_scope import library_source_types, normalize_recurring_question_scope
from ..Library.library_rag_answer_service import (
    ANSWER_STATUS_READY,
    LibraryRagAnswer,
    generate_library_rag_answer,
    resolve_library_rag_answer_model,
    resolve_library_rag_answer_provider,
)
from ..Library.library_rag_score_kinds import library_rag_similarity_input
from ..Library.library_rag_service import (
    LibraryRagSearchOutcome,
    LibraryRagSearchRequest,
    run_library_rag_search,
)
from ..Library.library_rag_state import LIBRARY_RAG_MATCH_STRONG_THRESHOLD
from .automation_run_state import RunStateService, digest_retrieval_results

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .db.scheduled_tasks_db import ScheduledTasksDB

#: Every summary this module writes is bounded to this length (server parity).
RESULT_SUMMARY_MAX_CHARS = 1000
_SUMMARY_ELLIPSIS = "…"

#: `resolve_execution_target` bounds.
_MAX_TOKENS_CAP = 4000
_DEFAULT_MAX_TOKENS = 1000

#: `finding_policy` -> retrieval `top_k`.
_FINDING_POLICY_TOP_K_DEFAULT = 10
_FINDING_POLICY_TOP_K_MIN = 1
_FINDING_POLICY_TOP_K_MAX = 100
_HIGH_CONFIDENCE_PRESET = "high_confidence_only"

_VALID_GENERATION_MODES = {"disabled", "optional", "required"}
_RETRIEVAL_DEGRADED_STATUSES = frozenset({"blocked", "failed"})

#: `build_continuity_block` bounds (ADR-368 B2): the last K results for the
#: definition, each entry truncated, the whole block capped -- continuity is
#: a bounded nudge toward "what changed", never a second evidence corpus.
_CONTINUITY_RESULT_COUNT = 3
_CONTINUITY_ENTRY_MAX_CHARS = 2_000
_CONTINUITY_FALLBACK_MAX_CHARS = 400
_CONTINUITY_SCRATCH_MAX_CHARS = 500
_CONTINUITY_BLOCK_MAX_CHARS = 6_000

@dataclass(frozen=True)
class ExecutionOutcome:
    """One `recurring_question` run's result, in the server's vocabulary."""

    outcome: str  # finding | no_match | degraded | none (monitor skip)
    title: str
    summary: str
    answer: Any | None
    answer_mode: str  # synthesized | evidence_only | none
    confidence: dict
    source_refs: list[dict]
    evidence_summary: dict  # {result_count, answer_present, retrieval_status, generation_status}
    failure_reason: dict | None
    #: Monitor-gate skip signal (TASK-38578, ADR-368 B3) -- the ONLY value
    #: today is ``"no_change"`` (evidence digest unchanged since the last
    #: fire). ``None`` on every classifier-built outcome; the handler maps
    #: a set value to ``status="skipped"`` / run ``outcome="no_change"``.
    skip_reason: str | None = None

def _bounded(text: str | None) -> str:
    """Cap `text` at `RESULT_SUMMARY_MAX_CHARS`, ellipsis included."""
    value = str(text or "")
    if len(value) <= RESULT_SUMMARY_MAX_CHARS:
        return value
    return value[: RESULT_SUMMARY_MAX_CHARS - len(_SUMMARY_ELLIPSIS)] + _SUMMARY_ELLIPSIS

def _sanitize_text(value: Any) -> str | None:
    """A non-blank stripped string, or `None` for blank/junk input."""
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None

def _sanitize_positive_int(value: Any) -> int | None:
    """A positive int, or `None` for blank/junk/non-positive input."""
    if value is None or isinstance(value, bool):
        return None
    try:
        as_int = int(value)
    except (TypeError, ValueError):
        return None
    return as_int if as_int > 0 else None

def resolve_execution_target(definition_row: dict) -> dict:
    """Resolve `{provider, model, max_tokens}` for one execution.

    Precedence, sanitized independently at each layer before it is
    consulted (server review-#5 discipline -- a blank or junk value at a
    layer falls through to the next one, it never wins by being present):
    definition `input.provider`/`input.model`/`input.max_tokens`, then
    `[scheduling] executor_provider`/`executor_model`/`executor_max_tokens`,
    then -- only when NO layer named a provider -- the pair from
    `resolve_library_rag_answer_provider()`; a provider named without a
    model takes that provider's OWN remembered model
    (`resolve_library_rag_answer_model`), never another provider's (there
    is no config-default fallback for `max_tokens`). `max_tokens` defaults
    to `_DEFAULT_MAX_TOKENS` when nothing resolves one, and is always capped
    at `_MAX_TOKENS_CAP`.

    Args:
        definition_row: An automation-definition row (as a dict). Its
            ``input`` field, when a mapping, is consulted first.

    Returns:
        A dict with ``provider``, ``model``, and ``max_tokens`` keys.
        ``provider``/``model`` may be ``None`` if no layer resolved a
        value; ``max_tokens`` is always a positive int.
    """
    definition_input = definition_row.get("input") if isinstance(definition_row, Mapping) else None
    if not isinstance(definition_input, Mapping):
        definition_input = {}

    provider = _sanitize_text(definition_input.get("provider"))
    model = _sanitize_text(definition_input.get("model"))
    max_tokens = _sanitize_positive_int(definition_input.get("max_tokens"))

    if provider is None:
        provider = _sanitize_text(get_cli_setting("scheduling", "executor_provider", None))
    if model is None:
        model = _sanitize_text(get_cli_setting("scheduling", "executor_model", None))
    if max_tokens is None:
        max_tokens = _sanitize_positive_int(
            get_cli_setting("scheduling", "executor_max_tokens", None)
        )

    # TASK-34000.21 review round 1: the fallback PAIR is adopted only when no
    # higher layer named a provider. Once one did, a missing model is THAT
    # provider's own remembered model -- never the chat-defaults model of a
    # different provider, which is what `if model is None: model =
    # fallback_model` quietly became once the Library resolver started
    # returning a real model (anthropic + gpt-4.1-mini, unattended).
    if provider is None:
        provider, fallback_model = resolve_library_rag_answer_provider()
        if model is None:
            model = fallback_model
    elif model is None:
        model = resolve_library_rag_answer_model(provider)

    if max_tokens is None:
        max_tokens = _DEFAULT_MAX_TOKENS
    max_tokens = min(max_tokens, _MAX_TOKENS_CAP)

    return {"provider": provider, "model": model, "max_tokens": max_tokens}

def _resolve_finding_policy(finding_policy: Any) -> tuple[int, bool]:
    """`(top_k, high_confidence_only)` from a `finding_policy` dict."""
    policy = finding_policy if isinstance(finding_policy, Mapping) else {}
    preset = str(policy.get("preset") or "balanced_findings")
    top_k = _FINDING_POLICY_TOP_K_DEFAULT
    if "top_k" in policy:
        top_k = coerce_int_setting(
            policy.get("top_k"),
            top_k,
            minimum=_FINDING_POLICY_TOP_K_MIN,
            maximum=_FINDING_POLICY_TOP_K_MAX,
        )
    return top_k, preset == _HIGH_CONFIDENCE_PRESET

def _filter_high_confidence(results: tuple) -> tuple:
    """Keep rows whose comparable similarity is strong, or has none at all."""
    kept = []
    for row in results:
        similarity = library_rag_similarity_input(
            row.score, score_kind=row.score_kind, vector_score=row.vector_score
        )
        if similarity is None or similarity >= LIBRARY_RAG_MATCH_STRONG_THRESHOLD:
            kept.append(row)
    return tuple(kept)

def _source_refs(results: tuple) -> list[dict]:
    """One `{source, id, title}` dict per row, from fields the row carries."""
    refs = []
    for row in results:
        provenance = row.provenance if isinstance(row.provenance, Mapping) else {}
        refs.append(
            {
                "source": provenance.get("source_type", ""),
                "id": row.result_id,
                "title": row.title,
            }
        )
    return refs

def _evidence_summary(
    *, result_count: int, answer_present: bool, retrieval_status: str, generation_status: str
) -> dict:
    return {
        "result_count": result_count,
        "answer_present": answer_present,
        "retrieval_status": retrieval_status,
        "generation_status": generation_status,
    }

def _degraded(
    *, failure_code: str, evidence_summary: dict, failure_reason: dict | None = None
) -> ExecutionOutcome:
    return ExecutionOutcome(
        outcome="degraded",
        title="",
        summary="",
        answer=None,
        answer_mode="none",
        confidence={},
        source_refs=[],
        evidence_summary=evidence_summary,
        failure_reason=failure_reason if failure_reason is not None else {"code": failure_code},
    )

def _classify(
    *,
    retrieval_status: str,
    results: tuple,
    generation_mode: str,
    answer: LibraryRagAnswer | None,
) -> ExecutionOutcome:
    """The six-row classification ladder (server `classify_rag_response`,
    adapted to the `run_library_rag_search`/`generate_library_rag_answer`
    seams)."""
    if retrieval_status in _RETRIEVAL_DEGRADED_STATUSES:
        return _degraded(
            failure_code=f"retrieval_{retrieval_status}",
            evidence_summary=_evidence_summary(
                result_count=0,
                answer_present=False,
                retrieval_status=retrieval_status,
                generation_status="",
            ),
        )

    if not results:
        return ExecutionOutcome(
            outcome="no_match",
            title="No matching sources found",
            summary="",
            answer=None,
            answer_mode="none",
            confidence={},
            source_refs=[],
            evidence_summary=_evidence_summary(
                result_count=0,
                answer_present=False,
                retrieval_status=retrieval_status,
                generation_status="",
            ),
            failure_reason=None,
        )

    result_count = len(results)
    source_refs = _source_refs(results)

    if generation_mode == "disabled":
        return ExecutionOutcome(
            outcome="finding",
            title="Relevant evidence found",
            summary="",
            answer=None,
            answer_mode="evidence_only",
            confidence={},
            source_refs=source_refs,
            evidence_summary=_evidence_summary(
                result_count=result_count,
                answer_present=False,
                retrieval_status=retrieval_status,
                generation_status="",
            ),
            failure_reason=None,
        )

    # generation_mode is "optional" or "required": generation was attempted.
    if answer is None:
        # Defensive: `execute_recurring_question` only reaches this branch
        # when generation was actually attempted (its own guard mirrors
        # these same three preconditions), so this should be unreachable --
        # but an internal invariant break must degrade honestly rather than
        # crash the spawned run task (server parity: `classify_rag_response`
        # never asserts either).
        return _degraded(
            failure_code="generation_unavailable",
            evidence_summary=_evidence_summary(
                result_count=result_count,
                answer_present=False,
                retrieval_status=retrieval_status,
                generation_status="",
            ),
        )
    confidence = {"citation_status": answer.citation_status} if answer.citation_status else {}

    if answer.status == ANSWER_STATUS_READY:
        return ExecutionOutcome(
            outcome="finding",
            title="Possible answer found",
            summary=_bounded(answer.text),
            answer=answer.text,
            answer_mode="synthesized",
            confidence=confidence,
            source_refs=source_refs,
            evidence_summary=_evidence_summary(
                result_count=result_count,
                answer_present=True,
                retrieval_status=retrieval_status,
                generation_status=answer.status,
            ),
            failure_reason=None,
        )

    if generation_mode == "required":
        return _degraded(
            failure_code="generation_required_unavailable",
            evidence_summary=_evidence_summary(
                result_count=result_count,
                answer_present=False,
                retrieval_status=retrieval_status,
                generation_status=answer.status,
            ),
        )

    # optional, and the answer abstained / had no evidence / failed: keep the
    # evidence, drop the (unusable) answer text.
    return ExecutionOutcome(
        outcome="finding",
        title="Relevant evidence found",
        summary="",
        answer=None,
        answer_mode="evidence_only",
        confidence=confidence,
        source_refs=source_refs,
        evidence_summary=_evidence_summary(
            result_count=result_count,
            answer_present=False,
            retrieval_status=retrieval_status,
            generation_status=answer.status,
        ),
        failure_reason=None,
    )

def build_continuity_block(db: ScheduledTasksDB, definition_id: str) -> str | None:
    """Bounded continuity block (ADR-368): last 3 results + scratch state.

    Read-only over rows that already exist -- the definition's newest
    ``automation_results`` (across owner scopes: a definition's history is
    its history whichever side executed it, ADR-368's conscious read-only
    exception to "never syncs") followed by its scratch run-state keys, each
    rendered as one ``- `` line. An ``evidence_only`` result carries no
    answer text, so it falls back to ``title + compact source_refs`` -- the
    block never contains an empty-string entry. Never touches the stored
    ``scope_snapshot``/``rag_request_snapshot``.

    Args:
        db: The scheduler DB the results and run state live in.
        definition_id: The definition whose history to render.

    Returns:
        The joined block capped at ``_CONTINUITY_BLOCK_MAX_CHARS``, or
        ``None`` when there is no history and no scratch (first run) -- the
        caller passes ``None`` on and the request stays byte-identical.
        Best-effort by contract: any failure logs and returns ``None``.
    """
    try:
        if not definition_id:
            # A blank id would list the newest results across EVERY
            # definition -- another definition's history injected into this
            # run's prompt. No id means no history.
            return None
        # owner_id=None is deliberate: continuity reads across owner scopes,
        # server-mirrored rows included, read-only (and the parameter has no
        # default -- None must be passed explicitly).
        results = db.list_automation_results(
            None, definition_id=definition_id, limit=_CONTINUITY_RESULT_COUNT
        )
        entries: list[str] = []
        for row in results:
            text = (row.get("answer") or row.get("summary") or "").strip()
            if not text:  # evidence_only: title + compact source_refs, never empty
                refs = row.get("source_refs") or ""
                text = f"{row.get('title') or '(untitled)'} — {refs}"[
                    :_CONTINUITY_FALLBACK_MAX_CHARS
                ]
            entries.append(f"- {text[:_CONTINUITY_ENTRY_MAX_CHARS]}")
        scratch = RunStateService(db).scratch(definition_id)
        for key, value in sorted(scratch.items()):
            entries.append(
                f"- note[{key}]: {json.dumps(value)[:_CONTINUITY_SCRATCH_MAX_CHARS]}"
            )
        if not entries:
            return None
        return "\n".join(entries)[:_CONTINUITY_BLOCK_MAX_CHARS]
    except Exception:  # noqa: BLE001 — continuity is best-effort
        logger.warning("Continuity block build failed for {}", definition_id)
        return None

async def _prior_context_for(db: Any, definition_id: Any) -> str | None:
    """The run's continuity block, or ``None`` (first run / no reachable DB).

    The DB read runs through ``asyncio.to_thread`` -- the scheduler loop's
    convention for DB access from async contexts. The DB arrives as the
    executor's ``run_state_db`` (the handler owns ``scheduling_service.db``
    and binds it into the default executor registration,
    ``automation_handler.py``). No DB or no definition id means no history
    to inject: ``None``, byte-identical to before this task.
    """
    if db is None or not definition_id:
        return None
    return await asyncio.to_thread(build_continuity_block, db, definition_id)

def _utcnow_iso() -> str:
    """UTC now in the canonical stored shape (ADR-173: ``...mmmZ``)."""
    return utc_now_iso()

def _monitor_skip_outcome(result_count: int, retrieval_status: str) -> ExecutionOutcome:
    """The monitor gate's skip outcome (TASK-38578, ADR-368 B3).

    ``outcome="none"`` -- not a finding, not a no-match, not degraded:
    the evidence is unchanged since the last fire. No answer and no
    ``source_refs``: the handler records no result row for a skip, so
    there is nothing downstream to feed (and a skip must never enter the
    definition's continuity history as a prior output).
    """
    return ExecutionOutcome(
        outcome="none",
        title="No change since the last run",
        summary="",
        answer=None,
        answer_mode="none",
        confidence={},
        source_refs=[],
        evidence_summary=_evidence_summary(
            result_count=result_count,
            answer_present=False,
            retrieval_status=retrieval_status,
            generation_status="skipped_monitor",
        ),
        failure_reason=None,
        skip_reason="no_change",
    )

async def _monitor_check(
    db: Any, definition_id: Any, results: tuple
) -> tuple[bool, str | None]:
    """Monitor gate (TASK-38578, ADR-368 B3): check whether this run should skip.

    Sits between the retrieval and the generation call, digesting the SAME
    retrieved results -- never a second retrieval. ``(True, None)`` means the
    digest matches the stored ``monitor.digest`` and generation must not run.
    ``(False, digest)`` means the digest changed; the caller persists
    ``monitor.digest`` + ``monitor.digest_at`` only after generation succeeds
    so a retried transient failure never silently skips the changed finding.

    Fail-open by contract: any error logs and returns ``(False, None)`` so the
    run proceeds normally.
    """
    if db is None or not definition_id:
        return False, None

    def _gate() -> tuple[bool, str | None]:
        state = RunStateService(db)
        if not state.get(definition_id, "monitor.enabled"):
            return False, None
        digest = digest_retrieval_results(results)
        if state.get(definition_id, "monitor.digest") == digest:
            return True, None
        return False, digest

    try:
        return await asyncio.to_thread(_gate)
    except Exception:  # noqa: BLE001 — the monitor fails open, always
        logger.warning("Monitor gate failed open for definition {}", definition_id)
        return False, None


async def _record_monitor_digest(
    db: Any, definition_id: Any, digest: str
) -> None:
    """Persist ``monitor.digest`` and ``monitor.digest_at`` after a non-degraded run."""
    if db is None or not definition_id:
        return

    def _write() -> None:
        state = RunStateService(db)
        state.set_reserved(definition_id, "monitor.digest", digest)
        state.set_reserved(definition_id, "monitor.digest_at", _utcnow_iso())

    try:
        await asyncio.to_thread(_write)
    except Exception:  # noqa: BLE001 — the monitor fails open, always
        logger.warning("Monitor gate failed open for definition {}", definition_id)

async def execute_recurring_question(
    search_service: Any, definition_row: dict, run_state_db: Any = None
) -> ExecutionOutcome:
    """Run one `recurring_question` definition: scope -> retrieval -> (maybe)
    generation -> classification.

    Composes `run_library_rag_search` and `generate_library_rag_answer`,
    both hardened not to raise for their own internal failures -- but this
    function does not itself add a blanket try/except around that
    composition. The one narrow exception is the retrieval call: a seam
    that raises outright (an unhardened path, a seam change) is mapped to
    the seam's own `failed` status vocabulary right here, per the monitor
    fail-open rule (ADR-368 B3) -- a retrieval failure must land as a
    normal degraded run, never as a monitor skip and never as an escape.
    Containment for anything else that still escapes (this function's own
    bug) is the caller's job: `AutomationDefinitionHandler._run`'s
    spawned-task wrapper is the actual "never raises" boundary for a
    scheduled run.

    Args:
        search_service: The app's Library RAG search service, or `None`
            when it is unavailable (retrieval then degrades).
        definition_row: The `recurring_question` automation-definition row
            (as a dict) to execute.
        run_state_db: The `ScheduledTasksDB` the run-state store lives in,
            bound in by the handler's default executor registration (the
            continuity read and the monitor gate are no-ops without it).

    Returns:
        The classified `ExecutionOutcome` for this run.
    """
    row = definition_row if isinstance(definition_row, Mapping) else {}

    definition_input = row.get("input")
    if not isinstance(definition_input, Mapping):
        definition_input = {}
    question = _sanitize_text(definition_input.get("question"))
    if question is None:
        return _degraded(
            failure_code="question_empty",
            evidence_summary=_evidence_summary(
                result_count=0,
                answer_present=False,
                retrieval_status="",
                generation_status="",
            ),
        )

    config = row.get("config")
    if not isinstance(config, Mapping):
        config = {}
    generation_mode = config.get("generation_mode")
    if generation_mode not in _VALID_GENERATION_MODES:
        generation_mode = "optional"

    normalized_scope, scope_errors, _warnings = normalize_recurring_question_scope(config.get("scope"))
    if scope_errors:
        # Server parity: an unsupported scope mode/field or an empty
        # resolved scope (`scope_empty`) is a non-retryable refusal, not a
        # signal to fall back to unscoped (everything) retrieval -- the
        # opposite of what a scoped definition asked for (Finding B).
        return _degraded(
            failure_code=scope_errors[0].get("code", "scope_invalid"),
            evidence_summary=_evidence_summary(
                result_count=0,
                answer_present=False,
                retrieval_status="",
                generation_status="",
            ),
            failure_reason={
                "code": scope_errors[0].get("code", "scope_invalid"),
                "errors": scope_errors,
            },
        )
    source_types = library_source_types(normalized_scope)

    top_k, high_confidence_only = _resolve_finding_policy(row.get("finding_policy"))

    try:
        retrieval_outcome = await run_library_rag_search(
            # `run_library_rag_search` reads the service off an app-shaped object.
            SimpleNamespace(library_rag_search_service=search_service),
            LibraryRagSearchRequest(
                query=question,
                source_types=source_types,
                mode="rag",
                top_k=top_k,
                include_citations=True,
            ),
        )
    except Exception as exc:  # noqa: BLE001 — degrade, never escape (see
        # docstring: the monitor fail-open rule requires the normal
        # `retrieval_failed` vocabulary, not a crash and not a skip)
        logger.warning(
            "Library retrieval raised for definition {}: {}",
            row.get("id"),
            type(exc).__name__,
        )
        retrieval_outcome = LibraryRagSearchOutcome(status="failed")
    results = retrieval_outcome.results
    if high_confidence_only:
        results = _filter_high_confidence(results)

    answer: LibraryRagAnswer | None = None
    pending_monitor_digest: str | None = None
    if (
        retrieval_outcome.status not in _RETRIEVAL_DEGRADED_STATUSES
        and results
        and generation_mode != "disabled"
    ):
        # Monitor gate (TASK-38578, ADR-368 B3) -- FIRST in the generation
        # branch, before the continuity build: a skip pays neither the
        # block's thread hop nor the generation call, and reuses exactly
        # the retrieval results above (single retrieval). Fail-open inside.
        should_skip, pending_monitor_digest = await _monitor_check(
            run_state_db, row.get("id"), results
        )
        if should_skip:
            return _monitor_skip_outcome(len(results), retrieval_outcome.status)
        target = resolve_execution_target(row)
        # target["max_tokens"] is resolved for future executors (agent_task)
        # but not passed here: `generate_library_rag_answer` computes its own
        # budget via `_effective_max_tokens` (reasoning-aware, model-keyed).
        answer = await generate_library_rag_answer(
            query=question,
            results=results,
            coverage_note="",
            prior_context=await _prior_context_for(run_state_db, row.get("id")),
            provider=target["provider"],
            model=target["model"],
            chat=None,
        )

    outcome = _classify(
        retrieval_status=retrieval_outcome.status,
        results=results,
        generation_mode=generation_mode,
        answer=answer,
    )
    if pending_monitor_digest is not None and outcome.outcome != "degraded":
        await _record_monitor_digest(
            run_state_db, row.get("id"), pending_monitor_digest
        )
    return outcome
