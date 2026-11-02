"""Continuity injection for `recurring_question` runs (TASK-38577, ADR-238 B2).

`build_continuity_block` assembles the bounded prior-context block -- the
definition's last 3 results (newest first, `evidence_only` rows falling back
to a title + source_refs line, never empty) followed by scratch run-state --
and `execute_recurring_question` threads it into
`generate_library_rag_answer` as `prior_context`, off the event loop. A
definition with no history and no scratch passes `None`: byte-identical to
before this task. The block is read across owner scopes (ADR-238's
conscious read-only exception: a definition's history is its history
whichever side executed it).

The block-building tests use a real on-disk `ScheduledTasksDB` (seeded
in-memory rows would not exercise the real newest-first ordering or the
`evidence_only` fallback); only retrieval and generation are faked for the
executor pass-through tests, per `test_automation_execution.py`'s style.
"""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import pytest

from tldw_chatbook.Library.library_rag_answer_service import (
    ANSWER_STATUS_READY,
    LibraryRagAnswer,
)
from tldw_chatbook.Library.library_rag_service import LibraryRagSearchOutcome
from tldw_chatbook.Library.library_rag_state import LibraryRagResultRow
from tldw_chatbook.Scheduling import automation_execution
from tldw_chatbook.Scheduling.automation_execution import (
    build_continuity_block,
    execute_recurring_question,
)
from tldw_chatbook.Scheduling.automation_run_state import RunStateService
from tldw_chatbook.Scheduling.db.scheduled_tasks_db import ScheduledTasksDB

pytestmark = pytest.mark.unit


def _db(tmp_path) -> ScheduledTasksDB:
    return ScheduledTasksDB(str(tmp_path / "s.db"), client_id="t")


def _seed_results(db, definition_id: str, answers: list) -> None:
    """Insert automation_results rows newest-LAST so list_automation_results
    returns them newest-first naturally."""
    for i, answer in enumerate(answers):
        db.create_automation_result(
            owner_id="local",
            definition_id=definition_id,
            run_id=f"seed-run-{i}",
            kind="finding",
            title=f"Seed finding {i}",
            summary=(answer or "")[:1000],
            answer=answer,
            answer_mode="synthesized" if answer else "evidence_only",
            source_refs=[{"source_id": f"s{i}", "title": f"src {i}"}],
            dedupe_key=f"seed-{definition_id}-{i}",
        )


# --- build_continuity_block: caps, fallback, first run ---------------------


def test_block_caps_and_fallback(tmp_path):
    db = _db(tmp_path)
    _seed_results(db, definition_id="d1", answers=["x" * 5_000, None, "short"])
    block = build_continuity_block(db, "d1")
    assert len(block) <= 6_200  # 6k cap + label slack
    assert "x" * 2_001 not in block            # per-entry 2k truncation
    assert "short" in block
    assert block.count("- ") >= 3              # no empty-string entries


def test_first_run_returns_none(tmp_path):
    db = _db(tmp_path)
    assert build_continuity_block(db, "d1") is None


def test_blank_definition_id_returns_none_even_with_other_history(tmp_path):
    """A blank id must not degrade to every definition's newest results --
    that would inject another definition's history into this run's prompt."""
    db = _db(tmp_path)
    _seed_results(db, definition_id="other", answers=["someone else's answer"])
    assert build_continuity_block(db, None) is None
    assert build_continuity_block(db, "") is None


def test_block_reads_across_owner_scopes(tmp_path):
    """ADR-238 decision 3: continuity blends locally-created and
    server-mirrored result rows read-only -- `owner_id=None`, not "local"."""
    db = _db(tmp_path)
    _seed_results(db, definition_id="d1", answers=["locally reported"])
    db.create_automation_result(
        "server-mirror",
        "d1",
        "seed-run-server",
        "finding",
        "Server finding",
        "",
        "seed-d1-server",
        answer="mirrored from the server",
        answer_mode="synthesized",
    )
    block = build_continuity_block(db, "d1")
    assert "locally reported" in block
    assert "mirrored from the server" in block


def test_block_appends_scratch_after_results_and_skips_reserved(tmp_path):
    db = _db(tmp_path)
    _seed_results(db, definition_id="d1", answers=["first answer"])
    run_state = RunStateService(db)
    run_state.set("d1", "seen_count", 4)
    run_state.set_reserved("d1", "monitor.enabled", True)  # reserved: never scratch
    block = build_continuity_block(db, "d1")
    assert "- note[seen_count]: 4" in block
    assert block.index("- first answer") < block.index("note[seen_count]")
    assert "monitor" not in block


def test_block_alone_scratch_still_builds(tmp_path):
    """No results yet but a monitor left a scratch note: the block exists."""
    db = _db(tmp_path)
    RunStateService(db).set("d1", "cursor", ["a", "b"])
    block = build_continuity_block(db, "d1")
    assert block == '- note[cursor]: ["a", "b"]'


def test_block_fail_soft_on_a_broken_db(tmp_path):
    class _BrokenDB:
        def list_automation_results(self, **kwargs):
            raise RuntimeError("db gone")

    assert build_continuity_block(_BrokenDB(), "d1") is None


# --- execute_recurring_question: pass-through -------------------------------


def _retrieval_row() -> LibraryRagResultRow:
    return LibraryRagResultRow(
        result_id="r1",
        title="Title r1",
        snippet="snippet",
        score=0.9,
        source_id="src-1",
        chunk_id="chunk-1",
        citations=(),
        provenance=MappingProxyType({"source_type": "media"}),
    )


class _App:
    """Stand-in app carrying the scheduler DB the way the live wiring does
    (`AutomationDefinitionHandler` is built on `scheduling_service.db`)."""

    def __init__(self, db):
        self.scheduling_service = SimpleNamespace(db=db)


def _definition_row(definition_id: str = "d1") -> dict:
    return {"id": definition_id, "input": {"question": "What changed?"}, "config": {}}


@pytest.mark.asyncio
async def test_executor_threads_the_block_into_generation(monkeypatch, tmp_path):
    db = _db(tmp_path)
    _seed_results(db, definition_id="d1", answers=["previously reported"])
    captured = {}

    async def fake_search(app, request):
        return LibraryRagSearchOutcome(status="ready", results=(_retrieval_row(),))

    async def fake_generate(**kwargs):
        captured.update(kwargs)
        return LibraryRagAnswer(status=ANSWER_STATUS_READY, text="what changed [S1].")

    monkeypatch.setattr(automation_execution, "run_library_rag_search", fake_search)
    monkeypatch.setattr(automation_execution, "generate_library_rag_answer", fake_generate)
    # The definition names no provider, so `resolve_execution_target` would
    # read `[scheduling]` config -- pinned to "nothing configured" here, the
    # module's own env-independence idiom (`test_resolve_execution_target_
    # falls_through_blank_definition_to_config`), not part of what this test
    # exercises.
    monkeypatch.setattr(automation_execution, "get_cli_setting", lambda *a, **k: None)
    monkeypatch.setattr(
        automation_execution, "resolve_library_rag_answer_provider", lambda: (None, None)
    )

    outcome = await execute_recurring_question(_App(db), _definition_row())

    assert outcome.outcome == "finding"
    assert "- previously reported" in captured["prior_context"]


@pytest.mark.asyncio
async def test_executor_first_run_passes_none_prior_context(monkeypatch, tmp_path):
    db = _db(tmp_path)  # no results, no scratch: first run
    captured = {}

    async def fake_search(app, request):
        return LibraryRagSearchOutcome(status="ready", results=(_retrieval_row(),))

    async def fake_generate(**kwargs):
        captured.update(kwargs)
        return LibraryRagAnswer(status=ANSWER_STATUS_READY, text="answer [S1].")

    monkeypatch.setattr(automation_execution, "run_library_rag_search", fake_search)
    monkeypatch.setattr(automation_execution, "generate_library_rag_answer", fake_generate)
    monkeypatch.setattr(automation_execution, "get_cli_setting", lambda *a, **k: None)
    monkeypatch.setattr(
        automation_execution, "resolve_library_rag_answer_provider", lambda: (None, None)
    )

    outcome = await execute_recurring_question(_App(db), _definition_row())

    assert outcome.outcome == "finding"
    assert captured["prior_context"] is None
