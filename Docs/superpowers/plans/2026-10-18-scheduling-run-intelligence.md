# Scheduling run intelligence — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give local `recurring_question` automations run intelligence — continuity, a per-definition notepad, monitor-mode silent skip, and a dispatch retry ladder with an incident seam (ADR-368; parity gaps F2–F5).

**Architecture:** One new local-only KV table (`automation_run_state`) plus ladder columns on `automation_runs` (schema v8); a service module (`automation_run_state.py`) owning reserved keys and the order-stable retrieval digest; three behavior changes at the executor/handler seam (continuity block through a new `prior_context` answer-service parameter, a monitor gate between retrieval and generation, retry UPDATE+spawn bypassing `_dispatch`); one new per-tick due-retry scan in the loop.

**Tech Stack:** Python ≥3.12, asyncio, SQLite (parameterized only), pytest with in-memory SQLite; no new dependencies.

**Spec:** `Docs/superpowers/specs/2026-10-18-scheduling-run-intelligence-design.md` (read it first; this plan argues from it)

## Global Constraints

- **Anchors are approximate — locate by symbol** (`_CURRENT_SCHEMA_VERSION`, `_AUTOMATION_RUN_COLUMNS`, `_TRANSFER_STATE_TABLES`, `execute_recurring_question`, `_dispatch`, `_notify`, `record_task_failure`). Sibling sessions are concurrently editing this repo; `git show <branch-base>:<path>` is the truth for constants (notably `_CURRENT_SCHEMA_VERSION` — **verify it is 7 on the branch base before claiming 8**; if another session shipped v8, take the next free number everywhere).
- Run state is **local execution state and never syncs** (ADR-368). Nothing here touches `_serialize_definition_fields`, `_TRANSFER_STATE_TABLES`, or any tldw_api schema.
- The server-parity contract of `recurring_question_scope.py` is inviolable — that file is never edited; all changes sit at/above `automation_execution.py`.
- DB access from async contexts goes through `asyncio.to_thread` (the loop's convention); every SQL statement parameterized.
- `timed_out`, `advance_error`, `bookkeeping_error` never ladder. `next_run_at` is never rewritten by the ladder. TASK-18937 missed-fire semantics are untouched.
- Never `git stash` (repo-global stack). Worktree per `using-git-worktrees`; targeted tests only; conventional commits; update the owning task file with each commit.
- ADR-237/238 numbers are provisional until merge (renumber per lessons if claimed).

## Task 0: Worktree + governing docs carry-over

**Files:** Create branch `feat/38576-automation-run-intelligence` in a fresh worktree from `origin/dev`. Copy from the main checkout (untracked there): the spec, this plan, `backlog/decisions/238-automation-run-intelligence-local-execution-state.md`, `backlog/decisions/237-console-compaction-automatic-default.md` (cross-referenced), and `backlog/tasks/task-3857{6,7,8,9} - *.md`.

- [ ] **Step 1:** Create the worktree/branch; copy the eight files in.
- [ ] **Step 2:** `git add <them> && git commit -m "docs(scheduling): ADR-368 + spec + plan for automation run intelligence (TASK-38576..38579)"`; read back `git log --oneline -1`.

## Task 1: Schema v8 + RunStateService + digest (TASK-38576)

**Files:**
- Create: `tldw_chatbook/Scheduling/db/migrations/v7_to_v8.py`
- Modify: `tldw_chatbook/Scheduling/db/scheduled_tasks_db.py` (`_CURRENT_SCHEMA_VERSION`; `_AUTOMATION_RUN_COLUMNS`; four run-state CRUD methods; one due-retry query stub for Task 4 — add `list_due_automation_retries` here so the migration task owns all DB surface)
- Modify: `tldw_chatbook/Scheduling/recovery.py` (captured `(8, ddls)` layout + the `versions=` tuple)
- Create: `tldw_chatbook/Scheduling/automation_run_state.py`
- Modify: `Tests/Scheduling/test_migrations.py` (floor pin)
- Create: `Tests/Scheduling/test_automation_run_state.py`

**Interfaces:**
- Produces (Tasks 2–4 and the workbench rider consume):
  - `ScheduledTasksDB.get_automation_run_state(definition_id: str, key: str) -> object | None`
  - `ScheduledTasksDB.set_automation_run_state(definition_id: str, key: str, value: object) -> None` (JSON-serializes; raises `ValueError` > 8 KiB serialized)
  - `ScheduledTasksDB.delete_automation_run_state(definition_id: str, key: str) -> None`
  - `ScheduledTasksDB.list_automation_run_state(definition_id: str) -> dict[str, object]`
  - `ScheduledTasksDB.list_due_automation_retries(now: datetime) -> list[dict]` (rows with `next_retry_at <= now`, `status='queued'`, `retry_exhausted=0`)
  - `RunStateService` (sync; handlers wrap in `asyncio.to_thread`): `.get(definition_id, key, default=None)`, `.set(definition_id, key, value)` (fail-soft, logs), `.set_reserved(definition_id, key, value)` (reserved keys only), `.watermark_success(definition_id, ts: str)`, `.scratch(definition_id) -> dict[str, object]` (non-reserved keys only)
  - `RESERVED_KEYS = frozenset({"watermark.last_success", "monitor.enabled", "monitor.digest", "monitor.digest_at"})`
  - `digest_retrieval_results(rows: Sequence) -> str`

- [ ] **Step 1: Orient.** Read `migrations/v6_to_v7.py` (the shape to copy), `_initialize_schema`, `_AUTOMATION_RUN_COLUMNS` + `_validate_kwargs`, `recovery.py`'s `_SCHEDULED_TASKS_SCHEMA` + `recovery_adapters`, and `Tests/Scheduling/test_migrations.py`'s floor pins.
- [ ] **Step 2: Write failing migration tests.**

```python
# appended to Tests/Scheduling/test_migrations.py — floor moves 7 → 8 (keep "floor not equality" pin style)
def test_fresh_db_schema_floor_is_v8(tmp_path):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    assert db.schema_version() >= 8
    # Use this module's existing query helper/idiom for the raw probes below
    # (orientation: however sibling floor tests open a cursor on `db`).
    with _connect(db) as cur:
        cur.execute("SELECT key FROM automation_run_state WHERE definition_id='x' AND key='k'")
        assert cur.fetchall() == []  # table exists and is queryable
        cur.execute("PRAGMA table_info(automation_runs)")
        cols = {row[1] for row in cur.fetchall()}
    assert {"attempt_count", "next_retry_at", "retry_exhausted"} <= cols
```

  Plus a `_DirectMigrationDB` v7→v8 test and a rollback round-trip, mirroring the existing v6→v7 tests' structure exactly (adapt names/asserts to the v8 DDL), and a recovery test asserting a v8 layout validates (`recovery_adapters()` includes version 8).
- [ ] **Step 3: Run to verify failure** (`pytest Tests/Scheduling/test_migrations.py -v`).
- [ ] **Step 4: Implement `v7_to_v8.py`** (idempotent, structurally self-detecting — column-existence probes before each ALTER, `CREATE TABLE IF NOT EXISTS` for the new table):

```python
"""Schema v7 → v8: automation run state + retry-ladder columns (ADR-368).

Run state is local execution state and never syncs (ADR-368 decision 1).
"""
_CREATE_RUN_STATE = """
CREATE TABLE IF NOT EXISTS automation_run_state (
    definition_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (definition_id, key)
)
"""
_LADDER_COLUMNS = (
    ("attempt_count", "INTEGER NOT NULL DEFAULT 0"),
    ("next_retry_at", "TEXT"),
    ("retry_exhausted", "INTEGER NOT NULL DEFAULT 0"),
)


def migrate(db) -> None:
    db.execute(_CREATE_RUN_STATE)
    existing = {row[1] for row in db.execute("PRAGMA table_info(automation_runs)")}
    for name, decl in _LADDER_COLUMNS:
        if name not in existing:
            db.execute(f"ALTER TABLE automation_runs ADD COLUMN {name} {decl}")


def rollback(db) -> None:
    # Rebuild automation_runs from the captured v7 DDL (Scheduling/recovery.py's
    # `_SCHEDULED_TASKS_SCHEMA` pins it — import or copy it here so types and
    # constraints survive the rebuild), copying every non-ladder column, then
    # drop the run-state table. Idempotent via structural probes.
    cols = {row[1] for row in db.execute("PRAGMA table_info(automation_runs)")}
    drop = {name for name, _ in _LADDER_COLUMNS if name in cols}
    if drop:
        keep = [row[1] for row in db.execute("PRAGMA table_info(automation_runs)")
                if row[1] not in drop]
        db.execute(_V7_RUNS_DDL.replace("automation_runs", "automation_runs_v7"))
        db.execute(
            f"INSERT INTO automation_runs_v7 ({', '.join(keep)}) "
            f"SELECT {', '.join(keep)} FROM automation_runs"
        )
        db.execute("DROP TABLE automation_runs")
        db.execute("ALTER TABLE automation_runs_v7 RENAME TO automation_runs")
    if _has_table(db, "automation_run_state"):
        db.execute("DROP TABLE automation_run_state")


def _has_table(db, name: str) -> bool:
    return bool(db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchall())
```

  (`_V7_RUNS_DDL` is the captured v7 runs DDL lifted verbatim from `Scheduling/recovery.py`'s `_SCHEDULED_TASKS_SCHEMA` — same columns, renamed table. If `v6_to_v7.rollback` already has a rebuild helper, reuse it instead of this inline form.)

  Bump `_CURRENT_SCHEMA_VERSION` to 8 (after the base-verification constraint), extend `_AUTOMATION_RUN_COLUMNS` with the three names, and append the captured `(8, ddls)` layout in `recovery.py` (full duplicated runs DDL **including the new columns**, plus the run-state table) and add `8` to the adapter `versions=` tuple.
- [ ] **Step 5: Run migration tests → PASS.**
- [ ] **Step 6: Write failing service/digest tests.**

```python
# Tests/Scheduling/test_automation_run_state.py
import pytest
from tldw_chatbook.Scheduling.automation_run_state import (
    RESERVED_KEYS,
    RunStateService,
    digest_retrieval_results,
)


class _Row:  # minimal LibraryRagResultRow stand-in
    def __init__(self, source_id, chunk_id, snippet, modified=None):
        self.source_id, self.chunk_id, self.snippet = source_id, chunk_id, snippet
        self.provenance = {"modified_at": modified} if modified else None


def test_digest_stable_under_reordering():
    a = [_Row("s1", "c1", "alpha"), _Row("s2", "c2", "beta", modified="2026-10-01")]
    b = list(reversed(a))
    assert digest_retrieval_results(a) == digest_retrieval_results(b)


def test_digest_changes_on_snippet_or_timestamp():
    base = [_Row("s1", "c1", "alpha")]
    assert digest_retrieval_results(base) != digest_retrieval_results([_Row("s1", "c1", "changed")])
    assert digest_retrieval_results(base) != digest_retrieval_results([_Row("s1", "c1", "alpha", modified="2026-10-02")])


def test_service_roundtrip_reserved_and_bound(tmp_path):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    svc = RunStateService(db)
    svc.set("d1", "my-key", {"cursor": 3})
    assert svc.get("d1", "my-key") == {"cursor": 3}
    svc.set_reserved("d1", "monitor.enabled", True)
    assert svc.get("d1", "monitor.enabled") is True
    assert svc.scratch("d1") == {"my-key": {"cursor": 3}}  # reserved excluded
    with pytest.raises(Exception):
        svc.set("d1", "big", "x" * (8 * 1024 + 1))
    svc.set("d1", "soft-fail", object())  # unserializable: logs, does not raise
```

- [ ] **Step 7: Run → fail** (module missing).
- [ ] **Step 8: Implement `automation_run_state.py`** (sync service; JSON in/out through the DB CRUD; `set` wraps `json.dumps` in try/except → `logger.warning` and return; serialized-size check before write; `set_reserved` asserts the key ∈ RESERVED_KEYS; `digest_retrieval_results` per the interface — sorted `(source_id, chunk_id, modified or "", sha256(snippet))` tuples, hashing `repr` of the sorted list, reading `modified_at` out of `row.provenance` when it is a mapping carrying that key).
- [ ] **Step 9: Run → PASS**; add the four CRUD methods + `list_due_automation_retries` to `scheduled_tasks_db.py` (parameterized SQL, `json.dumps/loads`, `updated_at` auto-stamp, `ORDER BY next_retry_at` for the due query).
- [ ] **Step 10: Update TASK-38576** (In Progress → ACs/notes at end); **commit** `git add tldw_chatbook/Scheduling/db/migrations/v7_to_v8.py tldw_chatbook/Scheduling/db/scheduled_tasks_db.py tldw_chatbook/Scheduling/recovery.py tldw_chatbook/Scheduling/automation_run_state.py Tests/Scheduling/ "backlog/tasks/task-38576 - Scheduling-schema-v8-run-state.md" && git commit -m "feat(scheduling): schema v8 run-state storage + service + digest (TASK-38576, ADR-368)"`; read back the log line.

## Task 2: Continuity injection (TASK-38577)

**Files:**
- Modify: `tldw_chatbook/Library/library_rag_answer_service.py` (`generate_library_rag_answer`, `build_library_rag_answer_prompt` — optional `prior_context: str | None = None`)
- Modify: `tldw_chatbook/Scheduling/automation_execution.py` (`_continuity_block(db, definition_id)` helper + pass-through at the generation call)
- Test: extend the answer-service prompt tests (locate by `build_library_rag_answer_prompt` in `Tests/`); Create: `Tests/Scheduling/test_automation_continuity.py`

**Interfaces:**
- Consumes: `ScheduledTasksDB.list_automation_results` (existing, newest-first), `RunStateService.scratch`.
- Produces: `prior_context` parameter on both answer-service functions (Tasks 3's monitor work does NOT touch it); `build_continuity_block(db: ScheduledTasksDB, definition_id: str) -> str | None` in `automation_execution.py`.

- [ ] **Step 1: Failing tests** — prompt rendering + executor assembly:

```python
# prompt rendering (extend the existing answer-service prompt test module)
def test_prior_context_renders_labeled_block_outside_fences():
    prompt = build_library_rag_answer_prompt(
        query="What changed?",
        results=_sample_results(),
        prior_context="- 2026-10-16: three new notes indexed",
    )
    assert "Earlier runs — already reported" in prompt
    assert "Avoid repeating what was already reported" in prompt
    assert prompt.index("Earlier runs") < prompt.index("EVIDENCE")  # before the evidence fence
    assert prompt.count("<evidence>") == 1  # not inside it


def test_no_prior_context_is_byte_identical():
    assert build_library_rag_answer_prompt(query="q", results=_sample_results(), prior_context=None) == \
           build_library_rag_answer_prompt(query="q", results=_sample_results())
```

```python
# Tests/Scheduling/test_automation_continuity.py — seeded in-memory DB
def test_block_caps_and_fallback(tmp_path):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    _seed_results(db, definition_id="d1", answers=["x" * 5_000, None, "short"])
    block = build_continuity_block(db, "d1")
    assert len(block) <= 6_200  # 6k cap + label slack
    assert "x" * 2_001 not in block            # per-entry 2k truncation
    assert "short" in block
    assert block.count("- ") >= 3              # no empty-string entries

def test_first_run_returns_none(tmp_path):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    assert build_continuity_block(db, "d1") is None
```

  (Test helpers — concrete, defined once at the top of the test module:

```python
from types import SimpleNamespace

def _sample_results():
    # Minimal result row for the prompt builder. Orientation: read
    # build_library_rag_answer_prompt's body and extend with any additional
    # attribute it reads (e.g. score/citations) — keep this fixture in the
    # answer-service test module's existing style if one already exists.
    return (
        SimpleNamespace(
            result_id="r1", source_id="s1", chunk_id="c1",
            title="Indexed note", snippet="snippet text",
            score=0.9, citations=(), provenance=None,
            score_kind="vector", vector_score=0.9,
        ),
    )

def _seed_results(db, definition_id: str, answers: list) -> None:
    """Insert automation_results rows newest-LAST so list_automation_results
    returns them newest-first naturally."""
    for i, answer in enumerate(answers):
        db.create_automation_result(
            definition_id=definition_id,
            run_id=f"seed-run-{i}",
            kind="finding",
            title=f"Seed finding {i}",
            summary=(answer or "")[:1000],
            answer=answer,
            answer_mode="synthesized" if answer else "evidence_only",
            source_refs=[{"source_id": f"s{i}", "title": f"src {i}"}],
            dedupe_key=f"seed-{definition_id}-{i}",
            owner_id="local",
        )
    # orientation: match create_automation_result's REAL required kwargs (read its
    # signature in scheduled_tasks_db.py); adjust names, keep the answer_mode split.
```
  )
- [ ] **Step 2: Run → fail.**
- [ ] **Step 3: Implement.** In `build_library_rag_answer_prompt` add the optional param and render, before the evidence fence:

```python
    if prior_context:
        parts.append(
            "## Earlier runs — already reported (do not repeat)\n"
            f"{prior_context}\n"
            "Avoid repeating what was already reported; focus on what is new or changed since then."
        )
```

  Thread `prior_context` through `generate_library_rag_answer` to it (default `None`; **do not touch `LIBRARY_RAG_ANSWER_SYSTEM_PROMPT`** — its pin test must stay green). In `automation_execution.py`:

```python
def build_continuity_block(db, definition_id: str) -> str | None:
    """Bounded continuity block (ADR-368): last 3 results + scratch state."""
    try:
        results = db.list_automation_results(definition_id=definition_id, limit=3)
        entries = []
        for row in results:
            text = (row.get("answer") or row.get("summary") or "").strip()
            if not text:  # evidence_only: title + compact source_refs, never empty
                refs = row.get("source_refs") or ""
                text = f"{row.get('title') or '(untitled)'} — {refs}"[:400]
            entries.append(f"- {text[:2_000]}")
        scratch = RunStateService(db).scratch(definition_id)
        for key, value in sorted(scratch.items()):
            entries.append(f"- note[{key}]: {json.dumps(value)[:500]}")
        if not entries:
            return None
        return "\n".join(entries)[:6_000]
    except Exception:  # noqa: BLE001 — continuity is best-effort
        logger.warning("Continuity block build failed for {}", definition_id)
        return None
```

  At the generation call inside `execute_recurring_question`, pass `prior_context=await asyncio.to_thread(build_continuity_block, db, definition_id)` (orientation: how the executor reaches the `ScheduledTasksDB` and `definition_id` — the handler holds the db and the row carries `id`; thread the db through the executor call the way other services are reached from it, and keep the call's other arguments identical).
- [ ] **Step 4: Run → PASS** (including the untouched system-prompt pin test). Targeted: `pytest Tests/Scheduling/test_automation_continuity.py <answer-service prompt tests> -x -q`.
- [ ] **Step 5: Update TASK-38577; commit** `feat(scheduling): automation continuity via answer-service prior_context (TASK-38577, ADR-368)` — files: the two modules, both test files, the task file.

## Task 3: Monitor-mode silent skip (TASK-38578)

**Files:**
- Modify: `tldw_chatbook/Scheduling/automation_execution.py` (`ExecutionOutcome.skip_reason` field; monitor gate between the retrieval and generation calls)
- Modify: `tldw_chatbook/Scheduling/scheduler/handlers/automation_handler.py` (skip-status mapping + watermark write)
- Test: Create `Tests/Scheduling/test_automation_monitor_skip.py`

**Interfaces:**
- Consumes: `digest_retrieval_results`, `RunStateService` (reserved keys `monitor.enabled`, `monitor.digest`, `monitor.digest_at`, `watermark.last_success`) from Task 1.
- Produces: `ExecutionOutcome(..., skip_reason: str | None = None)` — `"no_change"` is the only value in this task; the handler maps any skip_reason to `status="skipped"`, run `outcome="no_change"`.

- [ ] **Step 1: Failing tests.**

```python
# Tests/Scheduling/test_automation_monitor_skip.py
# Shared fakes (module level) — the executor reaches everything through `app`
# and module-level imports; read execute_recurring_question first and extend
# the fake app with any attribute it touches beyond these.
import asyncio
from types import SimpleNamespace

import tldw_chatbook.Scheduling.automation_execution as automation_execution


class _FakeApp:
    def __init__(self, db):
        self.scheduling_db = db  # orientation: match the real accessor the executor uses


def _row(source_id, chunk_id, snippet, modified=None):
    return SimpleNamespace(
        source_id=source_id, chunk_id=chunk_id, snippet=snippet,
        result_id=f"{source_id}-{chunk_id}", title=source_id, score=0.9,
        citations=(), score_kind="vector", vector_score=0.9,
        provenance={"modified_at": modified} if modified else None,
    )


def _outcome(rows, status="ok"):
    return SimpleNamespace(status=status, results=tuple(rows))


def _stub_retrieval(monkeypatch, rows, raises=False):
    calls = {"n": 0}

    async def fake_search(app, request):
        calls["n"] += 1
        if raises:
            raise RuntimeError("retrieval down")
        return _outcome(rows)

    monkeypatch.setattr(automation_execution, "run_library_rag_search", fake_search)
    return calls


def _stub_generation(monkeypatch, text="ANSWER"):
    calls = {"n": 0}

    async def fake_generate(**kwargs):
        calls["n"] += 1
        return SimpleNamespace(text=text)

    monkeypatch.setattr(automation_execution, "generate_library_rag_answer", fake_generate)
    return calls


def _definition(definition_id="d1", question="What changed?"):
    return {
        "id": definition_id,
        "family": "recurring_question",
        "owner_id": "local",
        "lifecycle": "configured",
        "input": {"question": question, "config": {"scope": {"mode": "all"}}},
        # orientation: match the real row shape input/config keys the executor reads
    }


async def test_unchanged_digest_skips_generation(tmp_path, monkeypatch):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    gen = _stub_generation(monkeypatch)
    first = await automation_execution.execute_recurring_question(
        _FakeApp(db), _definition()
    )
    assert first.skip_reason is None
    second = await automation_execution.execute_recurring_question(
        _FakeApp(db), _definition()
    )
    assert second.skip_reason == "no_change"
    assert gen["n"] == 1  # only the first fire paid for generation


async def test_changed_digest_runs_and_stores(tmp_path, monkeypatch):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    calls = _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    _stub_generation(monkeypatch)
    await automation_execution.execute_recurring_question(_FakeApp(db), _definition())
    # same source id, new content -> digest differs -> runs again, one retrieval per fire
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "beta")])
    _stub_generation(monkeypatch)
    third = await automation_execution.execute_recurring_question(_FakeApp(db), _definition())
    assert third.skip_reason is None
    assert RunStateService(db).get("d1", "monitor.digest") is not None


async def test_monitor_disabled_and_fail_open(tmp_path, monkeypatch):
    db = ScheduledTasksDB(path=tmp_path / "s.db")  # monitor.enabled unset
    _stub_retrieval(monkeypatch, [_row("s1", "c1", "alpha")])
    gen = _stub_generation(monkeypatch)
    result = await automation_execution.execute_recurring_question(_FakeApp(db), _definition())
    assert result.skip_reason is None and gen["n"] == 1

    RunStateService(db).set_reserved("d1", "monitor.enabled", True)
    _stub_retrieval(monkeypatch, [], raises=True)  # digest path dies -> fail open
    gen2 = _stub_generation(monkeypatch)
    result2 = await automation_execution.execute_recurring_question(_FakeApp(db), _definition())
    assert result2.skip_reason is None  # degraded outcome path, NOT a skip
```

  And a handler-mapping test asserting a `skip_reason="no_change"` outcome records `status="skipped"`, `outcome="no_change"`, updates `watermark.last_success`, and notifies through the `on_skip` gate (silent by default — assert the dispatch service received the `automation_run_skipped` kind when `on_skip` is enabled, nothing when absent).

  And a handler-mapping test asserting a `skip_reason="no_change"` outcome records `status="skipped"`, `outcome="no_change"`, updates `watermark.last_success`, and notifies through the `on_skip` gate (silent by default).
- [ ] **Step 2: Run → fail.**
- [ ] **Step 3: Implement.** Add `skip_reason: str | None = None` to `ExecutionOutcome`. In `execute_recurring_question`, immediately after the retrieval succeeds and before the generation branch:

```python
        monitor_on = False
        try:
            monitor_on = bool(RunStateService(db).get(definition_id, "monitor.enabled"))
        except Exception:
            monitor_on = False
        if monitor_on:
            try:
                digest = digest_retrieval_results(outcome.results)
                state = RunStateService(db)
                if state.get(definition_id, "monitor.digest") == digest:
                    state.watermark_success(definition_id, _utcnow_iso())
                    return ExecutionOutcome(..., outcome="none", skip_reason="no_change")
                state.set_reserved(definition_id, "monitor.digest", digest)
                state.set_reserved(definition_id, "monitor.digest_at", _utcnow_iso())
            except Exception:
                logger.warning("Monitor gate failed open for {}", definition_id)
```

  In the handler's outcome-mapping branch, before the existing completed-mapping:

```python
        if outcome.skip_reason == "no_change":
            run updates: status="skipped", outcome="no_change"
            _notify(..., status="skipped")   # existing on_skip gate applies
            return
```

- [ ] **Step 4: Run → PASS.** Targeted: `pytest Tests/Scheduling/test_automation_monitor_skip.py Tests/Scheduling/test_automation_handler.py -x -q` (orientation: the existing handler test module name may differ — locate by grepping for `automation_handler` under `Tests/Scheduling/`).
- [ ] **Step 5: Update TASK-38578** (notes must state the accepted snippet-window blind spot per AC#5); **commit** `feat(scheduling): automation monitor-mode silent skip (TASK-38578, ADR-368)`.

## Task 4: Retry ladder + incident seam (TASK-38579)

**Files:**
- Modify: `tldw_chatbook/config.py` (`[scheduling] automation_retry_offsets_minutes = [5, 15, 30]` template key + `_sanitize_automation_retry_offsets`)
- Modify: `tldw_chatbook/Scheduling/scheduler/handlers/automation_handler.py` (failure classification + row updates + notification suppression + `run_retry`; incident wiring at exhaustion/success)
- Modify: `tldw_chatbook/Scheduling/scheduler/loop.py` (due-retry check in the tick)
- Test: Create `Tests/Scheduling/test_automation_retry_ladder.py`

**Interfaces:**
- Consumes: `list_due_automation_retries` (Task 1), ladder columns, `record_task_failure` / `record_task_success` / `normalize_error_signature` (existing).
- Produces: `AutomationDefinitionHandler.run_retry(run_row: dict) -> None`; `[scheduling] automation_retry_offsets_minutes` config (sanitized `tuple[float, ...]`).

- [ ] **Step 1: Failing tests** (one per AC):

```python
# Tests/Scheduling/test_automation_retry_ladder.py
# Handler-level fakes: record notifications + incidents, drive failures.
from datetime import datetime, timedelta, timezone


class _DispatchRecorder:
    def __init__(self):
        self.notifications: list[tuple[str, str]] = []  # (definition_id, kind)

    async def notify(self, *args, **kwargs):
        self.notifications.append((kwargs.get("definition_id"), kwargs.get("kind")))


def _make_handler(tmp_path, offsets=(5.0, 15.0, 30.0)):
    db = ScheduledTasksDB(path=tmp_path / "s.db")
    recorder = _DispatchRecorder()
    handler = AutomationDefinitionHandler(
        db=db, app_getter=lambda: None, dispatch_service=recorder,
        on_queue_changed=lambda: None, handler_timeout_seconds=1,
        retry_offsets=offsets,
    )
    return db, handler, recorder


async def test_eligible_failure_schedules_retry_without_alerting(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)          # helper: local-owner recurring_question row
    async def boom(app, row): raise RuntimeError("provider 503")
    monkeypatch.setattr(handler_module, "_execute_recurring_question", boom)
    await handler._dispatch(definition)
    run = db.list_automation_runs(definition_id=definition["id"])[0]
    assert run["status"] == "queued" and run["attempt_count"] == 1
    assert run["next_retry_at"] is not None
    assert recorder.notifications == []                    # suppressed while pending
    assert db.list_task_incidents() == []                  # no incident opened


async def test_due_retry_dispatches_update_path_no_new_row(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    run = _seed_failed_run(db, definition, attempt_count=1,
                           next_retry_at=datetime.now(timezone.utc) - timedelta(minutes=1))
    async def ok(app, row): return _outcome_ok()
    monkeypatch.setattr(handler_module, "_execute_recurring_question", ok)
    await handler.run_retry(run)
    runs = db.list_automation_runs(definition_id=definition["id"])
    assert len(runs) == 1                                  # UPDATE, no second row
    assert runs[0]["status"] == "completed"


async def test_claim_collision_consumes_nothing(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    run = _seed_failed_run(db, definition, attempt_count=1,
                           next_retry_at=datetime.now(timezone.utc))
    handler._claimed.add(definition["id"])                 # manual run-now in flight
    await handler.run_retry(run)
    refreshed = db.list_automation_runs(definition_id=definition["id"])[0]
    assert refreshed["attempt_count"] == 1                 # unchanged
    assert refreshed["status"] == "queued"                 # retried next tick, not consumed


async def test_ownership_transfer_stands_down(tmp_path):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db, owner_id="server:user-1")
    run = _seed_failed_run(db, definition, attempt_count=1,
                           next_retry_at=datetime.now(timezone.utc))
    await handler.run_retry(run)
    refreshed = db.list_automation_runs(definition_id=definition["id"])[0]
    assert refreshed["status"] == "failed"
    assert refreshed["failure_reason"]["code"] == "retry_abandoned"


async def test_exhaustion_terminal_failure_opens_incident_and_notifies_once(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path, offsets=(5.0,))
    definition = _seed_configured_definition(db)
    async def boom(app, row): raise RuntimeError("provider 503")
    monkeypatch.setattr(handler_module, "_execute_recurring_question", boom)
    await handler._dispatch(definition)                    # attempt 1 of 1 -> exhausts immediately
    run = db.list_automation_runs(definition_id=definition["id"])[0]
    assert run["status"] == "failed" and run["retry_exhausted"] == 1
    assert len(recorder.notifications) == 1                # exactly one failure notice
    assert db.list_task_incidents()[0]["task_id"] == f"automation:{definition['id']}"


async def test_successful_retry_closes_incident(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    db.record_task_failure(task_id=f"automation:{definition['id']}",
                           error_signature="sig")           # stale incident from earlier occurrence
    run = _seed_failed_run(db, definition, attempt_count=1,
                           next_retry_at=datetime.now(timezone.utc))
    async def ok(app, row): return _outcome_ok()
    monkeypatch.setattr(handler_module, "_execute_recurring_question", ok)
    await handler.run_retry(run)
    assert db.list_task_incidents()[0]["status"] == "closed"   # orientation: match real closed-state column


async def test_timed_out_never_ladders(tmp_path, monkeypatch):
    db, handler, recorder = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    async def slow(app, row): await asyncio.sleep(10)
    monkeypatch.setattr(handler_module, "_execute_recurring_question", slow)
    await asyncio.wait_for(handler._dispatch_with_timeout(definition), timeout=2)
    run = db.list_automation_runs(definition_id=definition["id"])[0]
    assert run["status"] == "timed_out" and run["next_retry_at"] is None


async def test_interrupted_retry_does_not_rearm(tmp_path):
    db, _handler, _rec = _make_handler(tmp_path)
    definition = _seed_configured_definition(db)
    _seed_failed_run(db, definition, attempt_count=1, status="queued",
                     next_retry_at=datetime.now(timezone.utc) + timedelta(minutes=5))
    db.reconcile_stale_automation_runs()                   # existing startup path
    run = db.list_automation_runs(definition_id=definition["id"])[0]
    assert run["status"] in ("failed", "interrupted")      # terminalized; ladder does not re-arm


def test_offsets_sanitizer():
    assert _sanitize_automation_retry_offsets([5, 15, 30]) == (5.0, 15.0, 30.0)
    assert _sanitize_automation_retry_offsets([5, "x", -1]) == (5.0,)
    assert _sanitize_automation_retry_offsets([]) == ()     # disables the ladder
    assert _sanitize_automation_retry_offsets(None) == (5.0, 15.0, 30.0)
```

  (`_seed_configured_definition`, `_seed_failed_run`, `_outcome_ok` are local helpers writing through the DB's real create/update APIs — model them on the handler test suite's existing fixtures if it has any; every `# orientation:` comment marks the one thing to verify against the real signature before running.)

- [ ] **Step 2: Run → fail.**
- [ ] **Step 3: Implement config.** Template key in the `[scheduling]` block; sanitizer near the other scheduling coercers:

```python
def _sanitize_automation_retry_offsets(raw: object) -> tuple[float, ...]:
    """[scheduling] automation_retry_offsets_minutes — positive minutes, junk dropped."""
    if not isinstance(raw, (list, tuple)):
        return (5.0, 15.0, 30.0)  # default
    kept = tuple(
        float(item)
        for item in raw
        if isinstance(item, (int, float)) and not isinstance(item, bool) and float(item) > 0
    )
    if len(kept) != len(raw):
        logger.warning("Dropped invalid automation_retry_offsets_minutes entries")
    return kept  # empty tuple disables the ladder
```

- [ ] **Step 4: Implement the ladder in the handler.** In the failure branch (orientation: where `status="failed"`, `failure_reason={"code": "execution_error"}` is written today):

```python
_ELIGIBLE_RETRY_CODES = frozenset({"execution_error"})

# on eligible failure, offsets non-empty, attempt_count < len(offsets):
attempt = row_attempt_count + 1
update_automation_run(run_id, status="queued",
    attempt_count=attempt,
    next_retry_at=now + timedelta(minutes=offsets[attempt - 1]))
# skip _notify(...) — failure notification suppressed while a retry is pending
# skip record_task_failure — incident deferred to exhaustion
```

  At exhaustion (attempt == len(offsets) failing again): set `retry_exhausted=1`, terminal `failed`, `_notify` failure once, and:

```python
await asyncio.to_thread(
    db.record_task_failure,
    task_id=f"automation:{definition_id}",
    error_signature=normalize_error_signature(failure_reason),
)
```

  (orientation: mirror `briefing_handler`'s exact `record_task_failure` call shape.) On retry success: `db.record_task_success(task_id=f"automation:{definition_id}")`.

  `run_retry(run_row)`:

```python
    async def run_retry(self, run_row: dict) -> None:
        """Fire one due retry: UPDATE+spawn, never `_dispatch` (slot UNIQUE)."""
        definition_id = run_row["definition_id"]
        if definition_id in self._claimed:
            return  # manual run-now in flight: consume nothing, retry next tick
        definition = await asyncio.to_thread(
            self.db.get_automation_definition, definition_id
        )  # orientation: match the real definition-row getter's name/signature
        if definition is None or not _armable_local(definition):
            await asyncio.to_thread(
                self.db.update_automation_run, run_row["id"],
                status="failed", retry_exhausted=1,
                failure_reason={"code": "retry_abandoned",
                                "why": "definition no longer armable locally"},
            )
            return
        with self._claim(definition_id):
            outcome = await self._execute(definition)  # same executor seam; NO create_automation_run
            if outcome.skip_reason == "no_change":
                await asyncio.to_thread(self.db.update_automation_run, run_row["id"],
                    status="skipped", outcome="no_change")
                return
            if outcome.outcome == "finding":
                await asyncio.to_thread(self.db.update_automation_run, run_row["id"],
                    status="completed", outcome=outcome.outcome, ended_at=_utcnow_iso())
                await asyncio.to_thread(
                    self.db.record_task_success,
                    task_id=f"automation:{definition_id}",
                )
                return
            failure_code = (outcome.failure_reason or {}).get("code")
            attempt = int(run_row.get("attempt_count") or 0) + 1
            offsets = self.retry_offsets
            if (failure_code in _ELIGIBLE_RETRY_CODES
                    and offsets and attempt <= len(offsets)):
                await asyncio.to_thread(self.db.update_automation_run, run_row["id"],
                    status="queued", attempt_count=attempt,
                    next_retry_at=_utcnow() + timedelta(minutes=offsets[attempt - 1]))
                return  # still no notification, no incident
            exhausted = attempt > len(offsets) or failure_code not in _ELIGIBLE_RETRY_CODES
            await asyncio.to_thread(self.db.update_automation_run, run_row["id"],
                status="failed", retry_exhausted=1 if exhausted else 0,
                failure_reason=outcome.failure_reason, ended_at=_utcnow_iso())
            await asyncio.to_thread(
                self.db.record_task_failure,
                task_id=f"automation:{definition_id}",
                error_signature=normalize_error_signature(outcome.failure_reason),
            )
            self._notify(definition_row=definition, status="failed")
```

  (`self._claim(definition_id)` is the existing claim-guard context or an add/remove pair on `self._claimed` with `try/finally`, matching how `_run` releases it; `self.retry_offsets` is injected at construction from the sanitized config; `_armable_local` re-checks owner (`is_server_scoped_owner`), lifecycle, and family exactly as `list_armable_automation_definitions` filters.)

- [ ] **Step 5: Implement the tick scan in `loop.py`** (inside the existing maintenance/execution admission wrappers and after the emergency-stop check — orientation: `_dispatch_due`'s opening lines):

```python
        due_retries = await asyncio.to_thread(self.db.list_due_automation_retries, now)
        for run_row in due_retries:
            handler = self.handlers.get("automation_definition")
            if handler is not None:
                self._pending.add(asyncio.create_task(handler.run_retry(run_row)))
```

- [ ] **Step 6: Run → PASS**; targeted sweep `pytest Tests/Scheduling/ -x -q` (module-scoped, not the full suite).
- [ ] **Step 7: Update TASK-38579; commit** `feat(scheduling): automation retry ladder + incident seam (TASK-38579, ADR-368)`.

## Workbench rider (part of Task 1's commit or its own if the reviewer prefers)

- [ ] In `UI/Screens/scheduling/definition_detail.py`, add a read-only "Run state" section rendering `watermark.last_success`, `monitor.enabled`, `monitor.digest_at`, and ladder status (`attempt_count`/`next_retry_at`/`retry_exhausted` of the latest run) — plain label rows, no new keybindings, no editing. Token-compliant copy only (no ad-hoc styles; reuse existing label classes in that pane).

## Verification (plan-level)

- [ ] Live verification per `backlog/docs/lessons-live-verification.md` against a real library and provider: a monitored recurring question skips on an unchanged library and fires on an edit; a forced provider failure retries on schedule without alerting, then alerts exactly once on exhaustion; continuity visibly avoids repeating the prior fire's report.
