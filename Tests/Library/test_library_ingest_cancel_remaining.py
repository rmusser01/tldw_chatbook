"""TASK-34000.33 (L-30b): "Cancel remaining (N)" stops a local batch's waiting files.

The review's 60-file import ("bulk60 — 60 files · active · 3 parsing · 1
writing · 54 queued · 2 done") offered no way to stop it. Files that have not
started are cancelled; running ones finish and are kept, finished ones keep
their outcome, and other owners' jobs are never touched.

The last section drives the press against the real ingest dispatcher (see
its own comment).
"""

from __future__ import annotations

import threading
import types
from pathlib import Path

import pytest

import tldw_chatbook.app_ingest_queue as ingest_queue_module
from Tests.Library.test_library_ingest_runner import (
    _FakeIngestParsePool,
    _FakeLocalSTTExecutor,
    _IngestRunnerHarness,
    _fake_local_stt_dispatch,
    _wait_for_dispatches,
    _wait_for_runner_idle,
)
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.DB.Library_Ingest_Jobs_DB import LibraryIngestJobsDB
from tldw_chatbook.Library.library_ingest_jobs import (
    INGEST_BATCH_CANCELLED_REASON,
    IngestJobState,
    LibraryIngestJob,
    LibraryIngestJobRegistry,
    plan_restore,
)
from tldw_chatbook.Library.library_ingest_state import (
    LibraryIngestFormState,
    build_library_ingest_state,
)
from tldw_chatbook.STT.executor import ExecutorResult
from tldw_chatbook.UI.Library_Modules.library_ingest_controller import (
    LibraryIngestController,
)

# The dispatcher harness in the last section reads config (ingest backend,
# pool sizing, Parakeet source service) -- the same collection-time profile as
# test_library_ingest_runner.py. The whole file takes it, so bootstrap-profile
# and sandboxed tests never share this file's process (TASK-32873); the
# registry and state tests above read no config either way.
pytestmark = pytest.mark.bootstrap_profile

QUEUED = IngestJobState.QUEUED
PARSING = IngestJobState.PARSING
WRITING = IngestJobState.WRITING
DONE = IngestJobState.DONE
CANCELLED = IngestJobState.CANCELLED
BATCH = "local-0123456789ab"


def _job(n: int, state: IngestJobState, **fields) -> LibraryIngestJob:
    defaults = dict(
        job_id=f"ingest-job-{n}",
        source_path=f"/data/inbox/file-{n:02d}.md",
        state=state,
        batch_id=BATCH,
        submitted_at=100.0 + n,
        media_id=n if state is DONE else None,
    )
    defaults.update(fields)
    return LibraryIngestJob(**defaults)


def _registry(jobs) -> tuple[LibraryIngestJobRegistry, list[int]]:
    registry = LibraryIngestJobRegistry()
    registry.restore(list(jobs), next_id=len(jobs) + 1)
    notified: list[int] = []
    registry.add_listener(lambda: notified.append(1))
    return registry, notified


def test_cancel_queued_batch_cancels_only_the_batch_files_that_have_not_started():
    registry, notified = _registry(
        [
            _job(1, DONE),
            _job(2, DONE),
            _job(3, PARSING),
            _job(4, WRITING),
            _job(5, QUEUED),
            _job(6, QUEUED),
            _job(7, QUEUED),
            _job(8, QUEUED, batch_id="local-otherbatch01"),
            _job(9, QUEUED, batch_id=None),
        ]
    )

    assert registry.cancel_queued_batch(BATCH) == 3

    states = {job.job_id: job.state for job in registry.jobs()}
    assert states == {
        "ingest-job-1": DONE,
        "ingest-job-2": DONE,
        "ingest-job-3": PARSING,
        "ingest-job-4": WRITING,
        "ingest-job-5": CANCELLED,
        "ingest-job-6": CANCELLED,
        "ingest-job-7": CANCELLED,
        "ingest-job-8": QUEUED,
        "ingest-job-9": QUEUED,
    }
    cancelled = [registry.get_job(f"ingest-job-{n}") for n in (5, 6, 7)]
    assert {job.error for job in cancelled} == {INGEST_BATCH_CANCELLED_REASON}
    assert all(job.finished_at_wall for job in cancelled)
    assert notified == [1], "one listener notification for the whole batch"
    # The dispatcher passes them by: they are never parsed.
    assert registry.next_queued().job_id == "ingest-job-8"
    assert registry.mark_parsing("ingest-job-5") is None


def test_files_running_at_the_cancel_finish_and_are_counted_once():
    """The parsing and the writing file go on to DONE through their own path;
    nothing is counted twice and nothing is left queued."""
    registry, _notified = _registry(
        [_job(1, DONE), _job(2, PARSING), _job(3, WRITING), _job(4, QUEUED), _job(5, QUEUED)]
    )

    assert registry.cancel_queued_batch(BATCH) == 2
    assert registry.mark_writing("ingest-job-2") is not None
    assert registry.mark_done("ingest-job-2", media_id=2) is not None
    assert registry.mark_done("ingest-job-3", media_id=3) is not None

    counts = registry.counts()
    assert (counts["done"], counts["cancelled"]) == (3, 2)
    assert counts["queued"] + counts["parsing"] + counts["writing"] == 0
    # A second press finds nothing left and changes nothing.
    assert registry.cancel_queued_batch(BATCH) == 0


def test_cancel_queued_batch_leaves_other_owners_jobs_alone():
    registry, notified = _registry(
        [
            _job(1, QUEUED, dispatch_held=True),
            _job(2, QUEUED, research_source_operation_id="op-0001"),
            _job(3, QUEUED, origin="server"),
        ]
    )

    assert registry.cancel_queued_batch(BATCH) == 0
    assert notified == []
    assert registry.counts()["cancelled"] == 0


def test_a_file_the_dispatcher_already_holds_is_left_to_start():
    """A local transcription's hand-off reads QUEUED until the executor takes
    it (``_ingest_local_stt_jobs``); it has started, so it is not cancelled
    (cancelling it would orphan a running transcription)."""
    registry, _notified = _registry([_job(5, QUEUED), _job(6, QUEUED), _job(7, QUEUED)])

    assert registry.cancel_queued_batch(BATCH, dispatching=("ingest-job-5",)) == 2

    assert registry.get_job("ingest-job-5").state is QUEUED
    assert {registry.get_job(f"ingest-job-{n}").state for n in (6, 7)} == {CANCELLED}


def test_a_cancel_is_written_through_and_stays_cancelled_after_a_restart(tmp_path):
    """Real SQLite: the cancelled rows are persisted, and the restore that
    turns an interrupted queued file into a retryable failure leaves a
    cancelled one cancelled."""
    path = tmp_path / "ingest_jobs.sqlite"
    store = LibraryIngestJobsDB(path)
    try:
        registry = LibraryIngestJobRegistry()
        registry.attach_store(store)
        ids = [
            registry.submit(source_path=f"/data/inbox/file-{n}.md", batch_id=BATCH).job_id
            for n in range(4)
        ]
        registry.mark_parsing(ids[0])

        assert registry.cancel_queued_batch(BATCH) == 3
    finally:
        store.close()

    reopened = LibraryIngestJobsDB(path)
    try:
        rows = {row["job_id"]: row for row in reopened.all_jobs()}
    finally:
        reopened.close()
    assert [rows[job_id]["state"] for job_id in ids] == [
        "parsing",
        "cancelled",
        "cancelled",
        "cancelled",
    ]
    assert {rows[job_id]["error"] for job_id in ids[1:]} == {INGEST_BATCH_CANCELLED_REASON}
    # ADR-173: canonical UTC, millisecond precision, "Z" suffix.
    assert all(rows[job_id]["finished_at_wall"].endswith("Z") for job_id in ids[1:])

    plan = plan_restore(
        [rows[job_id] for job_id in ids], max_persisted=100, now_iso="2026-12-03T00:00:00.000Z"
    )
    restored = {job.job_id: job for job in plan.jobs}
    assert restored[ids[0]].state is IngestJobState.FAILED  # interrupted, retryable
    assert {restored[job_id].state for job_id in ids[1:]} == {CANCELLED}
    assert {restored[job_id].error for job_id in ids[1:]} == {INGEST_BATCH_CANCELLED_REASON}


def test_an_active_local_batch_header_offers_cancel_remaining_for_its_waiting_files():
    states = [QUEUED] * 54 + [PARSING] * 3 + [WRITING] + [DONE] * 2
    jobs = tuple(_job(n, state) for n, state in enumerate(states, start=1))

    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups

    assert group.cancel_remaining == 54
    assert group.cancel_label == "Cancel remaining (54)"


@pytest.mark.parametrize(
    "fields",
    [
        dict(origin="server"),
        dict(dispatch_held=True),
        dict(research_source_operation_id="op-0001"),
        dict(batch_id="local batch/with spaces"),
    ],
    ids=["server", "held", "research", "not-id-safe"],
)
def test_no_cancel_offer_for_batches_it_must_not_touch(fields):
    """Review Focus 4."""
    jobs = tuple(_job(n, QUEUED, **fields) for n in (1, 2))
    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups
    assert group.cancel_remaining == 0


def test_a_batch_with_nothing_waiting_offers_no_cancel():
    jobs = (_job(1, DONE), _job(2, CANCELLED), _job(3, PARSING))
    (group,) = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups
    assert group.cancel_remaining == 0


def test_a_batch_split_by_a_later_submission_offers_one_cancel_for_all_its_waiting_files():
    """A retry of a batch file lands after a newer submission, so the queue
    shows the batch as two runs. The press cancels the whole batch, so ONE
    run carries the offer with the batch-wide count -- two would also share
    one widget id, which Textual refuses at mount."""
    jobs = (
        _job(9, QUEUED, retry_of_job_id="ingest-job-1", retry_count=1),
        _job(8, QUEUED, batch_id=None, source_path="/data/other.md"),
        _job(7, QUEUED),
        _job(6, QUEUED),
        _job(5, PARSING),
    )

    groups = build_library_ingest_state(jobs, form=LibraryIngestFormState()).queue_groups

    batch_groups = [group for group in groups if group.batch_id == BATCH]
    assert [group.job_ids for group in batch_groups] == [
        ("ingest-job-9",),
        ("ingest-job-7", "ingest-job-6", "ingest-job-5"),
    ]
    assert [group.cancel_remaining for group in batch_groups] == [3, 0]


# --- TASK-34000.33 L-30b: the press against the real ingest dispatcher ------
#
# Drives the real ``LibraryIngestQueueMixin`` coordinator and writer through
# ``test_library_ingest_runner.py``'s ``_IngestRunnerHarness``, with a real
# registry, a real ``LibraryIngestJobsDB`` store, a real ``MediaDatabase`` and
# the real ``run_parse_job`` / ``persist_parsed_media``. Only the parse pool and
# the local-STT executor are faked, at the seams that file already fakes, so a
# file's start can be held still at the moment of the press. The press is the
# controller's own ``_cancel_library_ingest_batch_remaining``.
#
# What is pinned: a file already parsing or writing when the user presses
# finishes and is counted once; a waiting file is cancelled and never handed to
# the pool; a transcription whose executor hand-off is in flight (the row still
# reads queued) is left to start rather than orphaned; nothing stays queued.

_HOLD_SECONDS = 10.0


def _press_cancel_remaining(app, batch_id: str) -> None:
    """Run the controller's real handler body against the real app mixin."""
    host = types.SimpleNamespace(app_instance=app)
    host._library_ingest_registry = types.MethodType(
        LibraryIngestController._library_ingest_registry, host
    )
    LibraryIngestController._cancel_library_ingest_batch_remaining(host, batch_id)


async def _until(pilot, predicate, message: str, seconds: float = _HOLD_SECONDS) -> None:
    for _ in range(int(seconds / 0.02)):
        if predicate():
            return
        await pilot.pause(0.02)
    assert predicate(), message


def _states(registry, ids) -> list[IngestJobState]:
    return [registry.get_job(job_id).state for job_id in ids]


@pytest.fixture
def stores(tmp_path):
    media_db = MediaDatabase(tmp_path / "media.db", client_id="cancel-remaining-race")
    jobs_db = LibraryIngestJobsDB(tmp_path / "ingest_jobs.sqlite")
    yield media_db, jobs_db
    jobs_db.close()
    media_db.close_idle_connections()


@pytest.mark.asyncio
async def test_parsing_and_writing_files_finish_and_no_cancelled_file_is_parsed(
    tmp_path: Path, stores, monkeypatch
) -> None:
    """At the press: one file WRITING (its DB write held), two PARSING, three
    queued. The three are cancelled; the other three finish with real media
    rows; the pool is never handed a cancelled file."""
    media_db, jobs_db = stores
    folder = tmp_path / "bulk6"
    folder.mkdir()
    for n in range(6):
        (folder / f"note-{n}.txt").write_text(f"Note {n} body text.\n", encoding="utf-8")

    write_entered = threading.Event()
    release_write = threading.Event()
    real_persist = ingest_queue_module.persist_parsed_media

    def held_persist(*args, **kwargs):
        if not write_entered.is_set():
            write_entered.set()
            release_write.wait(_HOLD_SECONDS)
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(ingest_queue_module, "persist_parsed_media", held_persist)
    pool = _FakeIngestParsePool(auto_run=False)
    app = _IngestRunnerHarness(media_db, pool_factory=lambda: pool, worker_count=2)
    app.library_ingest_jobs.attach_store(jobs_db)
    try:
        async with app.run_test() as pilot:
            registry = app.library_ingest_jobs
            batch_id = app.submit_library_ingest_job(source_path=str(folder)).batch_id
            ids = [job.job_id for job in reversed(registry.jobs())]
            assert batch_id and len(ids) == 6
            assert len(pool.calls) == 2

            # The first parse completes; the writer claims it and holds in
            # its DB write, and the claim's top-up starts a third parse.
            pool._spawn(pool._run_one, pool.calls[0])
            await _until(pilot, write_entered.is_set, "the writer never started")
            await _until(
                pilot, lambda: len(pool.calls) == 3, "the claim did not top up the pool"
            )
            before = _states(registry, ids)
            assert before.count(IngestJobState.WRITING) == 1
            assert before.count(IngestJobState.PARSING) == 2
            assert before.count(IngestJobState.QUEUED) == 3

            _press_cancel_remaining(app, batch_id)

            after = _states(registry, ids)
            assert after.count(IngestJobState.CANCELLED) == 3
            assert [s for s, b in zip(after, before) if b is not IngestJobState.QUEUED] == [
                s for s in before if s is not IngestJobState.QUEUED
            ], "a file already started was touched"

            release_write.set()
            for record in pool.calls[1:]:
                pool._spawn(pool._run_one, record)
            await _until(
                pilot,
                lambda: registry.counts()["done"] == 3,
                f"the started files did not all finish: {registry.counts()}",
            )
            await _wait_for_runner_idle(app, pilot)

            counts = registry.counts()
            assert (counts["done"], counts["cancelled"]) == (3, 3)
            assert counts["queued"] + counts["parsing"] + counts["writing"] == 0
            assert counts["failed"] == 0
            assert len(pool.calls) == 3, "a cancelled file was handed to the parse pool"
            for job_id in ids:
                job = registry.get_job(job_id)
                if job.state is IngestJobState.DONE:
                    assert media_db.get_media_by_id(job.media_id) is not None
    finally:
        release_write.set()

    rows = {row["job_id"]: row for row in jobs_db.all_jobs()}
    assert sorted(row["state"] for row in rows.values()) == ["cancelled"] * 3 + ["done"] * 3
    assert {
        row["error"] for row in rows.values() if row["state"] == "cancelled"
    } == {INGEST_BATCH_CANCELLED_REASON}


@pytest.mark.asyncio
async def test_a_transcription_whose_hand_off_is_in_flight_is_left_to_start(
    tmp_path: Path, stores
) -> None:
    """The first audio file's executor hand-off is held (its row still reads
    queued, but the app's dispatch thread owns it). The press cancels the two
    waiting files and leaves that one, which then starts and delivers its
    result -- cancelling it would have orphaned a running transcription whose
    result the app then drops."""
    media_db, jobs_db = stores
    folder = tmp_path / "audio3"
    folder.mkdir()
    for n in range(3):
        (folder / f"talk-{n}.wav").write_bytes(b"fixture")

    hand_off_started = threading.Event()
    release_hand_off = threading.Event()

    def held_dispatch(job, options):
        hand_off_started.set()
        release_hand_off.wait(_HOLD_SECONDS)
        return _fake_local_stt_dispatch(job, options)

    executor = _FakeLocalSTTExecutor()
    app = _IngestRunnerHarness(
        media_db,
        local_stt_executor=executor,
        local_stt_dispatch_factory=held_dispatch,
    )
    app.library_ingest_jobs.attach_store(jobs_db)
    app._start_library_ingest_queue_if_idle = lambda: None
    try:
        async with app.run_test() as pilot:
            registry = app.library_ingest_jobs
            batch_id = app.submit_library_ingest_job(
                source_path=str(folder),
                ingest_options={
                    "audio_video": {"transcription_provider": "parakeet-onnx"}
                },
            ).batch_id
            ids = [job.job_id for job in reversed(registry.jobs())]
            await _until(pilot, hand_off_started.is_set, "no transcription hand-off")
            first = ids[0]
            assert first in app._ingest_local_stt_jobs
            assert _states(registry, ids) == [IngestJobState.QUEUED] * 3

            _press_cancel_remaining(app, batch_id)

            assert _states(registry, ids) == [IngestJobState.QUEUED] + [
                IngestJobState.CANCELLED
            ] * 2

            release_hand_off.set()
            await _wait_for_dispatches(executor)
            await _until(
                pilot,
                lambda: registry.get_job(first).state is IngestJobState.PARSING,
                "the held file did not start",
            )
            attempt_id = executor.calls[0]["attempt_id"]
            executor.trigger_result(0, ExecutorResult(1, attempt_id, {"content": "talk"}))
            await _until(
                pilot,
                lambda: first in app._ingest_parsed_payloads,
                "the started transcription's result was dropped",
            )

            assert len(executor.calls) == 1, "a cancelled file was transcribed"
            counts = registry.counts()
            assert (counts["parsing"], counts["cancelled"], counts["queued"]) == (1, 2, 0)
    finally:
        release_hand_off.set()
