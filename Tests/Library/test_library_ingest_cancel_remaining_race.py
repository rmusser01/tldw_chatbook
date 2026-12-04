"""TASK-34000.33 (L-30b): "Cancel remaining" against the real ingest dispatcher.

Drives the real ``LibraryIngestQueueMixin`` coordinator and writer through
``test_library_ingest_runner.py``'s ``_IngestRunnerHarness``, with a real
registry, a real ``LibraryIngestJobsDB`` store, a real ``MediaDatabase`` and
the real ``run_parse_job`` / ``persist_parsed_media``. Only the parse pool and
the local-STT executor are faked, at the seams that file already fakes, so a
file's start can be held still at the moment of the press. The press is the
controller's own ``_cancel_library_ingest_batch_remaining``.

What is pinned: a file already parsing or writing when the user presses
finishes and is counted once; a waiting file is cancelled and never handed to
the pool; a transcription whose executor hand-off is in flight (the row still
reads queued) is left to start rather than orphaned; nothing stays queued.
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
)
from tldw_chatbook.STT.executor import ExecutorResult
from tldw_chatbook.UI.Library_Modules.library_ingest_controller import (
    LibraryIngestController,
)

# The harness reads config (ingest backend, pool sizing, Parakeet source
# service) -- same collection-time profile as test_library_ingest_runner.py.
pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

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
