"""TASK-34000.33 (L-30b): "Cancel remaining (N)" stops a local batch's waiting files.

The review's 60-file import ("bulk60 — 60 files · active · 3 parsing · 1
writing · 54 queued · 2 done") offered no way to stop it. Files that have not
started are cancelled; running ones finish and are kept, finished ones keep
their outcome, and other owners' jobs are never touched.
"""

from __future__ import annotations

import pytest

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
