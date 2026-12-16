"""Worker and lifetime primitives for exact one-time Notes import authority."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from tldw_chatbook.Notes.note_import_execution_models import ApprovedNoteImportPlan
from tldw_chatbook.Notes.note_import_receipts import VerifiedImportReceipt


@dataclass(frozen=True, slots=True, repr=False)
class ImportBinding:
    """Local authorities used by the original review."""

    database: Any
    folders: Any
    receipts: Any


@dataclass(slots=True, repr=False)
class ImportAttempt:
    """One owned worker attempt; its admitted session identity is sticky."""

    approved: ApprovedNoteImportPlan
    binding: ImportBinding
    retry: bool
    inspect_only: bool
    session_id: str | None
    stop: threading.Event = field(default_factory=threading.Event)
    invoked: bool = False
    seen_durable: bool = False
    accepting_progress: bool = True

    def record_admission(self, session_id: str) -> None:
        # Called in the worker after commit; the event loop only consumes this
        # value after that worker has returned, including the exception path.
        if self.session_id is not None and self.session_id != session_id:
            raise ValueError("The durable import session changed.")
        self.session_id = session_id
        self.seen_durable = True


class ImportBindingChanged(RuntimeError):
    """The reviewed Notes authorities are no longer selected."""


def validate_binding(
    binding: ImportBinding,
    database: Callable[[], Any],
    folders: Callable[[], Any],
    receipts: Callable[[], Any],
) -> None:
    """Fail closed if the current profile no longer owns the reviewed target."""
    try:
        current = receipts()
        matches = (
            database() is binding.database
            and folders() is binding.folders
            and (
                current is binding.receipts
                or current.db_path == binding.receipts.db_path
            )
        )
    except Exception:
        matches = False
    if not matches:
        raise ImportBindingChanged("Reviewed Database Notes authority changed.")


def execute_attempt(attempt: ImportAttempt, executor_factory, check_binding, progress):
    """Run on a finite worker and release only that attempt's receipt handles."""
    binding = attempt.binding
    check_binding(binding)
    executor = executor_factory(binding.database, binding.folders, binding.receipts)
    attempt.invoked = True
    kwargs = dict(
        cancel_event=attempt.stop,
        progress_callback=progress,
        on_admitted=attempt.record_admission,
    )
    try:
        if attempt.retry:
            return executor.retry_failed(
                attempt.approved, expected_session_id=attempt.session_id, **kwargs
            )
        return executor.execute(attempt.approved, **kwargs)
    finally:
        binding.receipts.close()


def inspect_attempt(
    attempt: ImportAttempt, check_binding
) -> VerifiedImportReceipt | None:
    """Inspect on the original binding; inspection has no write authority."""
    check_binding(attempt.binding)
    return attempt.binding.receipts.inspect_approved_read_only(attempt.approved)


async def join_owned(task: asyncio.Future[Any]) -> None:
    """Join owned work even if the shutdown caller is cancelled repeatedly."""
    cancellation = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            if task.cancelled():
                raise
            cancellation = exc
    task.result()
    if cancellation is not None:
        raise cancellation
