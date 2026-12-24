"""Process-owned admission and bounded private SQLite helper lifetimes.

Only private pipes cross this boundary; original database file descriptors never
enter the parent. Reservations own children until reaping is actually confirmed.
"""

from __future__ import annotations

import copy
import math
import os
import selectors
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from tldw_chatbook.DB.private_sqlite_protocol import (
    MAX_SEQUENCE,
    PrepareRequest,
    PrepareResult,
    ProtocolError,
    SEQUENCE_FIELD,
    VERSION,
    SHARED_OPERATION,
    encode_frame,
    is_tts_authority_refusal,
    read_frame_from,
)

#: TASK-33620.15.55: macOS has no vfork launch, so a ``close_fds=True`` helper is
#: forked with the GIL held for the whole fork of this process. ``close_fds=False``
#: selects ``posix_spawn`` there instead. Every other platform keeps
#: ``close_fds=True`` and lets ``subprocess`` pick its launch (on Linux a vfork-based
#: ``fork_exec``, which releases the GIL); Windows launches no helper.
_SPAWN_WITHOUT_FORK = sys.platform == "darwin"

_LEASE_KINDS = {
    "prepare": "transient",
    "pin_source": "transient",
    "tts_exact_current": "retained",
}


class HelperUnavailableError(RuntimeError):
    """A helper or its ownership envelope is unavailable."""

    def __init__(self) -> None:
        super().__init__("private_sqlite_helper_unavailable")


class HelperTimeoutError(RuntimeError):
    """The operation budget expired; cleanup has a separate bound."""

    def __init__(self) -> None:
        super().__init__("private_sqlite_helper_timeout")


class _EntryNotOpened(HelperUnavailableError):
    """The interpreter ended before it ran any of the helper's code."""


class TTSAdmissionLatchedError(HelperUnavailableError):
    """New retained TTS ownership requires a fresh process after proof loss."""


class HelperPreDispatchTimeoutError(HelperTimeoutError):
    """A control request expired before entering the exchange state machine."""


class HelperProtocolError(RuntimeError):
    """The private channel failed its closed protocol."""

    def __init__(self) -> None:
        super().__init__("private_sqlite_helper_protocol_error")


class HelperCleanupError(RuntimeError):
    """Captured resources remain owned after bounded cleanup."""

    def __init__(self) -> None:
        super().__init__("private_sqlite_helper_cleanup_failed")


@dataclass(frozen=True)
class OperationDeadline:
    """Absolute monotonic operation budget, shared by admission and transport."""

    expires_at: float | None

    def __post_init__(self) -> None:
        if self.expires_at is not None and (
            type(self.expires_at) not in (int, float)
            or not math.isfinite(self.expires_at)
        ):
            raise HelperUnavailableError()

    def remaining(self, cap: float) -> float:
        """Refuse before further work once the absolute budget is exhausted."""
        remaining = (
            cap
            if self.expires_at is None
            else min(cap, self.expires_at - time.monotonic())
        )
        if remaining <= 0:
            raise HelperTimeoutError()
        return remaining

    def bounded(self, cap: float) -> OperationDeadline:
        """Anchor a phase cap once, never once per partial pipe event."""
        return OperationDeadline(time.monotonic() + self.remaining(cap))


class HelperAdmission:
    """One process's fixed four-transient/four-retained atomic accounting."""

    def __init__(self) -> None:
        self._pid = os.getpid()
        self._condition = threading.Condition()
        self._used = {"transient": 0, "retained": 0}
        # Strong ownership survives a failed start/cleanup and caller unwinding.
        self._owners: set[HelperReservation] = set()
        self._local = threading.local()
        self._tts_proof_lost = False

    def latch_tts_proof_loss(self) -> None:
        """Refuse new retained admissions, including current capacity waiters."""
        self._check_process()
        with self._condition:
            self._tts_proof_lost = True
            self._condition.notify_all()

    @property
    def tts_proof_lost(self) -> bool:
        """Read the process latch before allocating another repository worker."""
        self._check_process()
        with self._condition:
            return self._tts_proof_lost

    def _check_process(self) -> None:
        # Check before touching an inherited lock, which may be held at fork.
        if os.getpid() != self._pid:
            raise HelperUnavailableError()

    def reserve(
        self, *, transient: int, retained: int, deadline: OperationDeadline
    ) -> HelperReservation:
        """Reserve the complete pair or wait without holding either half."""
        self._check_process()
        if getattr(self._local, "operation", None) is not None:
            raise HelperUnavailableError()
        if (
            type(transient) is not int
            or type(retained) is not int
            or not 0 <= transient <= 4
            or not 0 <= retained <= 4
            or transient + retained == 0
        ):
            raise HelperUnavailableError()
        budget = deadline.bounded(5.0)
        with self._condition:
            while True:
                if retained and self._tts_proof_lost:
                    raise TTSAdmissionLatchedError()
                wait_seconds = budget.remaining(5.0)
                if (
                    self._used["transient"] + transient <= 4
                    and self._used["retained"] + retained <= 4
                ):
                    owner = HelperReservation(self, transient, retained, deadline)
                    self._owners.add(owner)
                    self._used["transient"] += transient
                    self._used["retained"] += retained
                    return owner
                self._condition.wait(wait_seconds)


class HelperReservation:
    """Explicit whole-operation owner; nested callers borrow this same object."""

    def __init__(
        self,
        admission: HelperAdmission,
        transient: int,
        retained: int,
        deadline: OperationDeadline,
    ) -> None:
        self._admission = admission
        self._capacity = {"transient": transient, "retained": retained}
        self._children: dict[HelperLease, str] = {}
        self._handoffs: set[HelperLease] = set()
        self._closed = False
        self._terminal = False
        self._deadline = deadline
        self._thread = threading.get_ident()

    def _check_owner(self, *, allow_closed: bool = False) -> None:
        self._admission._check_process()
        if threading.get_ident() != self._thread or (self._closed and not allow_closed):
            raise HelperUnavailableError()

    def __enter__(self) -> Self:
        self._check_owner()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._check_owner(allow_closed=True)
        failure = None

        def settle(leases):
            nonlocal failure
            for lease in leases:
                try:
                    lease.close()
                except BaseException as error:  # noqa: BLE001 - settle every owner before propagating control flow
                    if failure is None or (
                        isinstance(failure, Exception)
                        and not isinstance(error, Exception)
                    ):
                        failure = error

        try:
            settle(
                tuple(lease for lease in self._children if lease not in self._handoffs)
            )
            # A handoff becomes effective only after the entire context settles
            # successfully, including cleanup of its transient preparation child.
            if exc is not None or failure is not None:
                settle(tuple(self._handoffs))
        finally:
            with self._admission._condition:
                self._closed = True
                self._release_unused()
        if failure is not None:
            if exc is not None and (
                not isinstance(exc, Exception) or isinstance(failure, Exception)
            ):
                exc.add_note("private_sqlite_helper_cleanup_failed")
            elif not isinstance(failure, Exception):
                if exc is not None:
                    failure.add_note("private_sqlite_operation_failed")
                raise failure from None
            else:
                raise HelperCleanupError() from None

    def handoff_retained(self, lease: HelperLease) -> None:
        """On successful context exit, transfer a retained lease to its caller.

        Unused transient capacity is released; the same reservation still owns
        the live retained charge. Exceptional exit cleans up pending handoffs.
        The caller must retain and close the lease on its owning worker thread.
        """
        self._check_owner()
        if self._children.get(lease) != "retained":
            raise HelperUnavailableError()
        self._handoffs.add(lease)

    @contextmanager
    def operation_scope(self) -> Iterator[HelperReservation]:
        """Guard the whole public operation, including reentrant SQL callbacks.

        Explicit nested borrowing may enter the same scope. Public reentry must
        acquire no new reservation while this scope owns an operation envelope.
        """
        self._check_owner()
        local = self._admission._local
        previous = getattr(local, "operation", None)
        if previous is not None and previous is not self:
            raise HelperUnavailableError()
        local.operation = self
        try:
            yield self
        finally:
            local.operation = previous

    def retain_terminal_owner(self) -> None:
        """Latch this already-reserved retained owner permit until process exit.

        Future live-proof consumers call this before relinquishing partial/live
        ownership. This neither grants capacity nor implements repository policy.
        """
        self._check_owner()
        if self._capacity["retained"] < 1:
            raise HelperUnavailableError()
        self._terminal = True

    def _claim(self, lease: HelperLease, kind: str) -> None:
        self._check_owner()
        with self._admission._condition:
            if (
                sum(value == kind for value in self._children.values())
                >= self._capacity[kind]
            ):
                raise HelperUnavailableError()
            self._children[lease] = kind

    def _reaped(self, lease: HelperLease) -> None:
        with self._admission._condition:
            self._children.pop(lease, None)
            self._handoffs.discard(lease)
            if self._closed:
                self._release_unused()

    def _release_unused(self) -> None:
        for kind in self._capacity:
            needed = sum(value == kind for value in self._children.values())
            if kind == "retained" and self._terminal:
                needed = max(1, needed)
            self._admission._used[kind] -= self._capacity[kind] - needed
            self._capacity[kind] = needed
        if not any(self._capacity.values()):
            self._admission._owners.discard(self)
        self._admission._condition.notify_all()


#: The interpreter's own exit status when it cannot open the script it was
#: given. The entry ends with 0 or 1 only, so this proves no helper code ran
#: and the request was never read: starting again repeats nothing. macOS
#: refuses reads under a protected folder such as ``~/Documents`` for some
#: milliseconds now and then, the read of the entry itself included, which
#: nothing inside the entry can wait out (TASK-46140).
_ENTRY_NOT_OPENED_STATUS = 2
#: Pauses before such a helper is started again, inside the one phase budget.
_LAUNCH_RETRY_PAUSES = (0.05, 0.1, 0.2, 0.4)


class HelperLease:
    """One captured exec child and at most one outstanding bounded request."""

    def __init__(self, reservation: HelperReservation, operation: str) -> None:
        self._reservation = reservation
        self._operation = operation
        self._child: subprocess.Popen | None = None
        self._response: dict[str, object] | None = None
        self._busy = False
        self._failed = False
        self._reaped_child = False

    @classmethod
    def start(
        cls,
        request: PrepareRequest,
        *,
        operation: str,
        reservation: HelperReservation,
        deadline: OperationDeadline,
    ) -> HelperLease:
        """Launch fixed installed code and retain its validated initial reply."""
        reservation._check_owner()
        if (
            type(operation) is not str
            or operation not in _LEASE_KINDS
            or type(request) is not PrepareRequest
        ):
            raise HelperProtocolError()
        try:
            frame = encode_frame(
                {
                    "version": VERSION,
                    "operation": operation,
                    "path": request.path,
                    "writable": request.writable,
                    "create_if_missing": request.create_if_missing,
                    "preserve_source_mode": request.preserve_source_mode,
                    "require_private_mode": request.require_private_mode,
                }
            )
        except ProtocolError:
            raise HelperProtocolError() from None
        phase_cap = 30.0 if operation == "tts_exact_current" else 5.0
        budget = OperationDeadline(
            time.monotonic()
            + min(
                deadline.remaining(phase_cap),
                reservation._deadline.remaining(phase_cap),
            )
        )
        for pause in _LAUNCH_RETRY_PAUSES:
            try:
                return cls._launch(operation, frame, reservation, budget)
            except _EntryNotOpened:
                time.sleep(budget.remaining(pause))
        return cls._launch(operation, frame, reservation, budget)

    @classmethod
    def _launch(
        cls,
        operation: str,
        frame: bytes,
        reservation: HelperReservation,
        budget: OperationDeadline,
    ) -> HelperLease:
        """Start one helper and exchange its first frame, or settle it."""
        lease = cls(reservation, operation)
        reservation._claim(lease, _LEASE_KINDS[operation])
        try:
            budget.remaining(5.0)
            # Trusted launch-only identity, never supplied by a request or an
            # ambient override. Capture before exec, including delayed startup.
            environment = os.environ.copy()
            environment["_TLDW_PRIVATE_SQLITE_PARENT_PID"] = str(os.getpid())
            # TASK-33620.15.55: on macOS, launch through posix_spawn, not fork
            # (see _SPAWN_WITHOUT_FORK): every other Python thread, the UI loop
            # included, stalled for each fork, and a Console send launches 25-55
            # helpers. Descriptor isolation is unchanged: Python creates
            # descriptors non-inheritable (PEP 446), the spawn maps the pipes
            # below onto 0-2, and the entry closes anything else it inherited
            # before it reads its request.
            lease._child = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(
                        Path(__file__)
                        .with_name("private_sqlite_helper_entry.py")
                        .resolve()
                    ),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=not _SPAWN_WITHOUT_FORK,
                bufsize=0,
                env=environment,
            )
            os.set_blocking(lease._child.stdin.fileno(), False)
            os.set_blocking(lease._child.stdout.fileno(), False)
            lease._response = lease._exchange(frame, operation, budget)
            return lease
        except BaseException as error:
            lease._failed = True
            try:
                lease.close()
            except BaseException as cleanup_error:
                if isinstance(error, Exception) and not isinstance(
                    cleanup_error, Exception
                ):
                    cleanup_error.add_note("private_sqlite_operation_failed")
                    raise cleanup_error from None
                error.add_note("private_sqlite_helper_cleanup_failed")
            if (
                isinstance(error, (HelperUnavailableError, HelperProtocolError))
                and lease._reaped_child
                and lease._child is not None
                and lease._child.returncode == _ENTRY_NOT_OPENED_STATUS
            ):
                raise _EntryNotOpened() from None
            if isinstance(error, OSError):
                normalized = HelperUnavailableError()
                for note in getattr(error, "__notes__", ()):
                    normalized.add_note(note)
                raise normalized from None
            raise

    @classmethod
    def prepared(
        cls,
        request: PrepareRequest,
        *,
        reservation: HelperReservation,
        deadline: OperationDeadline,
    ) -> HelperLease | _SharedAnswer:
        """Answer one ordinary preparation and return what the caller closes.

        The shared helper answers where it may (``SharedPrepareHelper``). Where
        it may not, or it ended without answering, this is ``start`` exactly as
        before: a helper of the operation's own, closed by the caller.
        """
        reservation._check_owner()
        shared = SHARED_PREPARE_HELPER
        if shared.usable():
            # One five-second phase for the shared attempt and, should it hand
            # the call back, the helper started instead: never two in a row.
            deadline = OperationDeadline(
                time.monotonic()
                + min(deadline.remaining(5.0), reservation._deadline.remaining(5.0))
            )
            response = shared.prepare(request, deadline=deadline)
            if response is not None:
                return _SharedAnswer(response)
        else:
            shared.retire_unusable()
        return cls.start(
            request, operation="prepare", reservation=reservation, deadline=deadline
        )

    @property
    def initial_response(self) -> dict[str, object]:
        """Defensive closed metadata projection, including private refusals."""
        self._reservation._check_owner(allow_closed=True)
        if self._response is None:
            raise HelperUnavailableError()
        return copy.deepcopy(self._response)

    @property
    def initial_result(self) -> PrepareResult:
        """Typed success identity; refuse rather than inventing absent proof."""
        response = self.initial_response
        if response["status"] != "ok":
            raise HelperUnavailableError()
        return PrepareResult.from_payload(response["result"])

    @property
    def cleanup_state(self) -> str:
        """Distinguish safe reaping, still-owned child, and retained owner permit."""
        self._reservation._check_owner(allow_closed=True)
        if self._reservation._terminal:
            return "terminal_retained"
        return "reaped" if self._reaped_child else "still_owned"

    def request(
        self, operation: str, *, deadline: OperationDeadline
    ) -> dict[str, object]:
        """Recheck this pin on its owning worker, without replacing its target."""
        self._reservation._check_owner(allow_closed=self in self._reservation._handoffs)
        allowed = (
            {"tts_pin_sidecars", "tts_recheck", "tts_export_restore_authority"}
            if self._operation == "tts_exact_current"
            else {"recheck_source"}
            if self._operation == "pin_source"
            else set()
        )
        if type(operation) is not str or operation not in allowed:
            raise HelperProtocolError()
        if self._busy or self._failed or self._reaped_child:
            raise HelperUnavailableError()
        try:
            remaining = deadline.remaining(5.0)
            # Marking a handoff does not settle the initialization budget.
            if not self._reservation._closed or self not in self._reservation._handoffs:
                remaining = min(remaining, self._reservation._deadline.remaining(5.0))
        except HelperTimeoutError:
            raise HelperPreDispatchTimeoutError() from None
        budget = OperationDeadline(time.monotonic() + remaining)
        return self._exchange(
            encode_frame({"version": VERSION, "operation": operation}), operation, budget
        )

    def retain_terminal_owner(self) -> None:
        """Keep this live retained owner charge even after independent reaping.

        A handed-off wrapper uses this before cleanup when it loses live proof;
        partial initialization can instead mark its still-open reservation.
        """
        owner = self._reservation
        owner._check_owner(allow_closed=self in owner._handoffs)
        if owner._children.get(self) != "retained":
            raise HelperUnavailableError()
        owner._terminal = True

    def _exchange(
        self, frame: bytes, operation: str, deadline: OperationDeadline
    ) -> dict[str, object]:
        phase_cap = 30.0 if operation == "tts_exact_current" else 5.0
        self._busy = True
        try:
            with selectors.DefaultSelector() as selector:
                incoming = self._child.stdout.fileno()
                outgoing = self._child.stdin.fileno()
                if self._response is not None:
                    self._reject_extra_reply(incoming)
                selector.register(outgoing, selectors.EVENT_WRITE)
                offset = 0
                while offset < len(frame):
                    if not selector.select(deadline.remaining(phase_cap)):
                        raise HelperTimeoutError()
                    deadline.remaining(phase_cap)
                    try:
                        offset += os.write(outgoing, frame[offset:])
                    except BlockingIOError:
                        continue
                selector.unregister(outgoing)
                selector.register(incoming, selectors.EVENT_READ)

                def read_ready(count: int) -> bytes:
                    while True:
                        if not selector.select(deadline.remaining(phase_cap)):
                            raise HelperTimeoutError()
                        deadline.remaining(phase_cap)
                        try:
                            return os.read(incoming, count)
                        except BlockingIOError:
                            continue

                response = read_frame_from(read_ready)
                if response is None:
                    raise HelperUnavailableError()
                self._reject_extra_reply(incoming)
                if response["operation"] != operation or "status" not in response:
                    raise HelperProtocolError()
                if response["status"] == "protocol_error":
                    raise HelperProtocolError()
                if response["status"] == "helper_unavailable":
                    raise HelperUnavailableError()
                if response["status"] == "timeout":
                    raise HelperTimeoutError()
                recoverable = (
                    self._operation == "tts_exact_current"
                    and self._response is not None
                    and self._response["status"] == "ok"
                    and is_tts_authority_refusal(response)
                )
                if response["status"] != "ok" and not recoverable:
                    self._failed = True
                return response
        except (OSError, ProtocolError):
            self._failed = True
            raise HelperProtocolError() from None
        except BaseException:
            self._failed = True
            raise
        finally:
            self._busy = False

    @staticmethod
    def _reject_extra_reply(incoming: int) -> None:
        try:
            if os.read(incoming, 1):
                raise HelperProtocolError()
        except BlockingIOError:
            pass

    def close(self) -> None:
        """One-second orderly close, then two seconds for captured-child reap.

        An unreaped child stays strongly owned and charged. A later explicit
        close may retry; no unrelated process or descendant is ever signaled.
        """
        self._reservation._check_owner(allow_closed=True)
        if self._reaped_child:
            return
        child = self._child
        if child is None:
            self._reaped_child = True
            self._reservation._reaped(self)
            return
        primary = None
        normal = OperationDeadline(time.monotonic() + 1.0)
        try:
            if child.poll() is None:
                if not self._failed:
                    try:
                        self._exchange(
                            encode_frame({"version": VERSION, "operation": "close"}),
                            "close",
                            normal,
                        )
                    except (
                        HelperUnavailableError,
                        HelperProtocolError,
                        HelperTimeoutError,
                    ):
                        pass
                try:
                    child.wait(timeout=normal.remaining(1.0))
                except (subprocess.TimeoutExpired, HelperTimeoutError):
                    pass
        except BaseException as error:  # noqa: BLE001 - preserve control flow through owned cleanup
            primary = error
        cleanup = OperationDeadline(time.monotonic() + 2.0)
        try:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=cleanup.remaining(1.0))
                except (subprocess.TimeoutExpired, HelperTimeoutError):
                    child.kill()
                    child.wait(timeout=cleanup.remaining(2.0))
        except (OSError, subprocess.TimeoutExpired, HelperTimeoutError):
            pass
        except BaseException as error:  # noqa: BLE001 - re-raise after captured resources settle
            if primary is None:
                primary = error
        reaped = child.poll() is not None
        self._failed = True
        for stream in (child.stdin, child.stdout):
            try:
                stream.close()
            except OSError:
                reaped = False
        if reaped:
            self._reaped_child = True
            self._reservation._reaped(self)
        if primary is not None:
            if not reaped:
                primary.add_note("private_sqlite_helper_cleanup_failed")
            raise primary
        if not reaped:
            raise HelperCleanupError()


# --- The shared preparation helper (ADR-125, 2026-11-29 amendment) -----------
#
# Off Windows every new private SQLite connection started its own helper for
# one ``prepare`` batch: about 27 ms of waiting for the child's interpreter,
# 77 to 80 times in one Console turn (TASK-43480). One helper now answers each
# ordinary ``prepare`` over its private pipes, one request at a time. Every
# request still runs the whole batch against the files as they then are; the
# helper keeps nothing from one request to the next, and no database
# descriptor enters this process. Source pins and TTS proofs, which hold
# descriptors on purpose, keep helpers of their own.

#: The real constructor. A test that replaces ``subprocess.Popen`` observes
#: every spawn: no shared helper is started or used through a replacement.
_REAL_POPEN = subprocess.Popen
_STORAGE_ADMISSION = "tldw_chatbook.Backup_Recovery.storage_admission"
#: Pins whether ordinary preparations use the shared helper: True or False
#: decides it outright (tests of one rule or the other); None asks ``_sharing``.
_SHARE_PREPARE_HELPER: bool | None = None
#: A helper idle this long is replaced before its next request. The helper
#: ends itself at ``private_sqlite_helper.SHARED_IDLE_SECONDS`` (30 s); this
#: stays below it so a request is not written to a helper about to leave.
_SHARED_REUSE_SECONDS = 25.0
#: After a helper ended on its own or could not be started, connects start
#: their own helper, as before, for this long before another is shared.
_SHARED_BACKOFF_SECONDS = 30.0


def _sharing() -> bool:
    """Whether ordinary preparations go to the shared helper in this process.

    On by default on POSIX (Windows prepares in-process and starts no helper).
    Off under pytest, on the signal ``held_connections._holding`` uses: the
    suite's helper tests are about one process per preparation, which stays
    the rule for a paused profile, a source pin, a TTS proof and every
    fallback. Tests of the shared helper pin ``_SHARE_PREPARE_HELPER``.
    """
    pinned = _SHARE_PREPARE_HELPER
    if pinned is not None:
        return pinned
    return os.name == "posix" and "PYTEST_CURRENT_TEST" not in os.environ


class _HelperGone(Exception):
    """The shared helper ended without answering; nothing was decided."""


class _SharedAnswer:
    """The shared helper's reply, in the shape of the lease a caller closes."""

    def __init__(self, response: dict[str, object]) -> None:
        self._response = response

    @property
    def initial_response(self) -> dict[str, object]:
        """A private copy of the validated reply, refusals included."""
        return copy.deepcopy(self._response)

    def close(self) -> None:
        """Nothing to close: the helper belongs to the process, not the call."""


def _round_trip(
    child: subprocess.Popen,
    frame: bytes,
    operation: str,
    deadline: OperationDeadline,
) -> dict[str, object]:
    """Write one request to a shared helper and read its one reply.

    Bytes that were waiting before the request, or that follow the reply, are
    a protocol fault: nothing unasked is ever left to be read as an answer.

    Raises:
        _HelperGone: The helper had ended, or ended before a first reply byte.
        HelperTimeoutError: The budget ran out.
        HelperProtocolError: Anything else that is not exactly one valid reply.
        HelperUnavailableError: The helper reported an internal failure.
    """
    try:
        incoming = child.stdout.fileno()
        outgoing = child.stdin.fileno()
        with selectors.DefaultSelector() as selector:
            # A complete earlier exchange left nothing to read.
            try:
                early = os.read(incoming, 1)
            except BlockingIOError:
                early = None
            if early is not None:
                if early:
                    raise HelperProtocolError()
                raise _HelperGone()
            selector.register(outgoing, selectors.EVENT_WRITE)
            offset = 0
            while offset < len(frame):
                if not selector.select(deadline.remaining(5.0)):
                    raise HelperTimeoutError()
                deadline.remaining(5.0)
                try:
                    offset += os.write(outgoing, frame[offset:])
                except BlockingIOError:
                    continue
                except BrokenPipeError:
                    raise _HelperGone() from None
            selector.unregister(outgoing)
            selector.register(incoming, selectors.EVENT_READ)

            def read_ready(count: int) -> bytes:
                while True:
                    if not selector.select(deadline.remaining(5.0)):
                        raise HelperTimeoutError()
                    deadline.remaining(5.0)
                    try:
                        return os.read(incoming, count)
                    except BlockingIOError:
                        continue

            response = read_frame_from(read_ready)
            if response is None:
                raise _HelperGone()
            # As ``HelperLease._reject_extra_reply``; end-of-file here is a
            # helper that ended after answering, which the next call finds.
            try:
                if os.read(incoming, 1):
                    raise HelperProtocolError()
            except BlockingIOError:
                pass
    except (OSError, ValueError, ProtocolError):
        raise HelperProtocolError() from None
    if response["operation"] != operation or "status" not in response:
        raise HelperProtocolError()
    if response["status"] == "protocol_error":
        raise HelperProtocolError()
    if response["status"] == "helper_unavailable":
        raise HelperUnavailableError()
    if response["status"] == "timeout":
        raise HelperTimeoutError()
    return response


def _child_running(child: subprocess.Popen) -> bool:
    """True while ``child`` has not been reaped (treating OSError as still held)."""
    try:
        return child.poll() is None
    except OSError:
        return True


def _settle(child: subprocess.Popen, *, orderly: bool) -> bool:
    """End and reap one shared helper within about three seconds.

    Only the captured child is signalled. Returns True once it is reaped; a
    child that is not stays owned by the caller, which asks again later.
    """
    primary: BaseException | None = None
    orderly_deadline = time.monotonic() + 1.0
    try:
        if child.poll() is None and orderly:
            try:
                _round_trip(
                    child,
                    encode_frame({"version": VERSION, "operation": "close"}),
                    "close",
                    OperationDeadline(orderly_deadline),
                )
            except (
                _HelperGone,
                HelperUnavailableError,
                HelperProtocolError,
                HelperTimeoutError,
            ):
                pass
    except OSError:
        pass
    except BaseException as exc:
        primary = exc
    finally:
        try:
            if child.poll() is None:
                # End-of-file ends a helper that is waiting for its next frame.
                if child.stdin is not None:
                    try:
                        child.stdin.close()
                    except OSError:
                        pass
                eof_wait = max(0.0, orderly_deadline - time.monotonic()) if orderly else 1.0
                try:
                    if eof_wait > 0.0:
                        child.wait(timeout=eof_wait)
                    elif child.poll() is None:
                        raise subprocess.TimeoutExpired(child.args, 0.0)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        except BaseException as exc:
            if primary is None:
                primary = exc
        for stream in (child.stdin, child.stdout):
            if stream is None:
                continue
            try:
                stream.close()
            except OSError:
                pass
    if primary is not None:
        raise primary
    try:
        return child.poll() is not None
    except OSError:
        return False


class SharedPrepareHelper:
    """One process-owned helper that answers every ordinary ``prepare``.

    What ends it: thirty seconds without a request (the helper's own limit);
    its parent's death or end-of-file; any reply that is not "ok", any error
    or timeout (a helper is reused only after a complete, successful
    exchange); a descriptor found held between requests (the helper's own
    check); a local pause (``storage_admission._pause_listeners``; while the
    pause lasts every preparation starts its own helper, as before);
    interpreter exit; and a ``subprocess.Popen`` a test has replaced.

    What falls back to a helper of the call's own, exactly as before: the
    states above, a helper that ended without answering, one that could not
    be started, and a predecessor that is not reaped yet. A timeout or a
    malformed reply refuses the preparation, as it does for a one-shot
    helper. No state falls back to checks inside this process.

    One lock serialises the requests and owns every wait on the child, so a
    single owner reaps it. A forked child drops its copies of the pipes and
    cannot use the helper, which stays the parent's.
    """

    def __init__(self) -> None:
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._child: subprocess.Popen | None = None
        self._last_used = 0.0
        self._not_before = 0.0
        #: Children whose exit is not confirmed. While one exists no other is
        #: started: at most one shared helper is ever alive.
        self._unreaped: list[subprocess.Popen] = []
        self._exit_hook = False
        self._pause_hook = False
        #: Number of the last request; each reply must repeat its request's.
        self._sequence = 0
        #: Helpers started so far (diagnostics, tests).
        self.started = 0

    @staticmethod
    def _command() -> list[str]:
        return [
            sys.executable,
            "-I",
            "-S",
            str(Path(__file__).with_name("private_sqlite_helper_entry.py").resolve()),
        ]

    @property
    def pid(self) -> int | None:
        """The live shared helper's pid, or None (diagnostics, tests)."""
        child = self._child
        return None if child is None else child.pid

    def usable(self) -> bool:
        """Whether a preparation may go to the shared helper right now."""
        if (
            not _sharing()
            or os.getpid() != self._pid
            or subprocess.Popen is not _REAL_POPEN
        ):
            return False
        storage = sys.modules.get(_STORAGE_ADMISSION)
        return storage is None or storage._pause is None

    def retire_unusable(self) -> None:
        """Close a helper left from before sharing stopped being allowed."""
        if self._child is not None:
            self.retire()
        elif self._unreaped and os.getpid() == self._pid:
            if self._lock.acquire(blocking=False):
                try:
                    self._unreaped = [
                        held for held in self._unreaped if _child_running(held)
                    ]
                finally:
                    self._lock.release()

    def prepare(
        self, request: PrepareRequest, *, deadline: OperationDeadline
    ) -> dict[str, object] | None:
        """Run one preparation batch in the shared helper.

        Args:
            request: The parent-admitted preparation.
            deadline: The budget for the wait for the helper and the exchange.

        Returns:
            The validated reply ("ok" or a private-path refusal), or None when
            the caller must start a helper of its own.

        Raises:
            HelperTimeoutError: The budget ran out.
            HelperProtocolError: The request or the reply broke the protocol.
            HelperUnavailableError: The helper reported an internal failure.
        """
        if type(request) is not PrepareRequest:
            raise HelperProtocolError()
        payload = {
            "version": VERSION,
            "operation": "prepare",
            "path": request.path,
            "writable": request.writable,
            "create_if_missing": request.create_if_missing,
            "preserve_source_mode": request.preserve_source_mode,
            "require_private_mode": request.require_private_mode,
        }
        try:
            # Include the widest sequence value so adding SEQUENCE_FIELD below
            # cannot cross MAX_BODY_BYTES and drop a healthy helper.
            encode_frame({**payload, SEQUENCE_FIELD: MAX_SEQUENCE})
        except ProtocolError:
            raise HelperProtocolError() from None
        budget = deadline.bounded(5.0)
        if not self._lock.acquire(timeout=budget.remaining(5.0)):
            raise HelperTimeoutError()
        try:
            if not self.usable():
                # A local pause began while this call waited: retire any live
                # helper owned by this process and fall back to a one-shot one.
                if os.getpid() == self._pid and self._child is not None:
                    self._drop(self._child)
                return None
            child = self._current(budget)
            if child is None:
                return None
            budget.remaining(5.0)
            self._sequence = sequence = self._sequence % MAX_SEQUENCE + 1
            try:
                frame = encode_frame({**payload, SEQUENCE_FIELD: sequence})
            except ProtocolError:
                raise HelperProtocolError() from None
            try:
                response = _round_trip(
                    child,
                    frame,
                    "prepare",
                    budget,
                )
                # The helper repeats the number of the request it answers.
                if response.pop(SEQUENCE_FIELD, None) != sequence:
                    raise HelperProtocolError()
            except _HelperGone:
                self._drop(child, backoff=True)
                return None
            except BaseException:
                self._drop(child)
                raise
            if response["status"] != "ok" or (
                os.getpid() == self._pid and not self.usable()
            ):
                self._drop(child)  # it ends itself after any refusal or pause
            else:
                self._last_used = time.monotonic()
            return response
        finally:
            self._lock.release()

    def _current(self, budget: OperationDeadline) -> subprocess.Popen | None:
        """The helper to ask, started if need be; None means "start your own"."""
        child = self._child
        now = time.monotonic()
        if child is not None and (
            child.poll() is not None or now - self._last_used >= _SHARED_REUSE_SECONDS
        ):
            self._drop(child)
            child = None
        if child is not None:
            if not self._pause_hook:
                self._install_hooks()
            return child
        # A look only: a child that would not die is signalled again by
        # ``retire``, not on every connect's budget.
        self._unreaped = [held for held in self._unreaped if _child_running(held)]
        if self._unreaped or now < self._not_before:
            return None
        return self._start(budget)

    def _start(self, budget: OperationDeadline) -> subprocess.Popen | None:
        """Launch the fixed helper and mark it shared with its first frame."""
        budget.remaining(5.0)
        self._install_hooks()
        child = None
        try:
            # Trusted launch-only identity and the platform's launch choice,
            # both exactly as in ``HelperLease._launch`` (TASK-33620.15.55).
            environment = os.environ.copy()
            environment["_TLDW_PRIVATE_SQLITE_PARENT_PID"] = str(os.getpid())
            child = subprocess.Popen(
                self._command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=not _SPAWN_WITHOUT_FORK,
                bufsize=0,
                env=environment,
            )
            self.started += 1
            os.set_blocking(child.stdin.fileno(), False)
            os.set_blocking(child.stdout.fileno(), False)
            opened = _round_trip(
                child,
                encode_frame({"version": VERSION, "operation": SHARED_OPERATION}),
                SHARED_OPERATION,
                budget,
            )
            if opened["status"] != "ok":
                raise HelperUnavailableError()
        except (
            _HelperGone,
            OSError,
            HelperUnavailableError,
            HelperProtocolError,
        ):
            # Nothing was asked of it yet: this call starts its own helper.
            if child is not None:
                self._drop(child)
            self._not_before = time.monotonic() + _SHARED_BACKOFF_SECONDS
            return None
        except BaseException:
            if child is not None:
                self._drop(child, backoff=True)
            raise
        self._child = child
        self._last_used = time.monotonic()
        return child

    def _drop(self, child: subprocess.Popen, *, backoff: bool = False) -> None:
        """Stop using ``child`` and reap it; called with the lock held."""
        if self._child is child:
            self._child = None
        if backoff:
            self._not_before = time.monotonic() + _SHARED_BACKOFF_SECONDS
        settled = False
        try:
            settled = _settle(child, orderly=False)
        finally:
            if not settled and child not in self._unreaped:
                try:
                    alive = child.poll() is None
                except OSError:
                    alive = True
                if alive:
                    self._unreaped.append(child)

    def _install_hooks(self) -> None:
        """Register what closes the helper: interpreter exit and a local pause.

        Called with the lock held before every start (and on reuse if the
        pause hook was not yet registered). The pause hook waits for
        ``storage_admission`` to be loaded; until then ``usable`` still sees a
        pause and stops sharing.
        """
        if not self._exit_hook:
            import atexit

            atexit.register(self.retire)
            self._exit_hook = True
        if not self._pause_hook:
            storage = sys.modules.get(_STORAGE_ADMISSION)
            if storage is not None:
                storage._pause_listeners.append(self.retire)
                self._pause_hook = True

    def retire(self) -> bool:
        """Close and reap the helper (local pause, quit, sharing switched off).

        Returns:
            True when no helper of this owner is left alive or unreaped.
        """
        if os.getpid() != self._pid:
            return True
        if not self._lock.acquire(timeout=5.0):
            return False
        try:
            child, self._child = self._child, None
            if child is not None:
                settled = False
                try:
                    settled = _settle(child, orderly=True)
                finally:
                    if not settled and child not in self._unreaped:
                        try:
                            alive = child.poll() is None
                        except OSError:
                            alive = True
                        if alive:
                            self._unreaped.append(child)
            remaining = list(self._unreaped)
            self._unreaped = []
            for index, held in enumerate(remaining):
                settled = False
                try:
                    settled = _settle(held, orderly=False)
                except BaseException:
                    self._unreaped.extend(remaining[index:])
                    raise
                if not settled:
                    self._unreaped.append(held)
            return not self._unreaped
        finally:
            self._lock.release()

    def _forget_in_forked_child(self) -> None:
        """After ``fork``: drop this process's copies of the helper's pipes.

        The helper belongs to the parent: it is neither signalled nor waited
        for here, and the lock (which a thread of the parent may have held at
        the fork) is replaced, never taken. ``usable`` already refuses in this
        process, whose pid is not the owner's.
        """
        held = [self._child, *self._unreaped]
        self._child = None
        self._unreaped = []
        self._lock = threading.Lock()
        for child in held:
            if child is None:
                continue
            for stream in (child.stdin, child.stdout):
                if stream is None:
                    continue
                try:
                    stream.close()
                except OSError:
                    pass


# Inherited production accounting is refused after fork; exec gets a fresh owner.
HELPER_ADMISSION = HelperAdmission()
SHARED_PREPARE_HELPER = SharedPrepareHelper()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=SHARED_PREPARE_HELPER._forget_in_forked_child)
