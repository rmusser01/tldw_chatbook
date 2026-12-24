"""Fixed child-only operations for private SQLite validation (standard library)."""

from __future__ import annotations

import os
import select
import stat
import time
from pathlib import Path

from tldw_chatbook.DB import private_sqlite_files as files
from tldw_chatbook.DB.private_sqlite_protocol import (
    PRIVATE_REASONS,
    SEQUENCE_FIELD,
    VERSION,
    SHARED_OPERATION,
    FileIdentity,
    PrepareRequest,
    PrepareResult,
    ProtocolError,
    encode_frame,
    is_tts_authority_refusal,
    read_frame,
)
from tldw_chatbook.Utils import private_paths
from tldw_chatbook.Utils.private_paths import PrivatePathError, PrivatePathStatus

ROUND_TRIP_SECONDS = 5.0
PARENT_POLL_SECONDS = 1.0
#: The shared preparation helper (ADR-125, 2026-11-29 amendment) ends itself
#: after this long without a request. The bound lives in the child: no thread
#: of the parent has to be alive, or right, for it to hold.
SHARED_IDLE_SECONDS = 30.0


def _descriptor_census() -> frozenset[int] | None:
    """The descriptors this process holds open, or None where it cannot tell.

    The shared helper compares this after every preparation with what it held
    before its first one: it must hold nothing but its pipes between requests.
    """
    for root in ("/proc/self/fd", "/dev/fd"):
        try:
            names = os.listdir(root)
        except OSError:
            continue
        held = set()
        for name in names:
            if not name.isdecimal():
                continue
            try:
                os.fstat(int(name))
            except OSError:
                continue  # the listing's own descriptor, closed again by now
            held.add(int(name))
        if {0, 1} <= held:
            return frozenset(held)
    return None


class SourcePin:
    """Child-owned original main inode and parent; never transferred to a caller."""

    def __init__(self, request: PrepareRequest, result: PrepareResult) -> None:
        self.selected = Path(request.path)
        self.result = result
        self.enforce_private_mode = not request.preserve_source_mode
        self.parent_fd = self.file_fd = -1
        try:
            self.parent_fd, leaf = private_paths._open_verified_parent(
                self.selected, missing_leaf_allowed=False
            )
            self.parent_identity = FileIdentity.from_stat(os.fstat(self.parent_fd))
            self.file_fd = files._open_artifact_fd(
                self.parent_fd, leaf, writable=False, create=False
            )
            self.recheck()
        except BaseException as exc:
            self.close()
            if isinstance(exc, OSError) and not isinstance(exc, PrivatePathError):
                raise files._path_error_from_oserror(self.selected, exc) from None
            raise

    def recheck(self) -> PrepareResult:
        """Verify the bound source and parent without accepting another path."""
        other_parent_fd = -1
        try:
            other_parent_fd, leaf = private_paths._open_verified_parent(
                self.selected, missing_leaf_allowed=False
            )
            parent = FileIdentity.from_stat(os.fstat(self.parent_fd))
            named_parent = FileIdentity.from_stat(os.fstat(other_parent_fd))
            opened = os.fstat(self.file_fd)
            named = os.stat(leaf, dir_fd=self.parent_fd, follow_symlinks=False)
            valid = (
                parent.same_inode(self.parent_identity)
                and named_parent.same_inode(self.parent_identity)
                and (parent.mode, parent.uid, parent.gid)
                == (
                    self.parent_identity.mode,
                    self.parent_identity.uid,
                    self.parent_identity.gid,
                )
                and FileIdentity.from_stat(opened).same_inode(self.result.main_identity)
                and FileIdentity.from_stat(named).same_inode(self.result.main_identity)
                and private_paths._classify_private_file_stat(
                    opened, expected_uid=os.geteuid()
                )
                is None
                and private_paths._classify_private_file_stat(
                    named, expected_uid=os.geteuid()
                )
                is None
                and (
                    not self.enforce_private_mode
                    or stat.S_IMODE(opened.st_mode) == 0o600
                )
            )
            if valid:
                return PrepareResult(
                    FileIdentity.from_stat(opened), self.result.artifacts
                )
        except OSError:
            pass
        finally:
            if other_parent_fd >= 0:
                os.close(other_parent_fd)
        raise files._failure(
            self.selected,
            PrivatePathStatus.OPERATION_FAILED,
            "private_sqlite_source_identity_changed",
        )

    def close(self) -> None:
        """Release only this child's captured proof descriptors."""
        try:
            if self.file_fd >= 0:
                os.close(self.file_fd)
                self.file_fd = -1
        finally:
            if self.parent_fd >= 0:
                os.close(self.parent_fd)
                self.parent_fd = -1


class _ParentGone(Exception):
    pass


class _IdleExpired(Exception):
    """The shared helper waited its whole idle limit for a next request."""


class _PrivatePipe:
    """Idle parent polling and a single deadline across each frame and reply."""

    def __init__(self, parent_pid: int) -> None:
        self.parent_pid = parent_pid
        self.deadline: float | None = None
        #: Set by the shared helper only: when its wait for a next frame ends.
        self.idle_until: float | None = None
        os.set_blocking(0, False)
        os.set_blocking(1, False)

    def _wait(self, fd: int, *, writable: bool = False) -> None:
        while True:
            if os.getppid() != self.parent_pid:
                raise _ParentGone()
            remaining = PARENT_POLL_SECONDS
            if self.deadline is not None:
                remaining = min(remaining, self.deadline - time.monotonic())
                if remaining <= 0:
                    raise TimeoutError()
            elif self.idle_until is not None:
                # Between frames only: a frame that has begun has a deadline.
                remaining = min(remaining, self.idle_until - time.monotonic())
                if remaining <= 0:
                    raise _IdleExpired()
            readable, writeable, _ = select.select(
                [] if writable else [fd], [fd] if writable else [], [], remaining
            )
            if readable or writeable:
                return

    def read(self, count: int) -> bytes:
        while True:
            self._wait(0)
            try:
                value = os.read(0, count)
            except BlockingIOError:
                continue
            if value and self.deadline is None:
                self.deadline = time.monotonic() + ROUND_TRIP_SECONDS
            return value

    def write(self, frame: bytes) -> None:
        offset = 0
        while offset < len(frame):
            self._wait(1, writable=True)
            try:
                offset += os.write(1, frame[offset:])
            except BlockingIOError:
                continue


def run(parent_pid: int) -> int:
    """Serve one operation-owned stream; EOF or close always releases its pin.

    A stream that opens with ``serve_prepare`` is the process-owned shared
    helper instead: it answers ``prepare`` until a reply is not "ok", its idle
    limit passes, its parent is gone, or it finds itself holding a descriptor.
    """
    if os.getppid() != parent_pid:
        return 0
    pipe = _PrivatePipe(parent_pid)
    source: SourcePin | None = None
    proof = None
    initialized = False
    # The shared helper: any number of ``prepare`` requests, nothing else, and
    # no descriptor kept from one to the next (ADR-125, 2026-11-29 amendment).
    shared = False
    held_at_start: frozenset[int] | None = None
    try:
        while True:
            pipe.deadline = None
            if shared:
                pipe.idle_until = time.monotonic() + SHARED_IDLE_SECONDS
            try:
                payload = read_frame(pipe)
            except ProtocolError:
                pipe.write(
                    encode_frame(
                        {"version": VERSION, "operation": "close", "status": "protocol_error"}
                    )
                )
                return 0
            if payload is None:
                return 0
            if os.getppid() != parent_pid:
                return 0
            operation = payload["operation"]
            response = {"version": VERSION, "operation": operation}
            if SEQUENCE_FIELD in payload:
                # Repeated in whatever is answered, a refusal included.
                response[SEQUENCE_FIELD] = payload[SEQUENCE_FIELD]
            try:
                if "status" in payload:
                    raise ProtocolError()
                if operation == "close":
                    if proof is not None:
                        proof.close()
                        proof = None
                    if source is not None:
                        source.close()
                        source = None
                    pipe.write(encode_frame({**response, "status": "ok"}))
                    return 0
                if operation == SHARED_OPERATION:
                    if initialized:
                        raise ProtocolError()
                    initialized = True
                    held_at_start = _descriptor_census()
                    if held_at_start is None:
                        # It could not tell what it holds between requests,
                        # so it does not serve them: the parent starts a
                        # helper per preparation, as before.
                        raise RuntimeError("descriptor census unavailable")
                    shared = True
                    response.update(status="ok")
                elif operation == "tts_exact_current":
                    if initialized:
                        raise ProtocolError()
                    initialized = True
                    # The frame itself has already met its fixed five-second
                    # bound. Extend only this decoded initializer's anchored phase.
                    pipe.deadline += 25.0
                    from tldw_chatbook.TTS.profile_errors import ProfileRepositoryError
                    from tldw_chatbook.TTS.profile_sqlite_proof import (
                        TTSProof,
                        TTSProofError,
                        TTSProofTimeout,
                    )

                    def check_proof_deadline() -> None:
                        if os.getppid() != parent_pid:
                            raise _ParentGone()
                        if time.monotonic() >= pipe.deadline:
                            raise TTSProofTimeout()

                    proof = TTSProof(Path(payload["path"]))
                    try:
                        identity = proof.initialize(check_deadline=check_proof_deadline)
                    except TTSProofTimeout:
                        response.update(status="timeout")
                    except TTSProofError as error:
                        response.update(status="tts_error", reason=error.reason)
                    except ProfileRepositoryError as error:
                        response.update(
                            status="tts_error",
                            reason=error.code
                            if error.code in {"schema_corrupt", "corrupt_data"}
                            else "operation_failed",
                        )
                    else:
                        response.update(status="ok", identity=identity)
                elif (
                    operation
                    in {
                        "tts_pin_sidecars",
                        "tts_recheck",
                        "tts_export_restore_authority",
                    }
                    and proof is not None
                ):
                    try:
                        if operation == "tts_pin_sidecars":
                            identity = proof.pin_sidecars()
                        elif operation == "tts_recheck":
                            identity = proof.recheck()
                        else:
                            identity = proof.export_restore_authority().to_payload()
                    except TTSProofError as error:
                        response.update(status="tts_error", reason=error.reason)
                    else:
                        response.update(status="ok", identity=identity)
                elif operation in {"prepare", "pin_source"}:
                    # Only the shared helper takes a later request, and only
                    # ``prepare``: a pin would keep descriptors between them.
                    if initialized and not (shared and operation == "prepare"):
                        raise ProtocolError()
                    if shared and SEQUENCE_FIELD not in payload:
                        raise ProtocolError()  # its replies must be attributable
                    initialized = True
                    request = PrepareRequest(
                        **{
                            key: payload[key]
                            for key in (
                                "path",
                                "writable",
                                "create_if_missing",
                                "preserve_source_mode",
                                "require_private_mode",
                            )
                        }
                    )
                    result = files.prepare_batch(request)
                    if operation == "pin_source":
                        source = SourcePin(request, result)
                    response.update(status="ok", result=result.to_payload())
                elif operation == "recheck_source" and source is not None:
                    result = source.recheck()
                    response.update(status="ok", result=result.to_payload())
                else:
                    raise ProtocolError()
            except PrivatePathError as exc:
                reason = exc.result.reason
                response.update(
                    status="private_path_error",
                    privacy_status=exc.result.status.value,
                    reason=reason if reason in PRIVATE_REASONS else "operation_failed",
                )
            except ProtocolError:
                response.update(status="protocol_error")
            except Exception:  # noqa: BLE001 - child boundary must not emit exception text
                response.update(status="helper_unavailable")
            pipe.write(encode_frame(response))
            recoverable = (
                proof is not None
                and proof.initialized
                and is_tts_authority_refusal(response)
            )
            if response["status"] != "ok" and not recoverable:
                return 0
            if shared and _descriptor_census() != held_at_start:
                # That reply stands: its checks ran in full. But this process
                # is no longer the clean one the next request is owed, so it
                # ends and the parent starts another.
                return 0
    except (_ParentGone, _IdleExpired, BrokenPipeError, TimeoutError):
        return 0
    finally:
        if proof is not None:
            proof.close()
        if source is not None:
            source.close()
