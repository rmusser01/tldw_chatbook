"""Cross-platform operation leases for immutable model artifacts."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO

import portalocker

from tldw_chatbook.Utils.path_validation import validate_path_simple

from .maintenance import lease_lifetime


_IDENTITY_SEPARATOR = "\x1f"


def _validate_timing(
    timeout_seconds: float,
    check_interval_seconds: float,
) -> None:
    if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise ValueError("timeout_seconds must be finite and nonnegative")
    if not math.isfinite(check_interval_seconds) or check_interval_seconds <= 0:
        raise ValueError("check_interval_seconds must be finite and positive")


def _release_for_context(
    release: Callable[[], None],
    body_error: BaseException | None,
) -> None:
    try:
        release()
    except BaseException as cleanup_error:
        if body_error is None:
            raise
        body_error.add_note(f"lease context cleanup failed: {cleanup_error!r}")
        for note in getattr(cleanup_error, "__notes__", ()):
            body_error.add_note(note)


def _close_handle(
    handle: BinaryIO,
    *,
    primary_error: BaseException | None,
    failure_message: str,
) -> bool:
    try:
        handle.close()
    except Exception as close_error:
        if primary_error is None:
            raise ArtifactLeaseError(failure_message) from close_error
        primary_error.add_note(f"{failure_message}: {close_error!r}")
        return False
    return True


class ArtifactLeaseError(RuntimeError):
    """Base error for model-artifact lease operations."""


class ArtifactLeaseTimeoutError(ArtifactLeaseError):
    """Raised when an incompatible lease remains held past the deadline.

    ``key`` names the lease that was not free, when known.
    """

    def __init__(self, *args: object, key: ArtifactLeaseKey | None = None) -> None:
        super().__init__(*args)
        self.key = key


class ArtifactLeaseCancelledError(ArtifactLeaseError):
    """Raised when the caller cancels while waiting for a lease."""


class LeaseMode(str, Enum):
    """Supported interprocess lease modes."""

    SHARED = "shared"
    EXCLUSIVE = "exclusive"


def _validate_mode(mode: LeaseMode) -> None:
    if not isinstance(mode, LeaseMode):
        raise TypeError("mode must be a LeaseMode")


@dataclass(frozen=True, order=True)
class ArtifactLeaseKey:
    """Opaque identity of one immutable artifact version.

    Args:
        artifact_id: Stable artifact identifier.
        revision: Immutable artifact revision.
        variant: Artifact precision or platform variant.

    Raises:
        ValueError: If a field is empty or contains the reserved separator.
    """

    artifact_id: str
    revision: str
    variant: str

    def __post_init__(self) -> None:
        """Validate the three identity components.

        Raises:
            ValueError: If a field is empty or contains the reserved separator.
        """

        for field_name, value in (
            ("artifact_id", self.artifact_id),
            ("revision", self.revision),
            ("variant", self.variant),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
            if _IDENTITY_SEPARATOR in value:
                raise ValueError(f"{field_name} contains the reserved separator")

    @property
    def canonical_identity(self) -> str:
        """Return the unambiguous identity used only as hash input.

        Returns:
            The separator-delimited immutable artifact identity.
        """

        return _IDENTITY_SEPARATOR.join((self.artifact_id, self.revision, self.variant))


class ArtifactOperationLease:
    """Own one shared or exclusive OS-backed artifact lock."""

    def __init__(
        self,
        lock_root: Path,
        key: ArtifactLeaseKey,
        mode: LeaseMode,
        *,
        timeout_seconds: float = 5.0,
        check_interval_seconds: float = 0.05,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Initialize an operation lease.

        Args:
            lock_root: Persistent root for lock files. External input is validated
                with the repository path validator before use.
            key: Immutable artifact identity to lock.
            mode: Shared or exclusive lease mode.
            timeout_seconds: Maximum acquisition wait in seconds.
            check_interval_seconds: Maximum delay between acquisition attempts.
            cancelled: Optional callback that requests cancellation when true.

        Raises:
            TypeError: If ``mode`` is not a :class:`LeaseMode`.
            ValueError: If the path or timing values are invalid.
        """

        _validate_mode(mode)
        _validate_timing(timeout_seconds, check_interval_seconds)
        self._lock_root = validate_path_simple(
            lock_root, require_exists=False
        ).resolve()
        self.key = key
        self.mode = mode
        self.timeout_seconds = timeout_seconds
        self.check_interval_seconds = check_interval_seconds
        self._cancelled = cancelled
        self._handle: BinaryIO | None = None
        self._maintenance_lifetime = None
        self._maintenance_handle_open = False

    @property
    def lock_path(self) -> Path:
        """Return the contained lock-file path for this opaque identity.

        Returns:
            A SHA-256-named file beneath the validated lock root.
        """

        digest = hashlib.sha256(self.key.canonical_identity.encode("utf-8")).hexdigest()
        return self._lock_root / f"{digest}.lock"

    @property
    def acquired(self) -> bool:
        """Return whether this object currently owns its OS-backed lock.

        Returns:
            True when the lease owns an open, locked file handle.
        """

        return self._handle is not None

    def acquire(self) -> ArtifactOperationLease:
        """Acquire the lease.

        Returns:
            This acquired lease.

        Raises:
            ArtifactLeaseCancelledError: If the cancellation callback returns true.
            ArtifactLeaseTimeoutError: If contention lasts past the deadline.
            ArtifactLeaseError: If setup or the locking backend fails.
        """

        return self._acquire_until(
            time.monotonic() + self.timeout_seconds,
            allow_initial_attempt=True,
        )

    def _acquire_until(
        self,
        deadline: float,
        *,
        allow_initial_attempt: bool,
    ) -> ArtifactOperationLease:
        if self._handle is not None or self._maintenance_lifetime is not None:
            raise ArtifactLeaseError("lease is already acquired or close is unresolved")
        self._maintenance_lifetime = lease_lifetime(self._lock_root)
        try:
            return self._acquire_native_until(
                deadline, allow_initial_attempt=allow_initial_attempt
            )
        except BaseException:
            if not self._maintenance_handle_open:
                self._maintenance_lifetime.release()
                self._maintenance_lifetime = None
            raise

    def _acquire_native_until(
        self, deadline: float, *, allow_initial_attempt: bool
    ) -> ArtifactOperationLease:
        if self._handle is not None:
            raise ArtifactLeaseError("lease is already acquired")

        try:
            self._lock_root.mkdir(parents=True, exist_ok=True)
            handle = self.lock_path.open("a+b")
            self._maintenance_handle_open = True
        except OSError as error:
            raise ArtifactLeaseError(
                f"failed preparing {self.mode.value} lease for {self.key.artifact_id}"
            ) from error
        flags = portalocker.LockFlags.NON_BLOCKING
        flags |= (
            portalocker.LockFlags.SHARED
            if self.mode is LeaseMode.SHARED
            else portalocker.LockFlags.EXCLUSIVE
        )
        attempted = False
        last_contention: BaseException | None = None

        try:
            while True:
                if self._cancelled is not None and self._cancelled():
                    raise ArtifactLeaseCancelledError(
                        f"lease acquisition cancelled for {self.key.artifact_id}"
                    )
                if (attempted or not allow_initial_attempt) and (
                    time.monotonic() >= deadline
                ):
                    timeout_error = ArtifactLeaseTimeoutError(
                        f"timed out acquiring {self.mode.value} lease "
                        f"for {self.key.artifact_id}",
                        key=self.key,
                    )
                    if last_contention is None:
                        raise timeout_error
                    raise timeout_error from last_contention
                try:
                    portalocker.lock(handle, flags)
                except portalocker.exceptions.AlreadyLocked as exc:
                    attempted = True
                    last_contention = exc
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ArtifactLeaseTimeoutError(
                            f"timed out acquiring {self.mode.value} lease "
                            f"for {self.key.artifact_id}",
                            key=self.key,
                        ) from exc
                    time.sleep(min(self.check_interval_seconds, remaining))
                    continue
                except portalocker.exceptions.LockException as exc:
                    raise ArtifactLeaseError(
                        f"failed acquiring {self.mode.value} lease "
                        f"for {self.key.artifact_id}"
                    ) from exc
                except Exception as exc:
                    raise ArtifactLeaseError(
                        f"failed acquiring {self.mode.value} lease "
                        f"for {self.key.artifact_id}"
                    ) from exc
                self._handle = handle
                return self
        except BaseException as acquisition_error:
            self._maintenance_handle_open = not _close_handle(
                handle,
                primary_error=acquisition_error,
                failure_message=(
                    f"failed closing {self.mode.value} lease for {self.key.artifact_id}"
                ),
            )
            raise

    def release(self) -> None:
        """Release the OS lock and close its owning handle idempotently.

        Raises:
            ArtifactLeaseError: If unlocking or closing the handle fails.
        """

        handle = self._handle
        if handle is None:
            return
        try:
            portalocker.unlock(handle)
        except Exception as error:
            release_error = ArtifactLeaseError(
                f"failed releasing {self.mode.value} lease for {self.key.artifact_id}"
            )
            raise release_error from error
        except BaseException:
            raise
        # Unlock succeeded, so the OS lock authority is gone. Clear the numeric
        # handle before close: a failed close is terminal and retrying the fd may
        # close an unrelated file if the OS already released and reused it.
        self._handle = None
        _close_handle(
            handle,
            primary_error=None,
            failure_message=(
                f"failed closing {self.mode.value} lease for {self.key.artifact_id}"
            ),
        )
        self._maintenance_handle_open = False
        self._maintenance_lifetime.release()
        self._maintenance_lifetime = None

    def __enter__(self) -> ArtifactOperationLease:
        """Acquire and return this lease for a context manager.

        Returns:
            This acquired lease.

        Raises:
            ArtifactLeaseError: If the lease cannot be acquired.
        """

        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> None:
        """Release the lease when leaving a context.

        Args:
            exc_type: Type of an exception raised by the context body, if any.
            exc: Exception raised by the context body, if any.
            traceback: Traceback associated with ``exc``, if any.

        Raises:
            ArtifactLeaseError: If cleanup fails without an active body exception.
        """

        _release_for_context(self.release, exc)


class ArtifactOperationLeaseSet:
    """Acquire one mode over a canonical immutable artifact closure."""

    def __init__(
        self,
        lock_root: Path,
        keys: list[ArtifactLeaseKey] | tuple[ArtifactLeaseKey, ...],
        mode: LeaseMode,
        *,
        timeout_seconds: float = 5.0,
        check_interval_seconds: float = 0.05,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """Initialize an ordered lease set.

        Args:
            lock_root: Persistent root for lock files. External input is validated
                with the repository path validator before use.
            keys: Immutable artifact identities forming the operation closure.
            mode: Shared or exclusive lease mode for every key.
            timeout_seconds: Total acquisition budget in seconds.
            check_interval_seconds: Maximum delay between acquisition attempts.
            cancelled: Optional callback that requests cancellation when true.

        Raises:
            TypeError: If ``mode`` is not a :class:`LeaseMode`.
            ValueError: If the path, key collection, or timing values are invalid.
        """

        _validate_mode(mode)
        ordered_keys = tuple(sorted(set(keys)))
        if not ordered_keys:
            raise ValueError("lease set requires at least one artifact key")
        _validate_timing(timeout_seconds, check_interval_seconds)
        self._lock_root = validate_path_simple(
            lock_root, require_exists=False
        ).resolve()
        self.keys = ordered_keys
        self.mode = mode
        self.timeout_seconds = timeout_seconds
        self.check_interval_seconds = check_interval_seconds
        self._cancelled = cancelled
        self._leases: list[ArtifactOperationLease] = []

    @property
    def acquired(self) -> bool:
        """Return whether the complete key set is currently held.

        Returns:
            True when every artifact key has an acquired lease.
        """

        return len(self._leases) == len(self.keys)

    def acquire(self) -> ArtifactOperationLeaseSet:
        """Acquire every key in order under one total timeout budget.

        Returns:
            This acquired lease set.

        Raises:
            ArtifactLeaseCancelledError: If the cancellation callback returns true.
            ArtifactLeaseTimeoutError: If contention lasts past the shared deadline.
            ArtifactLeaseError: If setup, locking, or rollback cleanup fails.
        """

        if self._leases:
            raise ArtifactLeaseError("lease set is already acquired")
        deadline = time.monotonic() + self.timeout_seconds
        try:
            for index, key in enumerate(self.keys):
                if index > 0 and time.monotonic() >= deadline:
                    raise ArtifactLeaseTimeoutError(
                        f"timed out acquiring {self.mode.value} lease "
                        f"for {key.artifact_id}",
                        key=key,
                    )
                lease = ArtifactOperationLease(
                    self._lock_root,
                    key,
                    self.mode,
                    timeout_seconds=self.timeout_seconds,
                    check_interval_seconds=self.check_interval_seconds,
                    cancelled=self._cancelled,
                )
                lease._acquire_until(
                    deadline,
                    allow_initial_attempt=index == 0,
                )
                self._leases.append(lease)
        except BaseException as acquisition_error:
            try:
                self.release()
            except BaseException as cleanup_error:
                acquisition_error.add_note(
                    f"lease rollback cleanup failed: {cleanup_error!r}"
                )
                for note in getattr(cleanup_error, "__notes__", ()):
                    acquisition_error.add_note(note)
            raise
        return self

    def release(self) -> None:
        """Release all acquired keys in reverse order.

        Raises:
            ArtifactLeaseError: If one or more leases cannot be released cleanly.
        """

        first_error: BaseException | None = None
        for lease in reversed(tuple(self._leases)):
            try:
                lease.release()
            except BaseException as error:
                if not lease.acquired:
                    self._leases.remove(lease)
                if first_error is None or (
                    isinstance(first_error, Exception)
                    and not isinstance(error, Exception)
                ):
                    first_error = error
                else:
                    first_error.add_note(f"additional lease release failure: {error!r}")
            else:
                self._leases.remove(lease)
        if first_error is not None:
            raise first_error

    def __enter__(self) -> ArtifactOperationLeaseSet:
        """Acquire and return this lease set for a context manager.

        Returns:
            This acquired lease set.

        Raises:
            ArtifactLeaseError: If the complete set cannot be acquired.
        """

        return self.acquire()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> None:
        """Release the lease set when leaving a context.

        Args:
            exc_type: Type of an exception raised by the context body, if any.
            exc: Exception raised by the context body, if any.
            traceback: Traceback associated with ``exc``, if any.

        Raises:
            ArtifactLeaseError: If cleanup fails without an active body exception.
        """

        _release_for_context(self.release, exc)
