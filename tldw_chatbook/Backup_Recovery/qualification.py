"""Read-only, operation-specific native evidence. No runtime self-qualification."""

from __future__ import annotations

import ctypes
import platform
import sqlite3
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tldw_chatbook.Utils.platform_files import os


def release_capability(
    *,
    helper: bool,
    owner_coverage: bool,
    admission: bool,
    archive: bool,
    native_publish: bool,
    restore: bool,
    product_flow: bool,
) -> bool:
    """Combine demonstrated release gates; this supplies no native evidence."""
    return all(
        (
            helper,
            owner_coverage,
            admission,
            archive,
            native_publish,
            restore,
            product_flow,
        )
    )


# Darwin's statfs64 ABI from the installed sys/mount.h; no pathname shell probe.
class _StatFS(ctypes.Structure):
    _fields_ = [
        ("bsize", ctypes.c_uint32),
        ("iosize", ctypes.c_int32),
        ("counts", ctypes.c_uint64 * 5),
        ("fsid", ctypes.c_int32 * 2),
        ("owner", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("subtype", ctypes.c_uint32),
        ("fstype", ctypes.c_char * 16),
        ("mount", ctypes.c_char * 1024),
        ("source", ctypes.c_char * 1024),
        ("reserved", ctypes.c_uint32 * 8),
    ]


def native_identity(fd: int) -> dict[str, str | int]:
    """Read current native identity from a pinned directory descriptor."""
    if platform.system() == "Linux":
        from .native_platform import linux_identity

        return linux_identity(fd)
    if platform.system() == "Windows":
        from ..Utils.windows_files import native_identity as windows_identity

        return windows_identity(fd)
    if platform.system() != "Darwin":
        raise OSError("native_platform_unqualified")
    libc = ctypes.CDLL(None, use_errno=True)
    fn = libc.fstatfs
    fn.argtypes = [ctypes.c_int, ctypes.POINTER(_StatFS)]
    fn.restype = ctypes.c_int
    info = _StatFS()
    if fn(fd, ctypes.byref(info)) != 0:
        raise OSError("native_identity_unavailable")
    if not hasattr(libc, "renameatx_np"):
        raise OSError("native_rename_unavailable")
    return {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "filesystem": info.fstype.decode("ascii"),
        "flags": info.flags,
    }


# Protocol 2 includes a full native barrier after metadata publication. Evidence
# for the earlier fsync-only protocol must never authorize the amended operations.
_QUALIFICATION_PROTOCOL = 2
_OPERATIONS = frozenset(
    {"publish_new", "publish_file", "publish_directory", "admission"}
)

NativeCell = tuple[str, str, str, str, str, int, int]
ProductFact = Literal["owner_coverage", "archive", "restore", "product_flow"]
_PRODUCT_FACTS: tuple[ProductFact, ...] = (
    "owner_coverage",
    "archive",
    "restore",
    "product_flow",
)
_COMPLETE_CAPTURE_FACTS: dict[NativeCell, frozenset[ProductFact]] = {
    (
        "Darwin",
        "25.5.0",
        "arm64",
        "3.12.11",
        "apfs",
        76583040,
        2,
    ): frozenset(_PRODUCT_FACTS),
}
_NEW_REPLACEMENT_FACTS: dict[NativeCell, frozenset[ProductFact]] = {
    (
        "Darwin",
        "25.5.0",
        "arm64",
        "3.12.11",
        "apfs",
        76583040,
        2,
    ): frozenset(_PRODUCT_FACTS),
    (
        "Darwin",
        "25.5.0",
        "arm64",
        "3.12.11",
        "apfs",
        76583448,
        2,
    ): frozenset(_PRODUCT_FACTS),
}
_RELEASE_AVAILABLE = "release_capability_available"
_RELEASE_UNAVAILABLE = "release_capability_unavailable"
# TASK-42546: every backup and restore validation reads the candidate with
# PRAGMA trusted_schema=OFF, and SQLite before 3.41.0 then refuses every JSON
# scalar function in a schema ("unsafe use of json_valid()"). Measured
# 2026-11-27: SQLite 3.40.1 (Debian 12's, and the same release built from
# source) refused json_valid, json_type, json_extract, json_array_length and
# json in CHECKs, json_extract in an index and json_object and json_set in
# triggers; 3.41.0, 3.41.2, 3.42.0, 3.43.0, 3.43.2, 3.44.0, 3.44.2, 3.45.0,
# 3.45.1 and 3.45.3 accepted all of them.
MINIMUM_SQLITE_VERSION = (3, 41, 0)
SQLITE_VERSION_UNSUPPORTED = "sqlite_version_unsupported"


def sqlite_supported() -> bool:
    """Whether the linked SQLite can run backup and restore validation."""
    return sqlite3.sqlite_version_info >= MINIMUM_SQLITE_VERSION


def require_supported_sqlite() -> None:
    """Refuse a backup or restore before any work when SQLite is too old."""
    if not sqlite_supported():
        raise ValueError(SQLITE_VERSION_UNSUPPORTED)


def _source_product_facts(
    operation: str, identity: Mapping[str, str | int]
) -> frozenset[ProductFact]:
    """Return only facts declared for one exact identity and current protocol."""
    if operation not in {"complete_capture", "new_replacement"}:
        return frozenset()
    if _platform_contract(identity):
        return frozenset(_PRODUCT_FACTS)
    if operation == "complete_capture":
        rows = _COMPLETE_CAPTURE_FACTS
    elif operation == "new_replacement":
        rows = _NEW_REPLACEMENT_FACTS
    else:
        return frozenset()
    try:
        cell = (
            identity["os"],
            identity["release"],
            identity["arch"],
            identity["python"],
            identity["filesystem"],
            identity["flags"],
            _QUALIFICATION_PROTOCOL,
        )
    except (KeyError, TypeError):
        return frozenset()
    if any(type(value) is not str for value in cell[:5]) or type(cell[5]) is not int:
        return frozenset()
    return rows.get(cell, frozenset())


def _source_product_gates(
    operation: str, identities: Sequence[Mapping[str, str | int]]
) -> tuple[bool, bool, bool, bool]:
    """Require every participating native identity to carry every product fact."""
    rows = tuple(identities)
    return tuple(
        bool(rows)
        and all(fact in _source_product_facts(operation, identity) for identity in rows)
        for fact in _PRODUCT_FACTS
    )


class _Identity(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    os: str
    release: str
    arch: str
    python: str
    filesystem: str
    flags: int


class _EvidenceRow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    identity: _Identity
    operations: list[str] = Field(min_length=1)
    protocol: int
    tests: list[str] = Field(min_length=1)
    date: str
    scope: str


class _Evidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    schema_version: int
    evidence: list[_EvidenceRow]


def _platform_contract(identity: Mapping[str, str | int]) -> bool:
    """Support native storage contracts, independent of OS/Python patch numbers.

    Identity acquisition first checks actual native API availability. Operation
    execution still checks permissions, pinned objects, volume and every barrier.
    Network/unknown filesystems and read-only POSIX mounts remain unavailable.
    """
    if _QUALIFICATION_PROTOCOL != 2:
        return False
    try:
        row = _Identity.model_validate(dict(identity))
    except ValidationError:
        return False
    if row.os == "Linux":
        return row.filesystem == "ext4" and not row.flags & 1
    if row.os == "Darwin":
        return row.filesystem == "apfs" and not row.flags & 1
    if row.os == "Windows":
        return row.filesystem == "NTFS" and not row.flags & 0x80000
    return False


_EvidenceStamp = tuple[int, int, int, int, int]
_EVIDENCE_CACHE: tuple[Path, _EvidenceStamp, _Evidence] | None = None
_EVIDENCE_CACHE_LOCK = threading.Lock()
#: ``time.monotonic()`` when the look that last confirmed ``_EVIDENCE_CACHE``
#: began, and the generation that look was read under. A look writes both
#: under ``_EVIDENCE_CACHE_LOCK``; ``forget_window`` resets the time without
#: it. The look stands only while its generation is the current one, which
#: is what decides.
_EVIDENCE_OBSERVED = float("-inf")
_EVIDENCE_LOOK_GENERATION = 0
#: Advanced by ``forget_window``.
_EVIDENCE_GENERATION = 0


def _evidence_stamp(info: os.stat_result) -> _EvidenceStamp:
    # The native Windows facade supplies change time, rather than creation time.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _observation_window() -> float:
    """How long a confirming look at the evidence file stands (0: look now).

    The storage layer's window (owner decisions O1 and O3, ADR-126): one
    second on Windows, where the look opens every folder down to this
    package, none elsewhere, and none inside ``fresh_observation()``. Every
    admission's folder check and every pause probe asked for this file: 88
    to 174 looks in one Console turn, a sixth of all its native opens
    (TASK-40608, counted 2026-11-27). Read through ``sys.modules`` because
    the storage layer imports this module.
    """
    storage = sys.modules.get("tldw_chatbook.Backup_Recovery.storage_admission")
    window = getattr(storage, "_observation_window", None)
    return window() if window is not None else 0.0


def forget_window() -> None:
    """End the confirming look's window (a local pause begins): look again next time.

    Takes no lock. The storage layer calls it under its coordinator lock, and
    ``_load_evidence`` holds ``_EVIDENCE_CACHE_LOCK`` across a whole look; a
    finalizer the collector runs on that thread may need the coordinator
    lock, which would close a cycle. Advancing the generation is enough: a
    look read under an older one stands for nothing, whenever it is stored.
    """
    global _EVIDENCE_OBSERVED, _EVIDENCE_GENERATION
    _EVIDENCE_GENERATION += 1
    _EVIDENCE_OBSERVED = float("-inf")


def _load_evidence() -> _Evidence:
    """Reuse parsing only while the same installed evidence generation remains."""
    global _EVIDENCE_CACHE, _EVIDENCE_OBSERVED, _EVIDENCE_LOOK_GENERATION
    path = Path(__file__).with_name("native_qualification.json")
    with _EVIDENCE_CACHE_LOCK:
        # The generation is read before the window: a pause that began before
        # this line leaves no window, and one that begins after it advances
        # the generation, so this look stands for nothing once it is stored.
        generation = _EVIDENCE_GENERATION
        window = _observation_window()
        cached = _EVIDENCE_CACHE
        began = time.monotonic()
        if (
            window
            and cached is not None
            and cached[0] == path
            and _EVIDENCE_LOOK_GENERATION == generation
            and began - _EVIDENCE_OBSERVED < window
        ):
            return cached[2]
        # Looking now: an earlier confirming look stops standing. If this look
        # fails or finds another file, no caller in the rest of that second
        # is served the old answer.
        _EVIDENCE_OBSERVED = float("-inf")
        stamp = _evidence_stamp(os.stat(path, follow_symlinks=False))
        if cached is not None and cached[:2] == (path, stamp):
            if window:  # a look made with no window stands for no later call
                _EVIDENCE_OBSERVED, _EVIDENCE_LOOK_GENERATION = began, generation
            return cached[2]
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if _evidence_stamp(os.fstat(stream.fileno())) != stamp:
                raise OSError("qualification_evidence_changed")
            raw = stream.read()
            if _evidence_stamp(os.fstat(stream.fileno())) != stamp:
                raise OSError("qualification_evidence_changed")
        evidence = _Evidence.model_validate_json(raw)
        if _evidence_stamp(os.stat(path, follow_symlinks=False)) != stamp:
            raise OSError("qualification_evidence_changed")
        _EVIDENCE_CACHE = (path, stamp, evidence)
        if window:
            _EVIDENCE_OBSERVED, _EVIDENCE_LOOK_GENERATION = began, generation
        return evidence


def _qualified_identity(
    operation: str, identity: dict[str, str | int]
) -> tuple[bool, str]:
    try:
        evidence = _load_evidence()
    except OSError:
        return False, "qualification_unavailable"
    except ValidationError:
        return False, "qualification_evidence_invalid"
    if evidence.schema_version != 1 or any(
        row.protocol != _QUALIFICATION_PROTOCOL
        or not set(row.operations) <= _OPERATIONS
        or len(set(row.operations)) != len(row.operations)
        for row in evidence.evidence
    ):
        return False, "qualification_evidence_invalid"
    for row in evidence.evidence:
        if row.identity.model_dump() == identity and operation in row.operations:
            return True, "qualified_native_evidence"
    if operation in _OPERATIONS and _platform_contract(identity):
        return True, "supported_native_contract"
    return False, "operation_not_qualified"


def qualified_for(operation: str, root: Path, *, _custody=None) -> tuple[bool, str]:
    """Match installed test evidence and current identity without writing probes."""
    from .native_files import pinned_directory

    try:
        with pinned_directory(root, _custody=_custody) as fd:
            return _qualified_identity(operation, native_identity(fd))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False, "qualification_unavailable"


def _release_for_roots(
    operation: str,
    *,
    product_roots: Sequence[Path],
    admission_roots: Sequence[Path],
) -> tuple[bool, str]:
    """Compose installed facts with actual helper, Admission and native checks."""
    from .crypto import helper_capability
    from .native_files import pinned_directory
    from .restore_plan import _ancestor

    if not sqlite_supported():
        return False, SQLITE_VERSION_UNSUPPORTED
    try:
        parents = tuple(dict.fromkeys(_ancestor(Path(path)) for path in product_roots))
        authorities = tuple(
            dict.fromkeys(_ancestor(Path(path)) for path in admission_roots)
        )
        identities = []
        for parent in parents:
            with pinned_directory(parent) as fd:
                identities.append(native_identity(fd))
        owner_coverage, archive, restore, product_flow = _source_product_gates(
            operation, identities
        )
        helper = helper_capability()[0]
        admission = bool(authorities) and all(
            qualified_for("admission", root)[0] for root in authorities
        )
        native_publish = bool(parents) and all(
            qualified_for(primitive, root)[0]
            for root in parents
            for primitive in ("publish_new", "publish_file", "publish_directory")
        )
        available = release_capability(
            helper=helper,
            owner_coverage=owner_coverage,
            admission=admission,
            archive=archive,
            native_publish=native_publish,
            restore=restore,
            product_flow=product_flow,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        available = False
    return (True, _RELEASE_AVAILABLE) if available else (False, _RELEASE_UNAVAILABLE)


def complete_capture_capability(
    *, staging_parent: Path, destination: Path, control_root: Path
) -> tuple[bool, str]:
    """Report Complete capture availability for its actual local write roots."""
    from . import bootstrap
    from .service_storage import work_root

    return _release_for_roots(
        "complete_capture",
        product_roots=(
            Path(staging_parent),
            Path(destination),
            Path(control_root),
            work_root(Path(control_root)),
            bootstrap.default_bootstrap_root().parent,
            bootstrap.default_bootstrap_root(),
            bootstrap.default_bootstrap_root() / "admission",
        ),
        admission_roots=(
            bootstrap.default_bootstrap_root().parent,
            bootstrap.default_bootstrap_root(),
            bootstrap.default_bootstrap_root() / "admission",
        ),
    )


def replacement_capability(plan, *, control_root: Path) -> tuple[bool, str]:
    """Report new replacement availability for one actual reviewed plan."""
    from . import bootstrap
    from .restore_plan import RestorePlan, required_rollback_dependencies
    from .service_storage import work_root

    if (
        type(plan) is not RestorePlan
        or plan.mode != "replace"
        or plan.target is None
        or plan.local_snapshot is not None
        and plan.local_snapshot.control_root != Path(control_root)
    ):
        return False, _RELEASE_UNAVAILABLE
    # Before the dependency check, so an old SQLite is the one reason shown.
    if not sqlite_supported():
        return False, SQLITE_VERSION_UNSUPPORTED
    if required_rollback_dependencies(plan):
        return False, "rollback_dependency_selection_required"
    paths = tuple(
        path
        for _, path in (
            *plan.destinations,
            *plan.restore,
            *plan.retire,
        )
    )
    return _release_for_roots(
        "new_replacement",
        product_roots=(
            Path(control_root),
            work_root(Path(control_root)),
            bootstrap.default_bootstrap_root().parent,
            bootstrap.default_bootstrap_root(),
            bootstrap.default_bootstrap_root() / "admission",
            *paths,
        ),
        admission_roots=(
            bootstrap.default_bootstrap_root().parent,
            bootstrap.default_bootstrap_root(),
            bootstrap.default_bootstrap_root() / "admission",
        ),
    )
