"""Read local recovery evidence before config imports, fallback, or composition.

This module deliberately uses only stdlib and the private native path reader.
There is no cleanup, catalog fallback, config parsing, or native qualification here.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
import stat
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import ParamSpec, TypeVar

from tldw_chatbook.Utils.platform_files import fcntl, os

from ..Utils.private_paths import _native_close, _open_verified_parent
from .limits import _TraceReadLimit
from .profile_paths import default_config_path, effective_config_path, lexical_path


def inode_token(info: os.stat_result) -> str:
    """Return the physical-identity token for a file: its inode, not its device.

    TASK-34200: macOS can renumber a volume's ``st_dev`` across a reboot. A
    token that pinned the device made the app treat its own unchanged files as
    replaced and refuse every start ("Recovery required:
    recovery_scope_uncertain"). A replaced or copied file still gets a new
    inode, so the replacement fence holds; the path tokens still pin where.

    Args:
        info: ``os.stat`` result of the file.

    Returns:
        ``"inode:<st_ino>"``.
    """
    return inode_token_for(info.st_ino)


def inode_token_for(st_ino: int) -> str:
    """Return the physical-identity token for an inode number (TASK-34200).

    Args:
        st_ino: The file's inode number.

    Returns:
        ``"inode:<st_ino>"``.
    """
    return f"inode:{st_ino}"


#: A token recorded before TASK-34200: ``inode:<st_dev>:<st_ino>``, both numeric.
_LEGACY_INODE_TOKEN = re.compile(r"inode:(\d+):(\d+)")


def identity_view(tokens: Iterable[str]) -> set[str]:
    """Return tokens as identity compares them, whatever format recorded them.

    Registries written before TASK-34200 hold ``"inode:<dev>:<ino>"``; this
    reads them as ``"inode:<ino>"`` so an existing registry keeps matching
    after a device renumbering. Every other token is unchanged.

    Args:
        tokens: Recorded or freshly observed identity tokens.

    Returns:
        The device-free set used for every membership/overlap comparison.
    """
    view = set()
    for token in tokens:
        legacy = _LEGACY_INODE_TOKEN.fullmatch(token)
        # Only a well-formed legacy token is normalized; a malformed one stays
        # as recorded, so it can never match a current identity (Qodo #2994).
        view.add(inode_token_for(int(legacy.group(2))) if legacy else token)
    return view

MAX_RECORD = 1048576
MAX_RECORDS = 4096

#: How long a start waits for another process that is creating the control
#: folder. On a busy Mac 15 creations took 0.3 s (median) to 0.8 s.
CREATION_WAIT_SECONDS = 10.0
_CREATION_POLL_SECONDS = 0.01
#: All that folder holds until its first registration is published.
_CREATION_NAMES = frozenset({"ancestry-settled.json", "unbound-owner", "admission"})
#: Roots whose creation failed in this process, or for which its wait ran out.
#: Nobody is left to finish them, so this process does not wait for them again.
_given_up: set[Path] = set()


class RecoveryRequired(RuntimeError):
    """A bounded reason code, never a local locator or original exception.

    A subclass may carry a local path as an attribute (``RegisteredStorageMissing
    .path``); that path is never rendered through ``str()``, which stays the code.
    """


#: PERF-07/08 (ADR-126 amendment, 2026-09-29). Advanced by in-process writers
#: of admission state so reused admission evidence is dropped at once. This is
#: hardening: per-call stamps are what detect every writer, other processes too.
_admission_epoch = 0
_admission_epoch_lock = threading.Lock()


def advance_admission_epoch() -> None:
    """Invalidate every piece of reused admission evidence in this process."""
    global _admission_epoch
    with _admission_epoch_lock:
        _admission_epoch += 1


_P = ParamSpec("_P")
_R = TypeVar("_R")


def advances_admission_epoch(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Advance the admission epoch before and after a writer of admission state.

    Args:
        function: A writer of admission records, the registry, or the profile.

    Returns:
        The writer, wrapped; its arguments, result and exceptions pass through.
    """

    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        advance_admission_epoch()
        try:
            return function(*args, **kwargs)
        finally:
            advance_admission_epoch()

    return wrapper


def default_bootstrap_root() -> Path:
    return default_config_path().parent / "recovery-bootstrap"


@contextmanager
def pinned_directory(root: Path, *, _close: Callable[[int], None] | None = None):
    parent, _ = _open_verified_parent(
        root / ".bootstrap-reader", missing_leaf_allowed=True, _close=_close
    )
    try:
        yield parent
    finally:
        (_close or _native_close)(parent)


def _read(
    parent: int, name: str, *, max_bytes: int = MAX_RECORD, _budget=None, _custody=None
) -> dict:
    from .mobile_preview_budget import read_options

    _budget, _custody = read_options(_budget, _custody)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    if _custody is not None:
        _custody.fds.append(fd)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("unsafe_record")
        if info.st_size > max_bytes:
            raise ValueError("oversized_record")
        if _budget is not None:
            _budget.reserve(128 + 2 * info.st_size)
            max_bytes = info.st_size
        data = bytearray()
        while chunk := os.read(fd, min(64 * 1024, max_bytes - len(data) + 1)):
            data.extend(chunk)
            if len(data) > max_bytes:
                raise ValueError("oversized_record")

        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("duplicate_key")
                result[key] = value
            return result

        if _budget is not None:
            _budget.json(data)

        def invalid_constant(_):
            raise ValueError("nonfinite_record")

        result = json.loads(
            data, object_pairs_hook=unique, parse_constant=invalid_constant
        )
        if (
            type(result) is not dict
            or type(result.get("version")) is not int
            or result["version"] != 1
        ):
            raise ValueError("record_version")
        return result
    finally:
        if _custody is None:
            os.close(fd)
        else:
            _custody.close_descriptor(fd)
            _custody.fds.remove(fd)


def _strings(values: object) -> bool:
    return (
        type(values) is list
        and bool(values)
        and len(values) <= MAX_RECORDS
        and all(type(v) is str and 0 < len(v) <= 4096 and "\0" not in v for v in values)
        and len(set(values)) == len(values)
    )


def _paths(values: object) -> bool:
    return _strings(values) and all(
        Path(v).is_absolute() and ".." not in Path(v).parts for v in values
    )


def _key(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fingerprint(selector: Path, *, _budget=None, _custody=None) -> str:
    """Read a bounded ordinary config without parsing or changing its mode."""
    pin = pinned_directory if _custody is None else _custody.pinned_directory
    with pin(selector.parent) as parent:
        fd = os.open(
            selector.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
        )
        if _custody is not None:
            _custody.fds.append(fd)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid():
                raise ValueError("selector_unverified")
            if _budget is not None:
                if not 0 <= before.st_size <= MAX_RECORD:
                    raise ValueError("selector_unverified")
                _budget.reserve(4096 + before.st_size + 1)
            raw = os.read(fd, MAX_RECORD + 1 if _budget is None else before.st_size + 1)
            after = os.fstat(fd)
            identity = lambda info: (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
            if len(raw) > MAX_RECORD or identity(after) != identity(before):
                raise ValueError("selector_unverified")
            return hashlib.sha256(raw).hexdigest()
        finally:
            if _custody is None:
                os.close(fd)
            else:
                _custody.close_descriptor(fd)
                _custody.fds.remove(fd)


def _overlap(left: Path, right: Path) -> bool:
    a, b = left.resolve(), right.resolve()
    if a == b or a in b.parents or b in a.parents:
        return True
    try:
        return a.samefile(b)
    except FileNotFoundError:
        return False


def _activation_witness(record: object) -> None:
    """Validate local generation evidence without importing execution owners."""
    if (
        type(record) is not dict
        or set(record)
        != {"operation_id", "generation", "owners", "namespaces", "store_root"}
        or any(
            type(record[key]) is not str
            or not 0 < len(record[key]) <= 256
            or "\0" in record[key]
            for key in ("operation_id", "generation")
        )
        or not _strings(record["owners"])
        or any(len(owner) > 256 for owner in record["owners"])
        or record["owners"] != sorted(record["owners"])
        or not _strings(record["namespaces"])
        or record["namespaces"] != sorted(record["namespaces"])
        or not _paths([record["store_root"]])
    ):
        raise ValueError("invalid_activation_witness")


def _same_activation_generation(
    left: Mapping[str, object], right: Mapping[str, object]
) -> bool:
    """Compare validated generation identity across per-profile namespace scopes."""
    return all(
        left[key] == right[key]
        for key in ("operation_id", "generation", "owners", "store_root")
    )


def _validate_ancestry_record(root: Path, parent: int, record: dict) -> None:
    """Require a creation receipt bound to this actual local directory."""
    info = os.fstat(parent)
    device = record.get("root_device")
    valid_device = (
        type(device) is int and device == info.st_dev  # noqa: E721 - JSON bool is not an integer
        if os.name == "nt"
        else device is None
    )
    if (
        set(record) != {"version", "root_inode", "root_device", "root_path"}
        or type(record["version"]) is not int  # noqa: E721 - JSON bool is not an integer
        or record["version"] != 1
        or type(record["root_inode"]) is not int  # noqa: E721 - JSON bool is not an integer
        or record["root_inode"] != info.st_ino
        or not valid_device
        or record["root_path"] != os.path.normcase(str(root.resolve(strict=True)))
    ):
        raise ValueError("invalid_bootstrap_ancestry")


#: TASK-40608 D1, Windows only: ``storage_admission`` installs its
#: ``_control_snapshot`` here when it loads. This module stays an import leaf,
#: so it is handed the function instead of importing its owner.
_control_snapshot = None


def _snapshot_on_windows(kind: str):
    """Serve a control-record reader from the live hold's verified snapshot.

    POSIX keeps the plain reader (its checks are cheap). On Windows the
    installed snapshot function decides, per call, whether the previous result
    is still exactly what the files hold; until one is installed the reader
    runs unchanged.
    """

    def decorate(function):
        if os.name != "nt":
            return function

        @functools.wraps(function)
        def reader(root, **options):
            snapshot = _control_snapshot
            if snapshot is None:
                return function(root, **options)
            from .mobile_preview_budget import read_options

            budget, custody = read_options(options.get("_budget"), options.get("_custody"))
            if budget is not None or custody is not None:
                return function(root, **options)
            return snapshot(
                root,
                (kind, tuple(sorted(options.items()))),
                lambda: function(root, **options),
            )

        return reader

    return decorate


@_snapshot_on_windows("records")
def _control_records(
    root: Path, *, activation: bool = True, _budget=None, _custody=None
) -> tuple[list[dict], list[dict], list[dict]]:
    """Read independent fixed evidence; incomplete paired writes remain fenced."""
    from .mobile_preview_budget import read_options

    _budget, _custody = read_options(_budget, _custody)
    try:
        if stat.S_ISLNK(os.stat(root, follow_symlinks=False).st_mode):
            raise ValueError("bootstrap_linked")
    except FileNotFoundError:
        return [], [], []
    pending, profiles, activations = [], [], []
    pin = pinned_directory if _custody is None else _custody.pinned_directory
    with pin(root) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("bootstrap_not_private")
        names = (
            os.listdir(parent)
            if _budget is None
            else _bounded_names(parent, MAX_RECORDS, _budget, _custody)
        )
        if len(names) > MAX_RECORDS:
            raise ValueError("too_many_records")
        for name in names:
            if name in ("admission", "unbound-owner", "projection-dependencies"):
                continue
            if name.startswith("activation-") and not name.startswith(
                "activation-update-"
            ):
                digest = name.removeprefix("activation-").removesuffix(".json")
                if (
                    len(digest) != 64
                    or any(c not in "0123456789abcdef" for c in digest)
                    or not name.endswith(".json")
                ):
                    raise ValueError("unknown_activation_record")
                if not activation:
                    # Fixed activation-only evidence cannot authorize execution
                    # here. Its unavailability must still allow safe inspection.
                    continue
            record = _read(parent, name, _budget=_budget, _custody=_custody)
            if name.startswith("activation-update-"):
                # This is explicit write-intent evidence, never a record to skip
                # or repair on reads. Even a damaged intent requires recovery.
                raise ValueError("activation_update_pending")
            if name.startswith("activation-"):
                if (
                    set(record) != {"version", "selector", "activation"}
                    or not _paths([record["selector"]])
                    or name != "activation-" + _key(record["selector"]) + ".json"
                ):
                    raise ValueError("invalid_activation_association")
                _activation_witness(record["activation"])
                activations.append(record)
            elif name == "ancestry-settled.json":
                _validate_ancestry_record(root, parent, record)
            elif name.startswith("pending-"):
                if (
                    set(record)
                    != {
                        "version",
                        "operation_id",
                        "namespaces",
                        "control_root",
                        "selectors",
                    }
                    or type(record["operation_id"]) is not str
                    or not 0 < len(record["operation_id"]) <= 256
                    or not _strings(record["namespaces"])
                    or not _paths(record["selectors"])
                    or not _paths([record["control_root"]])
                    or name != "pending-" + _key(record["operation_id"]) + ".json"
                ):
                    raise ValueError("invalid_pending")
                pending.append(record)
            elif name.startswith("profile-"):
                if (
                    set(record) - {"activation"}
                    != {"version", "selector", "fingerprint", "namespaces", "roots"}
                    or not _paths([record["selector"]])
                    or not _strings(record["namespaces"])
                    or not _paths(record["roots"])
                    or type(record["fingerprint"]) is not str
                    or len(record["fingerprint"]) != 64
                    or any(c not in "0123456789abcdef" for c in record["fingerprint"])
                    or name != "profile-" + _key(record["selector"]) + ".json"
                ):
                    raise ValueError("invalid_profile")
                if activation and "activation" in record:
                    _activation_witness(record["activation"])
                    if record["activation"]["namespaces"] != record["namespaces"]:
                        raise ValueError("invalid_profile_activation_scope")
                profiles.append(record)
            else:
                raise ValueError("unknown_record")
    return pending, profiles, activations


def _records(
    root: Path, *, _budget=None, _custody=None
) -> tuple[list[dict], list[dict]]:
    """Read content admission, leaving activation validation to its read gate."""
    pending, profiles, _ = _control_records(
        root, activation=False, _budget=_budget, _custody=_custody
    )
    return pending, profiles


def _bounded_names(parent, maximum, budget, custody):
    """Pre-admit this caller's native name census; never retain an unknown tail."""
    if custody is None:
        raise ValueError("mobile_native_custody_required")
    from .journal import _artifact_component_limit

    component = _artifact_component_limit(parent)
    budget.reserve(1024 + 16 * component)
    names = []
    iterator = os.scandir(parent)
    custody.directory_iterators.append(iterator)
    try:
        for entry in iterator:
            if len(names) >= maximum or len(os.fsencode(entry.name)) > component:
                raise ValueError("too_many_records")
            budget.value(entry.name, text_copies=4)
            budget.container(1)
            names.append(entry.name)
    finally:
        custody.close_directory_iterator(iterator)
    return names


@contextmanager
def _registry_read_lock(parent: int, *, _custody=None):
    """Observe a finished native publication; never create or repair its lock."""
    fd = os.open(
        "registry.lock", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent
    )
    if _custody is not None:
        _custody.fds.append(fd)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
            or info.st_mode & 0o077
        ):
            raise ValueError("registry_lock_unsafe")
        fcntl.flock(fd, fcntl.LOCK_SH)
        current = os.stat("registry.lock", dir_fd=parent, follow_symlinks=False)
        if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError("registry_lock_changed")
        yield
    finally:
        if _custody is None:
            os.close(fd)
        else:
            _custody.close_descriptor(fd)
            _custody.fds.remove(fd)


@_snapshot_on_windows("registry")
def _registry(root: Path, *, _budget=None, _custody=None) -> dict | None:
    from .mobile_preview_budget import read_options

    _budget, _custody = read_options(_budget, _custody)
    authority = root / "admission"
    try:
        info = os.stat(authority, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("authority_unsafe")
    marker = root / "unbound-owner"
    marker_info = os.stat(marker, follow_symlinks=False)
    if (
        not stat.S_ISREG(marker_info.st_mode)
        or marker_info.st_nlink != 1
        or marker_info.st_uid != os.geteuid()
        or marker_info.st_mode & 0o077
    ):
        raise ValueError("enrollment_marker_unsafe")
    pin = pinned_directory if _custody is None else _custody.pinned_directory
    with pin(authority) as parent, _registry_read_lock(parent, _custody=_custody):
        names = (
            os.listdir(parent)
            if _budget is None
            else _bounded_names(parent, MAX_RECORDS, _budget, _custody)
        )
        if "registry.pending.json" in names:
            raise ValueError("registry_pending")
        result = _read(parent, "registry.json", _budget=_budget, _custody=_custody)
        if set(result) != {"version", "entries"} or type(result["entries"]) is not dict:
            raise ValueError("invalid_registry")
        for name, entry in result["entries"].items():
            if (
                not name
                or type(entry) is not dict
                or set(entry) != {"roots", "historical", "pending", "proposed"}
                or not _paths(entry["roots"])
                or type(entry["historical"]) is not list
                or not all(type(v) is str for v in entry["historical"])
                or entry["pending"] is not None
                or entry["proposed"] != []
            ):
                raise ValueError("uncertain_registry")
        return result["entries"]


def effective_roots(
    roots: Iterable[str | Path],
    entries: Iterable[Mapping[str, object]],
    *,
    _read_budget=None,
    _custody=None,
) -> tuple[Path, ...]:
    """Defer absent-alias proof until an enrolled root is actually absent.

    Args:
        roots: Declared paths from the selected namespace set.
        entries: Registry entries from that same namespace set.

    Returns:
        Existing roots unchanged, or roots qualified by the native absence proof.
        Consumers still perform their ordinary strict identity validation.
    """
    if _read_budget is not None:
        from .admission import _price_paths

        _price_paths(roots, _read_budget, copies=3)
        _read_budget.container(2 * len(roots))
    roots = tuple(dict.fromkeys(Path(root) for root in roots))
    entries = tuple(entries)
    if all(os.path.lexists(root) for root in roots):
        return roots
    from .effective_roots import effective_roots as prove_absence

    return prove_absence(roots, entries, _read_budget=_read_budget, _custody=_custody)


def _binding(
    selector: Path,
    profiles: list[dict],
    registry: dict | None,
    *,
    _budget=None,
    _custody=None,
) -> dict | None:
    from .mobile_preview_budget import read_options

    _budget, _custody = read_options(_budget, _custody)
    match = next((r for r in profiles if r["selector"] == str(selector)), None)
    if match is None:
        return None
    try:
        if (
            _fingerprint(selector, _budget=_budget, _custody=_custody)
            != match["fingerprint"]
        ):
            return None
    except FileNotFoundError:
        return None
    if registry is None or any(n not in registry for n in match["namespaces"]):
        raise ValueError("binding_authority_missing")
    if _budget is not None:
        for name in match["namespaces"]:
            _budget.value(registry[name], text_copies=8)
        _budget.reserve(4096)
    roots = sorted({p for n in match["namespaces"] for p in registry[n]["roots"]})
    if roots != match["roots"]:
        raise ValueError("binding_mapping_changed")
    # Declared mapping equality stays exact. Omit only absent aliases covered
    # by this profile's already enrolled and physically verified directory.
    entries = tuple(registry[name] for name in match["namespaces"])
    deleted = None
    for raw in effective_roots(roots, entries, _read_budget=_budget, _custody=_custody):
        try:
            path = Path(raw).resolve(strict=True)
        except FileNotFoundError:
            # TASK-42115: a deleted file root holds nothing.
            if deleted is None:
                from .effective_roots import deleted_file_roots

                deleted = deleted_file_roots(
                    (value for entry in registry.values() for value in entry["roots"]),
                    registry.values(),
                    _read_budget=_budget,
                    _custody=_custody,
                )
            if Path(raw) in deleted:
                continue
            raise
        pin = pinned_directory if _custody is None else _custody.pinned_directory
        with pin(path.parent) as parent:
            info = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
            if not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)):
                raise ValueError("root_unverified")
    return match


def _startup_permission_from_records(
    selector: Path,
    bootstrap_root: Path,
    pending: list[dict],
    profiles: list[dict],
    registry: dict | None,
) -> tuple[bool, str]:
    """Evaluate startup admission from already-read control records and registry."""
    if not pending:
        # A normal config edit can require re-enrollment but is not recovery.
        if (
            profiles or (bootstrap_root / "unbound-owner").exists()
        ) and registry is None:
            return False, "recovery_scope_uncertain"
        return True, "startup_allowed"
    if any(
        any(_overlap(selector, Path(p)) for p in r["selectors"]) for r in pending
    ):
        return False, "recovery_pending"
    binding = _binding(selector, profiles, registry)
    if binding is None:
        return False, "recovery_scope_uncertain"
    for record in pending:
        if set(binding["namespaces"]) & set(record["namespaces"]):
            return False, "recovery_pending"
        if registry is None or any(n not in registry for n in record["namespaces"]):
            return False, "recovery_scope_uncertain"
        own_tokens = identity_view(
            t for n in binding["namespaces"] for t in registry[n]["historical"]
        )
        affected_tokens = identity_view(
            t for n in record["namespaces"] for t in registry[n]["historical"]
        )
        if own_tokens & affected_tokens:
            return False, "recovery_pending"
        affected = record["selectors"] + [
            p for n in record["namespaces"] for p in registry[n]["roots"]
        ]
        if any(
            _overlap(Path(a), Path(b))
            for a in [binding["selector"]] + binding["roots"]
            for b in affected
        ):
            return False, "recovery_pending"
    return True, "startup_allowed"


def _half_created(root: Path) -> bool:
    """Whether the control folder looks as it does during its first creation."""
    try:
        with pinned_directory(root) as root_fd:
            names = set(os.listdir(root_fd))
    except (OSError, ValueError):
        return False
    if not names <= _CREATION_NAMES:
        return False
    if "admission" not in names:
        return True
    if "unbound-owner" not in names:
        return False  # The marker comes first, so this one was lost.
    try:
        with pinned_directory(root / "admission") as parent:
            if "registry.json" not in os.listdir(parent):
                return True
            # Locked, because Windows cannot replace a file that is open here.
            with _registry_read_lock(parent):
                return _read(parent, "registry.json")["entries"] == {}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return False


class CreationWait:
    """Decide after a refusal whether another process may still be creating the root.

    Two processes that start together on a new profile both find no control
    folder. One creates it; the other meets it half made and used to be refused
    for that. It now looks again until the creation has finished. Waiting
    repairs and removes nothing: what is still unfinished at the deadline is
    refused as before (ADR-126).
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        patience = 0.0 if root in _given_up else CREATION_WAIT_SECONDS
        self._deadline = time.monotonic() + patience
        # The creation may have finished between the refused look and the first
        # question here, so one more look is always worth it.
        self._seen = True

    def look_again(self, *, creating: bool = False) -> bool:
        """Pause and return True when the refused look should be repeated.

        Args:
            creating: The refusal itself showed another process's creation.
        """
        now = creating or _half_created(self._root)
        if not (now or self._seen):
            return False
        if time.monotonic() >= self._deadline:
            self.give_up()
            return False
        self._seen = now
        time.sleep(_CREATION_POLL_SECONDS)
        return True

    def give_up(self) -> None:
        """Refuse this root without another wait from now on in this process."""
        _given_up.add(self._root)


def startup_permission(config_selector: Path, bootstrap_root: Path) -> tuple[bool, str]:
    """Return admission without loading config or creating any default state.

    Waits, up to ``CREATION_WAIT_SECONDS``, while another process creates the root.
    """
    wait = CreationWait(bootstrap_root)
    while True:
        try:
            selector = lexical_path(config_selector)
            pending, profiles = _records(bootstrap_root)
            registry = _registry(bootstrap_root)
            result = _startup_permission_from_records(
                selector, bootstrap_root, pending, profiles, registry
            )
        except _TraceReadLimit:
            raise
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
            result = False, "recovery_scope_uncertain"
        if result != (False, "recovery_scope_uncertain") or not wait.look_again():
            return result


def require_startup_permission() -> None:
    """Bounded launcher refusal. Custom config cannot relocate this check."""
    allowed, reason = startup_permission(
        effective_config_path(), default_bootstrap_root()
    )
    if not allowed:
        raise SystemExit("Recovery required: " + reason)
