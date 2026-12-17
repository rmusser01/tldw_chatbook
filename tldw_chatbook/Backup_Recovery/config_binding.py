"""Preserve existing recovery authority across an installed config-owner write."""

import hashlib
import json
import secrets
import threading
import tomllib
from contextlib import contextmanager
from pathlib import Path

from tldw_chatbook.Utils.platform_files import os
from tldw_chatbook.Utils.private_paths import PrivateFileWritePrecondition

from . import bootstrap, raw_participants
from .activation import _private
from .admission import Admission, fcntl
from .control_records import _activation_record_identity, _stat_identity
from .native_files import flush_directory
from .profile_paths import (
    DATABASE_PATHS,
    DataFolderBound,
    StoragePathBound,
    data_dir_setting,
    database_path,
    setting,
    user_data_dir,
)

_REFUSAL = threading.local()


def take_storage_path_refusal():
    """Return, once, the ``StoragePathBound`` behind this thread's last failed write.

    The settings writers report every failure as False, so Settings ▸ Storage
    calls this on the writer's thread right after a False, to say why
    (TASK-47119). Only ``preserve_owned_binding`` records one, and each run of
    it clears the last. ponytail: a thread-local, not a result type; it would
    go stale only if a refusal on a reused executor thread went untaken and a
    later write there failed before this check, and Storage, the one app
    writer of a database path through the settings writers, always takes it.
    """
    refusal = getattr(_REFUSAL, "error", None)
    _REFUSAL.error = None
    return refusal


def refuse_data_folder_change(selected, current, proposed):
    """Refuse a write that would change a bound profile's user data folder (TASK-47104).

    It also refuses one that would move a ``[database]`` path outside the
    binding (TASK-47119, ``_refuse_moved_storage``).

    A binding enrols only the storage its restore chose (a Replace binds the
    user directory itself, ``replacement._first_user_data_root``), and a later
    start checks the folder against it and more
    (``config_participants.verified_user_data_directory``). Any change of the
    folder the config selects is refused, and so is a relative ``data_dir``
    the current text does not spell the same way, because it selects a folder
    by the working directory. Nothing here enrols, remaps or unbinds storage
    (ADR-126); changing a bound profile's folder is an open owner decision
    (TASK-47120). ``preserve_owned_binding`` runs the same comparison on every
    owned write; the raw replacement calls this function as well, early,
    before it writes its backup.

    Args:
        selected: The config file about to be written.
        current: Its current text, or None when absent.
        proposed: The exact text about to be written.

    Raises:
        DataFolderBound: The selector is bound and the proposed text selects
            another user data folder, none (unparseable, or an ill-typed
            ``users_name`` or ``data_dir``), or a relative ``data_dir`` the
            current text does not spell. Where no folder resolves because both
            default data roots exist and no ``data_dir`` picks one (ADR-127),
            any change of ``data_dir`` as spelled or of ``users_name`` counts
            as another folder.
        StoragePathBound: The selector is bound and the proposed text moves a
            ``[database]`` path outside the binding (``_refuse_moved_storage``).
    """
    root = bootstrap.default_bootstrap_root()
    _, profiles, _ = bootstrap._control_records(root)
    registry = bootstrap._registry(root)
    binding = bootstrap._binding(selected, profiles, registry)
    if binding is not None:
        _refuse_moved_folder(current, proposed)
        _refuse_moved_storage(binding, registry, current, proposed)


def _refuse_moved_folder(current, proposed):
    # Over-refuses on purpose: a start also needs the folder's parent pinned,
    # private ownership and (no data_dir) the HOME lock, so any change is
    # refused until an owner decides how a bound folder may move (TASK-47120).
    spelled, folder = _data_folder(current)
    new_spelled, new_folder = _data_folder(proposed)
    # A relative data_dir selects a folder by the writer's working directory.
    relative = new_spelled and not Path(os.path.expanduser(new_spelled)).is_absolute()
    if (
        new_folder is None
        or new_folder != folder
        or (relative and new_spelled != spelled)
    ):
        raise DataFolderBound()


def _data_folder(text):
    """(``data_dir`` as spelled, the user folder selected); Nones if unreadable."""
    try:
        config = tomllib.loads(text or "")
        spelled = data_dir_setting(config)
        return spelled, user_data_dir(config)
    except ValueError as error:
        if error.args != ("ambiguous_default_data_roots",):
            return None, None  # unparseable or ill-typed
    # Both default roots exist and no data_dir picks one (ADR-127), so no
    # folder resolves: key it on the inputs that select it. A users_name
    # change here would move the folder once a root is removed (TASK-47104).
    return spelled, (spelled, setting(config, "general", "users_name", "default_user"))


def _refuse_moved_storage(binding, registry, current, proposed):
    """Refuse a ``[database]`` value a start would read outside the binding (TASK-47119).

    A start admits a database only inside ``storage_admission.binding_scope``,
    and so does this check, but the two find the path differently: a start
    reads the value through the ``config`` getters, this check through
    ``profile_paths.database_path``. They agree on an absolute string. A
    relative spelling, and a value that is not a string (a start reads
    ``str(value)``, a relative path), depend on the folder the app is started
    from, so a changed one is refused without a scope check. A refused
    database leaves its owner unusable, and two owners (subscriptions,
    scheduled tasks) stop the start (TASK-47540). A value whose spelling and
    resolved path did not change still saves, so an unrelated write and the
    way back inside do. Runs after ``_refuse_moved_folder``, so both texts
    parse and keep the folder.
    """
    old, new = tomllib.loads(current or ""), tomllib.loads(proposed)
    scope, refused = None, []
    for _, key, _, _ in DATABASE_PATHS:
        reason, value = _database(new, key)
        if value is None or (reason, value) == _database(old, key):
            continue
        if reason is None:
            if scope is None:
                from .storage_admission import _contains_capture_path, binding_scope

                scope = binding_scope(binding, registry)
            if _contains_capture_path(scope, value):
                continue
            reason = "outside"
        refused.append((key, reason))
    if refused:
        try:
            folder = user_data_dir(new)
        except ValueError:
            folder = None
        raise StoragePathBound(tuple(refused), folder)


def _database(config, key):
    """How a start would read one ``[database]`` value: (reason, what to compare).

    ``("not_a_path", str(value))`` for a value that is not a string (what a
    start reads, so a stored ``nan`` is unchanged and ``1`` to ``true`` is not),
    ``("relative", (spelling, path))`` for a relative spelling, else
    ``(None, path)``. ``(None, None)`` when it does not resolve (an ill-typed
    section, or a spelling ``database_path`` refuses; its owner refuses it,
    bound or not).
    """
    try:
        spelled = setting(config, "database", key)
        if spelled is not None and not isinstance(spelled, str):
            return "not_a_path", str(spelled)
        path = database_path(config, key)
    except ValueError:
        return None, None
    if spelled and not Path(os.path.expanduser(spelled)).is_absolute():
        return "relative", (spelled, path)
    return None, path


@contextmanager
def preserve_owned_binding(source, selected, serialized):
    """Advance only a valid bound fingerprint, never enroll or choose storage.

    Before yielding the write precondition it also refuses, with
    ``DataFolderBound``, a write that would change the bound user data folder
    or set a relative ``data_dir`` the current text does not spell
    (TASK-47104). Within this function the authority and preimage checks run
    first, so their refusals take precedence. The raw replacement's early
    ``refuse_data_folder_change`` runs before this function, so for that
    writer a data-folder refusal comes before either of them.
    """
    _REFUSAL.error = None
    operation = getattr(raw_participants._local, "operation", None)
    state = raw_participants.check(operation, selected, writing=True)
    if (
        state.source is not source
        or state.route != "config"
        or state.selected != selected
    ):
        raise bootstrap.RecoveryRequired("config_binding_source_changed")
    root = bootstrap.default_bootstrap_root()
    pending, profiles, associations = bootstrap._control_records(root)
    registry = bootstrap._registry(root)
    previous = bootstrap._binding(selected, profiles, registry)
    if previous is None:
        # Ordinary/unbound or externally edited selectors gain no new authority.
        yield None
        return
    association = next(
        (row for row in associations if row["selector"] == str(selected)), None
    )
    if pending or (association["activation"] if association else None) != previous.get(
        "activation"
    ):
        raise bootstrap.RecoveryRequired("config_binding_authority_changed")
    hold = next(
        (
            held
            for lease, held in zip(state.leases, state.holds)
            if held is not None
            and lease.execution_scope()[0] == root
            and set(previous["namespaces"]) <= set(lease.execution_scope()[1])
        ),
        None,
    )
    if hold is None:
        raise bootstrap.RecoveryRequired("config_binding_scope_unheld")
    authority = hold.authority
    name = "profile-" + bootstrap._key(str(selected)) + ".json"
    association_name = "activation-" + bootstrap._key(str(selected)) + ".json"
    expected_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    after = dict(previous, fingerprint=expected_hash)
    with (
        _private(root) as parent,
        authority._directory() as staging,
        authority._lock(staging, "registry.lock", fcntl.LOCK_SH),
    ):
        identity = _activation_record_identity(parent, name, previous)
        association_identity = _activation_record_identity(
            parent, association_name, association
        )
        selected_before = os.stat(selected, follow_symlinks=False)

        def check_authority():
            raw_participants.check(operation, selected, writing=True)
            current_pending, _, _ = bootstrap._control_records(root)
            if (
                current_pending != pending
                or bootstrap._registry(root) != registry
                or _activation_record_identity(parent, name, previous) != identity
                or _activation_record_identity(parent, association_name, association)
                != association_identity
            ):
                raise bootstrap.RecoveryRequired("config_binding_authority_changed")

        check_authority()
        if bootstrap._fingerprint(selected) != previous[
            "fingerprint"
        ] or _stat_identity(os.stat(selected, follow_symlinks=False)) != _stat_identity(
            selected_before
        ):
            raise bootstrap.RecoveryRequired("config_binding_preimage_changed")
        # TASK-47104: a write that moves the enrolled folder is refused
        # unwritten; TASK-47119: so is one that moves a database outside.
        current = source._try_read_cli_config_serialized_unlocked(selected)
        _refuse_moved_folder(current, serialized)
        try:
            _refuse_moved_storage(previous, registry, current, serialized)
        except StoragePathBound as error:
            _REFUSAL.error = error  # take_storage_path_refusal
            raise
        state.config_publication = None
        yield PrivateFileWritePrecondition(
            (selected_before.st_dev, selected_before.st_ino)
        )

        def check_publication():
            raw_participants.check(operation, selected, writing=True)
            info = os.stat(selected, follow_symlinks=False)
            if (
                state.config_publication != (selected, (info.st_dev, info.st_ino))
                or bootstrap._fingerprint(selected) != expected_hash
                or _stat_identity(os.stat(selected, follow_symlinks=False))
                != _stat_identity(info)
            ):
                raise bootstrap.RecoveryRequired("config_binding_publication_changed")

        check_publication()
        check_authority()
        temporary = "config-binding-" + secrets.token_hex(16) + ".json"
        Admission._write_new_record(staging, temporary, json.dumps(after).encode())
        temporary_identity = _stat_identity(
            os.stat(temporary, dir_fd=staging, follow_symlinks=False)
        )
        try:
            flush_directory(staging)
            check_publication()
            check_authority()
            if (
                _activation_record_identity(staging, temporary, after)
                != temporary_identity
            ):
                raise bootstrap.RecoveryRequired("config_binding_stage_changed")
            bootstrap.advance_admission_epoch()  # PERF-07/08: drop reused evidence
            try:
                os.replace(temporary, name, src_dir_fd=staging, dst_dir_fd=parent)
            finally:
                bootstrap.advance_admission_epoch()
            flush_directory(parent)
            flush_directory(staging)
            check_publication()
            if bootstrap._read(parent, name) != after:
                raise bootstrap.RecoveryRequired("config_binding_publication_changed")
        finally:
            try:
                remaining = os.stat(temporary, dir_fd=staging, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if (
                    _stat_identity(remaining) == temporary_identity
                    and _activation_record_identity(staging, temporary, after)
                    == temporary_identity
                ):
                    os.unlink(temporary, dir_fd=staging)
                    flush_directory(staging)
