"""Concrete configuration source lifetimes; no public maintenance authority."""

import secrets
import stat
import sys
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path

from tldw_chatbook.Utils.platform_files import fcntl, os

from . import bootstrap, profile_paths
from . import storage_admission as storage

ROUTES = {
    "config",
    "config_snapshot",
    "config_data",
    "config_data_lock",
    "config_default_root",
    "config_chat_dicts",
    "config_models",
}
_STATE_NAMES = (
    "_CONFIG_CACHE",
    "_CONFIG_CACHE_SOURCE",
    "_CONFIG_FILE_STAMP",
    "_CONFIG_STAT_CHECKED_MONOTONIC",
    "_CONFIG_EDIT_VERDICT",
    "_CONFIG_FAILED_PARSE",
    "_SETTINGS_CACHE",
    "_SETTINGS_CACHE_SOURCE",
    "settings",
    "_CONFIG_GENERATION",
    "_CONFIG_SOURCE_GENERATION",
    "_ENCRYPTION_PASSWORD",
    "_FIRST_PROFILE_CREATED_THIS_SESSION",
)


def record_config_sources(namespace, entries):
    from types import FunctionType

    rows = []
    for owner, name in entries:
        original = (
            owner[name] if type(owner) is dict else getattr(owner, name)
        )  # exact stock compatibility boundary
        function = getattr(original, "__func__", original)
        records = []
        while type(function) is FunctionType:
            records.append(
                (
                    function,
                    function.__code__,
                    function.__globals__,
                    function.__defaults__,
                    function.__kwdefaults__,
                    tuple((function.__kwdefaults__ or {}).items()),
                    function.__closure__,
                    tuple(
                        (cell, cell.cell_contents)
                        for cell in function.__closure__ or ()
                    ),
                    vars(function).get("__wrapped__"),
                )
            )
            function = vars(function).get("__wrapped__")
        rows.append((owner, name, original, tuple(records)))
    return namespace, tuple(rows)


def checked_config_identity(source: object, active: object) -> tuple[int, str]:
    """Tag data with its active checked config generation and selected path."""
    from . import raw_participants as raw

    state = raw.check(active)
    if state.source is not source or state.route not in {"config", "config_snapshot"}:
        raise bootstrap.RecoveryRequired("config_operation_source_invalid")
    return source._CONFIG_GENERATION, str(state.selected)


def binding(source):
    module = sys.modules.get("tldw_chatbook.config")
    if module is not None and source is module:
        return (
            "config",
            profile_paths.lexical_path(source._get_effective_config_path()),
            True,
        )
    return None


def selection(source, route, target):
    try:
        return _selection_now(source, route, target)
    except bootstrap.RecoveryRequired as refusal:
        # A refusal must come from the disk, never from the default-root
        # selection ``profile_paths`` keeps for a second on Windows: a root
        # moved a moment ago made the kept and the fresh selection disagree
        # here (TASK-40608). Drop it and decide once more. Only the refusal
        # that compares the selected directory can rest on it.
        if refusal.args[:1] != (
            "config_directory_selection_changed",
        ) or not profile_paths.forget_selected_default_base_data_dir():
            raise
        return _selection_now(source, route, target)


def _selection_now(source, route, target):
    bound = binding(source)
    if bound is None:
        raise bootstrap.RecoveryRequired("raw_source_not_supported")
    _, selected, installed = bound
    if route in {"config", "config_snapshot"}:
        if (
            target is not None
            and route == "config"
            and profile_paths.lexical_path(target) != selected
        ):
            raise bootstrap.RecoveryRequired("raw_source_selection_changed")
        return selected, installed, False
    if route == "config_data_lock":
        lock_path = profile_paths.lexical_path(
            profile_paths.default_base_data_dir().parents[2] / profile_paths.DATA_ROOT_LOCK_NAME
        )
        if target is not None and profile_paths.lexical_path(target) != lock_path:
            raise bootstrap.RecoveryRequired("config_directory_selection_changed")
        return lock_path, installed, False
    data = source._CONFIG_CACHE
    if data is None or source._CONFIG_CACHE_SOURCE != selected:
        raise bootstrap.RecoveryRequired("config_directory_selection_unavailable")
    if route == "config_default_root":
        configured = profile_paths.setting(data, "paths", "data_dir")
        if configured is None:
            configured = profile_paths.setting(data, "Paths", "data_dir")
        conventional = profile_paths.lexical_path(profile_paths.default_base_data_dir())
        fallback = conventional.parents[2] / profile_paths.DEFAULT_DATA_FALLBACK_DIRECTORY
        selected_root = profile_paths.lexical_path(target)
        if configured or selected_root not in {conventional, fallback}:
            raise bootstrap.RecoveryRequired("config_directory_selection_changed")
        return selected_root, installed, True
    directory = profile_paths.user_data_dir(data)
    if route == "config_chat_dicts":
        directory /= "chat_dicts"
    elif route == "config_models":
        default = source.DEFAULT_CONFIG_FROM_TOML.get("embedding_config", {}).get(
            "model_cache_dir"
        )
        custom = data.get("embedding_config", {}).get("model_cache_dir", default)
        directory = (
            profile_paths.lexical_path(custom).resolve()
            if custom and custom != default
            else directory / "models" / "embeddings"
        )
    if profile_paths.lexical_path(target) != profile_paths.lexical_path(directory):
        raise bootstrap.RecoveryRequired("config_directory_selection_changed")
    return profile_paths.lexical_path(directory), installed, True


def members(source, selected, route, target):
    paths = (
        selected,
        selected.with_name(selected.name + ".lock"),
        source._advanced_backup_path(selected),
    )
    if route == "config_snapshot":
        paths += (source._config_snapshot_path(selected, target),)
    temporaries = {
        path: path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        for path in paths
        if path.suffix != ".lock"
    }
    return paths + tuple(temporaries.values()), temporaries


def sibling_selector(source, route, selected):
    """Resolve only installed fixed config siblings, without config IO."""
    from . import raw_participants as raw

    module = sys.modules.get("tldw_chatbook.config")
    if module is None:
        return None
    if route == "sidebar_state":
        path, installed = raw._async_source_selection(source, route)
        leaf = "ui_state.toml"
    elif route == "emoji" and source is sys.modules.get("tldw_chatbook.Widgets.emoji_picker"):
        path, installed, leaf = source._recent_emojis_path(), True, "recent_emojis.json"
    elif route in {"runtime_read", "runtime_state"}:
        bound = raw.settings_files.binding(source)
        if bound is None or bound[0] != "runtime.source_state":
            return None
        _, path, installed = bound
        leaf = "runtime_policy.json"
    elif route == "pet":
        # TASK-42115: the profile's pet file is a config companion, so a bound
        # profile never needs its config folder (or a pet file) as a root.
        bound = raw.settings_files.binding(source)
        if bound is None or bound[0] != "tamagotchi.config":
            return None
        _, path, installed = bound
        leaf = "tamagotchi_pets.json"
    else:
        return None
    if not installed:
        return None
    selector = profile_paths.lexical_path(module._get_effective_config_path())
    if profile_paths.lexical_path(path) != selected:
        raise bootstrap.RecoveryRequired("config_companion_scope_changed")
    return selector if selected == selector.parent / leaf else None


def companion_guard(operation, attempt):
    """Keep exact installed config siblings disjoint until their IO retires."""
    from . import raw_participants as raw
    from .native_files import pinned_directory

    state = raw._states[operation]
    selected = state.config_anchor or state.selected
    hold = state.holds[-1]
    if hold is None:
        return None
    root = bootstrap.default_bootstrap_root()
    guard = ExitStack()
    try:
        parent = guard.enter_context(hold.authority._directory())
        guard.enter_context(
            hold.authority._lock(
                parent, "registry.lock", fcntl.LOCK_SH, cancel=attempt.cancel
            )
        )
        attempt.check()
        key = ("companions", str(selected))
        before = storage._derived_before(hold, key)
        stock = _companion_metadata_current()
        eligible = (
            stock
            and storage._ordinary_hold(hold.authority) is hold
            and storage.effective_config_path() == selected
            and hold.authority.control_root == root / "admission"
            and state.pinned
        )
        reused, metadata = (
            storage._derived_reuse(hold, key, before)
            if eligible else (False, None)
        )
        stock = stock and _companion_metadata_current()
        if not stock:
            eligible = False
            reused = False
            storage._note_derived(hold, key, None, None, before)
        if reused:
            record, registry = metadata
            pending = ()
        else:
            pending, profiles = bootstrap._records(root)
            record = next(
                (row for row in profiles if row["selector"] == str(selected)), None
            )
        if record is None:
            evidence = (
                storage._metadata_evidence(
                    hold, (selected, selected.parent)
                )
                if eligible and not reused and not pending else None
            )
            if evidence is not None and not any(
                path == selected for path, _ in evidence.content
            ):
                evidence = None
            # A successful missing result grants no companion authority. The
            # caller still takes its independent full-member fallback lease.
            # Close every temporary context before publishing passive absence.
            guard.close()
            attempt.check()
            if not reused:
                storage._note_derived(
                    hold,
                    key,
                    evidence if (
                        stock
                        and _companion_metadata_current()
                        and storage.effective_config_path() == selected
                    ) else None,
                    (None, None),
                    before,
                )
            return None
        if tuple(record["namespaces"]) != hold.names:
            guard.close()
            return None
        if (
            pending
            or hold.authority.control_root != root / "admission"
            or not reused
            and storage._scope(root, selected, selected, authority=hold.authority)
            != hold.names
            or (
                sibling_selector(state.source, state.route, state.selected) != selected
                if state.config_anchor is not None
                else binding(state.source) != ("config", selected, True)
                or state.route not in {"config", "config_snapshot"}
            )
            or not state.pinned
        ):
            raise bootstrap.RecoveryRequired("config_companion_scope_changed")
        if not reused:
            registry = bootstrap._registry(root)
        directory = guard.enter_context(pinned_directory(selected.parent))
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise bootstrap.RecoveryRequired("config_companion_parent_unsafe")
        if any(
            _foreign_member(member, selected, root, registry, hold.names)
            for member in state.paths
        ):
            raise bootstrap.RecoveryRequired("config_companion_scope_changed")
        # Existing parent posture is verified, never delegated for creation.
        state.directories = ()
        state.companion_roots = tuple(Path(path) for path in record["roots"])
        if not reused:
            evidence = storage._metadata_evidence(
                hold, (selected, selected.parent), registry=registry
            )
            storage._note_derived(
                hold, key, evidence if stock and _companion_metadata_current() else None,
                (record, registry), before,
            )
        return guard
    except BaseException:
        # No later call may reuse evidence after this attempt's uncertain close
        # or cancellation. Original native cleanup/error custody stays below.
        with storage._lock:
            hold.derived_evidence.pop(("companions", str(selected)), None)
        guard.close()
        raise


def _foreign_member(member, selected, root, registry, names):
    """Whether a namespace outside ``names`` claims this exact config sibling.

    A sibling outside the config folder, over a control root, or not a single
    regular file refuses outright.
    """
    from .service_storage import default_control_root, work_root

    controls = (root, default_control_root(), work_root(default_control_root()))
    if member.parent != selected.parent or any(
        bootstrap._overlap(member, control) for control in controls
    ):
        raise bootstrap.RecoveryRequired("config_companion_scope_changed")
    tokens = {"path:" + str(member), "path:" + str(member.resolve())}
    try:
        info = os.stat(member, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise bootstrap.RecoveryRequired("config_companion_scope_changed")
        tokens.add(bootstrap.inode_token(info))
    return any(
        tokens.intersection(bootstrap.identity_view(entry["historical"]))
        or any(bootstrap._overlap(member, Path(path)) for path in entry["roots"])
        or any(
            bootstrap._overlap(member, Path(token[5:]))
            for token in entry["historical"]
            if token.startswith("path:")
        )
        for name, entry in registry.items()
        if name not in names
    )


def foreign_companion_members(state, members):
    """Check more exact siblings under this operation's held companion guard.

    TASK-42115: the pet store's dated copies are checked like the guard's own
    members, so a bound profile needs no root for them. The guard still holds
    the registry lock, so the registry read here is the one it checked.

    Returns:
        The members a namespace outside the profile claims (a dated copy a
        backup registered before TASK-42114); the caller leases those.
    """
    if state.companion_guard is None or state.config_anchor is None:
        raise bootstrap.RecoveryRequired("config_companion_scope_changed")
    root = bootstrap.default_bootstrap_root()
    registry = bootstrap._registry(root)
    names = state.holds[0].names
    return tuple(
        member
        for member in members
        if _foreign_member(member, state.config_anchor, root, registry, names)
    )


def verified_companion_parent(source, path):
    """Only a current proven owner operation uses a verify-only parent seam."""
    from . import raw_participants as raw

    operation = getattr(raw._local, "operation", None)
    if operation is None:
        return False
    state = raw.check(operation)
    return (
        state.source is source
        and state.companion_guard is not None
        and (
            state.route in {"config", "config_snapshot"}
            or state.route == "runtime_state" and state.config_anchor is not None
        )
        and state.selected == profile_paths.lexical_path(path)
    )


def verified_user_data_directory(source):
    """Observe an existing bound profile directory without root-selection writes."""
    from . import raw_participants as raw
    from .native_files import pinned_directory

    operation = getattr(raw._local, "operation", None)
    if operation is None:
        return None
    state = raw.check(operation)
    if state.source is not source or state.companion_guard is None:
        return None
    if source._CONFIG_CACHE_SOURCE != state.selected or source._CONFIG_CACHE is None:
        raise bootstrap.RecoveryRequired("config_directory_selection_unavailable")
    # Both edges of this check read the default-root selection with no
    # window: a kept selection (``profile_paths``, Windows) would make the
    # second read repeat the first, and a refusal must not rest on it.
    with storage.fresh_observation():
        selected = profile_paths.user_data_dir(source._CONFIG_CACHE)
    associated = False
    owned_parent = False
    for root in state.companion_roots:
        if root == state.selected:
            continue
        try:
            info = os.stat(root, follow_symlinks=False)
        except FileNotFoundError:
            # An absent root cannot associate the data directory (TASK-42000:
            # e.g. a file a Replace retired since it was enrolled).
            continue
        if (
            root.parent == selected and (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
            or stat.S_ISDIR(info.st_mode) and (root == selected or root in selected.parents)
        ):
            associated = True
            owned_parent = stat.S_ISDIR(info.st_mode) and root in selected.parents
            break
    if not associated:
        raise bootstrap.RecoveryRequired("config_directory_selection_changed")
    missing = False
    try:
        os.stat(selected, follow_symlinks=False)
    except FileNotFoundError:
        if not owned_parent:
            raise
        missing = True
    with ExitStack() as parents:
        for directory in ((selected.parent,) if missing else (selected.parent, selected)):
            fd = parents.enter_context(pinned_directory(directory))
            info = os.fstat(fd)
            current = os.stat(directory, follow_symlinks=False)
            if (
                info.st_uid != os.geteuid() or info.st_mode & 0o077
                or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
            ):
                raise bootstrap.RecoveryRequired("config_directory_selection_changed")
        # Retain the installed default/fallback ambiguity check at both edges.
        with storage.fresh_observation():
            unchanged = profile_paths.user_data_dir(source._CONFIG_CACHE) == selected
        if not unchanged:
            raise bootstrap.RecoveryRequired("config_directory_selection_changed")
        raw.check(operation)
        # Creation still belongs to the fully admitted config_data operation.
        return None if missing else selected


@contextmanager
def operation(source, *, route="config", target=None):
    from . import raw_participants as raw

    previous = getattr(raw._local, "operation", None)
    nested = (
        previous is not None
        and raw.check(previous).source is source
        and route in {"config", "config_snapshot"}
    )
    nested_target = target
    if nested and route == "config_snapshot":
        raw.check(
            previous,
            source._config_snapshot_path(raw.check(previous).selected, target),
            writing=True,
        )
        nested_target = None
    if nested:
        before = {
            name: getattr(source, name)
            for name in _STATE_NAMES
            if hasattr(source, name)
        }
        try:
            with raw.scope(
                source, "config", writing=True, selected_read=nested_target
            ) as active:
                yield active
        except BaseException:
            for name, value in before.items():
                setattr(source, name, value)
            raw._states[previous].config_failed = True
            source._CONFIG_PERSISTENCE_ERROR = "config_operation_failed"
            raise
        return
    core = getattr(storage._operation_local, "operation", None)
    if core is not None:
        storage._check_operation(core, core.path)
    storage._operation_local.operation = None
    attempt = None
    acquired = ExitStack()
    before = None
    entered = False
    try:
        attempt = storage._Acquisition()
        # Config snapshots and rebuilds already use REBUILD -> FILE. Keep
        # that order before entering any guarded reader or writer body.
        for lock in (source._settings_rebuild_lock(), source._config_file_lock()):
            while not lock.acquire(timeout=0.05):
                attempt.check()
            acquired.callback(lock.release)
            attempt.check()
        before = {
            name: getattr(source, name)
            for name in _STATE_NAMES
            if hasattr(source, name)
        }
        with raw.scope(source, route, writing=True, selected_read=target) as active:
            state = raw._states[active]
            entered = True
            yield active
        if active in raw._states:
            raise bootstrap.RecoveryRequired("raw_resources_not_retired")
        if state.config_failed:
            for name, value in before.items():
                setattr(source, name, value)
    except BaseException:
        if before is not None:
            for name, value in before.items():
                setattr(source, name, value)
        if entered:
            source._CONFIG_PERSISTENCE_ERROR = "config_operation_failed"
        raise
    finally:
        acquired.close()
        if attempt is not None:
            attempt.close()
        if core is not None:
            storage._check_operation(core, core.path)
        storage._operation_local.operation = core


def guarded(function):
    """Enclose the actual config reader/cache bodies, including direct helpers."""
    allowed = {
        # PERF-06: the public load_settings / get_runtime_config_snapshot
        # serve warm hits unguarded; their bodies below stay guarded.
        "_load_settings_guarded",
        "_load_settings_uncached",
        "_load_cli_config_bootstrap",
        "_load_cli_config_bootstrap_unlocked",
        "_read_raw_cli_config_unlocked",
        "_write_raw_cli_config_unlocked",
        "_try_read_cli_config_serialized_unlocked",
        "_read_cli_config_serialized_unlocked",
        "read_cli_config_serialized",
        "read_cli_config_backup_serialized",
        "_publish_runtime_config_unlocked",
        "_prepare_config_parent",
        "_get_runtime_config_snapshot_guarded",
        "get_user_data_dir",
        "get_model_cache_dir",
        "_replace_cli_config_serialized_guarded",
    }
    if function.__name__ not in allowed:
        raise ValueError("config_source_not_supported")

    @wraps(function)
    def wrapped(*args, **kwargs):
        source = sys.modules.get("tldw_chatbook.config")
        if (
            source is None
            or source.__dict__ is not function.__globals__
            or getattr(source, function.__name__, None) is not wrapped
        ):
            raise bootstrap.RecoveryRequired("config_source_not_installed")
        path_helper = function.__name__ in {
            "_prepare_config_parent",
            "_read_raw_cli_config_unlocked",
            "_write_raw_cli_config_unlocked",
            "_try_read_cli_config_serialized_unlocked",
            "_read_cli_config_serialized_unlocked",
        }
        target = (
            (args[0] if args else kwargs.get("config_path")) if path_helper else None
        )
        with operation(source, target=target):
            return function(*args, **kwargs)

    return wrapped


def check_lock_wait(source, operation):
    from . import raw_participants as raw

    state = raw.check(operation)
    if state.source is not source:
        raise bootstrap.RecoveryRequired("config_source_not_installed")
    if storage._pause is not None or (
        state.participant is not None
        and raw._participant_state(state.participant).closed
    ):
        raise bootstrap.RecoveryRequired("storage_locally_paused")
    if any(
        hold is not None and hold.authority.pause_requested(hold.names)
        for hold in state.holds
    ):
        raise bootstrap.RecoveryRequired("storage_locally_paused")


# Finite defining readers for the optional companion metadata observation.
# The ordinary None/two-lease route remains available to custom readers.
def _companion_metadata_current():
    if (
        bootstrap is not _COMPANION_METADATA_SOURCE[0][0]
        or storage is not _COMPANION_METADATA_SOURCE[1][0]
        or profile_paths is not _COMPANION_METADATA_SOURCE[2][0]
    ):
        return False
    for module, namespace, filename, spec, origin, callbacks in _COMPANION_METADATA_SOURCE:
        if (
            sys.modules.get(namespace["__name__"]) is not module
            or vars(module) is not namespace
            or namespace.get("__file__") != filename
            or namespace.get("__spec__") is not spec
            or getattr(spec, "origin", None) != origin
        ):
            return False
        for owner, name, original, code, defining_globals, defaults, keywords, items, cells, values in callbacks:
            if (
                owner.get(name) is not original
                or original.__code__ is not code
                or original.__globals__ is not defining_globals
                or original.__defaults__ is not defaults
                or original.__kwdefaults__ is not keywords
                or keywords is not None and (
                    len(keywords) != len(items)
                    or any(key not in keywords or keywords[key] is not value for key, value in items)
                )
                or original.__closure__ is not cells
                or any(cell.cell_contents is not value for cell, value in values)
            ):
                return False
    return True


_COMPANION_METADATA_SOURCE = tuple(
    (
        module,
        vars(module),
        module.__file__,
        module.__spec__,
        getattr(module.__spec__, "origin", None),
        tuple(
            (
                owner,
                name,
                function,
                function.__code__,
                function.__globals__,
                function.__defaults__,
                function.__kwdefaults__,
                tuple((function.__kwdefaults__ or {}).items()),
                function.__closure__,
                tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
            )
            for name in names
            for original in (vars(module)[name],)
            for owner, name, function in (
                (vars(module), name, original),
                *(
                    ((vars(original), "__wrapped__", original.__wrapped__),)
                    if hasattr(original, "__wrapped__") else ()
                ),
            )
        ),
    )
    for module, names in (
        (bootstrap, (
            "_records", "_control_records", "_registry", "_registry_read_lock",
            "pinned_directory", "_read", "_strings", "_paths", "_key",
            "_activation_witness", "_validate_ancestry_record",
            "_open_verified_parent", "_native_close",
        )),
        (storage, ("_metadata_evidence", "_selector_evidence", "effective_config_path")),
        (profile_paths, ("effective_config_path", "lexical_path", "default_config_path")),
        (sys.modules[__name__], (
            "companion_guard", "binding", "sibling_selector", "_companion_metadata_current",
        )),
    )
)
