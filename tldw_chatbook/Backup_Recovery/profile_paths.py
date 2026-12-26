"""Canonical path selection and explicit native-cohort read-only preflight.

No config loading, bootstrap, owner construction or filesystem writes.

Relative custom paths retain the application's cwd interpretation. XDG_DATA_HOME
is intentionally ignored: honoring it here would silently select a different profile.
"""

from __future__ import annotations

import itertools
import re
import sqlite3
import stat
import sys
import time
from pathlib import Path
from typing import Mapping

from tldw_chatbook.Utils.platform_files import os


LLAMACPP_RUNTIME_DIRECTORY = "llamacpp_runtimes"
LLAMACPP_ASSOCIATIONS_DIRECTORY = "llamacpp_associations"
LLAMACPP_COMPARISONS_DIRECTORY = "llamacpp_comparisons"
MODEL_SERVER_CLAIMS_DIRECTORY = "local-server-claims"


def local_server_private_roots(data_dir: Path) -> tuple[Path, ...]:
    """Return device-bound llama.cpp storage and managed process state roots."""
    return (
        data_dir / LLAMACPP_RUNTIME_DIRECTORY,
        data_dir / "models" / "managed" / "locks" / MODEL_SERVER_CLAIMS_DIRECTORY,
        data_dir / LLAMACPP_ASSOCIATIONS_DIRECTORY,
        data_dir / LLAMACPP_COMPARISONS_DIRECTORY,
    )


def lexical_path(value: str | Path) -> Path:
    """Expand home and make absolute without resolving links or probing parents."""
    if isinstance(value, Path) and value.is_absolute() and ".." not in value.parts:
        return value
    from .mobile_preview_budget import path_cost, reserve

    reserve(
        path_cost(value, copies=3) if isinstance(value, Path) else 768 + 48 * len(value)
    )
    return Path(os.path.abspath(os.path.expanduser(str(value))))


def _nofollow_any_flag() -> int:
    """``O_NOFOLLOW_ANY`` where the running kernel is known to honour it, else 0.

    macOS 11 (Darwin 20) refuses a symbolic link in any component of an open
    with this flag. The constant comes from the build SDK, and an older kernel
    may ignore an open flag it does not know, which would follow links.
    """
    if sys.platform != "darwin":
        return 0
    flag = getattr(os, "O_NOFOLLOW_ANY", 0)
    if not flag:
        return 0
    try:
        major = int(os.uname().release.split(".", 1)[0])
    except (AttributeError, ValueError):
        return 0
    return flag if major >= 20 else 0


def _verified_resolved_path(path: Path, nofollow_any: int) -> Path | None:
    """Prove the path resolves to itself with one nofollow parent open.

    TASK-33620.15.47: ``Path.resolve`` lstat()s one component per call, and each
    call releases the GIL. Every transaction entry resolves the participant path,
    the config selector and the acquired source several times, so a UI-loop entry
    waited for the scheduler dozens of times per resolution at high host load.

    An absolute, normalized path that has no link in any component resolves to
    itself. One ``O_NOFOLLOW_ANY`` open of its parent (the kernel refuses a link
    anywhere on the way) and an lstat of its leaf prove that. A link, any error,
    another path shape or a kernel without the flag leaves the original
    ``path.resolve()`` to the caller.

    Only the parent directory is opened, never the leaf: the leaf is often a
    SQLite database, and closing any descriptor of it would drop every POSIX
    lock this process holds on that file.
    """
    if nofollow_any:
        text = str(path)
        if (
            text.startswith("/")
            and not text.startswith("//")
            and text != "/"
            and os.path.normpath(text) == text
        ):
            parent, name = os.path.split(text)
            try:
                descriptor = os.open(
                    parent,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | nofollow_any,
                )
            except (OSError, ValueError):
                descriptor = -1
            if descriptor >= 0:
                try:
                    leaf = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                except FileNotFoundError:
                    leaf = None  # resolve() keeps an absent leaf as written
                except (OSError, ValueError):
                    leaf = False
                finally:
                    try:
                        os.close(descriptor)
                    except OSError:
                        pass  # a read-only directory descriptor holds nothing
                if leaf is None or (
                    leaf is not False and not stat.S_ISLNK(leaf.st_mode)
                ):
                    return path


def _chain(path: Path) -> tuple[Path, ...]:
    """Every component from the filesystem root down to ``path`` itself."""
    return (*reversed(path.parents), path)


def _selected_paths(path, related_paths) -> tuple[Path, ...]:
    return tuple(
        selected
        for selected in (
            (lexical_path(path) if path is not None else None),
            *related_paths,
        )
        if selected is not None
    )


def default_config_path() -> Path:
    return Path.home() / ".config" / "tldw_cli" / "config.toml"


def effective_config_path(default: Path | None = None) -> Path:
    """Select TLDW_CONFIG_PATH ahead of the supplied canonical default."""
    return lexical_path(
        os.environ.get("TLDW_CONFIG_PATH") or default or default_config_path()
    )


def default_base_data_dir() -> Path:
    home = os.environ.get("HOME")
    base = Path(home).expanduser() if home else Path.home()
    return base / ".local" / "share" / "tldw_cli"


DEFAULT_DATA_FALLBACK_DIRECTORY = ".tldw_cli-data"
#: Lock file serializing default data-root selection, beside the conventional
#: root's home-level parent. One name for the selector, the admission check and
#: the PERF-07 memo stamp.
DATA_ROOT_LOCK_NAME = ".tldw_cli-data-root.lock"
#: The Raw CLI's app-private run-log directory, directly in the profile's user
#: data directory (ADR-094). One name for the Raw CLI owner that creates it,
#: the ``RunLogWriter`` that fills it (its ``local-command-runs`` dir name,
#: dotted) and the ``agents.history`` backup owner that declares it (TASK-44900).
LOCAL_COMMAND_RUN_LOG_CONTAINER = ".local-command-runs"


#: Advanced by ``forget_windows``. A look that began before it is not kept
#: afterwards: every kept look carries the generation read before it began
#: and is used only while that is the current one. No lock joins a look's
#: comparison with its store, so the stamp is what makes a late store
#: harmless; the comparison only spares storing a look that is already dead.
#: Two functions advance it, on any thread and with no lock, so each takes its
#: value from a counter (``next`` is one step): every value is assigned once,
#: and an old stamp can never become current again.
_window_generations = itertools.count(1)
_window_generation = 0


def _window(seconds: float) -> float:
    """``seconds``, or 0 where this thread must look now.

    Asks the storage layer's one switch (``storage_admission._observation_window``:
    no window inside ``fresh_observation()``, during a local pause, with the
    storage window at 0 or with evidence reuse off). Read through
    ``sys.modules``: the storage layer imports this module, and before it is
    loaded there is nothing that could ask for a look now.
    """
    if not seconds:
        return 0.0
    import sys

    storage = sys.modules.get("tldw_chatbook.Backup_Recovery.storage_admission")
    current = getattr(storage, "_observation_window", None)
    if current is not None and not current():
        return 0.0
    return seconds


def forget_windows() -> None:
    """Drop every kept look of this module (a local pause begins).

    A backup or restore may replace the config file, the data folder or the
    default data root: the next read of each looks at the disk.
    """
    global _selected_data_dir, _posture_held, _data_dir_held, _window_generation
    _window_generation = next(_window_generations)
    _selected_data_dir = _posture_held = _data_dir_held = None


#: Windows (TASK-40608 D1): (conventional root, selected root, time.monotonic(),
#: generation) of the last selection. Each one costs two file opens and one Console turn
#: asked several thousand times; a root that appears or disappears is seen
#: within a second. Two callers must not rest a refusal on it:
#: ``config_participants.selection`` drops it and decides again before it
#: refuses a changed selection, and
#: ``config_participants.verified_user_data_directory`` reads with no window.
#: One immutable tuple, replaced whole.
_selected_data_dir = None
_SELECTED_DATA_DIR_SECONDS = 1.0 if os.name == "nt" else 0.0


def selected_default_base_data_dir() -> Path:
    """Observe ADR-127's durable fallback without creating or resolving paths."""
    global _selected_data_dir
    conventional = default_base_data_dir()
    # Read before the window: a pause that begins in between is then seen.
    generation = _window_generation
    window = _window(_SELECTED_DATA_DIR_SECONDS)
    now = 0.0
    if window:
        import time

        now = time.monotonic()
        known = _selected_data_dir
        if (
            known is not None
            and known[3] == generation
            and known[0] == conventional
            and now - known[2] < window
        ):
            return known[1]
    try:
        selected = _select_default_base_data_dir(conventional)
    except BaseException:
        # A look made now that fails ends the kept answer as well.
        _selected_data_dir = None
        raise
    if window:
        if generation == _window_generation:
            _selected_data_dir = (conventional, selected, now, generation)
        return selected
    known = _selected_data_dir
    if known is not None and known[:2] != (conventional, selected):
        # A look made now that finds another root ends the kept answer.
        _selected_data_dir = None
    return selected


def forget_selected_default_base_data_dir() -> bool:
    """Drop the kept default-root selection.

    Returns:
        True when there was a kept selection, so the caller's next read
        observes the disk and may decide differently.
    """
    global _selected_data_dir, _window_generation
    # Advanced as well: a selection in flight would otherwise store its
    # answer after this drop under the current stamp, and the caller's next
    # read would not be of the disk.
    _window_generation = next(_window_generations)
    known, _selected_data_dir = _selected_data_dir, None
    return known is not None


def _select_default_base_data_dir(conventional: Path) -> Path:
    fallback = conventional.parents[2] / DEFAULT_DATA_FALLBACK_DIRECTORY

    def exists(path):
        try:
            os.lstat(path)
        except FileNotFoundError:
            return False
        return True

    if not exists(fallback):
        return conventional
    if exists(conventional):
        raise ValueError("ambiguous_default_data_roots")
    return fallback


#: Windows (TASK-40608 D1, owner decision O3): (settings, posture, path,
#: time.monotonic(), generation) of the last positive config posture check. One immutable
#: tuple, replaced whole, so any thread may read it.
_posture_held = None
_POSTURE_HELD_SECONDS = 1.0 if os.name == "nt" else 0.0


def posture_holds(config_path: Path, settings, posture: tuple, observe) -> bool:
    """Whether the config path still has ``posture``.

    Each check stats every component of the config path. Worker threads made
    one per warm settings read, several thousand per Console turn, and the UI
    loop one per batch of callbacks (the 0.2 s Console tick alone: 1.3 s of
    UI-thread time across two turns). On Windows every component costs a file
    open, so there one positive check covers all threads for a second; a
    rebuild or a write installs a new settings object, which never matches.
    Other platforms check every time, and so does Windows where there is no
    window (``_window``).

    Args:
        config_path: The config path the warm hit is for.
        settings: The installed settings object that hit.
        posture: The identity stamped when ``settings`` was read.
        observe: ``config._config_file_posture``.
    """
    global _posture_held
    generation = _window_generation
    window = _window(_POSTURE_HELD_SECONDS)
    now = 0.0
    if window:
        import time

        now = time.monotonic()
        held = _posture_held
        if (
            held is not None
            and held[4] == generation
            and held[0] is settings
            and held[1] is posture
            and held[2] == config_path
            and now - held[3] < window
        ):
            return True
    try:
        same = observe(config_path) == posture
    except BaseException:
        _posture_held = None
        raise
    if not same:
        # A failed look made now ends an earlier confirmation too.
        _posture_held = None
        return False
    if window and generation == _window_generation:
        _posture_held = (settings, posture, config_path, now, generation)
    return True


#: Windows (TASK-40608, owner decisions O1 and O3): (data-directory resolution
#: memo, time.monotonic() when the look that confirmed it began, generation). One immutable
#: tuple, replaced whole, so any thread may read it.
_data_dir_held = None
_DATA_DIR_HELD_SECONDS = 1.0 if os.name == "nt" else 0.0


def data_dir_holds(memo: tuple, paths: tuple, observe) -> bool:
    """Whether the data-directory resolution ``memo`` still describes ``paths``.

    ``memo[1]`` is the posture of every path component, stamped around the
    resolution that produced ``memo``. Looking again costs one native open
    per component on Windows: 32 opens a call and 23 to 58 calls in one
    Console turn, a fifth of all its native opens (counted 2026-11-27). So
    there one positive look covers every thread for a second, as for the
    config path above. A changed setting, environment or config generation
    makes the caller compare another memo, which never matches. There is no
    window where the storage layer has none (``_window``). Other platforms
    look on every call.

    Args:
        memo: ``config._USER_DATA_DIR_MEMO``: (key, stamps, directory).
        paths: The components the stamps were taken for.
        observe: ``config._user_data_dir_stamps``.

    Returns:
        True while the components have the stamped posture.
    """
    global _data_dir_held
    import time

    generation = _window_generation
    window = _window(_DATA_DIR_HELD_SECONDS)
    began = time.monotonic()
    held = _data_dir_held
    if (
        window
        and held is not None
        and held[2] == generation
        and held[0] is memo
        and began - held[1] < window
    ):
        return True
    try:
        same = memo[1] == observe(paths)
    except BaseException:
        _data_dir_held = None
        raise
    if not same:
        _data_dir_held = None
        return False
    if window and generation == _window_generation:
        _data_dir_held = (memo, began, generation)
    return True


class DataFolderBound(ValueError):
    """A config write would move a bound profile's user data folder.

    A profile is bound once a backup Replace on it passes its plan, archive
    and mapping checks (the binding is written before publication and
    survives an abort) or once an isolated restore creates it.

    Raised before anything is written (TASK-47104); see
    ``config_binding.refuse_data_folder_change``.
    """


class StoragePathBound(ValueError):
    """A config write would put a bound profile's database outside its binding.

    Raised before anything is written (TASK-47119); see
    ``config_binding.refuse_data_folder_change``. The arguments are the
    refused ``[database]`` setting names, never a path.

    Attributes:
        settings: The refused setting names, in ``DATABASE_PATHS`` order.
        reasons: Each refused setting's reason: ``outside`` (it resolves
            outside the binding), ``relative`` (a new relative spelling) or
            ``not_a_path`` (a value that is not a string).
        folder: The profile's user data folder, which the binding covers, or
            None when it does not resolve. For the user's copy only.
    """

    def __init__(
        self, refused: tuple[tuple[str, str], ...], folder: Path | None
    ) -> None:
        self.settings = tuple(name for name, _ in refused)
        super().__init__(*self.settings)
        self.reasons = dict(refused)
        self.folder = folder


def user_folder_name(user_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", user_name) or "default_user"


def setting(
    config: Mapping[str, object], section: str, key: str, default: object = None
) -> object:
    values = config.get(section, {})
    if not isinstance(values, Mapping):
        raise ValueError("invalid_config_shape")
    return values.get(key, default)


def custom_user_db_base_dir(value: object) -> object:
    """Return ``value`` when it is an explicit non-default ``USER_DB_BASE_DIR`` override."""
    if not value:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or lexical_path(cleaned) == lexical_path(default_base_data_dir()):
            return None
    return value


def data_dir_setting(config: Mapping[str, object]) -> object:
    """``data_dir`` as spelled: ``[paths]``, legacy ``[Paths]``, then ``[database] USER_DB_BASE_DIR``."""
    selected = setting(config, "paths", "data_dir")
    if selected is None:
        selected = setting(config, "Paths", "data_dir")
    if not selected:
        selected = custom_user_db_base_dir(setting(config, "database", "USER_DB_BASE_DIR"))
    return selected


def data_base(config: Mapping[str, object]) -> Path:
    selected = data_dir_setting(config)
    if selected and not isinstance(selected, str):
        raise ValueError("invalid_config_path")
    return lexical_path(selected) if selected else selected_default_base_data_dir()


def user_data_dir(config: Mapping[str, object]) -> Path:
    name = setting(config, "general", "users_name", "default_user")
    if not isinstance(name, str):
        raise ValueError("invalid_profile_name")
    return data_base(config) / user_folder_name(name)


PRODUCT_SYNC_LOCK_SUFFIXES = {
    "db.library_collections": "reading-sync.lock",
    "db.prompts.primary": "prompt-sync.lock",
    "db.workspaces": "workspace-sync.lock",
}

# owner, setting, canonical profile leaf, legacy shipped sentinel (None = no sentinel).
DATABASE_PATHS = (
    ("db.dreams", "dreams_db_path", "dreams.sqlite", None),
    ("db.guardian", "guardian_db_path", "guardian.sqlite", None),
    (
        "db.chachanotes.primary",
        "chachanotes_db_path",
        "tldw_chatbook_ChaChaNotes.db",
        "tldw_chatbook_ChaChaNotes.db",
    ),
    (
        "db.prompts.primary",
        "prompts_db_path",
        "tldw_chatbook_prompts.db",
        "tldw_cli_prompts.db",
    ),
    (
        "db.media.primary",
        "media_db_path",
        "tldw_chatbook_media_v2.db",
        "tldw_cli_media_v2.db",
    ),
    (
        "db.library_collections",
        "library_collections_db_path",
        "tldw_chatbook_library_collections.db",
        "tldw_chatbook_library_collections.db",
    ),
    (
        "db.library_ingest_jobs",
        "library_ingest_jobs_db_path",
        "tldw_chatbook_library_ingest_jobs.db",
        None,
    ),
    (
        "db.workspaces",
        "workspaces_db_path",
        "tldw_chatbook_workspaces.db",
        "tldw_chatbook_workspaces.db",
    ),
    (
        "db.subscriptions",
        "subscriptions_db_path",
        "tldw_chatbook_subscriptions.db",
        "tldw_chatbook_subscriptions.db",
    ),
    ("db.evals", "evals_db_path", "evals.db", "evals.db"),
    ("db.rag_indexing", "rag_indexing_db_path", "rag_indexing.db", "rag_indexing.db"),
    (
        "notifications.client",
        "notifications_db_path",
        "tldw_chatbook_notifications.db",
        None,
    ),
    (
        "research.local",
        "research_db_path",
        "tldw_chatbook_research.db",
        "tldw_chatbook_research.db",
    ),
    (
        "writing.local",
        "writing_db_path",
        "tldw_chatbook_writing.db",
        "tldw_chatbook_writing.db",
    ),
    (
        "db.scheduled_tasks",
        "scheduled_tasks_db_path",
        "tldw_chatbook_scheduled_tasks.db",
        None,
    ),
    (
        "tts.profile_store",
        "tts_profiles_db_path",
        "tldw_chatbook_tts_profiles.db",
        None,
    ),
)


def database_leaf(setting_name: str) -> str:
    return next(row[2] for row in DATABASE_PATHS if row[1] == setting_name)


def custom_database_input(
    value: object, default: object, *, expand_before_validation: bool = True
) -> Path | None:
    """Select the custom spelling; callers own validation and opening authority."""
    if not value or value == default:
        return None
    selected = Path(str(value))
    return selected.expanduser() if expand_before_validation else selected


def database_path(config: Mapping[str, object], setting_name: str) -> Path:
    row = next(row for row in DATABASE_PATHS if row[1] == setting_name)
    # The shipped TOML default is a literal selector, independent of OS spelling.
    legacy = "~/.local/share/tldw_cli/" + row[3] if row[3] else None
    raw = setting(config, "database", setting_name)
    if raw is not None and not isinstance(raw, str):
        raise ValueError("invalid_config_path")
    selected = custom_database_input(
        raw, legacy, expand_before_validation=setting_name != "scheduled_tasks_db_path"
    )
    if selected is None:
        return user_data_dir(config) / row[2]
    # Same lexical selection rejection as validate_path_simple(probe_existing=False).
    # Do not import that module here: its metrics dependency bootstraps configuration.
    # TASK-38227: dev's mirror also refused the shell spellings `| ; && ` $( ${`,
    # which are legal in a file name that only ever reaches SQLite; the validator
    # dropped them from its default in the same PR, so the two keep agreeing.
    if any(
        value in str(selected)
        for value in (
            "../..",
            "..\\..",
            "~/",
            "~\\",
            "\0",
        )
    ):
        raise ValueError("invalid_config_path")
    if setting_name == "tts_profiles_db_path" and ".." in Path(str(raw)).parts:
        raise ValueError("invalid_config_path")
    return (
        lexical_path(selected).resolve()
        if setting_name == "tts_profiles_db_path"
        else lexical_path(selected)
    )


def legacy_mobile_dir(config: Mapping[str, object]) -> Path:
    """The legacy physical source is independent of canonical DB overrides."""
    return user_data_dir(config) / "mobile"


def canonical_console_paths(config: Mapping[str, object]) -> tuple[Path, Path, Path]:
    """Resolve native Console stores without constructing a repository."""
    chat = database_path(config, "chachanotes_db_path")
    return (
        chat,
        database_path(config, "workspaces_db_path"),
        chat.parent / "agent_runs.db",
    )


def preflight_selected_console_stores(
    values: Mapping[str, object],
    *,
    chat_path: str | Path | None = None,
    workspace_path: str | Path | None = None,
) -> None:
    """Select and check the full native cohort from one supplied config snapshot."""
    selected_chat, selected_workspace, selected_runs = canonical_console_paths(values)
    if chat_path is not None:
        selected_chat = chat_path
        selected_runs = (
            ":memory:"
            if isinstance(chat_path, str) and chat_path == ":memory:"
            else Path(chat_path).parent / "agent_runs.db"
        )
    if workspace_path is not None:
        selected_workspace = workspace_path
    reject_incompatible_console_stores(selected_chat, selected_workspace, selected_runs)


def _user_data_dir_inputs(*, source_globals) -> tuple[tuple, tuple[Path, ...]]:
    """The memo key and every path whose posture the resolution depends on.

    Returns:
        ``(key, stamped_paths)``. The key starts with the config cache object
        (compared by identity) and its generation, so any reload or write
        invalidates the memo; then the settings the resolution reads and the
        default data base, which follows HOME. The stamped paths are every
        component of each candidate user directory's chain plus the entries
        the default-root selection reads (conventional root, fallback root,
        root lock file).
    """
    user_folder = source_globals["get_user_folder_name"]()
    configured_data_dir = source_globals["get_cli_setting"]("paths", "data_dir", None)
    if configured_data_dir is None:
        configured_data_dir = source_globals["get_cli_setting"](
            "Paths", "data_dir", None
        )
    if not configured_data_dir:
        configured_data_dir = custom_user_db_base_dir(
            source_globals["get_cli_setting"]("database", "USER_DB_BASE_DIR", None)
        )
    if configured_data_dir:
        candidates = (
            source_globals["lexical_path"](configured_data_dir) / user_folder,
        )
        entries: tuple[Path, ...] = ()
        # Expanded, not as written: a relative value follows the working dir.
        base = str(candidates[0].parent)
    else:
        conventional = source_globals["_default_base_data_dir"]()
        fallback = (
            conventional.parents[2] / source_globals["_DEFAULT_DATA_FALLBACK_DIRECTORY"]
        )
        candidates = (conventional / user_folder, fallback / user_folder)
        entries = (
            conventional,
            fallback,
            conventional.parents[2]
            / source_globals["profile_paths"].DATA_ROOT_LOCK_NAME,
        )
        base = str(conventional)
    key = (
        source_globals["_CONFIG_CACHE"],
        source_globals["_CONFIG_GENERATION"],
        source_globals["_CONFIG_CACHE_SOURCE"],
        user_folder,
        base,
    )
    paths = (*(p for c in candidates for p in _chain(c)), *entries)
    return key, tuple(dict.fromkeys(paths))


class IncompatiblePreviewError(ValueError):
    """The selected store requires its matching retained preview build."""


_GUIDANCE = (
    "incompatible_unmerged_preview: Retain this database, its captures, and any "
    "SQLite coordination sidecars. "
    "Use its matching build on an isolated retained copy, or retain it for a "
    "separately reviewed conversion. Select a compatible native profile."
)


def _existing_preview_target(path: str | Path):
    """Distinguish native missing targets from failed or unsafe inspections."""
    if isinstance(path, str) and path == ":memory:":
        return None
    selected = lexical_path(path)
    try:
        identity = os.stat(selected, follow_symlinks=False)
    except FileNotFoundError:
        for suffix in ("-wal", "-shm", "-journal"):
            try:
                os.stat(Path(str(selected) + suffix), follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ValueError("preview_preflight_orphaned_sidecar") from None
        return None
    return selected, identity


def _reject_preview_connection(connection, family, deadline):
    """Inspect only fixed schema names/stamps in one bounded live read snapshot.

    Every ordinary open of these stores runs this check, so callers allow 60 s:
    a busy computer must not fail startup. Lock waits keep their own 5 s limit.
    """
    if family not in {"chat", "workspaces", "runs"}:
        raise ValueError("preview_preflight_family_invalid")
    connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError("preview_preflight_deadline")
        connection.execute("BEGIN")
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_schema WHERE type='table' AND name IN "
                "('mobile_consolidation_batches','mobile_import_authority_holds',"
                "'console_command_receipts','schema_version','db_schema_version')"
            )
        }
        mobile = bool(
            names & {"mobile_consolidation_batches", "mobile_import_authority_holds"}
        )
        commands = family == "runs" and "console_command_receipts" in names
        if not mobile and not commands:
            return
        if family == "chat" and "db_schema_version" in names:
            rows = connection.execute(
                "SELECT version FROM db_schema_version WHERE schema_name='rag_char_chat_schema' LIMIT 2"
            ).fetchall()
            version = rows[0][0] if len(rows) == 1 else None
        elif family != "chat" and "schema_version" in names:
            version = connection.execute(
                "SELECT MAX(version) FROM schema_version"
            ).fetchone()[0]
        else:
            version = None
        minimum = {"chat": 101, "workspaces": 16, "runs": 33 if mobile else 32}[family]
        if type(version) is not int or version < minimum:
            raise IncompatiblePreviewError(_GUIDANCE)
    except sqlite3.OperationalError as error:
        if time.monotonic() >= deadline:
            raise TimeoutError("preview_preflight_deadline") from error
        raise
    finally:
        connection.set_progress_handler(None, 0)


def _open_runs_history(db_path: str | Path) -> sqlite3.Connection:
    """Open existing Runs history for the native read-only repository."""
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    return connect_private_sqlite(
        "db.agent_runs.read",
        db_path,
        read_only=True,
        must_exist=True,
        check_same_thread=False,
    )


def _reject_incompatible_runs_preview(db_path: str | Path) -> None:
    """Read the selected runs schema before loading the repository owner."""
    from tldw_chatbook.DB.private_sqlite import connect_private_sqlite

    target = _existing_preview_target(db_path)
    if target is None:
        return
    selected, identity = target
    deadline = time.monotonic() + 60.0
    connection = connect_private_sqlite(
        "db.agent_runs.read",
        selected,
        read_only=True,
        must_exist=True,
        immutable=False,
        expected_identity=identity,
        operation_deadline=deadline,
        timeout=5.0,
    )
    try:
        _reject_preview_connection(connection, "runs", deadline)
    finally:
        connection.close()


def reject_incompatible_console_stores(
    chat_path: str | Path,
    workspace_path: str | Path,
    run_path: str | Path,
) -> None:
    """Preflight all actual selected stores before any coordinated owner upgrade."""
    chat = _existing_preview_target(chat_path)
    if chat is not None:
        from tldw_chatbook.DB.ChaChaNotes_DB import _reject_incompatible_preview_target as reject_chat

        reject_chat(*chat)

    workspaces = _existing_preview_target(workspace_path)
    if workspaces is not None:
        from tldw_chatbook.DB.Workspace_DB import _reject_incompatible_preview_target as reject_workspaces

        reject_workspaces(*workspaces)

    _reject_incompatible_runs_preview(run_path)
