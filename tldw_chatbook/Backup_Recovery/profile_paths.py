"""Canonical path selection; no bootstrap, service imports or filesystem writes.

Relative custom paths retain the application's cwd interpretation. XDG_DATA_HOME
is intentionally ignored: honoring it here would silently select a different profile.
"""

from __future__ import annotations

import itertools
import re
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
    return Path(os.path.abspath(os.path.expanduser(str(value))))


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


def data_dir_setting(config: Mapping[str, object]) -> object:
    """``data_dir`` as spelled: ``[paths]`` first, then the legacy ``[Paths]``."""
    selected = setting(config, "paths", "data_dir")
    return setting(config, "Paths", "data_dir") if selected is None else selected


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
