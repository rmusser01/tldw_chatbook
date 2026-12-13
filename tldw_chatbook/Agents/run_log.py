"""Segmented, append-only run log writer.

Impure by design (filesystem + config). Path resolution reuses the file
tools' own chain -- ``allowed_file_roots`` -> ``is_within`` ->
``is_sensitive_path`` -- so this writer can never become a path-validation
bypass. See the design spec §3.3, §7, §8, §9.2. The one exception is the Raw
CLI's own run-log directory, which agent tools are refused entirely: the
writer checks that directory without that one refusal
(``sensitive_paths.app_private_run_log_context``, TASK-44940).

Those checks name paths. What the writer then creates and writes, it creates
and opens relative to directories it holds open, refusing a link at every
step, so a link swapped in after a check is never followed
(``run_log_tree``, TASK-44941; Windows keeps a documented by-path fallback).
"""

from __future__ import annotations

import fnmatch
import inspect
import os
import threading
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Callable, ContextManager

from loguru import logger

from . import run_log_tree
from .run_log_format import RunLogRecord, encode_record

#: F3 (Qodo #3): CLAUDE.md mandates "env vars -> config.toml -> defaults",
#: but `_setting` below previously never consulted the environment at all.
#: Named ``TLDW_AGENTS_<KEY>`` to match this repo's existing per-setting
#: override convention -- e.g. ``TLDW_CONSOLE_LLAMA_CPP_BASE_URL`` in
#: UI/Screens/chat_screen.py is ``TLDW_`` + the config SECTION
#: (``console``) + the key. The ``[agents]`` section name gives the middle
#: segment here.
_ENV_PREFIX = "TLDW_AGENTS_"
_ENV_TRUE = {"1", "true", "yes", "on"}
_ENV_FALSE = {"0", "false", "no", "off"}

#: Directory created inside the resolved root, in BOTH the sandbox-fallback
#: and the bound-workspace case: `bind()` always dots this name
#: (`.agent-runs`) before creating it. `_is_hidden_within`
#: (`Tools/file_operation_tools.py`) excludes any dot-prefixed path
#: component from `glob_files`/`grep_files`/`read_file`, so a sub-agent --
#: which inherits its parent's tool allow-list -- can never reach the
#: parent's run log through those tools, regardless of which root (the
#: sandbox, or a bound workspace folder) the log happened to land under.
#:
#: History (TASK-1270, 2026-07-28): this was originally a conditional --
#: dotted only under the sandbox fallback, undotted for a bound workspace
#: folder. The sandbox-only dotting was a real, reviewed fix for a
#: sub-agent log-disclosure bug (a child could `grep_files` its parent's
#: log and extract secrets). Staying undotted for a bound workspace folder
#: was CORRECT when that decision was made: at the time,
#: `glob_files`/`grep_files` globbed `_tool_sandbox_root()` alone and could
#: not reach a workspace folder root at all, so undotted there cost
#: nothing and bought the log user-visibility inside the user's own
#: project. TASK-850 ("Scope glob_files and grep_files to workspace folder
#: roots") invalidated that premise: both tools now resolve every root
#: `allowed_file_roots()` returns, so an undotted workspace-folder log
#: became reachable by a sub-agent through them -- the exact disclosure
#: the sandbox-fallback dotting was meant to prevent, reopened for the
#: workspace case by an unrelated change. TASK-1270 reproduced this with a
#: planted secret (`Tests/Agents/test_run_log_workspace_isolation.py`) and
#: closed it by dotting the name unconditionally, deleting the
#: sandbox-vs-workspace conditional (and the `_root_kind` side channel it
#: depended on) entirely: the security property must not depend on which
#: root was chosen, nor on what the generic file tools happen to search
#: this month -- a uniform rule cannot rot the way that conditional did.
#:
#: What this does NOT give up: a dotted directory is still an ORDINARY
#: directory to the user -- `ls -a` lists it, editors show it, it is fully
#: diffable and keepable in the user's own repository. It is hidden only
#: from this app's own sandboxed file tools, which is precisely the
#: point. `search_run_log`'s own reader (`run_log_search.load_records`) is
#: unaffected either way: it globs `log_dir` directly and never routes
#: through `validate_path`/`_is_hidden_within`, which is what rejects a
#: hidden path component.
DEFAULT_DIR_NAME = "agent-runs"
DEFAULT_SEGMENT_BYTES = 4_000_000
DEFAULT_MAX_RECORD_BYTES = 1_000_000
MANIFEST_NAME = "MANIFEST"


def _env_override(key: str) -> str | None:
    """Read ``TLDW_AGENTS_<KEY>`` from the environment, or ``None`` if unset.

    F3 (Qodo #3): the highest-priority tier below an explicit constructor
    argument (CLAUDE.md: "env vars -> config.toml -> defaults"). Only a
    non-empty string counts as "set" -- an env var present but blank falls
    through to the TOML/default tiers, same as an unset one.

    Args:
        key: Key name within the ``[agents]`` section (e.g. ``run_log_dir_name``).

    Returns:
        The raw environment string, or ``None`` when not set to a
        non-empty value.
    """
    value = os.environ.get(f"{_ENV_PREFIX}{key.upper()}")
    return value if value not in (None, "") else None


def _parse_env_bool(raw: str, key: str, default: bool) -> bool:
    """Parse an env-var override for a boolean ``[agents]`` setting.

    Args:
        raw: The raw environment string (already confirmed non-empty).
        key: Setting key, named in the warning on an unrecognised value.
        default: Value returned when ``raw`` cannot be parsed as a boolean.

    Returns:
        ``True``/``False`` for a recognised token (case-insensitive
        ``1``/``true``/``yes``/``on`` or ``0``/``false``/``no``/``off``),
        else ``default``.
    """
    lowered = raw.strip().lower()
    if lowered in _ENV_TRUE:
        return True
    if lowered in _ENV_FALSE:
        return False
    logger.warning(
        f"run log: TLDW_AGENTS_{key.upper()}={raw!r} is not a recognised "
        f"boolean; using default"
    )
    return default


def setting(key: str, default):
    """Read one ``[agents]`` config key: env var, then TOML, then default.

    F3 (Qodo #3): CLAUDE.md's documented priority is "env vars ->
    config.toml -> defaults", but this previously skipped the env tier
    entirely. An explicit constructor argument on ``RunLogWriter`` (see
    ``__init__``) short-circuits this function altogether and is therefore
    still the highest-priority override overall -- this only fixes the
    ordering of the two tiers BELOW that.

    Args:
        key: Key name within the ``[agents]`` section.
        default: Value returned when unset or unreadable.

    Returns:
        The env override (boolean-parsed when ``default`` is a ``bool``,
        else the raw string) when set; otherwise the configured TOML value;
        otherwise ``default``.
    """
    env_value = _env_override(key)
    if env_value is not None:
        if isinstance(default, bool):
            return _parse_env_bool(env_value, key, default)
        return env_value
    try:
        from tldw_chatbook.config import get_cli_setting

        value = get_cli_setting("agents", key, default)
    except Exception:
        return default
    return default if value is None else value


_setting = setting  # alias: tests patch run_log._setting, which this module's own callers read


def _coerce_dir_name(value, default: str) -> str:
    """Coerce dir_name defensively into a single, safe path COMPONENT.

    F1 (Qodo #1, PR #1066 review ruling): ``dir_name`` is configurable
    (``[agents] run_log_dir_name`` or an explicit constructor argument) and
    therefore untrusted like any config value, and it is joined directly
    onto the resolved log root (``root / dir_name`` in ``bind()``) --
    pathlib's ``/`` operator REPLACES the whole path outright when the
    right-hand side is absolute, so an unvalidated value could silently
    redirect the log tree entirely rather than merely fail the later
    containment check. This rejects a separator, ``.``/``..``, an absolute
    form, or an empty/whitespace-only value UP FRONT and falls back to
    ``default`` (logged at warning) so a bad config value degrades to
    "log under the default name" rather than "logging silently disabled" --
    a config typo should not be able to kill a crash-durability feature.
    ``bind()``'s existing ``allowed_file_roots`` -> ``is_within``
    containment check on the ASSEMBLED path remains as defense in depth
    (it is what actually matters for ``run_id``, which is not vetted here).

    Deliberately NOT routed through ``Utils/path_validation.validate_path``:
    that function raises "Access to hidden files/directories is not
    allowed" on any hidden (dotted) path component, and ``bind()``
    intentionally dots this directory UNCONDITIONALLY (TASK-1270: both
    under the sandbox fallback and for a bound workspace folder) -- a
    real, reviewed fix for a sub-agent log-disclosure bug (a child could
    ``grep_files``/``glob_files`` its parent's log and extract secrets;
    see the module-level comment above ``DEFAULT_DIR_NAME``). Routing
    through ``validate_path`` would reject ``.agent-runs`` outright and
    disable logging in the DEFAULT configuration -- do not "fix" this by
    reaching for that function.

    Args:
        value: Value to coerce (from explicit arg or config).
        default: Default value if coercion fails.

    Returns:
        A safe, single-path-component directory name, or ``default``.
    """
    try:
        s = str(value).strip()
        if not s:
            raise ValueError("empty dir_name")
        if "/" in s or "\\" in s:
            raise ValueError(f"dir_name contains a path separator: {s!r}")
        if s in (".", ".."):
            raise ValueError(f"dir_name is a path-traversal segment: {s!r}")
        if Path(s).is_absolute():
            raise ValueError(f"dir_name is absolute: {s!r}")
    except Exception:
        logger.opt(exception=True).warning("run log: invalid dir_name, using default")
        return default
    return s


def _coerce_positive_int(value, default: int, name: str) -> int:
    """Coerce to positive int defensively: non-numeric, zero, or negative falls back to default.

    Args:
        value: Value to coerce (from explicit arg or config).
        default: Default value if coercion fails.
        name: Parameter name for logging (e.g., "segment_bytes").

    Returns:
        A positive integer, or ``default``.
    """
    try:
        val = int(value)
        if val <= 0:
            raise ValueError(f"non-positive {name}")
        return val
    except Exception:
        logger.opt(exception=True).warning(f"run log: invalid {name}, using default")
        return default


def configured_max_record_bytes() -> int:
    """Return the currently configured ``[agents] run_log_max_record_bytes``.

    Review finding E (PR #1082): the writer has no enforced UPPER bound on
    this setting (only ``_coerce_positive_int``'s "must be positive" floor)
    -- a user who raises it can legitimately store records larger than the
    Console's "read the full result" viewer used to render
    (``ConsoleAgentBridge.load_run_log_text``'s old fixed 2,000,000-char
    ``format_results`` window). This is the shared read of that same
    setting, so the viewer can size its own window to always cover a
    record the CURRENT config allows the writer to store, instead of
    leaving an unreachable "Use offset=N to continue" marker behind (that
    marker is for ``search_run_log``'s interactive paging, which the
    static viewer has no way to act on).

    Returns:
        The configured value, coerced the same way ``RunLogWriter.__init__``
        coerces it (falls back to ``DEFAULT_MAX_RECORD_BYTES`` for a
        non-positive or unparsable value).
    """
    configured = _setting("run_log_max_record_bytes", DEFAULT_MAX_RECORD_BYTES)
    return _coerce_positive_int(
        configured, DEFAULT_MAX_RECORD_BYTES, "max_record_bytes"
    )


def _validate_run_id_path_component(run_id: str) -> str | None:
    """Validate ``run_id`` as a single, safe path COMPONENT.

    Review finding F (PR #1082, ruling PARTIAL-ACCEPT): the run-log path is
    deliberately NOT routed through ``Utils/path_validation.validate_path``
    -- that helper rejects any hidden (dotted) path component outright,
    which would make the sandbox-fallback/TASK-1270 ``.agent-runs``
    directory unreadable by design (see ``_coerce_dir_name``'s docstring
    for the full rationale, which still applies here unchanged). What IS a
    real gap: ``resolve_existing_log_dir`` joins a CALLER-supplied
    ``run_id`` onto the resolved root without validating that component at
    all -- unlike ``RunLogWriter.bind()``, which has its own
    ``is_within(run_dir, root)`` containment check as defense in depth
    (see ``_coerce_dir_name``'s "Deliberately NOT routed..." paragraph).
    A path separator, ``..``, or an absolute value in ``run_id`` could
    otherwise redirect the read (pathlib's ``/`` operator REPLACES the
    whole path outright when the right-hand side is absolute -- the same
    hazard ``_coerce_dir_name`` guards against for ``dir_name``).

    Mirrors ``_coerce_dir_name``'s checks, but returns ``None`` on failure
    instead of falling back to a default -- there is no sensible default
    run id to substitute; the caller must fail closed (treat it as "no log
    for this id") rather than raise into the Console rail.

    Args:
        run_id: The candidate run id (arbitrary caller input -- from the
            Console rail's drill-in state or a resumed conversation's
            durable run record).

    Returns:
        ``run_id`` unchanged when it is a safe single path component,
        else ``None``.
    """
    try:
        s = str(run_id).strip()
        if not s:
            raise ValueError("empty run_id")
        if "/" in s or "\\" in s:
            raise ValueError(f"run_id contains a path separator: {s!r}")
        if s in (".", ".."):
            raise ValueError(f"run_id is a path-traversal segment: {s!r}")
        if Path(s).is_absolute():
            raise ValueError(f"run_id is absolute: {s!r}")
    except Exception:
        logger.warning("run log: rejected invalid run_id for log lookup")
        return None
    return s


def resolve_log_root(
    *,
    sandbox_root: Path | None = None,
    workspace_id: str | None = None,
) -> Path | None:
    """Return the directory the log tree is created under, or ``None``.

    Prefers the run's first read-write workspace folder root so the log is
    a user-visible artifact; falls back to the tool sandbox root when no
    such folder is bound. Any failure resolves to ``None`` (logging off)
    rather than to a wider or unvalidated location.

    TASK-1270: this used to also report, via a thread-local side channel,
    whether the call resolved via the sandbox fallback -- ``bind()`` read
    that back to decide whether to dot the log directory name. Since
    ``bind()`` now dots the name unconditionally regardless of which root
    this function chose (see the comment above ``DEFAULT_DIR_NAME``), that
    side channel had no remaining purpose and was removed. The return
    value is a bare ``Path | None``, exactly as before.

    Args:
        sandbox_root: Optional explicit fallback root. When omitted, preserve
            the non-Console global sandbox behavior.
        workspace_id: Optional live Workspace scope used to resolve writable
            explicit folder bindings before the fallback root.

    Returns:
        The chosen root directory, or ``None`` when none is usable.
    """
    try:
        from tldw_chatbook.Tools.file_operation_tools import _tool_sandbox_root
        from tldw_chatbook.Tools.workspace_file_roots import (
            allowed_file_roots,
            run_workspace,
        )

        sandbox = (
            Path(sandbox_root).resolve()
            if sandbox_root is not None
            else _tool_sandbox_root()
        )
        workspace_scope = (
            run_workspace(workspace_id) if workspace_id is not None else nullcontext()
        )
        with workspace_scope:
            roots = allowed_file_roots(write=True, sandbox_root=sandbox)
    except Exception as exc:
        logger.warning(
            "run log: cannot resolve any root category={}",
            exc.__class__.__name__,
        )
        return None
    if not roots:
        return None
    # allowed_file_roots returns (sandbox, *workspace_folders); prefer a
    # bound workspace folder, fall back to the sandbox. Which branch fires
    # no longer affects the log directory's NAME (TASK-1270) -- only which
    # root it is created under.
    for candidate in roots[1:]:
        return candidate
    return roots[0]


def resolve_existing_log_dir(
    run_id: str,
    *,
    root: Path | None = None,
) -> Path | None:
    """Locate an already-written run log directory for ``run_id``, if any.

    TASK-870: the Console's "read the full result" affordance needs to
    check, for an ARBITRARY (possibly long-finished, possibly from a prior
    process) run, whether a log exists at all -- distinct from
    ``RunLogWriter.log_dir``, which only ever answers that question for the
    ONE run tree a given writer instance is currently bound to. This is the
    read-only counterpart to ``RunLogWriter.bind()``: it resolves the same
    root via ``resolve_log_root()`` and tries both directory-name
    candidates ``bind()`` can produce as of THIS task -- undotted, and
    dotted under the sandbox-fallback naming (see ``bind()``'s own
    "Final-review CRITICAL 2" comment) -- without creating anything.

    TASK-1270 (PR #1071, open as of this writing) changes ``bind()`` to dot
    the directory UNCONDITIONALLY -- the undotted workspace-folder case let
    a sub-agent ``grep_files`` its parent's log, the same disclosure CRITICAL
    2 already closed for the sandbox-fallback case. Once #1071 merges, no
    run will ever write to the undotted candidate again; it is kept here
    ONLY so a log written before that merge stays discoverable. This is a
    known, deliberate backward-compatibility case, not a live write path --
    do not "helpfully" reintroduce undotted writes anywhere to match it.

    Deliberately NOT routed through ``Utils/path_validation.validate_path``:
    that rejects any hidden (dotted) path component outright, which would
    make the sandbox-fallback ``.agent-runs`` case unreadable by design --
    see ``_coerce_dir_name``'s own docstring for the same point. ``run_id``
    itself IS validated as a path component (review finding F,
    ``_validate_run_id_path_component``) before being joined onto the
    resolved root -- unlike ``bind()``, this read path had no containment
    check on the caller-supplied id at all until this fix.

    Args:
        run_id: The run's id (matches ``RunLogRecord.run_id`` and the
            ``AgentRunsDB`` run id -- ``AgentService._run_one`` binds the
            writer to this same id via ``self.db.create_run()``'s return
            value).
        root: Optional explicit confinement root. When supplied, global
            Workspace and sandbox discovery is never consulted.

    Returns:
        The run's log directory when it exists and holds at least one
        segment file, else ``None`` -- including when no root can be
        resolved at all (logging off, or nothing in ``allowed_file_roots``),
        or when ``run_id`` fails path-component validation (a separator,
        ``..``, an absolute value, or empty/whitespace).
    """
    safe_run_id = _validate_run_id_path_component(run_id)
    if safe_run_id is None:
        return None
    resolved_root = Path(root).resolve() if root is not None else resolve_log_root()
    if resolved_root is None:
        return None
    configured = _setting("run_log_dir_name", DEFAULT_DIR_NAME)
    dir_name = _coerce_dir_name(configured, DEFAULT_DIR_NAME)
    for candidate_dir_name in (dir_name, f".{dir_name}"):
        run_dir = resolved_root / candidate_dir_name / safe_run_id
        try:
            if run_dir.is_dir() and any(run_dir.glob("logs.*.txt")):
                return run_dir
        except OSError:
            continue
    return None


class RunLogRecordNumber(int):
    """A record number that also reports whether the LOG capped this record.

    F7 (Qodo #7): a caller following a truncation trailer's pointer needs to
    know whether the pointed-at record is itself complete -- ``append()``
    already knows this (it is the same comparison that decides whether to
    set ``truncated_from`` on the record), but plumbing it back to
    ``agent_runtime._truncate_tool_result`` without this class would mean
    either changing ``append()``'s / ``LoopDeps.on_record``'s return shape
    (which ``test_on_record_returns_the_assigned_record_number`` pins as a
    plain ``int``) or adding a whole new ``LoopDeps`` callable for one
    boolean. Subclassing ``int`` instead means every existing caller --
    equality, comparison, ``%06d`` formatting, ``isinstance(x, int)``,
    hashing/set membership -- sees no difference at all, while a caller that
    knows to look can read ``.truncated``. Callers that don't know about
    this class read it exactly like a plain ``int`` and are unaffected.
    """

    truncated: bool

    def __new__(cls, value: int, *, truncated: bool) -> "RunLogRecordNumber":
        obj = super().__new__(cls, value)
        obj.truncated = truncated
        return obj


class RunLogWriter:
    """Appends records for ONE run tree to a segmented log.

    Constructed unbound (the run id does not exist until ``_run_one`` calls
    ``create_run``), then bound once by the primary run. Child runs share
    the instance, and therefore the record counter, so parent and child
    record numbers can never collide.
    """

    def __init__(
        self,
        *,
        dir_name: str | None = None,
        segment_bytes: int | None = None,
        max_record_bytes: int | None = None,
        root: Path | None = None,
        access_scope: Callable[[], ContextManager[Path]] | None = None,
        on_bound: Callable[[str, Path], None] | None = None,
        app_private: bool = False,
    ) -> None:
        """Build an UNBOUND writer. Explicit args override ``[agents]`` config.

        Args:
            dir_name: Directory name; defaults to ``[agents] run_log_dir_name``.
            segment_bytes: Roll threshold; defaults to
                ``[agents] run_log_segment_bytes``.
            max_record_bytes: Per-record ceiling; defaults to
                ``[agents] run_log_max_record_bytes``.
            root: Optional explicit confinement root. When supplied, global
                workspace/sandbox resolution is never consulted.
            access_scope: Optional context manager factory required around
                every filesystem access.
            on_bound: Optional callback receiving the primary run id and
                resolved confinement root after a successful bind.
            app_private: Bind only into the Raw CLI's app-private run-log
                directory, which agent tools are refused; any other base
                leaves the writer inactive before anything is created
                (TASK-44940).
        """
        # Coerce dir_name defensively using shared helper.
        if dir_name is not None:
            self._dir_name = _coerce_dir_name(dir_name, DEFAULT_DIR_NAME)
        else:
            configured = _setting("run_log_dir_name", DEFAULT_DIR_NAME)
            self._dir_name = _coerce_dir_name(configured, DEFAULT_DIR_NAME)

        # Coerce segment_bytes defensively using shared helper.
        if segment_bytes is not None:
            self._segment_bytes = _coerce_positive_int(
                segment_bytes, DEFAULT_SEGMENT_BYTES, "segment_bytes"
            )
        else:
            configured = _setting("run_log_segment_bytes", DEFAULT_SEGMENT_BYTES)
            self._segment_bytes = _coerce_positive_int(
                configured, DEFAULT_SEGMENT_BYTES, "segment_bytes"
            )

        # Coerce max_record_bytes defensively using shared helper.
        if max_record_bytes is not None:
            self._max_record_bytes = _coerce_positive_int(
                max_record_bytes, DEFAULT_MAX_RECORD_BYTES, "max_record_bytes"
            )
        else:
            self._max_record_bytes = configured_max_record_bytes()

        self._lock = threading.Lock()
        self._explicit_root = Path(root).resolve() if root is not None else None
        self._access_scope = access_scope or nullcontext
        self._on_bound = on_bound
        self._counter = 0
        self._segment_index = 1
        self._segment_size = 0
        # TASK-44940: set by bind() for the Raw CLI's app-private directory,
        # whose run directories and files are created owner-only.
        self._owner_only = False
        self._require_app_private = app_private
        # TASK-44941: the bound root/base/run chain and the directory
        # identities pinned at bind; every write walks it again.
        self._tree: run_log_tree.BoundTree | None = None
        self._active = False
        self._bind_attempted = (
            False  # Track whether bind() was called, success or failure
        )
        self.log_dir: Path | None = None

    @property
    def is_active(self) -> bool:
        """Whether records are currently being written.

        Returns:
            ``True`` once ``bind()`` has successfully activated the writer
            (root resolved, directory created); ``False`` before ``bind()``
            is called, after a failed bind (disabled config, unresolvable
            root, or a directory-creation failure), or once a later write
            failure has deactivated it (see ``append()``).
        """
        return self._active

    def bind(self, run_id: str) -> None:
        """Bind to ``run_id`` and create its directory. Idempotent.

        Args:
            run_id: The PRIMARY run's id. Later calls are ignored so a
                child run never rebinds its parent's writer.
        """
        if self._bind_attempted:
            return
        self._bind_attempted = True

        if not _setting("run_log_enabled", True):
            self._active = False
            return
        try:
            from .native_source_storage import console_writer_source

            source = console_writer_source(self)
            with self._access_scope():
                if source is not None:
                    source.check_storage()
                self._bind_under_scope(run_id)
        except Exception as exc:
            logger.warning(
                "run log: access scope unavailable; logging disabled category={}",
                exc.__class__.__name__,
            )
            self._active = False

    def _bind_under_scope(self, run_id: str) -> None:
        """Create the run directory while the caller holds file authority."""
        root = self._explicit_root or resolve_log_root()
        if root is None:
            self._active = False
            return
        dir_name = self._dir_name
        legacy_dir_name: str | None = None
        if not dir_name.startswith("."):
            # TASK-1270: dotted UNCONDITIONALLY -- in both the
            # sandbox-fallback and the bound-workspace case. See the
            # module-level comment above `DEFAULT_DIR_NAME` for the full
            # history: this used to depend on WHICH root `resolve_log_root`
            # picked (a conditional that was correct when written and
            # silently stopped being true when TASK-850 changed
            # `glob_files`/`grep_files`'s reach). The security property
            # must not depend on which root was chosen, nor on what the
            # generic file tools happen to search this month -- a uniform
            # rule cannot rot the way that conditional did. Dotting here
            # does not break OUR OWN reader: `search_run_log` ->
            # `run_log_search.load_records` globs this directory directly
            # and never routes through `validate_path`/`_is_hidden_within`
            # -- it only removes the directory from what
            # `glob_files`/`grep_files`/`read_file` can see, which is
            # exactly the intent.
            #
            # The dotting above only governs FUTURE writes. An install that
            # ran an earlier version already has an UNDOTTED
            # `<root>/<dir_name>` tree of historical run logs on disk --
            # remember the pre-dot name so it can be migrated below, once
            # `base` (the dotted target) is known.
            legacy_dir_name = dir_name
            dir_name = f".{dir_name}"
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(root):
            from tldw_chatbook.Tools import file_operation_tools as path_tools
            from tldw_chatbook.Tools.file_operation_tools import (
                _IS_WITHIN_ORIGINAL,
                is_within,
            )
            from tldw_chatbook.Utils import sensitive_paths
            from tldw_chatbook.Utils.sensitive_paths import (
                _IS_SENSITIVE_PATH_ORIGINAL,
                _RESOLVE_SENSITIVE_CONTEXT_ORIGINAL,
                resolve_sensitive_context,
            )

            writer_class, writer_methods = _RUN_LOG_PATH_WRITER_ORIGINAL
            callback_records = (
                (is_within, _IS_WITHIN_ORIGINAL),
                (path_tools.is_sensitive_path, _IS_SENSITIVE_PATH_ORIGINAL),
                (resolve_sensitive_context, _RESOLVE_SENSITIVE_CONTEXT_ORIGINAL),
            )

            def can_share_context():
                return (
                    type(self) is writer_class
                    and writer_class.__getattribute__ is object.__getattribute__
                    and all(
                        inspect.getattr_static(self, name, None) is function
                        and function.__code__ is code
                        and function.__defaults__ is defaults
                        for name, function, code, defaults in writer_methods
                    )
                    and path_tools.is_sensitive_path is callback_records[1][0]
                    and sensitive_paths.resolve_sensitive_context is resolve_sensitive_context
                    and all(
                        callback is original
                        and callback.__code__ is code
                        and callback.__defaults__ is defaults
                        for callback, (original, code, defaults) in callback_records
                    )
                )

            context_kwargs = (
                {"context": resolve_sensitive_context()} if can_share_context() else {}
            )
            base = root / dir_name
            # TASK-44940: agent tools are refused the whole Raw CLI run-log
            # directory. This writer is the app itself, so it checks that one
            # directory against the agent rule without that carve-out; any
            # other base keeps the agent rule unchanged.
            private_context = sensitive_paths.app_private_run_log_context(
                base, context_kwargs.get("context")
            )
            self._owner_only = private_context is not None
            if self._require_app_private and not self._owner_only:
                logger.warning(
                    "run log: base is not the app-private run-log directory; "
                    "logging disabled"
                )
                self._active = False
                return

            def check_kwargs():
                if private_context is not None:
                    return {"context": private_context}
                return context_kwargs if can_share_context() else {}

            # Verify containment before creating any directories. `is_within`
            # resolves links, so a linked `base` inside the root would pass
            # it; never create or write anything through a link.
            if base.is_symlink() or not is_within(base, root, **check_kwargs()):
                logger.warning("run log: base directory escapes root; logging disabled")
                self._active = False
                return
            if legacy_dir_name is not None:
                # Best-effort, self-contained (never raises): see
                # `_migrate_legacy_dir` for the full upgrade-safety policy.
                self._migrate_legacy_dir(root, legacy_dir_name, base)
            # TASK-44941: the checks name paths, and anything that can write
            # in the root can swap a link in after them. So the root is held
            # open and each directory under it is created and opened relative
            # to its held parent, refusing a link at every step
            # (`run_log_tree`). Owner-only for the Raw CLI's directory
            # (TASK-44940): its runs hold exact command text and output.
            opener = _owner_only_opener if self._owner_only else None
            file_mode = 0o600 if self._owner_only else 0o666
            run_dir = base / run_id
            try:
                with ExitStack() as held:
                    root_dir = held.enter_context(run_log_tree.held_root(root))
                    base_dir = held.enter_context(
                        run_log_tree.child_directory(
                            root_dir, dir_name, create_mode=0o777
                        )
                    )
                    # Created only if absent: writing into a user's repository
                    # is itself a mutation.
                    run_log_tree.create_new_text(
                        base_dir, ".gitignore", "*\n", opener=opener, mode=file_mode
                    )
                    # Verify containment of run_dir before creating it; a
                    # run id must name one directory (TASK-44941).
                    if (
                        run_dir.is_symlink()
                        or not is_within(run_dir, root, **check_kwargs())
                        or not run_log_tree.is_single_component(run_id)
                    ):
                        logger.warning(
                            "run log: run directory escapes root; logging disabled"
                        )
                        self._active = False
                        return
                    run_held = held.enter_context(
                        run_log_tree.child_directory(
                            base_dir,
                            run_id,
                            create_mode=0o700 if self._owner_only else 0o777,
                        )
                    )
                    tree = run_log_tree.BoundTree(
                        root, dir_name, run_id, base_dir.identity, run_held.identity
                    )
            except run_log_tree.RunLogPathChanged:
                logger.warning(
                    "run log: a log directory is a link or was replaced; "
                    "logging disabled"
                )
                self._active = False
                return
            self._tree = tree
            from .native_source_storage import console_writer_source

            source = console_writer_source(self)
            if source is not None:
                source.writer_bound(self, run_id, root, run_dir)
            self.log_dir = run_dir
            self._active = True
            if self._on_bound is not None:
                try:
                    self._on_bound(run_id, root)
                except Exception as exc:  # noqa: BLE001 -- observers never break logging
                    logger.debug(
                        "run log: on_bound callback failed category={}",
                        exc.__class__.__name__,
                    )

    def _migrate_legacy_dir(self, root: Path, legacy_name: str, dotted: Path) -> None:
        """Move a pre-TASK-1270 undotted log tree under its dotted name.

        TASK-1270 stopped the disclosure for FUTURE writes by dotting the
        log directory unconditionally, but an install that ran an earlier
        version already has an UNDOTTED ``root / legacy_name`` tree full of
        historical run logs on disk. After upgrading, a sub-agent with
        inherited ``glob_files``/``grep_files`` access could still read
        every one of them, since ``_is_hidden_within`` only excludes
        dot-prefixed components -- the vulnerability would otherwise persist
        for exactly the users who have the most history. This runs once per
        ``bind()`` (itself idempotent per writer via ``_bind_attempted``,
        called once per run) and is cheap on every call after the first: an
        install migrates at most once per (root, dir_name) pair -- once the
        legacy directory is gone (the common case, a single rename), every
        later bind pays only one ``Path.is_dir()`` check and returns
        immediately. Nothing here scans or re-walks on ``append()``.

        Policy, in priority order (matches the module's own failure-mode
        conventions):

        1. Never destroys user data. This moves records; it never deletes
           one. The one ``rmdir`` below only ever removes an already-EMPTY
           legacy directory husk, never its contents.
        2. Whichever legacy records get moved stop being reachable through
           the generic file tools, because they land under ``dotted`` and
           ``_is_hidden_within`` then excludes them, exactly like a
           freshly-written record.
        3. Two shapes are handled explicitly:
           - Only the legacy directory exists (``dotted`` absent): a single
             atomic ``rename`` moves the whole tree -- including any stray
             top-level file such as the legacy ``.gitignore`` -- in one
             step.
           - Both exist (an install that has run both before and after this
             fix): merge entry-by-entry. Run directories are keyed by
             ``uuid4`` run ids, so a same-name collision is not expected in
             practice, but this NEVER overwrites -- a colliding entry is
             skipped and logged, and both copies are left exactly as they
             were, deliberately preferring "one entry stays reachable via
             the legacy tools" over any risk of silently merging two
             unrelated runs' logs or losing either one.
        4. Never raises into an agent run. Any failure -- permissions, a
           partial move, a locked file -- is caught here, logged once at
           warning, and left for a later bind to retry; the caller (bind())
           proceeds to create/use ``dotted`` regardless, so THIS run's own
           logging keeps working even when the historical migration did
           not complete.

        Args:
            root: The resolved log root (sandbox or bound workspace folder)
                that both ``legacy`` and ``dotted`` live directly under.
            legacy_name: The pre-dot directory name (e.g. ``"agent-runs"``).
            dotted: The dotted target directory (e.g. ``root / ".agent-runs"``).
        """
        legacy = root / legacy_name
        try:
            # A link would move or merge whatever it points at.
            if legacy.is_symlink() or dotted.is_symlink() or not legacy.is_dir():
                return
            from tldw_chatbook.Tools.file_operation_tools import is_within

            if not is_within(legacy, root):
                # Refuse to touch anything outside root -- matches bind()'s
                # own containment discipline for `base`/`run_dir` above.
                return
            # TASK-44941: everything below acts relative to held directories,
            # so a link swapped in for `legacy` or `dotted` after the checks
            # above is never listed, moved or merged through (a link raises,
            # and the outer handler leaves the migration for a later bind).
            with ExitStack() as held:
                root_dir = held.enter_context(run_log_tree.held_root(root))
                legacy_dir = held.enter_context(
                    run_log_tree.child_directory(root_dir, legacy_name)
                )
                if not run_log_tree.entry_exists(root_dir, dotted.name):
                    # Nothing to collide with: one atomic rename moves the
                    # whole tree, including any stray files, in a single
                    # step. `rename` moves an entry, never what a link names.
                    run_log_tree.rename_entry(
                        root_dir, legacy_name, root_dir, dotted.name
                    )
                    logger.info(
                        f"run log: migrated legacy log directory {legacy} -> {dotted}"
                    )
                    return
                dotted_dir = held.enter_context(
                    run_log_tree.child_directory(root_dir, dotted.name)
                )
                # Both exist: merge entry-by-entry, never overwriting.
                moved = 0
                skipped = 0
                for name in run_log_tree.names(legacy_dir):
                    entry = legacy / name
                    target = dotted / name
                    if run_log_tree.entry_exists(dotted_dir, name):
                        skipped += 1
                        logger.warning(
                            f"run log: legacy migration skipped {entry.name!r} "
                            f"-- {target} already exists; leaving the legacy "
                            f"copy at {entry} in place rather than overwriting"
                        )
                        continue
                    run_log_tree.rename_entry(legacy_dir, name, dotted_dir, name)
                    moved += 1
                logger.info(
                    f"run log: merged legacy log directory {legacy} into "
                    f"{dotted} ({moved} moved, {skipped} skipped)"
                )
                # Remove the legacy directory only once it is genuinely
                # empty -- a skipped entry deliberately leaves it non-empty,
                # and `rmdir` only ever removes an empty directory, never
                # contents (nor what a link names).
                try:
                    run_log_tree.remove_empty_directory(root_dir, legacy_name)
                except OSError:
                    pass
        except Exception as exc:
            logger.warning(
                "run log: legacy directory migration failed; historical "
                "logs may remain reachable until a future run retries category={}",
                exc.__class__.__name__,
            )

    def _segment_path(self) -> Path:
        assert self.log_dir is not None
        return self.log_dir / f"logs.{self._segment_index:04d}.txt"

    def _write_bytes(self, path: Path, payload: bytes, *, sync: bool = False) -> None:
        """Append ``payload`` to ``path``.

        ``flush()`` on every record survives a process crash. ``fsync`` is
        reserved for segment rolls and run end (``sync=True``): calling it
        per record into a user's project directory is wasteful.

        TASK-44941: ``path`` is a file directly in the bound run directory.
        The root, log and run directories are walked again without following
        a link and checked against the directories pinned at bind, and the
        file is opened relative to the held run directory without following
        a link (``run_log_tree.append_bytes``). A link, a replaced directory
        or a hard-linked file deactivates the writer and raises before a
        byte is written.

        Args:
            path: Target file, opened in append-binary mode.
            payload: Bytes to append.
            sync: Whether to force an ``fsync`` after flushing.

        Raises:
            ValueError: ``path`` is not a file in the bound run directory.
            OSError: The write failed or was refused.
        """
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        tree = self._tree
        if tree is None or path.parent != tree.run_path:
            raise ValueError("run log: write outside the bound run directory")
        with acquire_storage(path):
            opener = _owner_only_opener if self._owner_only else None
            try:
                run_log_tree.append_bytes(
                    tree,
                    path.name,
                    payload,
                    sync=sync,
                    opener=opener,
                    mode=0o600 if self._owner_only else 0o666,
                )
            except run_log_tree.RunLogPathChanged:
                self._active = False
                raise

    def append(
        self,
        *,
        run_id: str,
        kind: str,
        type: str,
        content: str,
        tool: str = "",
        status: str = "",
        call_id: str = "",
    ) -> int | None:
        """Append one record while holding the configured file authority.

        Args:
            run_id: Identifier of the parent or child run.
            kind: Run kind, such as ``primary`` or ``subagent``.
            type: Record type, such as ``model``, ``tool_result``, or ``error``.
            content: Full record content before the configured byte cap.
            tool: Tool name when the record describes a tool operation.
            status: Tool or run status when applicable.
            call_id: Provider tool-call identifier when applicable.

        Returns:
            The assigned record number, or ``None`` when logging is inactive
            or file authority cannot be acquired.
        """
        if not self._active or self.log_dir is None:
            return None
        try:
            from .native_source_storage import console_writer_source

            source = console_writer_source(self)
            with self._access_scope():
                if source is not None:
                    source.check_storage()
                return self._append_under_scope(
                    run_id=run_id,
                    kind=kind,
                    type=type,
                    content=content,
                    tool=tool,
                    status=status,
                    call_id=call_id,
                )
        except Exception as exc:
            logger.warning(
                "run log: access scope unavailable; logging disabled category={}",
                exc.__class__.__name__,
            )
            self._active = False
            return None

    def _append_under_scope(
        self,
        *,
        run_id: str,
        kind: str,
        type: str,
        content: str,
        tool: str = "",
        status: str = "",
        call_id: str = "",
    ) -> int | None:
        """Append one record after the caller acquires file authority.

        Args:
            run_id: Id of the run this record belongs to (parent or child).
            kind: ``primary`` or ``subagent``.
            type: ``model``, ``tool_call``, ``tool_result``, ``spawn``, or ``error``.
            content: Full, untruncated text.
            tool: Tool name, when applicable.
            status: ``ok`` / ``error``, when applicable.
            call_id: Provider ``tool_call_id``, when applicable.

        Returns:
            The assigned record number as a ``RunLogRecordNumber`` (a plain
            ``int`` for every purpose -- equality, formatting, hashing --
            plus a ``.truncated`` attribute reporting whether THIS record's
            content exceeded ``run_log_max_record_bytes`` and was cut), or
            ``None`` when the writer is inactive or the write failed. Never
            raises.
        """
        if not self._active or self.log_dir is None:
            return None
        from tldw_chatbook.Backup_Recovery.storage_admission import acquire_storage

        with acquire_storage(self.log_dir):
            with self._lock:
                truncated_from = 0
                body = content.encode("utf-8")
                if len(body) > self._max_record_bytes:
                    truncated_from = len(body)
                    # Cut on a character boundary, then re-encode.
                    body = body[: self._max_record_bytes]
                    content = body.decode("utf-8", "ignore")
                self._counter += 1
                record = RunLogRecord(
                    number=self._counter,
                    run_id=run_id,
                    kind=kind,
                    type=type,
                    ts=_now_iso(),
                    content=content,
                    tool=tool,
                    status=status,
                    call_id=call_id,
                    truncated_from=truncated_from,
                )
                payload = encode_record(record)
                # Roll BEFORE writing: a record must never span segments, or
                # bytes=-exact parsing (which assumes one file) breaks.
                if self._segment_size and self._segment_size + len(payload) > (
                    self._segment_bytes
                ):
                    try:
                        # fsync the segment being retired; it will not be
                        # appended to again.
                        self._write_bytes(self._segment_path(), b"", sync=True)
                    except Exception as exc:  # noqa: BLE001 — durability is best-effort
                        logger.warning(
                            "run log: segment fsync failed category={}",
                            exc.__class__.__name__,
                        )
                    self._segment_index += 1
                    self._segment_size = 0
                try:
                    self._write_bytes(self._segment_path(), payload)
                except Exception as exc:
                    logger.warning(
                        "run log: append failed; logging disabled for this run category={}",
                        exc.__class__.__name__,
                    )
                    self._active = False
                    return None
                self._segment_size += len(payload)
                return RunLogRecordNumber(record.number, truncated=bool(truncated_from))

    def write_manifest(self, metadata: dict) -> None:
        """Write run-level metadata while holding configured file authority."""
        if self.log_dir is None:
            return
        try:
            from .native_source_storage import console_writer_source

            source = console_writer_source(self)
            with self._access_scope():
                if source is not None:
                    source.check_storage()
                self._write_manifest_under_scope(metadata)
        except Exception as exc:
            logger.warning(
                "run log: access scope unavailable; logging disabled category={}",
                exc.__class__.__name__,
            )
            self._active = False

    def _write_manifest_under_scope(self, metadata: dict) -> None:
        """Write run-level convenience metadata. Never raises.

        The manifest is deliberately NOT load-bearing: segment discovery is
        glob + sort (``run_log_search.load_records``), so a crashed run that
        never reaches this call is still fully readable.

        Args:
            metadata: Run-level fields (model, budget, status, supersession).
        """
        if self.log_dir is None:
            return
        import json

        payload = dict(metadata)
        try:
            tree = self._tree
            if tree is None:
                raise ValueError("run log: no bound run directory")
            # Listed through the same held, pinned walk as every write
            # (TASK-44941), never through a link.
            with run_log_tree.held_run_directory(tree) as run:
                names = run_log_tree.names(run)
            payload["segments"] = sorted(
                name for name in names if fnmatch.fnmatchcase(name, "logs.*.txt")
            )
            payload["record_count"] = self._counter
            self._write_bytes(
                self.log_dir / MANIFEST_NAME,
                json.dumps(payload, indent=2, default=str).encode("utf-8"),
                sync=True,
            )
        except Exception as exc:  # noqa: BLE001 — convenience metadata only
            if isinstance(exc, run_log_tree.RunLogPathChanged):
                self._active = False
            logger.warning(
                "run log: manifest write failed category={}",
                exc.__class__.__name__,
            )

    def close(self) -> None:
        """Flush the final segment while holding configured file authority."""
        if not self._active or self.log_dir is None:
            return
        try:
            from .native_source_storage import console_writer_source

            source = console_writer_source(self)
            with self._access_scope():
                if source is not None:
                    source.check_storage()
                self._close_under_scope()
        except Exception as exc:
            logger.warning(
                "run log: access scope unavailable; logging disabled category={}",
                exc.__class__.__name__,
            )
            self._active = False

    def _close_under_scope(self) -> None:
        """Flush the final segment to disk. Idempotent and always safe."""
        if not self._active or self.log_dir is None:
            return
        try:
            self._write_bytes(self._segment_path(), b"", sync=True)
        except Exception as exc:  # noqa: BLE001 — best-effort durability
            logger.warning(
                "run log: final fsync failed category={}",
                exc.__class__.__name__,
            )


# Concrete stock callbacks reached by bind, append and finalization.
_RUN_LOG_PATH_WRITER_ORIGINAL = (
    RunLogWriter,
    tuple(
        (name, function, function.__code__, function.__defaults__)
        for name in (
            "__init__",
            "bind",
            "_bind_under_scope",
            "_migrate_legacy_dir",
            "append",
            "_append_under_scope",
            "_segment_path",
            "_write_bytes",
            "write_manifest",
            "_write_manifest_under_scope",
            "close",
            "_close_under_scope",
        )
        for function in (RunLogWriter.__dict__[name],)
    ),
)


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _owner_only_opener(path, flags: int) -> int:
    """``open()`` opener that creates a file owner-only (0600, TASK-44940)."""
    return os.open(path, flags, 0o600)


# Definition-time originals for the finite stock run-log availability read.
_RUN_LOG_PROBE_SOURCE = (
    globals(),
    __file__,
    __spec__,
    getattr(__spec__, "origin", None),
    (
        *(
            (globals(), name, globals()[name])
            for name in (
                "resolve_existing_log_dir",
                "resolve_log_root",
                "_validate_run_id_path_component",
                "_setting",
                "_env_override",
                "_coerce_dir_name",
            )
        ),
    ),
    tuple(
        (
            function,
            function.__code__,
            function.__globals__,
            function.__defaults__,
            function.__kwdefaults__,
            tuple((function.__kwdefaults__ or {}).items()),
            function.__closure__,
            tuple((cell, cell.cell_contents) for cell in function.__closure__ or ()),
            vars(function).get("__wrapped__"),
        )
        for _owner, _name, descriptor in (
            *(
                (globals(), name, globals()[name])
                for name in (
                    "resolve_existing_log_dir",
                    "resolve_log_root",
                    "_validate_run_id_path_component",
                    "_setting",
                    "_env_override",
                    "_coerce_dir_name",
                )
            ),
        )
        if callable(descriptor) or isinstance(descriptor, (staticmethod, classmethod))
        for outer in (
            descriptor.__func__
            if isinstance(descriptor, (staticmethod, classmethod))
            else descriptor,
        )
        if hasattr(outer, "__code__")
        for function in (
            outer,
            *((outer.__wrapped__,) if hasattr(outer, "__wrapped__") else ()),
            *(
                (outer.__wrapped__.__wrapped__,)
                if hasattr(outer, "__wrapped__")
                and hasattr(outer.__wrapped__, "__wrapped__")
                else ()
            ),
        )
    ),
)
