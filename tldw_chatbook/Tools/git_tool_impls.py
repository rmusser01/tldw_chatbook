"""Sync ``run_git`` wrapper + repository preparation for the read-only git tools.

Ported from tldw_server's
tldw_Server_API/app/core/MCP_unified/modules/implementations/git_module.py
@ 5605b9d9906322c2e6b5342b48c391ae674d315e
(https://github.com/rmusser01/tldw_server, GPL-3.0-only).

``run_git`` (argv validation, sanitized environment, bounded output reads)
is a near-verbatim sync port of ``AsyncGitCommandRunner`` (reference
:120-297). The async ``_communicate_bounded``/``_read_bounded_stream`` pair
becomes a Popen + reader-thread bounded read loop so output is killed AT the
cap rather than fully buffered — ``subprocess.run(capture_output=True)``
would let a runaway ``git log`` buffer unbounded memory before the 1 MB cap
applies, so capture-then-truncate is deliberately NOT used.

``prepare_repository`` adapts the reference's ``_prepare_repository``
(:1134+) to the chatbook shape: confinement via ``resolve_workspace_path``,
sync ``run_git``, and ``LocalToolError`` (shared model-actionable error)
instead of the reference's ``_GitToolError``. Deviations from the reference
(deliberate, per the phase-3b-ii plan):

1. A timeout raises ``LocalToolError("git command timed out ...")`` instead
   of returning a result with ``timed_out=True`` (the field is kept on
   ``GitCommandResult`` for shape fidelity with the reference).
2. ``GitCommandResult.duration_ms`` is dropped; truncation is surfaced with
   a human-readable marker appended to the affected stream.
3. The repo root must be the workspace root or INSIDE it; a repo root above
   the workspace root is refused (the reference's ``_path_inside`` rule,
   :2062-2063), so the model cannot read repo state outside confinement.

The tool cores (``git_status``/``git_branches``/``git_log``/``git_diff``/
``git_blame``) are sync adaptations of the reference's ``_execute_status``
(:570), ``_execute_branches`` (:621), ``_execute_log`` (:831),
``_execute_diff`` (:709) + ``_run_diff_command`` (:1049-1080 — the
``--no-ext-diff``/``--no-textconv``/``--no-color`` machine-safe flags are
ported), and ``_execute_blame`` (:892), returning plain text for the agent
provider instead of the reference's structured dicts. Disclosed deviations
from the reference (deliberate, per the phase-3b-ii plan):

(a) ``git_diff`` adds ``commit_range`` and ``stat`` modes the reference
    does not have; the reference's third ``working_tree`` scope is omitted
    (``staged=False`` maps to ``unstaged``, ``staged=True`` to ``staged``).
    ``commit_range`` is regex-validated (``^[A-Za-z0-9._/~^-]+$``) before
    entering argv to keep the fixed-argv guarantee meaningful.
(b) ``git_log`` defaults ``count=20`` (the reference has no default — an
    absent limit falls back to its max-100); both clamp to 1..100.
(c) ``_parse_blame_header`` accepts 3-field headers (``sha orig final``),
    not just 4-field group headers: git emits 3-field headers for the
    remaining lines of a commit group, and the reference's 4-field minimum
    silently drops those lines.
(d) ``git_blame``'s ``-L`` range is optional (the reference always passes
    one); the range is capped at ``GIT_BLAME_MAX_LINES`` lines.

TASK-19632 adds one thing the reference has no equivalent of: these tools
enumerate a repository on the model's behalf, so ``path`` being optional
meant no candidate ever reached the sensitive-path denylist and
``git_diff`` returned ``~/.ssh/id_rsa``'s CONTENT from a CLEAN worktree.
The fix constrains git's INPUT rather than filtering its OUTPUT -- see
``_denylist_pathspecs`` for the mechanism and ``Utils/sensitive_paths.py``
for why that direction was chosen. Two properties of pathspecs are
load-bearing there and are easy to lose in a later edit: an exclude-only
pathspec list applies to the whole tree (no positive pathspec is needed),
and pathspec MAGIC is honoured after ``--``, so every pathspec built here
carries explicit magic -- ``:(literal)`` for the one that SCOPES output,
``:(exclude,literal,icase)``/``:(exclude,glob,icase)`` for the ones that
DENY from it. The ``icase`` asymmetry is deliberate; see
``_literal_pathspec`` and ``_denylist_pathspecs``.
"""

from __future__ import annotations

import contextlib
import os
import queue
import re
import signal
import subprocess
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tldw_chatbook.Tools.local_tool_impls import (
    LocalToolError,
    _folded_exclusions,
    _is_relative_sensitive_path,
    _relative_target_is_safe,
    resolve_workspace_path,
)
from tldw_chatbook.Utils.path_validation import fold_path_part
from tldw_chatbook.Utils.sensitive_paths import (
    SensitiveExclusion,
    SensitivePathContext,
    is_sensitive_path,
    resolve_sensitive_context,
    sensitive_exclusions_under,
)

GIT_TIMEOUT_SECONDS = 30.0
GIT_MAX_OUTPUT_BYTES = 1_000_000
REPOSITORY_DISCOVERY_TIMEOUT_SECONDS = 5.0
GIT_TRUNCATED_MARKER = "\n...[output truncated]"

_ALLOWED_GIT_SUBCOMMANDS = frozenset(
    {
        "--version",
        "blame",
        "branch",
        "diff",
        "log",
        "ls-files",
        "rev-parse",
        "status",
    }
)


@dataclass(frozen=True, slots=True)
class GitCommandResult:
    """Result returned by :func:`run_git` (sync port of the reference's)."""

    argv: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False


def _git_environment() -> dict[str, str]:
    env: dict[str, str] = {}
    path_value = os.environ.get("PATH")
    if path_value:
        env["PATH"] = path_value
    for key in ("SYSTEMROOT", "WINDIR"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    # Built from scratch, so ambient GIT_*_PATHSPECS never reaches git --
    # and nothing here may ever ADD one. TASK-16801's lesson recommends
    # `GIT_LITERAL_PATHSPECS=1` as blanket hardening for git argv; it is
    # incompatible with this module's denylist exclusions and fails
    # SILENTLY, not loudly: under it, `:(exclude,literal)<path>` is taken
    # as a literal FILENAME, matches nothing, and every `git_diff` /
    # `git_status` returns "(no changes)" / "(working tree clean)" with
    # exit 0 (verified on git 2.39). The per-pathspec `:(literal)` magic
    # in `_literal_pathspec` is this module's equivalent, and it composes
    # with exclusions instead of disabling them.
    env.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_PAGER": "cat",
            "GIT_EXTERNAL_DIFF": "",
            "GIT_CONFIG_COUNT": "4",
            "GIT_CONFIG_KEY_0": "core.fsmonitor",
            "GIT_CONFIG_VALUE_0": "false",
            "GIT_CONFIG_KEY_1": "core.hooksPath",
            "GIT_CONFIG_VALUE_1": os.devnull,
            "GIT_CONFIG_KEY_2": "gc.auto",
            "GIT_CONFIG_VALUE_2": "0",
            "GIT_CONFIG_KEY_3": "maintenance.auto",
            "GIT_CONFIG_VALUE_3": "false",
        }
    )
    return env


_DISALLOWED_GIT_CONFIG_PATTERN = (
    r"^(filter\..*\.(clean|process|smudge)|remote\..*\.promisor|extensions\.partialclone)$"
)


def _check_safe_git_config(
    cwd: Path,
    *,
    executable: Path | None = None,
    own_process_group: bool = True,
    timeout: float = REPOSITORY_DISCOVERY_TIMEOUT_SECONDS,
) -> None:
    """Reject repos configuring filter drivers or partial-clone promisors."""
    result = _run_git_bytes(
        [
            "git",
            "config",
            "--includes",
            "--null",
            "--name-only",
            "--get-regexp",
            _DISALLOWED_GIT_CONFIG_PATTERN,
        ],
        cwd=cwd,
        executable=executable,
        own_process_group=own_process_group,
        timeout=timeout,
        extra_env={"LC_ALL": "C"},
    )
    if result.returncode not in (0, 1):
        raise LocalToolError(
            "git repository configuration could not be verified; refusing"
        )
    names = [name for name in result.stdout.split(b"\0") if name]
    if any(not name.startswith(b"filter.") for name in names):
        raise LocalToolError(
            "git repository configures disallowed partial-clone/promisor settings (history_unavailable); refusing"
        )
    if names:
        raise LocalToolError(
            "git repository configures disallowed filter settings; refusing"
        )


def _extract_subcommand_and_validate_globals(argv: list[str]) -> str | None:
    index = 1
    while index < len(argv):
        value = argv[index]
        if value == "--version":
            if len(argv) != 2:
                raise LocalToolError("git global option --version must be used alone")
            return value
        if value == "--no-pager":
            index += 1
            continue
        if value.startswith("-"):
            raise LocalToolError(f"git global option is not allowlisted: {value}")
        return value
    return None


def _validate_argv(argv: list[str]) -> None:
    if not argv or argv[0] != "git":
        raise LocalToolError("git runner only executes git commands")
    subcommand = _extract_subcommand_and_validate_globals(argv)
    if subcommand is None:
        raise LocalToolError("git requires a subcommand (e.g. status, diff, log)")
    if subcommand not in _ALLOWED_GIT_SUBCOMMANDS:
        raise LocalToolError(f"git subcommand is not allowlisted: {subcommand}")


def _read_bounded_stream(stream, max_output_bytes: int) -> tuple[bytes, bool]:
    """Read a stream until EOF or the byte cap; report cap hits."""
    output = bytearray()
    while len(output) <= max_output_bytes:
        read_size = min(8192, max_output_bytes + 1 - len(output))
        chunk = stream.read(read_size)
        if not chunk:
            return bytes(output), False
        output.extend(chunk)
        if len(output) > max_output_bytes:
            return bytes(output[:max_output_bytes]), True
    return bytes(output[:max_output_bytes]), True


@dataclass(frozen=True, slots=True)
class GitBytesResult:
    """Internal bounded bytes; a failed stream is never successful empty output."""

    returncode: int
    stdout: bytes
    stderr: bytes
    truncated: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def run_git(
    argv: list[str],
    *,
    cwd: Path | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
    timeout: float = GIT_TIMEOUT_SECONDS,
    max_output_bytes: int = GIT_MAX_OUTPUT_BYTES,
) -> GitCommandResult:
    """Preserve the allowlisted public text API over the bounded byte runner."""
    _validate_argv(argv)
    subcommand = _extract_subcommand_and_validate_globals(argv)
    if cwd is not None and subcommand not in ("--version", "rev-parse") and cwd.exists():
        _check_safe_git_config(
            cwd,
            executable=executable,
            own_process_group=own_process_group,
            timeout=min(float(timeout), REPOSITORY_DISCOVERY_TIMEOUT_SECONDS),
        )
    result = _run_git_bytes(
        argv,
        cwd=cwd,
        executable=executable,
        own_process_group=own_process_group,
        timeout=timeout,
        max_output_bytes=max_output_bytes,
    )
    return GitCommandResult(
        argv=list(argv),
        returncode=result.returncode,
        stdout=result.stdout.decode("utf-8", errors="replace")
        + (
            GIT_TRUNCATED_MARKER if result.truncated and result.stdout_truncated else ""
        ),
        stderr=result.stderr.decode("utf-8", errors="replace")
        + (
            GIT_TRUNCATED_MARKER if result.truncated and result.stderr_truncated else ""
        ),
        truncated=result.truncated,
    )


def _git_on_path() -> Path | None:
    """Git from the fully qualified ``PATH`` entries, never the current directory.

    On Windows ``shutil.which`` searches the current directory first, which in
    the app process is the folder the app was launched from (TASK-43260). Only
    callers that pass no ``executable`` reach this: the app process's own
    repository preparation and review readers. The workspace worker, and so the
    remote worker bundle, always passes one, so this lazy import never runs
    there (inside the bundle it is rewritten into an ``ImportError`` raise).
    """
    from tldw_chatbook.Utils.path_programs import find_path_program

    found = find_path_program("git")
    return Path(found) if found is not None else None


def _run_git_bytes(
    argv: list[str],
    *,
    cwd: Path | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
    timeout: float = GIT_TIMEOUT_SECONDS,
    max_output_bytes: int = GIT_MAX_OUTPUT_BYTES,
    immutable_objects: bool = False,
    extra_env: dict[str, str] | None = None,
) -> GitBytesResult:
    """Run host-built fixed argv, preserving bytes and bounded failure signals.

    Public callers enter through run_git's allowlist. Internal object readers
    construct every flag here themselves and validate their OIDs and paths.
    """
    resolved_executable = executable or _git_on_path()
    if resolved_executable is None:
        raise LocalToolError("git is not available on this system")
    resolved_executable = resolved_executable.resolve()
    if (
        not isinstance(max_output_bytes, int)
        or isinstance(max_output_bytes, bool)
        or max_output_bytes <= 0
    ):
        max_output_bytes = GIT_MAX_OUTPUT_BYTES

    environment = _git_environment()
    if extra_env:
        environment.update(extra_env)
    if immutable_objects:
        environment.update(
            {
                "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_NO_LAZY_FETCH": "1",
                "GIT_GRAFT_FILE": os.devnull,
            }
        )
    process = subprocess.Popen(
        [str(resolved_executable), *argv[1:]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=environment,
        # Own process group so the timeout/cap kills can reap grandchildren
        # too (a bare process.kill() leaves e.g. a textconv child alive —
        # and a live grandchild holding the pipe write end would stall the
        # truncation fast-path until the full timeout).
        start_new_session=own_process_group and os.name == "posix",
    )

    results: dict[str, tuple[bytes, bool]] = {}
    read_errors: list[Exception] = []
    done: queue.Queue[tuple[str, tuple[bytes, bool]]] = queue.Queue()

    def _reader(name: str, stream) -> None:  # noqa: ANN001 - pipe reader
        try:
            done.put((name, _read_bounded_stream(stream, max_output_bytes)))
        except Exception as exc:  # a broken pipe must not become an empty tree
            read_errors.append(exc)
            done.put((name, (b"", True)))

    for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
        threading.Thread(target=_reader, args=(name, stream), daemon=True).start()

    deadline = time.monotonic() + float(timeout)
    while len(results) < 2:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _kill_process(process, own_process_group=own_process_group)
            with contextlib.suppress(Exception):
                process.wait()
            # Only argv before `--`: the pathspecs after it name excluded paths.
            shown = argv[: argv.index("--")] if "--" in argv else argv
            raise LocalToolError(
                f"git command timed out after {timeout} seconds: {list(shown)}"
            )
        try:
            name, data = done.get(timeout=min(remaining, 0.05))
        except queue.Empty:
            continue
        results[name] = data
        if data[1]:
            # Cap exceeded: kill now (the reference behaviour) instead of
            # letting the process keep producing output we will discard.
            _kill_process(process, own_process_group=own_process_group)

    with contextlib.suppress(Exception):
        process.wait(timeout=REPOSITORY_DISCOVERY_TIMEOUT_SECONDS)

    stdout_bytes, stdout_truncated = results.get("stdout", (b"", False))
    stderr_bytes, stderr_truncated = results.get("stderr", (b"", False))
    if read_errors:
        raise LocalToolError("git output read failed") from read_errors[0]
    return GitBytesResult(
        returncode=int(process.returncode if process.returncode is not None else -1),
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        truncated=stdout_truncated or stderr_truncated,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
    )


def _kill_process(process: subprocess.Popen, *, own_process_group: bool = True) -> None:
    """Kill the whole process group on POSIX; fall back to the direct child."""
    if own_process_group and os.name == "posix":
        # process was started with start_new_session=True, so its pid is
        # the group id: SIGKILL the group to reap grandchildren as well.
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(process.pid, signal.SIGKILL)
        return
    with contextlib.suppress(ProcessLookupError):
        process.kill()


#: Characters wildmatch (git's glob engine) treats as metacharacters. A
#: backslash escapes the next character, so escaping these renders a real
#: filename literally inside a ``:(exclude,glob)`` pathspec. Verified
#: against git 2.39: a container directory literally named ``co*ntainer``
#: excluded ``coXntainer/`` too until its ``*`` was escaped.
_GLOB_METACHARACTERS = "\\*?["


def _glob_escape(value: str) -> str:
    """Escape ``value`` so a ``:(...,glob)`` pathspec matches it literally."""
    return "".join(
        f"\\{char}" if char in _GLOB_METACHARACTERS else char for char in value
    )


def _literal_pathspec(relative_posix: str) -> str:
    """Render a repo-relative path as a pathspec that CANNOT carry magic.

    A pathspec is not a path. ``--`` ends git's OPTION parsing, not its
    pathspec-magic parsing, so a repository file legitimately named
    ``:(exclude)notes.txt`` -- resolved, confined and denylist-checked by
    the choke point exactly like any other filename -- inverted the scope
    of the diff it was spliced into and returned the rest of the
    repository, ``~/.ssh/id_rsa`` included (measured; TASK-19632).
    ``:(literal)`` disables magic AND wildcard interpretation for the
    remainder of the element, so the value is matched as the byte string
    it is.

    ``:(literal).`` behaves identically to a bare ``.`` (verified), so the
    repo-root case needs no special handling.

    Deliberately NOT given the ``icase`` magic the EXCLUSIONS carry. This
    pathspec SCOPES the output; theirs DENY from it, and the two fail in
    opposite directions -- exactly the asymmetry TASK-19800 records for
    ``_compare_key`` versus confinement. Folding case here would ADD files
    to what the model gets back (a ``README`` alongside the ``readme`` it
    asked for); folding it there only ever removes more.
    """
    return f":(literal){relative_posix}"


def _denylist_pathspecs(
    repo_root: Path,
    context: SensitivePathContext | None = None,
    *,
    workspace_root: Path | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    exclusions: tuple[SensitiveExclusion, ...] | None = None,
) -> tuple[str, ...]:
    """Render the sensitive-path denylist as git exclude pathspecs.

    The TASK-19632 fix, in one place. ``git_status``/``git_diff`` hand a
    whole repository to git and return what comes back, so a path the
    model never named -- ``~/.ssh/id_rsa`` under a ``$HOME``-rooted
    workspace -- never reached ``Utils/sensitive_paths.py`` at all.

    Excluding by PATHSPEC rather than filtering git's output is the
    deliberate choice: git stays the authority on what matches, and no
    unified-diff text is ever parsed to decide what to withhold -- a
    half-parsed diff is worse than none. TASK-38463 adds the folded matcher
    behind these pathspecs, because git's ``icase`` is ASCII-only:
    ``git_status`` drops denied entries from the ``-z`` records it already
    parses to render, and ``git_diff`` excludes denied stored names
    byte-exactly (``_withheld_names``). Direct callers
    recompute the live denylist on each call. The pinned helper instead
    consumes the bounded snapshot admitted by its parent before the helper
    environment is scrubbed.

    Each :class:`~tldw_chatbook.Utils.sensitive_paths.SensitiveExclusion`
    kind maps to the pathspec form that expresses exactly that rule and
    no more, which is what keeps a legitimate diff intact:

    * ``subtree``/``file`` -> ``:(exclude,literal,icase)<rel>``. Literal
      magic, so a real filename containing ``*`` excludes only itself.
    * ``direct_children`` -> ``:(exclude,glob,icase)<rel>/*``. Under
      ``glob`` magic ``*`` does not cross ``/``, so this refuses the
      container's direct child FILES and leaves its subdirectories fully
      visible -- the same distinction ``is_sensitive_path``'s own
      container rule draws (``tool_sandbox/`` stays diffable; a loose file
      beside it does not).
    * ``name`` -> ``:(exclude,glob,icase)**/<name>``, which matches at
      every depth INCLUDING the repository root (verified).

    Every one of them carries ``icase``, for the reason TASK-19800 gives
    for folding the denylist itself: macOS and Windows filesystems are
    case-insensitive by default, git records whatever spelling a path was
    added under, and a denial that misses ``.SSH/id_rsa`` because the
    denylist says ``.ssh`` is a leak. Folding an EXCLUSION only ever
    removes more from the output, so it fails in the cheap direction --
    unlike folding a scoping pathspec (see ``_literal_pathspec``) or a
    confinement check.

    An unrecognized kind raises rather than being skipped: a denial added
    to the denylist that this renderer does not understand must fail the
    call, not silently pass through.

    Args:
        repo_root: The already-resolved repository root; every pathspec
            is rendered relative to it; git resolves pathspecs against the
            process's working directory.
        context: Optional pre-resolved ``SensitivePathContext``, so one
            tool call resolves the denylist once.
        exclusions: The rules already read by ``_repo_exclusions``; when
            given, nothing is read again, so the folded matcher a caller runs
            beside these pathspecs judges the same snapshot.

    Returns:
        Exclude pathspecs, possibly empty of location-based entries but
        never empty overall (the name rule always applies). They may be
        passed as the ONLY pathspecs after ``--``: git applies an
        exclude-only list to the whole tree (verified).

    Raises:
        LocalToolError: The repository root is itself a protected path,
            or the denylist produced an exclusion kind this renderer does
            not know how to express.
    """
    if exclusions is None:
        exclusions = _repo_exclusions(
            repo_root,
            context,
            workspace_root=workspace_root,
            sensitive_exclusions=sensitive_exclusions,
        )

    specs: list[str] = []
    for kind, raw_value in exclusions:
        # TASK-37655: git matches pathspecs byte-wise and, with
        # core.precomposeunicode off, keeps a name in the normalization it was
        # created in, so each rule excludes both its NFC and NFD spellings.
        # TASK-38463: a non-ASCII rule that folds to ASCII (``Straße`` ->
        # ``strasse``) also gets that spelling: an unscoped ``git_diff`` scans
        # only non-ASCII names (``_withheld_names``), so there a stored ASCII
        # name is excluded here or not at all. (A scoped diff scans every
        # name in its scope; ``git_status`` filters every entry.) A stored
        # non-ASCII spelling these miss (non-ASCII case, mixed normalization)
        # is ``git_diff``'s scan's job.
        spellings = [unicodedata.normalize(form, raw_value) for form in ("NFC", "NFD")]
        if not raw_value.isascii() and (folded := fold_path_part(raw_value)).isascii():
            spellings.append(folded)
        for value in dict.fromkeys(spellings):
            if kind in {"subtree", "file"}:
                if not value:
                    raise LocalToolError(
                        f"repository root ({repo_root}) is a protected path; refusing"
                    )
                specs.append(f":(exclude,literal,icase){value}")
            elif kind == "direct_children":
                prefix = f"{_glob_escape(value)}/" if value else ""
                specs.append(f":(exclude,glob,icase){prefix}*")
            elif kind == "name":
                specs.append(f":(exclude,glob,icase)**/{_glob_escape(value)}")
            else:  # pragma: no cover - defensive; see the docstring
                raise LocalToolError(
                    f"unsupported sensitive-path exclusion kind: {kind!r}"
                )
    return tuple(specs)


def _repo_exclusions(
    repo_root: Path,
    context: SensitivePathContext | None,
    *,
    workspace_root: Path | None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None,
) -> tuple[SensitiveExclusion, ...]:
    """The denylist rules, relative to ``repo_root`` (live or parent-admitted)."""
    if sensitive_exclusions is None:
        return sensitive_exclusions_under(repo_root, context=context)
    if workspace_root is None:
        raise LocalToolError("workspace root is required for admitted exclusions")
    return _repo_relative_exclusions(
        Path(workspace_root).resolve(), repo_root, sensitive_exclusions
    )


#: Positive pathspecs selecting every path with a non-ASCII byte in any
#: component (TASK-38463). Only those can differ from a rule in a way git's
#: ``icase`` (ASCII-only) does not fold; a rule that folds to ASCII is
#: rendered in that spelling by ``_denylist_pathspecs`` instead.
_NON_ASCII_PATHSPECS = (":(glob)**/*[!\x01-\x7f]*", ":(glob)**/*[!\x01-\x7f]*/**")
#: Bounds on the withheld-name check: the scan's output and the bytes of the
#: pathspecs it adds. Past either, ``git_diff`` refuses rather than run with a
#: partial list.
_WITHHELD_SCAN_MAX_BYTES = 8_000_000
_WITHHELD_PATHSPEC_BUDGET = 16_000
#: ``git_diff``'s one refusal when that check cannot complete. Neutral on
#: purpose: naming excluded paths would announce that an exclusion took
#: effect (see ``git_diff``), and the post-run check can fail every time, so
#: it must not invite a retry.
_UNVERIFIED_EXCLUSIONS = "git diff output withheld: could not verify path exclusions"


def _exact_exclude_pathspec(stored: str, *, subtree: bool) -> str:
    """Exclude exactly the stored bytes of ``stored`` (``subtree``: and below).

    With ``core.precomposeunicode`` on (macOS's default) git precomposes its
    argv, so a literal NFD or mixed-normalization name is rewritten to NFC
    before it is matched and misses the stored entry (measured, git 2.39.5).
    Each non-ASCII byte therefore goes in its own bracket: wildmatch compares
    bytes, and an element that is not valid UTF-8 is left alone by the
    precomposition. The bytes are the stored ones: ``stored`` was decoded as
    UTF-8 with surrogateescape (``_withheld_names``), so it is re-encoded the
    same way, never by the filesystem encoding. Windows git does not
    precompose and its argv is UTF-16, so it gets the literal form, whose
    plain prefix already covers a subtree.
    """
    if os.name == "nt":
        return f":(exclude,literal){stored}"
    pattern = "".join(
        _glob_escape(char)
        if char.isascii()
        else "".join(
            f"[{chr(0xDC00 + byte)}]"
            for byte in char.encode("utf-8", "surrogateescape")
        )
        for char in stored
    )
    return f":(exclude,glob){pattern}{'/**' if subtree else ''}"


def _withheld_names(
    mode_args: list[str],
    pathspecs: list[str],
    exclusions: tuple[SensitiveExclusion, ...],
    *,
    scoped: bool,
    cwd: Path,
    executable: Path | None,
    own_process_group: bool,
) -> list[str]:
    """Names ``pathspecs`` let into the diff but the folded matcher denies.

    Unscoped, scans every non-ASCII name. ``scoped`` (``pathspecs`` carries
    the diff's ``path``): scans every name under that scope and nothing else,
    since git ORs positive pathspecs and the non-ASCII globs would add names
    from the whole repository. ``--no-renames``: both sides of a rename are
    listed. ``-z``: names come back as stored, unquoted. A truncated or failed
    scan refuses.
    """
    argv = [
        "git",
        "--no-pager",
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-only",
        "-z",
        *mode_args,
        "--",
        *pathspecs,
    ]
    if not scoped:
        argv.extend(_NON_ASCII_PATHSPECS)
    result = _run_git_bytes(
        argv,
        cwd=cwd,
        executable=executable,
        own_process_group=own_process_group,
        max_output_bytes=_WITHHELD_SCAN_MAX_BYTES,
    )
    if result.truncated:
        raise LocalToolError(_UNVERIFIED_EXCLUSIONS)
    if result.returncode != 0:
        gist = result.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise LocalToolError(
            f"git diff failed: {gist[0][:200] if gist else result.returncode}"
        )
    folded = _folded_exclusions(exclusions)
    names = (
        raw.decode("utf-8", "surrogateescape") for raw in result.stdout.split(b"\0")
    )
    return [
        name
        for name in dict.fromkeys(names)
        if name
        and _is_relative_sensitive_path(
            PurePosixPath(name),
            exclusions,
            is_directory=False,
            folded_exclusions=folded,
        )
    ]


def _withheld_name_pathspecs(
    names: list[str], exclusions: tuple[SensitiveExclusion, ...]
) -> list[str]:
    """Byte-exact exclusions for ``names``; a denied directory covers its files."""
    subtrees = tuple(rule for rule in exclusions if rule.kind == "subtree")
    folded_subtrees = _folded_exclusions(subtrees)
    specs: dict[str, None] = {}
    for name in names:
        parts = name.split("/")
        for depth in range(1, len(parts)):
            if _is_relative_sensitive_path(
                PurePosixPath(*parts[:depth]),
                subtrees,
                is_directory=True,
                folded_exclusions=folded_subtrees,
            ):
                specs[
                    _exact_exclude_pathspec("/".join(parts[:depth]), subtree=True)
                ] = None
                break
        else:
            specs[_exact_exclude_pathspec(name, subtree=False)] = None
    if sum(len(spec) for spec in specs) > _WITHHELD_PATHSPEC_BUDGET:
        raise LocalToolError(_UNVERIFIED_EXCLUSIONS)
    return list(specs)


def _repo_relative_exclusions(
    workspace_root: Path,
    repo_root: Path,
    exclusions: tuple[SensitiveExclusion, ...],
) -> tuple[SensitiveExclusion, ...]:
    """Translate parent-admitted workspace exclusions to repository-relative."""
    repo_parts = tuple(
        fold_path_part(part) for part in repo_root.relative_to(workspace_root).parts
    )
    translated: list[SensitiveExclusion] = []
    for exclusion in exclusions:
        if exclusion.kind == "name":
            translated.append(exclusion)
            continue
        value_parts = PurePosixPath(exclusion.value).parts if exclusion.value else ()
        folded_value = tuple(fold_path_part(part) for part in value_parts)
        if folded_value[: len(repo_parts)] == repo_parts:
            relative_parts = value_parts[len(repo_parts) :]
            translated.append(
                SensitiveExclusion(
                    exclusion.kind,
                    PurePosixPath(*relative_parts).as_posix() if relative_parts else "",
                )
            )
            continue
        if repo_parts[: len(folded_value)] != folded_value:
            continue
        if exclusion.kind in {"subtree", "file"}:
            translated.append(SensitiveExclusion(exclusion.kind, ""))
        elif exclusion.kind == "direct_children" and len(repo_parts) == len(
            folded_value
        ):
            translated.append(SensitiveExclusion("direct_children", ""))
    return tuple(translated)


def prepare_repository(
    workspace_root: Path,
    path: str = ".",
    *,
    context: SensitivePathContext | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> Path:
    """Resolve the git repo root for ``path``, confined to ``workspace_root``.

    Refuses (LocalToolError) when git is unavailable, ``path`` escapes the
    workspace, no repository is found, or the discovered repo root is ABOVE
    the workspace root (the repo root must be the workspace root or inside
    it — a workspace nested inside a repo is refused so the model cannot
    read repo state outside the confinement).

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        path: The workspace-relative (or absolute-but-confined) location to
            discover a repository from; ``"."`` (the default) discovers
            from ``workspace_root`` itself.
        context: Optional pre-resolved ``SensitivePathContext``. Passed
            through to both denylist checks this function makes (the
            ``path`` argument, via ``resolve_workspace_path``, and the
            DISCOVERED repo root below) so a caller that also needs the
            same context for e.g. ``_denylist_pathspecs`` resolves the
            ~11 config accessors behind the denylist once per tool call
            instead of once per check. ``None`` resolves fresh each time —
            still enforces the denylist, just not shared.

    Returns:
        The resolved repository root path.
    """
    if executable is None and _git_on_path() is None:
        raise LocalToolError("git is not available on this system")
    workspace_root = Path(workspace_root).resolve()
    target = _resolve_git_path(
        path,
        workspace_root,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
    )
    result = run_git(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=_git_cwd(workspace_root, target, own_process_group=own_process_group),
        executable=executable,
        own_process_group=own_process_group,
        timeout=REPOSITORY_DISCOVERY_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        gist = (result.stderr or result.stdout).strip().splitlines()
        gist_text = gist[0][:200] if gist else "unknown error"
        combined = (result.stderr + result.stdout).lower()
        if "not a git repository" in combined:
            raise LocalToolError(f"'{path}' is not a git repository: {gist_text}")
        raise LocalToolError(f"git repository discovery failed: {gist_text}")
    if result.truncated:
        raise LocalToolError("git returned truncated repository information")
    first_line = result.stdout.strip().splitlines()
    if not first_line:
        raise LocalToolError("git returned invalid repository information")
    repo_root = Path(first_line[0]).expanduser()
    if not repo_root.is_absolute():
        raise LocalToolError("git returned invalid repository information")
    repo_root = repo_root.resolve()
    if not (repo_root == workspace_root or workspace_root in repo_root.parents):
        raise LocalToolError(
            f"repository root ({repo_root}) is outside the workspace root ({workspace_root}); refusing"
        )
    # The repo root is DISCOVERED by git, not supplied by the model, so it
    # is the one path in this family the choke point never sees. Today it
    # can only be the workspace root or below it, and both are already
    # denylist-checked -- this is here so that stays true if either
    # relationship is ever relaxed: excluding denied paths from a
    # repository that is ITSELF denied would leave nothing honest to show.
    if sensitive_exclusions is None:
        repo_is_sensitive = is_sensitive_path(repo_root, context=context)
    else:
        repo_relative = repo_root.relative_to(workspace_root)
        repo_is_sensitive = not _relative_target_is_safe(
            repo_relative,
            workspace_root,
            sensitive_exclusions,
            is_directory=True,
        )
    if repo_is_sensitive:
        raise LocalToolError(
            f"repository root ({repo_root}) is a protected path; refusing"
        )
    _check_safe_git_config(
        repo_root,
        executable=executable,
        own_process_group=own_process_group,
    )
    return repo_root


# ---------------------------------------------------------------------------
# Tool cores (sync adaptations of the reference's _execute_* functions)
# ---------------------------------------------------------------------------

GIT_LOG_DEFAULT_COUNT = 20
GIT_LOG_MAX_COUNT = 100
GIT_STATUS_MAX_ENTRIES = 200
GIT_BLAME_MAX_LINES = 500

_COMMIT_RANGE_PATTERN = re.compile(r"^[A-Za-z0-9._/~^-]+$")
_EMAIL_PATTERN = re.compile(r"<[^<>\s@]+@[^<>\s@]+>|\b\S+@\S+\b")


def _stderr_gist(result: GitCommandResult) -> str:
    for line in (result.stderr or result.stdout).strip().splitlines():
        if line.strip():
            return line.strip()[:200]
    return f"exit code {result.returncode}"


def _run_git_checked(
    argv: list[str],
    *,
    subcommand: str,
    cwd: Path,
    executable: Path | None,
    own_process_group: bool,
) -> GitCommandResult:
    result = run_git(
        argv,
        cwd=cwd,
        executable=executable,
        own_process_group=own_process_group,
    )
    # A truncated result means the output cap fired and WE killed git
    # (SIGKILL -> returncode -9): that is not a git failure. Deliver the
    # bounded partial output (run_git already appended the truncation
    # marker) — that is the whole point of the bounded-read design.
    if result.returncode != 0 and not result.truncated:
        raise LocalToolError(f"git {subcommand} failed: {_stderr_gist(result)}")
    return result


def _git_cwd(
    workspace_root: Path,
    target: Path,
    *,
    own_process_group: bool,
) -> Path:
    """Return absolute compatibility cwd or helper-root-relative cwd."""
    if own_process_group:
        return target
    relative = target.relative_to(workspace_root)
    return relative if relative.parts else Path(".")


def _resolve_git_path(
    path: str,
    workspace_root: Path,
    *,
    context: SensitivePathContext | None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None,
) -> Path:
    """Resolve a Git path using either live or parent-admitted exclusions."""
    workspace_root = Path(workspace_root).resolve()
    if sensitive_exclusions is None:
        return resolve_workspace_path(path, workspace_root, context=context)
    candidate = Path(path)
    try:
        if candidate.is_absolute():
            relative = candidate.resolve().relative_to(workspace_root)
        else:
            relative = candidate
        target = workspace_root / relative
        if not _relative_target_is_safe(
            relative,
            workspace_root,
            sensitive_exclusions,
            is_directory=target.is_dir(),
        ):
            raise LocalToolError(f"path '{path}' is outside the workspace or protected")
        return target.resolve()
    except (OSError, ValueError):
        raise LocalToolError(
            f"path '{path}' is outside the workspace or protected"
        ) from None


def _repo_relative_path(
    workspace_root: Path,
    repo_root: Path,
    path: str,
    *,
    context: SensitivePathContext | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
) -> str:
    """Resolve ``path`` confined to the workspace, rendered repo-relative.

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        repo_root: The already-discovered repository root.
        path: The workspace-relative (or absolute-but-confined) path.
        context: Optional pre-resolved ``SensitivePathContext``, threaded
            through to ``resolve_workspace_path`` so a caller that has
            already resolved one for the same tool call does not pay for
            it again here.
    """
    resolved = _resolve_git_path(
        path,
        Path(workspace_root).resolve(),
        context=context,
        sensitive_exclusions=sensitive_exclusions,
    )
    try:
        relative = resolved.relative_to(repo_root)
    except ValueError:
        raise LocalToolError(
            f"path '{path}' is outside the repository root ({repo_root})"
        ) from None
    return relative.as_posix() or "."


def _prepare_for_path(
    workspace_root: Path,
    path: str | None,
    *,
    context: SensitivePathContext | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> Path:
    """Repo discovery that tolerates ``path`` being a file (uses its parent).

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        path: The workspace-relative (or absolute-but-confined) path to
            discover a repository from, or ``None`` to discover from
            ``workspace_root`` itself.
        context: Optional pre-resolved ``SensitivePathContext``, threaded
            through to every denylist check this function (and
            ``prepare_repository`` beneath it) makes, so a caller that
            resolves one per tool call — rather than letting each check
            resolve its own — pays the ~11 config-accessor cost once.
    """
    if path is None:
        return prepare_repository(
            workspace_root,
            ".",
            context=context,
            sensitive_exclusions=sensitive_exclusions,
            executable=executable,
            own_process_group=own_process_group,
        )
    resolved = _resolve_git_path(
        path,
        Path(workspace_root).resolve(),
        context=context,
        sensitive_exclusions=sensitive_exclusions,
    )
    discovery = resolved if resolved.is_dir() else resolved.parent
    relative = os.path.relpath(discovery, Path(workspace_root).resolve())
    return prepare_repository(
        workspace_root,
        relative,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )


def _sanitize_author_name(value: str) -> str:
    return " ".join(_EMAIL_PATTERN.sub("", value).split())


def _nul_records(stdout: str) -> list[str]:
    return [record for record in stdout.split("\0") if record]


def git_status(
    workspace_root: Path,
    path: str = ".",
    *,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> str:
    """Branch header + staged/unstaged/untracked/conflicted entries as text.

    Sync adaptation of the reference's ``_execute_status`` (:570): porcelain
    v2 ``-z`` output with the ``--branch`` header, parsed and rendered as
    ``category: XY path`` lines capped at ``GIT_STATUS_MAX_ENTRIES``.

    Denylisted paths are excluded by pathspec (``_denylist_pathspecs``):
    this tool named ``~/.ssh/id_rsa`` on a dirty ``$HOME``-rooted
    workspace (TASK-19632). Existence and a name are all a status entry
    carries, so excluding them is the whole refusal.

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        path: Scopes the reported entries to this path (a file or
            directory), relative to the workspace root, exactly as
            ``git_diff``/``git_log`` apply theirs. The path ALSO discovers
            which repository to report on (discovery walks up to the repo
            root from it). TASK-19874: this used to be discovery-only --
            a model narrowing to a subdirectory silently received every
            changed file in the whole repository; the argv now carries
            the path as a ``:(literal)`` positive pathspec ahead of the
            denylist exclusions, so a magic-shaped filename cannot invert
            the scope and the exclusions still apply on top (both pinned
            by tests).

    Returns:
        The branch header line, one ``category: XY path`` (or
        ``untracked: path``) line per entry up to ``GIT_STATUS_MAX_ENTRIES``,
        ``"(working tree clean)"`` when there are none, and a truncation
        note appended if the repository has more entries than the cap.
    """
    workspace_root = Path(workspace_root).resolve()
    context = None if sensitive_exclusions is not None else resolve_sensitive_context()
    repo_root = _prepare_for_path(
        workspace_root,
        path,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )
    pathspecs: list[str] = []
    if path not in (None, "."):
        # TASK-19874: the positive scoping pathspec, spelled exactly like
        # git_diff/git_log's (``_literal_pathspec`` -- ``:(literal)`` kills
        # pathspec magic, so a repository file named like a magic prefix
        # cannot invert the scope; TASK-19632's tripwire covers this call
        # site like the other two).
        pathspecs.append(
            _literal_pathspec(
                _repo_relative_path(
                    workspace_root,
                    repo_root,
                    path,
                    context=context,
                    sensitive_exclusions=sensitive_exclusions,
                )
            )
        )
    # TASK-38463: one rule snapshot backs the pathspecs and the folded filter.
    exclusions = _repo_exclusions(
        repo_root,
        context,
        workspace_root=workspace_root,
        sensitive_exclusions=sensitive_exclusions,
    )
    pathspecs.extend(_denylist_pathspecs(repo_root, exclusions=exclusions))
    result = _run_git_checked(
        [
            "git",
            "--no-pager",
            "status",
            "--porcelain=v2",
            "-z",
            "--branch",
            "--untracked-files=all",
            "--",
            *pathspecs,
        ],
        subcommand="status",
        cwd=_git_cwd(workspace_root, repo_root, own_process_group=own_process_group),
        executable=executable,
        own_process_group=own_process_group,
    )
    # TASK-38463: the pathspecs above fold ASCII case only, and git
    # precomposes argv on macOS; every entry is parsed to be rendered anyway,
    # so the folded matcher drops any spelling they missed before it counts.
    branch, entries, truncated = _parse_status_porcelain_v2(
        result.stdout,
        limit=GIT_STATUS_MAX_ENTRIES,
        exclusions=exclusions,
    )
    lines = [_format_branch_header(branch)]
    lines.extend(_format_status_entry(entry) for entry in entries)
    if not entries:
        lines.append("(working tree clean)")
    if truncated:
        lines.append("… (more entries, truncated)")
    return "\n".join(lines)


def _parse_status_porcelain_v2(
    stdout: str, *, limit: int, exclusions: tuple[SensitiveExclusion, ...] = ()
) -> tuple[dict[str, object], list[dict[str, object]], bool]:
    folded = _folded_exclusions(exclusions)
    branch: dict[str, object] = {
        "branch": None,
        "upstream": None,
        "ahead": None,
        "behind": None,
    }
    entries: list[dict[str, object]] = []
    total = 0
    for record in _nul_records(stdout):
        if record.startswith("# "):
            _parse_status_branch_header(record, branch)
            continue
        if record.startswith("! "):
            continue
        entry = _parse_status_entry(record)
        if entry is None or _is_relative_sensitive_path(
            PurePosixPath(str(entry["path"])),
            exclusions,
            is_directory=False,
            folded_exclusions=folded,
        ):
            continue
        total += 1
        if len(entries) < limit:
            entries.append(entry)
    return branch, entries, total > limit


def _parse_status_branch_header(record: str, branch: dict[str, object]) -> None:
    if record.startswith("# branch.head "):
        value = record.removeprefix("# branch.head ").strip()
        branch["branch"] = None if value == "(detached)" else value or None
        return
    if record.startswith("# branch.upstream "):
        branch["upstream"] = record.removeprefix("# branch.upstream ").strip() or None
        return
    if record.startswith("# branch.ab "):
        for part in record.removeprefix("# branch.ab ").split():
            if part.startswith("+"):
                with contextlib.suppress(ValueError):
                    branch["ahead"] = int(part[1:])
            elif part.startswith("-"):
                with contextlib.suppress(ValueError):
                    branch["behind"] = int(part[1:])


def _parse_status_entry(record: str) -> dict[str, object] | None:
    if record.startswith("? "):
        path = record[2:].strip()
        if not path:
            return None
        return {"path": path, "xy": "??", "category": "untracked"}
    if record.startswith("1 "):
        parts = record.split(" ", 8)
        if len(parts) < 9:
            return None
        return _status_entry_from_xy(parts[1], parts[8])
    if record.startswith("2 "):
        parts = record.split(" ", 9)
        if len(parts) < 10:
            return None
        return _status_entry_from_xy(parts[1], parts[9])
    if record.startswith("u "):
        parts = record.split(" ", 10)
        if len(parts) < 11 or not parts[10].strip():
            return None
        return {"path": parts[10].strip(), "xy": parts[1], "category": "conflicted"}
    return None


def _status_entry_from_xy(xy: str, path_raw: str) -> dict[str, object] | None:
    path = path_raw.strip()
    if not path or len(xy) < 2:
        return None
    staged = xy[0] not in {".", "?", "!"}
    unstaged = xy[1] not in {".", "?", "!"}
    if staged and unstaged:
        category = "staged+unstaged"
    elif staged:
        category = "staged"
    elif unstaged:
        category = "unstaged"
    else:
        category = "clean"
    return {"path": path, "xy": xy, "category": category}


def _format_branch_header(branch: dict[str, object]) -> str:
    name = branch.get("branch") or "(detached)"
    extras: list[str] = []
    if branch.get("upstream"):
        extras.append(f"upstream: {branch['upstream']}")
    if branch.get("ahead") is not None:
        extras.append(f"ahead: {branch['ahead']}")
    if branch.get("behind") is not None:
        extras.append(f"behind: {branch['behind']}")
    suffix = f" ({', '.join(extras)})" if extras else ""
    return f"branch: {name}{suffix}"


def _format_status_entry(entry: dict[str, object]) -> str:
    category = entry["category"]
    if category == "untracked":
        return f"untracked: {entry['path']}"
    return f"{category}: {entry['xy']} {entry['path']}"


def git_branches(
    workspace_root: Path,
    *,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> str:
    """Verbose branch list with the current branch marked by ``*``.

    Sync adaptation of the reference's ``_execute_branches`` (:621).
    """
    workspace_root = Path(workspace_root).resolve()
    context = None if sensitive_exclusions is not None else resolve_sensitive_context()
    repo_root = prepare_repository(
        workspace_root,
        ".",
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )
    result = _run_git_checked(
        [
            "git",
            "--no-pager",
            "branch",
            "--format=%(HEAD)%00%(refname:short)%00%(upstream:short)%00%(objectname)",
        ],
        subcommand="branch",
        cwd=_git_cwd(workspace_root, repo_root, own_process_group=own_process_group),
        executable=executable,
        own_process_group=own_process_group,
    )
    lines: list[str] = []
    for record in result.stdout.splitlines():
        if not record:
            continue
        parts = record.split("\0")
        if len(parts) < 4:
            continue
        marker, name, upstream, commit = (part.strip() for part in parts[:4])
        if not name:
            continue
        extras: list[str] = []
        if commit:
            extras.append(commit[:12])
        if upstream:
            extras.append(f"upstream: {upstream}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"* {name}{suffix}" if marker == "*" else f"  {name}{suffix}")
    return "\n".join(lines) if lines else "(no branches)"


def git_log(
    workspace_root: Path,
    *,
    count: int = GIT_LOG_DEFAULT_COUNT,
    path: str | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> str:
    """Bounded commit log, newest first; ``count`` is clamped to 1..100.

    Sync adaptation of the reference's ``_execute_log`` (:831). Deviation:
    ``count`` defaults to 20 here (the reference has no default and falls
    back to its max-100 when no limit is given).

    Deliberately NOT given the denylist exclusions ``git_status``/
    ``git_diff`` carry: the ``--format`` below emits commit metadata only
    -- no paths, no content -- so this tool was measured leaking nothing,
    and excluding denied paths here would silently drop commits from a
    legitimate history instead of protecting anything (TASK-19632). Its
    ``path`` pathspec IS rendered literally, for the same reason
    ``git_diff``'s is: the value is a model-supplied filename and a bare
    one would be parsed as pathspec magic.

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        count: Maximum number of commits to return, clamped to 1..100.
        path: When given, scopes the log to commits touching this file or
            directory (rendered as a literal pathspec — see the note
            above); ``None`` (the default) returns the log for the whole
            repository ``path`` (or ``workspace_root`` when ``path`` is
            also omitted) discovers.

    Returns:
        One ``short_hash date author: subject`` line per commit, newest
        first, or ``"(no commits)"`` when there are none.
    """
    count = min(max(int(count), 1), GIT_LOG_MAX_COUNT)
    workspace_root = Path(workspace_root).resolve()
    context = None if sensitive_exclusions is not None else resolve_sensitive_context()
    repo_root = _prepare_for_path(
        workspace_root,
        path,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )
    argv = [
        "git",
        "--no-pager",
        "log",
        "--format=%H%x1f%h%x1f%an%x1f%aI%x1f%s%x1e",
        "-n",
        str(count),
    ]
    if path is not None:
        argv.extend(
            [
                "--",
                _literal_pathspec(
                    _repo_relative_path(
                        workspace_root,
                        repo_root,
                        path,
                        context=context,
                        sensitive_exclusions=sensitive_exclusions,
                    )
                ),
            ]
        )
    result = _run_git_checked(
        argv,
        subcommand="log",
        cwd=_git_cwd(workspace_root, repo_root, own_process_group=own_process_group),
        executable=executable,
        own_process_group=own_process_group,
    )
    lines: list[str] = []
    for record in result.stdout.split("\x1e"):
        fields = record.strip("\n").split("\x1f", 4)
        if len(fields) < 5:
            continue
        _commit_hash, short_hash, author_name, author_date, subject = fields
        lines.append(
            f"{short_hash} {author_date} {_sanitize_author_name(author_name)}: {subject}"
        )
    return "\n".join(lines) if lines else "(no commits)"


def git_diff(
    workspace_root: Path,
    *,
    staged: bool = False,
    commit_range: str | None = None,
    path: str | None = None,
    stat: bool = False,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> str:
    """Unified diff of the worktree (default) or the index (``staged=True``).

    Sync adaptation of the reference's ``_execute_diff`` (:709) +
    ``_run_diff_command`` (:1049-1080 — ``--no-ext-diff``/``--no-textconv``/
    ``--no-color`` ported). Disclosed deviations: adds ``commit_range``
    (regex-validated before entering argv) and ``stat`` modes; the
    reference's third ``working_tree`` scope is omitted.

    Denylisted paths are excluded by pathspec (``_denylist_pathspecs``)
    in every mode — worktree, index and ``commit_range`` alike, since the
    leak this closes was reachable from a CLEAN worktree by reading the
    credential out of history (TASK-19632). Exclusions apply whether or
    not the caller supplied ``path``: a denylisted ``path`` is refused by
    the choke point, but the leak was in the no-``path`` case, where the
    model names nothing and git enumerates the repository.

    Nothing announces that an exclusion took effect, deliberately. The
    only honest note would state that this repository contains a protected
    path — which is the same disclosure ``stat=True``/``git_status`` were
    leaking. A model that names the path still gets a "protected path"
    refusal, which is the case where the information is actionable.

    Args:
        workspace_root: The confinement root ``path`` must resolve inside.
        staged: When True, diff the index against ``HEAD`` (``--cached``)
            instead of the worktree.
        commit_range: When given, diff across this ref/range instead of
            against the worktree or index (validated against
            ``^[A-Za-z0-9._/~^-]+$`` and refused if it starts with ``-``).
        path: When given, scopes the diff to this file or directory
            (rendered as a literal pathspec, so a magic-shaped filename is
            matched literally); ``None`` (the default) diffs the whole
            repository ``path`` (or ``workspace_root`` when ``path`` is
            also omitted) discovers.
        stat: When True, return a ``--stat`` summary instead of a unified
            patch.

    Returns:
        The unified diff (or ``--stat`` summary) text, or ``"(no
        changes)"`` when the diff is empty.
    """
    if commit_range is not None:
        # Leading-dash values are FLAGS, not refnames (git refnames cannot
        # begin with a dash). The regex alone allows "--textconv" et al.,
        # and because the range lands LAST in argv, git's
        # last-occurrence-wins would re-enable textconv/ext-diff over the
        # machine-safe --no-textconv/--no-ext-diff already present —
        # verified as a command-execution escape via a hostile repo's
        # .gitattributes diff driver. Refuse outright.
        if commit_range.startswith("-") or not _COMMIT_RANGE_PATTERN.match(
            commit_range
        ):
            raise LocalToolError(
                f"invalid commit_range {commit_range!r}: "
                "must be a ref/range matching [A-Za-z0-9._/~^-] and not start with '-'"
            )
    workspace_root = Path(workspace_root).resolve()
    context = None if sensitive_exclusions is not None else resolve_sensitive_context()
    repo_root = _prepare_for_path(
        workspace_root,
        path,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )
    argv = [
        "git",
        "--no-pager",
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-color",
    ]
    if stat:
        argv.append("--stat")
    else:
        # --unified implies patch output; combining it with --stat would
        # emit BOTH formats, so patch context is only set in patch mode.
        argv.append("--unified=3")
    mode_args = ["--cached"] if staged else []
    if commit_range is not None:
        mode_args.append(commit_range)
    argv.extend(mode_args)
    pathspecs: list[str] = []
    if path is not None:
        pathspecs.append(
            _literal_pathspec(
                _repo_relative_path(
                    workspace_root,
                    repo_root,
                    path,
                    context=context,
                    sensitive_exclusions=sensitive_exclusions,
                )
            )
        )
    # Exclusions come LAST and are never empty (the name rule always
    # applies), so `--` is always present: an exclude-only pathspec list
    # is applied to the whole tree, which is exactly the no-`path` case.
    # One rule snapshot backs these pathspecs and the scan below.
    exclusions = _repo_exclusions(
        repo_root,
        context,
        workspace_root=workspace_root,
        sensitive_exclusions=sensitive_exclusions,
    )
    pathspecs.extend(_denylist_pathspecs(repo_root, exclusions=exclusions))
    # TASK-38463: git's `icase` folds ASCII only and git precomposes argv on
    # macOS, so the pathspecs above miss a stored name that differs from a
    # rule by non-ASCII case or is in a mixed normalization. The folded
    # matcher decides: scan the names the diff would include, exclude the
    # ones it denies byte-exactly, and re-scan after the run. A name still
    # there means the file changed mid-call or git ignored the exclusion, so
    # the output is dropped (fail closed).
    cwd = _git_cwd(workspace_root, repo_root, own_process_group=own_process_group)

    def _scan() -> list[str]:
        return _withheld_names(
            mode_args,
            pathspecs,
            exclusions,
            scoped=path is not None,
            cwd=cwd,
            executable=executable,
            own_process_group=own_process_group,
        )

    pathspecs.extend(_withheld_name_pathspecs(_scan(), exclusions))
    argv.extend(["--", *pathspecs])
    result = _run_git_checked(
        argv,
        subcommand="diff",
        cwd=cwd,
        executable=executable,
        own_process_group=own_process_group,
    )
    if _scan():
        raise LocalToolError(_UNVERIFIED_EXCLUSIONS)
    return result.stdout if result.stdout.strip() else "(no changes)"


def git_blame(
    workspace_root: Path,
    path: str,
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    sensitive_exclusions: tuple[SensitiveExclusion, ...] | None = None,
    executable: Path | None = None,
    own_process_group: bool = True,
) -> str:
    """Per-line blame for ``path``; optional 1-based inclusive line range.

    Sync adaptation of the reference's ``_execute_blame`` (:892) — line
    porcelain parse — except the ``-L`` range is optional here (omitted when
    neither bound is given) and the range is capped at
    ``GIT_BLAME_MAX_LINES`` lines.
    """
    workspace_root = Path(workspace_root).resolve()
    context = None if sensitive_exclusions is not None else resolve_sensitive_context()
    resolved = _resolve_git_path(
        path,
        Path(workspace_root).resolve(),
        context=context,
        sensitive_exclusions=sensitive_exclusions,
    )
    if not resolved.is_file():
        raise LocalToolError(f"file not found: {path}")
    repo_root = _prepare_for_path(
        workspace_root,
        path,
        context=context,
        sensitive_exclusions=sensitive_exclusions,
        executable=executable,
        own_process_group=own_process_group,
    )
    try:
        repo_relative = resolved.relative_to(repo_root).as_posix()
    except ValueError:
        raise LocalToolError(
            f"path '{path}' is outside the repository root ({repo_root})"
        ) from None

    argv = [
        "git",
        "--no-pager",
        "blame",
        "--line-porcelain",
        "--no-textconv",
    ]
    if start_line is not None or end_line is not None:
        start = int(start_line) if start_line is not None else 1
        if start < 1:
            raise LocalToolError(f"start_line must be >= 1, got {start}")
        end = int(end_line) if end_line is not None else start + GIT_BLAME_MAX_LINES - 1
        if end < start:
            raise LocalToolError(f"end_line ({end}) is before start_line ({start})")
        end = min(end, start + GIT_BLAME_MAX_LINES - 1)
        argv.extend(["-L", f"{start},{end}"])
    # NOT wrapped in `:(literal)` like the diff/log pathspecs above:
    # `git blame` takes a plain PATH here, not a pathspec, and rejects
    # magic outright (`fatal: no such path ':(literal)a.txt' in HEAD`,
    # verified on git 2.39). It therefore never interprets a magic-shaped
    # filename either -- blaming a repository file literally named
    # `:(exclude)notes.txt` blames that file, checked the same way as any
    # other path: `resolve_workspace_path` above already denylist-checked
    # it, and `resolved.is_file()` means it must genuinely exist.
    argv.extend(["--", repo_relative])

    result = _run_git_checked(
        argv,
        subcommand="blame",
        cwd=_git_cwd(workspace_root, repo_root, own_process_group=own_process_group),
        executable=executable,
        own_process_group=own_process_group,
    )
    lines = [
        f"{ln}: {author}: {text}" for ln, author, text in _parse_blame(result.stdout)
    ]
    return "\n".join(lines) if lines else "(no blame output)"


def _parse_blame(stdout: str) -> list[tuple[int, str, str]]:
    """Parse ``blame --line-porcelain`` into (line_number, author, text)."""
    lines: list[tuple[int, str, str]] = []
    current: dict[str, object] | None = None
    commit_metadata: dict[str, dict[str, object]] = {}
    for raw_line in stdout.splitlines():
        if raw_line.startswith("\t"):
            if current is None:
                continue
            author = _sanitize_author_name(str(current.get("author_name") or ""))
            lines.append((int(current["line_number"]), author, raw_line[1:]))
            current = None
            continue
        header = _parse_blame_header(raw_line)
        if header is not None:
            cached = commit_metadata.get(str(header["commit"]))
            if cached:
                header.update(cached)
            current = header
            continue
        if current is None:
            continue
        if raw_line.startswith("author "):
            author_name = raw_line.removeprefix("author ")
            current["author_name"] = author_name
            commit_metadata.setdefault(str(current["commit"]), {})["author_name"] = (
                author_name
            )
    return lines


def _parse_blame_header(raw_line: str) -> dict[str, object] | None:
    # Group headers carry 4 fields (sha orig final count); subsequent headers
    # for lines of the same commit group carry only 3 (sha orig final) — the
    # reference's `len(parts) < 4` check drops those lines, so this port
    # deliberately accepts >= 3 (deviation; see module header).
    parts = raw_line.split()
    if len(parts) < 3:
        return None
    commit_hash = parts[0]
    if len(commit_hash) < 8 or not all(
        character in "0123456789abcdefABCDEF" for character in commit_hash
    ):
        return None
    with contextlib.suppress(ValueError):
        return {
            "commit": commit_hash,
            "line_number": int(parts[2]),
            "author_name": None,
        }
    return None
