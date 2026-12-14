"""One-shot local worker for reads against a user-reviewed directory identity."""

from __future__ import annotations

import json
import os
import stat
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Literal
from uuid import uuid4

from tldw_chatbook.Tools.project_index_scan_worker import (
    UnsafeCapture,
    _allowed,
    _capture_candidate_text,
    _directory,
    _safe_stat,
    file_revision,
    literal_posix_relative_path,
)
from tldw_chatbook.Tools.workspace_root_pin import (
    WorkspaceRootPinError,
    pin_workspace_root,
)
from tldw_chatbook.Tools.workspace_tool_worker import _emit, _failure, _frame
from tldw_chatbook.Tools.workspace_wire_decode import MAX_REQUEST_BYTES
from tldw_chatbook.Utils.filesystem_identity import (
    DirectoryChain,
    DirectoryIdentity,
    capture_directory_chain,
)
from tldw_chatbook.Utils.sensitive_paths import (
    SensitiveExclusion,
    sensitive_exclusions_under,
)
from tldw_chatbook.Workspaces.project_index.models import MAX_FILE_BYTES

_MAX_QUERY_CHARS = 1024
_MAX_EXCERPT_BYTES = 1024
_MAX_SCAN_SECONDS = 20.0
_CLEANUP_SECONDS = 4
_READ_LINE_LIMIT = 200
EXTERNAL_WORK_LIMITS = frozenset(
    {"byte_limit", "entry_limit", "match_limit", "output_limit", "time_limit"}
)
# The external-file tool names. The Agents tool specs and the Console's tool
# authority both read them here, below Chat (TASK-46540).
SEARCH_EXTERNAL_FILES = "search_external_files"
READ_EXTERNAL_MATCH = "read_external_match"
PROPOSE_WORKSPACE_FOLDER = "propose_workspace_folder"


@dataclass(frozen=True, slots=True)
class ExternalReadBudget:
    """Ceilings for one admitted share of the attempt's read budget."""

    entries: int = 10_000
    input_bytes: int = 32 * 1024**2
    seconds: float = _MAX_SCAN_SECONDS
    output_bytes: int = 32 * 1024
    matches: int = 100

    def __post_init__(self) -> None:
        limits = (10_000, 32 * 1024**2, _MAX_SCAN_SECONDS, 32 * 1024, 100)
        for value, limit in zip(asdict(self).values(), limits, strict=True):
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError("invalid external read ceiling")
        if any(
            type(value) is not int
            for value in (
                self.entries,
                self.input_bytes,
                self.output_bytes,
                self.matches,
            )
        ):
            raise ValueError("invalid external read ceiling")


DEFAULT_EXTERNAL_READ_BUDGET = ExternalReadBudget()


@dataclass(frozen=True, slots=True)
class ExternalFileMatch:
    relative_path: str
    revision: tuple[int, ...] = field(repr=False)
    line: int | None = None
    excerpt: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        literal_posix_relative_path(self.relative_path)
        if len(self.revision) != 6 or any(
            type(value) is not int for value in self.revision
        ):
            raise ValueError("invalid matched revision")


@dataclass(frozen=True, slots=True)
class ExternalScanResult:
    entries_visited: int = 0
    bytes_inspected: int = 0
    matches: tuple[ExternalFileMatch, ...] = ()
    partial_reason: str | None = None
    text: str = field(default="", repr=False)

    @property
    def bytes_returned(self) -> int:
        return len(self.text.encode("utf-8")) + sum(
            len(match.relative_path.encode("utf-8"))
            + len(match.excerpt.encode("utf-8"))
            for match in self.matches
        )


@dataclass(frozen=True, slots=True)
class _LocalScanRequest:
    operation_id: str
    chain: DirectoryChain = field(repr=False)
    budget: ExternalReadBudget
    exclusions: tuple[SensitiveExclusion, ...] = field(repr=False)
    query: str = field(default="", repr=False)
    mode: Literal["name", "text"] = "text"
    match: ExternalFileMatch | None = field(default=None, repr=False)
    start_line: int = 1
    line_count: int = _READ_LINE_LIMIT

    @property
    def timeout_seconds(self) -> float:
        return self.budget.seconds + _CLEANUP_SECONDS + 1

    def to_bytes(self) -> bytes:
        body = asdict(self)
        body["chain"]["canonical_root"] = str(self.chain.canonical_root)
        raw = json.dumps(body, ensure_ascii=True).encode("ascii")
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("external read request too large")
        return raw

    @classmethod
    def from_bytes(cls, raw: bytes) -> _LocalScanRequest:
        if len(raw) > MAX_REQUEST_BYTES:
            raise ValueError("external read request too large")
        body = json.loads(raw)
        chain = body.pop("chain")
        return cls(
            chain=DirectoryChain(
                Path(chain["canonical_root"]),
                tuple(
                    DirectoryIdentity(**identity) for identity in chain["identities"]
                ),
            ),
            budget=ExternalReadBudget(**body.pop("budget")),
            exclusions=tuple(
                SensitiveExclusion(*item) for item in body.pop("exclusions")
            ),
            match=_decode_match(body.pop("match")),
            **body,
        )

    def __post_init__(self) -> None:
        if self.mode not in {"name", "text"} or not isinstance(self.query, str):
            raise ValueError("invalid search query")
        if self.match is None and not 0 < len(self.query) <= _MAX_QUERY_CHARS:
            raise ValueError("invalid search query")
        if (
            type(self.start_line) is not int
            or self.start_line < 1
            or type(self.line_count) is not int
            or not 1 <= self.line_count <= _READ_LINE_LIMIT
        ):
            raise ValueError("invalid line range")


def external_file_worker_available() -> bool:
    """Require native descriptor-relative iteration and no-follow opens."""
    return bool(
        os.name == "posix"
        and os.scandir in os.supports_fd
        and os.open in os.supports_dir_fd
        and os.stat in os.supports_dir_fd
        and hasattr(os, "O_NOFOLLOW")
    )


def scan_external_files(
    chain: DirectoryChain,
    *,
    query: str,
    mode: Literal["name", "text"],
    budget: ExternalReadBudget = DEFAULT_EXTERNAL_READ_BUDGET,
    exclusions: tuple[SensitiveExclusion, ...] = (),
) -> ExternalScanResult:
    """Search one approved local folder in a physically contained worker."""
    return _run_local(
        _LocalScanRequest(
            uuid4().hex, chain, budget, exclusions, query=query, mode=mode
        )
    )


def read_external_file(
    chain: DirectoryChain,
    match: ExternalFileMatch,
    *,
    start_line: int,
    line_count: int,
    budget: ExternalReadBudget = DEFAULT_EXTERNAL_READ_BUDGET,
    exclusions: tuple[SensitiveExclusion, ...] = (),
) -> ExternalScanResult:
    """Re-read a previously observed file through the same approved root."""
    return _run_local(
        _LocalScanRequest(
            uuid4().hex,
            chain,
            budget,
            exclusions,
            match=match,
            start_line=start_line,
            line_count=line_count,
        )
    )


def _run_local(request: _LocalScanRequest) -> ExternalScanResult:
    from tldw_chatbook.Tools.workspace_tool_executor import (
        WorkspaceToolExecutionError,
        WorkspaceToolExecutor,
    )

    if not external_file_worker_available():
        raise WorkspaceToolExecutionError("external_read_unsupported")
    root = request.chain.canonical_root
    try:
        if capture_directory_chain(root) != request.chain:
            raise ValueError("root changed")
    except (OSError, ValueError):
        raise WorkspaceToolExecutionError("root_pin_failed") from None
    exclusions = tuple(
        sorted(set(request.exclusions) | set(sensitive_exclusions_under(root)))
    )
    request = replace(request, exclusions=exclusions)
    executor = WorkspaceToolExecutor(root)
    if executor.local_authority_chain != request.chain:
        raise WorkspaceToolExecutionError("root_pin_failed")
    raw = executor._execute_local_request(
        request,
        external_tool=(
            "search_external_files" if request.match is None else "read_external_match"
        ),
    )
    try:
        response = json.loads(raw)
        response["matches"] = tuple(
            _decode_match(match) for match in response["matches"]
        )
        result = ExternalScanResult(**response)
        if (
            not 0 <= result.entries_visited <= request.budget.entries
            or not 0 <= result.bytes_inspected <= request.budget.input_bytes
            or not 0 <= result.bytes_returned <= request.budget.output_bytes
            or len(result.matches) > request.budget.matches
            or capture_directory_chain(root) != request.chain
        ):
            raise ValueError("invalid worker result")
        return result
    except (TypeError, KeyError, ValueError, OSError):
        raise WorkspaceToolExecutionError("protocol_failure") from None


def _decode_match(value: dict | None) -> ExternalFileMatch | None:
    if value is None:
        return None
    return ExternalFileMatch(**{**value, "revision": tuple(value["revision"])})


def _clip(text: str, limit: int) -> str:
    return text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


class _ScanWork:
    def __init__(self, request: _LocalScanRequest, started: float) -> None:
        self.request = request
        self.deadline = started + request.budget.seconds
        self.entries = 0
        self.inspected = 0
        self.returned = 0
        self.matches: list[ExternalFileMatch] = []
        self.partial: str | None = None

    def result(self, *, text: str = "") -> ExternalScanResult:
        return ExternalScanResult(
            self.entries, self.inspected, tuple(self.matches), self.partial, text
        )

    def _charge(self, count: int) -> None:
        self.inspected += count

    def _limit(self) -> str | None:
        budget = self.request.budget
        if self.partial in EXTERNAL_WORK_LIMITS:
            return self.partial
        if time.monotonic() >= self.deadline:
            return "time_limit"
        if self.entries >= budget.entries:
            return "entry_limit"
        if len(self.matches) >= budget.matches:
            return "match_limit"
        if self.returned >= budget.output_bytes:
            return "output_limit"
        return None

    def scan(self) -> ExternalScanResult:
        pending = deque([""])
        while pending:
            directory = pending.popleft()
            if limit := self._limit():
                self.partial = limit
                break
            pending_count = len(pending)
            matches_before = len(self.matches)
            output_before = self.returned
            try:
                self._visit(directory, pending)
            except (OSError, UnsafeCapture, ValueError):
                # The descriptor exit check can reject children observed under
                # a displaced directory. Drop those observations, charging work.
                del self.matches[matches_before:]
                self.returned = output_before
                while len(pending) > pending_count:
                    pending.pop()
                self.partial = self.partial or "unavailable_files"
        return self.result()

    def _visit(self, directory: str, pending: deque[str]) -> None:
        exclusions = self.request.exclusions
        with (
            _directory(directory, exclusions, literal_posix=True) as (base, _),
            os.scandir(base) as children,
        ):
            while True:
                if limit := self._limit():
                    self.partial = limit
                    pending.clear()
                    return
                item = next(children, None)
                if item is None:
                    return
                self.entries += 1
                path = f"{directory}/{item.name}" if directory else item.name
                if not _allowed(path, exclusions, directory=True) and not _allowed(
                    path, exclusions, directory=False
                ):
                    continue
                try:
                    metadata = item.stat(follow_symlinks=False)
                    is_dir = stat.S_ISDIR(metadata.st_mode)
                    _safe_stat(metadata, directory=is_dir)
                    if _allowed(path, exclusions, directory=is_dir):
                        if is_dir:
                            pending.append(path)
                        else:
                            self._match_file(path, metadata)
                except (OSError, UnsafeCapture, ValueError):
                    self.partial = self.partial or "unavailable_files"

    def _match_file(self, path: str, metadata: os.stat_result) -> None:
        request = self.request
        revision = file_revision(metadata)
        needle = request.query.casefold()
        if request.mode == "name":
            if needle in Path(path).name.casefold():
                self._add_match(ExternalFileMatch(path, revision))
            return
        if metadata.st_size > MAX_FILE_BYTES:
            self.partial = self.partial or "unsupported_content"
            return
        if metadata.st_size > request.budget.input_bytes - self.inspected:
            self.partial = "byte_limit"
            return
        capture = _capture_candidate_text(
            path,
            request.exclusions,
            max_bytes=request.budget.input_bytes - self.inspected,
            expected_revision=revision,
            on_bytes=self._charge,
            literal_posix=True,
        )
        if capture is None:
            self.partial = self.partial or "unsupported_content"
            return
        if time.monotonic() >= self.deadline:
            self.partial = "time_limit"
            return
        for number, line in enumerate(capture.text.splitlines(), 1):
            if needle in line.casefold():
                excerpt = _clip(
                    line,
                    min(
                        max(
                            0,
                            request.budget.output_bytes
                            - self.returned
                            - len(path.encode("utf-8")),
                        ),
                        _MAX_EXCERPT_BYTES,
                    ),
                )
                self._add_match(ExternalFileMatch(path, revision, number, excerpt))
                return

    def _add_match(self, match: ExternalFileMatch) -> None:
        size = len(match.relative_path.encode("utf-8")) + len(
            match.excerpt.encode("utf-8")
        )
        if size > self.request.budget.output_bytes - self.returned:
            self.partial = "output_limit"
            return
        self.returned += size
        self.matches.append(match)

    def read(self) -> ExternalScanResult:
        request = self.request
        match = request.match
        if request.budget.seconds <= 0:
            self.partial = "time_limit"
        elif match.revision[3] > MAX_FILE_BYTES:
            self.partial = "unsupported_content"
        elif match.revision[3] > request.budget.input_bytes:
            self.partial = "byte_limit"
        else:
            try:
                capture = _capture_candidate_text(
                    match.relative_path,
                    request.exclusions,
                    max_bytes=request.budget.input_bytes,
                    expected_revision=match.revision,
                    on_bytes=self._charge,
                    literal_posix=True,
                )
            except (OSError, UnsafeCapture, ValueError):
                self.partial = "search_again"
            else:
                if capture is not None and time.monotonic() < self.deadline:
                    offset = request.start_line - 1
                    text = "\n".join(
                        capture.text.splitlines()[offset : offset + request.line_count]
                    )
                    bounded = _clip(text, request.budget.output_bytes)
                    if text != bounded:
                        self.partial = "output_limit"
                    return self.result(text=bounded)
                self.partial = (
                    "unsupported_content" if capture is None else "time_limit"
                )
        return self.result()


def _worker_main() -> int:
    """Run precisely one pinned operation. Only closed codes leave on failure."""
    started = time.monotonic()
    request_id = "unknown"
    stdout = sys.stdout.buffer
    try:
        request = _LocalScanRequest.from_bytes(
            sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
        )
        request_id = request.operation_id
        if not external_file_worker_available():
            raise WorkspaceRootPinError("native handles unavailable")
        root = request.chain.canonical_root
        if capture_directory_chain(root) != request.chain:
            raise WorkspaceRootPinError("root identity changed")
        with pin_workspace_root(root, request.chain):
            _emit(
                stdout,
                _frame(
                    request_id,
                    outcome="admitted",
                    code="root_pinned",
                    result=None,
                    error=None,
                    started=started,
                ),
            )
            work = _ScanWork(request, started)
            result = work.scan() if request.match is None else work.read()
            if capture_directory_chain(root) != request.chain:
                raise WorkspaceRootPinError("root identity changed")
        _emit(
            stdout,
            _frame(
                request_id,
                outcome="success",
                code="ok",
                result=json.dumps(asdict(result), ensure_ascii=True),
                error=None,
                started=started,
            ),
        )
        return 0
    except WorkspaceRootPinError:
        _emit(stdout, _failure(request_id, "root_pin_failed", started))
    except (OSError, ValueError, TypeError, KeyError):
        _emit(stdout, _failure(request_id, "tool_failure", started))
    return 2


if __name__ == "__main__":
    raise SystemExit(_worker_main())
