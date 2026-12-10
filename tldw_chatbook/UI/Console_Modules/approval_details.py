"""Lazy redacted pages from one captured approval; never an authority input."""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING
from unicodedata import category

from tldw_chatbook.MCP.redaction import (
    REDACTED,
    _redact_value,
    looks_like_secret_value,
    redact_args,
    redact_mapping,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.approval_presentation import ApprovalRowView

DetailsIdentity = tuple[str, int, int, str]
_UNAVAILABLE = "Arguments unavailable"
_CACHE_PAGES = 2
_PEM_PRIVATE_KEY_BEGIN_RE = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY")
_PEM_PRIVATE_KEY_END_RE = re.compile(r"-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY")


def _is_new_skill_proposal_arguments(arguments: Mapping[str, object]) -> bool:
    """Return True when ``arguments`` matches the new-skill proposal payload shape."""
    if not isinstance(arguments.get("skill_name"), str):
        return False
    files = arguments.get("files")
    if not isinstance(files, list):
        return False
    return all(
        isinstance(entry, Mapping)
        and isinstance(entry.get("path"), str)
        and isinstance(entry.get("content"), str)
        for entry in files
    )


def _redact_proposal_text(text: str) -> str:
    """Apply value-level secret redaction while preserving literal newlines."""
    if not text:
        return text
    if "\n" not in text and "\r" not in text:
        return str(_redact_value(text))
    redacted_lines: list[str] = []
    in_pem = False
    for line in text.splitlines(keepends=True):
        ending = ""
        body = line
        if line.endswith("\r\n"):
            body, ending = line[:-2], "\r\n"
        elif line.endswith(("\n", "\r")):
            body, ending = line[:-1], line[-1]
        if in_pem:
            if _PEM_PRIVATE_KEY_END_RE.search(body):
                in_pem = False
            redacted_lines.append(f"{REDACTED}{ending}")
            continue
        if _PEM_PRIVATE_KEY_BEGIN_RE.search(body):
            if not _PEM_PRIVATE_KEY_END_RE.search(body):
                in_pem = True
            redacted_lines.append(f"{REDACTED}{ending}")
            continue
        safe_body = str(_redact_value(body)) if body else body
        redacted_lines.append(f"{safe_body}{ending}")
    result = "".join(redacted_lines)
    if looks_like_secret_value(result):
        return REDACTED
    return result


def _entry_byte_count(entry: Mapping[str, object]) -> int:
    raw_bytes = entry.get("bytes")
    if isinstance(raw_bytes, int) and not isinstance(raw_bytes, bool):
        return raw_bytes
    content = entry["content"]
    assert isinstance(content, str)
    return len(content.encode("utf-8", errors="replace"))


def _iter_new_skill_proposal_chunks(
    argument_sets: Sequence[Mapping[str, object]],
) -> Iterator[str]:
    """Yield readable multi-line plain-text chunks for new-skill proposals."""
    prev_ended_nl = True
    for set_index, arguments in enumerate(argument_sets):
        if set_index:
            yield "\n" if prev_ended_nl else "\n\n"
        skill_name = _redact_proposal_text(str(arguments["skill_name"]))
        files = arguments["files"]
        assert isinstance(files, list)

        header_lines = [f"Skill: {skill_name}"]
        for key, label in (
            ("description", "Description"),
            ("context", "Context"),
        ):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                header_lines.append(f"{label}: {_redact_proposal_text(value)}")

        allowed_tools = arguments.get("allowed_tools")
        if isinstance(allowed_tools, (list, tuple)) and allowed_tools:
            tools_text = ", ".join(
                _redact_proposal_text(item)
                for item in allowed_tools
                if isinstance(item, str) and item
            )
            if tools_text:
                header_lines.append(f"Allowed tools: {tools_text}")

        for key, label in (
            ("rationale", "Rationale"),
            ("trust_notice", "Trust"),
        ):
            value = arguments.get(key)
            if isinstance(value, str) and value:
                header_lines.append(f"{label}: {_redact_proposal_text(value)}")

        raw_total_bytes = arguments.get("total_bytes")
        total_bytes = (
            raw_total_bytes
            if isinstance(raw_total_bytes, int)
            and not isinstance(raw_total_bytes, bool)
            else sum(_entry_byte_count(entry) for entry in files)
        )
        file_list = (
            ", ".join(_redact_proposal_text(str(entry["path"])) for entry in files)
            or "(none)"
        )
        header_lines.append(
            f"Files ({len(files)}, {total_bytes} bytes): {file_list}"
        )
        yield "\n".join(header_lines) + "\n"
        prev_ended_nl = True

        for entry_index, entry in enumerate(files):
            path = _redact_proposal_text(str(entry["path"]))
            byte_count = _entry_byte_count(entry)
            runnability = entry.get("runnability")
            if isinstance(runnability, str) and runnability.strip():
                section_header = (
                    f"=== {path} ({byte_count} bytes, "
                    f"{_redact_proposal_text(runnability.strip())}) ==="
                )
            else:
                section_header = f"=== {path} ({byte_count} bytes) ==="
            prefix = "\n" if entry_index == 0 or prev_ended_nl else "\n\n"
            yield f"{prefix}{section_header}\n"
            body = _redact_proposal_text(str(entry["content"]))
            yield body
            prev_ended_nl = body.endswith(("\n", "\r"))


@dataclass(frozen=True)
class ApprovalDetailsPage:
    """One bounded literal page and an honest continuation flag."""

    index: int
    text: str
    has_more: bool


def iter_redacted_details(
    argument_sets: Sequence[Mapping[str, object]],
    *,
    page_chars: int = 4096,
    targets: Sequence[str] = (),
) -> Iterator[ApprovalDetailsPage]:
    """Encode all captured sets incrementally after display-only redaction.

    Args:
        argument_sets: Original captured inputs, never mutated.
        page_chars: Maximum characters in each displayed page.
        targets: Complete already-redacted captured display targets; when supplied,
            prepend a target record without changing the default argument-list shape.

    Yields:
        Complete consecutive pages of one JSON array, or a safe error page.
    """
    if page_chars <= 0:
        raise ValueError("Invalid page size")
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)

    def chunks() -> Iterator[str]:
        if argument_sets and all(
            _is_new_skill_proposal_arguments(arguments)
            for arguments in argument_sets
        ):
            yield from _iter_new_skill_proposal_chunks(argument_sets)
            return
        yield "["
        if targets:
            yield from encoder.iterencode({"captured_targets": targets})
        for index, arguments in enumerate(argument_sets):
            if index or targets:
                yield ","
            display_arguments = dict(arguments)
            argv = display_arguments.get("argv")
            if isinstance(argv, (list, tuple)) and all(
                isinstance(arg, str) for arg in argv
            ):
                display_arguments["argv"] = redact_args(argv)
            yield from encoder.iterencode(redact_mapping(display_arguments))
        yield "]"

    buffer = ""
    index = 0
    try:
        for chunk in chunks():
            # Keep JSON whitespace and ordinary Unicode literal; prevent TextArea
            # line splitting, bidi controls and unencodable surrogates in data.
            chunk = "".join(
                json.dumps(char, ensure_ascii=True)[1:-1]
                if category(char) in {"Cf", "Zl", "Zp", "Cs"}
                else char
                for char in chunk
            )
            offset = 0
            while offset < len(chunk):
                count = min(page_chars + 1 - len(buffer), len(chunk) - offset)
                buffer += chunk[offset : offset + count]
                offset += count
                if len(buffer) > page_chars:
                    yield ApprovalDetailsPage(index, buffer[:page_chars], True)
                    index += 1
                    buffer = buffer[page_chars:]
        yield ApprovalDetailsPage(index, buffer, False)
    except Exception:  # noqa: BLE001 - malformed captures expose only a safe error page
        yield ApprovalDetailsPage(index, _UNAVAILABLE, False)


class ApprovalDetailsController:
    """Prepare captured pages off the UI thread and fence their delivery."""

    def __init__(
        self,
        *,
        current_identity: Callable[[], DetailsIdentity | None],
        spawn_worker: Callable[[Callable[[], None]], object],
        post_page: Callable[[DetailsIdentity, ApprovalDetailsPage], None],
        paint_page: Callable[[ApprovalDetailsPage], None],
        paint_loading: Callable[[], None],
    ) -> None:
        self._current_identity = current_identity
        self._spawn_worker = spawn_worker
        self._post_page = post_page
        self._paint_page = paint_page
        self._paint_loading = paint_loading
        self._identity: DetailsIdentity | None = None
        self._arguments: Sequence[Mapping[str, object]] = ()
        self._targets: Sequence[str] = ()
        self._requested = 0
        self._cancel = Event()
        self._pages: OrderedDict[int, ApprovalDetailsPage] = OrderedDict()

    def open(
        self, row: ApprovalRowView, *, round_id: str, revision: int, generation: int
    ) -> None:
        """Open one captured row without doing serialization on the UI thread.

        Args:
            row: Immutable owner snapshot.
            round_id: Owning approval round.
            revision: Semantic snapshot revision.
            generation: Current card gesture generation.
        """
        self.close()
        self._identity = (round_id, revision, generation, row.verdict_key)
        self._arguments = row.argument_sets
        self._targets = row.targets
        self.request_page(0)

    def request_page(self, index: int) -> None:
        """Prepare or paint an available page for the current captured row."""
        identity = self._identity
        if identity is None or index < 0:
            return
        self._requested = index
        self._cancel.set()
        self._cancel = Event()
        cancel = self._cancel
        cached = self._pages.get(index)
        if cached is not None:
            self.deliver_page(identity, cached)
            return
        self._paint_loading()
        arguments = self._arguments
        targets = self._targets
        post_page = self._post_page

        # shortcut: replay from the capture after two-page cache eviction; retain a
        # worker-owned iterator if measured navigation cost warrants more state.
        def prepare() -> None:
            if cancel.is_set():
                return
            for page in iter_redacted_details(arguments, targets=targets):
                if cancel.is_set():
                    return
                if page.index == index:
                    try:
                        post_page(identity, page)
                    except Exception:  # noqa: BLE001, S110 - a retired view cannot delay its worker
                        pass
                    return
                if not page.has_more:
                    return

        self._spawn_worker(prepare)

    def deliver_page(
        self, identity: DetailsIdentity, page: ApprovalDetailsPage
    ) -> bool:
        """Paint only the current identity and latest requested page on UI thread."""
        if (
            identity != self._identity
            or identity != self._current_identity()
            or page.index != self._requested
            or self._cancel.is_set()
        ):
            return False
        self._pages[page.index] = page
        self._pages.move_to_end(page.index)
        while len(self._pages) > _CACHE_PAGES:
            self._pages.popitem(last=False)
        self._paint_page(page)
        return True

    def close(self) -> None:
        """Cancel cooperatively and release every prepared page/capture reference."""
        self._cancel.set()
        self._identity = None
        self._arguments = ()
        self._targets = ()
        self._pages.clear()
