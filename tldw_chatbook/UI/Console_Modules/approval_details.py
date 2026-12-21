"""Lazy redacted pages from one captured approval; never an authority input."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING
from unicodedata import category

from tldw_chatbook.MCP.redaction import (
    is_secret_key,
    redact_args,
    redact_mapping,
    redact_text_spans,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.approval_presentation import ApprovalRowView

DetailsIdentity = tuple[str, int, int, str]
_UNAVAILABLE = "Arguments unavailable"
_CACHE_PAGES = 2
#: TASK-47887 security re-review: Details redacts what the write preview
#: does, the first 64 K characters of a text value; the raw view has it all.
_REDACTED_TEXT_CHARS = 64 * 1024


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
    raw_text: str | None = None,
    reveal: bool = False,
) -> Iterator[ApprovalDetailsPage]:
    """Encode all captured sets incrementally after display-only redaction.

    Args:
        argument_sets: Original captured inputs, never mutated.
        page_chars: Maximum characters in each displayed page.
        targets: Complete already-redacted captured display targets; when supplied,
            prepend a target record without changing the default argument-list shape.
        raw_text: The top-level text the card can show raw (a write's
            ``content``); every other value stays redacted (round 6).
        reveal: The approver asked to see ``raw_text`` unredacted and uncapped.

    Yields:
        Complete consecutive pages of one JSON array, or a safe error page.
    """
    if page_chars <= 0:
        raise ValueError("Invalid page size")
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)

    def chunks() -> Iterator[str]:
        yield "["
        if targets:
            yield from encoder.iterencode({"captured_targets": targets})
        for index, arguments in enumerate(argument_sets):
            if index or targets:
                yield ","
            # Top-level text hides each secret span, not the whole value, as
            # the write preview does, over the same bounded prefix (TASK-47887
            # reviews): it is redacted below, not by the whole-value pass.
            texts = {
                key: value
                for key, value in arguments.items()
                if isinstance(value, str) and not is_secret_key(key)
            }
            display_arguments = {**arguments, **dict.fromkeys(texts, "")}
            argv = display_arguments.get("argv")
            if isinstance(argv, (list, tuple)) and all(
                isinstance(arg, str) for arg in argv
            ):
                display_arguments["argv"] = redact_args(argv)
            safe = redact_mapping(display_arguments)
            for key, value in texts.items():
                if reveal and key == raw_text:
                    safe[key] = value
                    continue
                safe[key] = redact_text_spans(value, limit=_REDACTED_TEXT_CHARS).text
                if len(value) > _REDACTED_TEXT_CHARS:
                    more = len(value) - _REDACTED_TEXT_CHARS
                    safe[key] += (
                        f"…[{more:,} more characters; Show hidden to see them]"
                        if key == raw_text
                        else f"…[first 64 KB shown; {more:,} more characters]"
                    )
            yield from encoder.iterencode(safe)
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
        self.reveal = False  # the card's raw view: local, never logged or kept
        self.raw_text: str | None = None  # the one value that view lifts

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
        reveal, raw_text = self.reveal, self.raw_text

        # shortcut: replay from the capture after two-page cache eviction; retain a
        # worker-owned iterator if measured navigation cost warrants more state.
        def prepare() -> None:
            if cancel.is_set():
                return
            for page in iter_redacted_details(
                arguments, targets=targets, raw_text=raw_text, reveal=reveal
            ):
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

    def set_reveal(self, reveal: bool) -> None:
        """Swap between redacted and raw pages; repaint the current page."""
        self.reveal = reveal
        self._pages.clear()
        self.request_page(self._requested)

    def close(self) -> None:
        """Cancel cooperatively and release every prepared page/capture reference."""
        self._cancel.set()
        self._identity = None
        self._arguments = ()
        self._targets = ()
        self._pages.clear()
