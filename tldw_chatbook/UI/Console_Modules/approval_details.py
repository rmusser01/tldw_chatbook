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
    is_config_path,
    is_secret_name,
    redact_args,
    redact_for_review,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.approval_presentation import ApprovalRowView

DetailsIdentity = tuple[str, int, int, str]
_UNAVAILABLE = "Arguments unavailable"
_CACHE_PAGES = 2


@dataclass(frozen=True)
class ApprovalDetailsPage:
    """One bounded literal page and an honest continuation flag."""

    index: int
    text: str
    has_more: bool
    hidden: int = 0  # values the redaction hid in this row (round 10)


def _hidden_values(raw: object, safe: object) -> int:
    """How many leaf values of ``raw`` the redaction changed."""
    if isinstance(raw, Mapping) and isinstance(safe, Mapping):
        return sum(_hidden_values(item, safe.get(key)) for key, item in raw.items())
    if isinstance(raw, (list, tuple)) and isinstance(safe, (list, tuple)):
        return sum(map(_hidden_values, raw, safe))
    return int(raw is not safe and raw != safe)


def iter_redacted_details(
    argument_sets: Sequence[Mapping[str, object]],
    *,
    page_chars: int = 4096,
    targets: Sequence[str] = (),
    raw_text: str | None = None,
    reveal: bool = False,
    reveal_values: bool = False,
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
        reveal_values: The approver asked to see this row's arguments raw,
            every value of them (round 10: any over-hiding is recoverable).

    Yields:
        Complete consecutive pages of one JSON array, or a safe error page.
    """
    if page_chars <= 0:
        raise ValueError("Invalid page size")
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)

    def shown(arguments: Mapping[str, object]) -> Mapping[str, object]:
        if reveal_values:
            return dict(arguments)  # the capture's top level is read-only
        # Text hides each secret span, as the write preview does (TASK-47887
        # reviews), and all of it: the page view reaches every character.
        # Rules A and B apply at every level (round 7).
        raw = arguments.get(raw_text) if reveal and raw_text else None
        safe = redact_for_review(
            {key: "" if key == raw_text and isinstance(raw, str) else value
             for key, value in arguments.items()},
            config=is_config_path(arguments.get("path")),
        )
        if isinstance(raw, str):
            safe[raw_text] = raw
        argv = arguments.get("argv")
        if isinstance(argv, (list, tuple)) and all(isinstance(arg, str) for arg in argv):
            safe["argv"] = redact_args(argv, secret_name=is_secret_name)
        return safe

    def chunks(sets: Sequence[Mapping[str, object]]) -> Iterator[str]:
        yield "["
        if targets:
            yield from encoder.iterencode({"captured_targets": targets})
        for index, safe in enumerate(sets):
            if index or targets:
                yield ","
            yield from encoder.iterencode(safe)
        yield "]"

    buffer = ""
    index = 0
    try:
        # Every set is redacted before the first page, so each page can say
        # how many values the row hides (round 10).
        sets = [shown(arguments) for arguments in argument_sets]
        hidden = sum(map(_hidden_values, argument_sets, sets))
        for chunk in chunks(sets):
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
                    yield ApprovalDetailsPage(index, buffer[:page_chars], True, hidden)
                    index += 1
                    buffer = buffer[page_chars:]
        yield ApprovalDetailsPage(index, buffer, False, hidden)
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
        self.reveal_values = False  # this row's raw arguments; reset on close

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
        reveal, raw_text, reveal_values = self.reveal, self.raw_text, self.reveal_values

        # shortcut: replay from the capture after two-page cache eviction; retain a
        # worker-owned iterator if measured navigation cost warrants more state.
        def prepare() -> None:
            if cancel.is_set():
                return
            for page in iter_redacted_details(
                arguments, targets=targets, raw_text=raw_text, reveal=reveal,
                reveal_values=reveal_values,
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

    def set_reveal(self, reveal: bool, *, values: bool | None = None) -> None:
        """Swap between redacted and raw pages; repaint the current page.

        ``values`` swaps the row's whole raw view (round 10); ``close``
        resets it, so it never outlives this row's Details.
        """
        self.reveal = reveal
        if values is not None:
            self.reveal_values = values
        self._pages.clear()
        self.request_page(self._requested)

    def close(self) -> None:
        """Cancel cooperatively and release every prepared page/capture reference."""
        self._cancel.set()
        self._identity = None
        self._arguments = ()
        self._targets = ()
        self._pages.clear()
        self.reveal_values = False
