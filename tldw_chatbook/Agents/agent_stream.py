"""Incremental fence gate for text streamed by the Console model adapter.

A confirmed tool-call tag holds the rest of the response until the full fence
parser can validate its body. Incomplete tags and preceding whitespace stay
out of the live transcript. A look-alike tag resumes ordinary text delivery.
"""

from __future__ import annotations

import re
from io import StringIO

from .agent_models import ToolCall
from .agent_runtime import FENCE_OPEN, split_visible_text_and_tool_call

_HOLDBACK = len(FENCE_OPEN) - 1
_TAG_PADDING = re.compile(r"[^\S\r\n]*")  # same Unicode whitespace as the final parser


class StreamGate:
    """Feed raw chunks and return visible text safe to flush right now."""

    def __init__(self) -> None:
        self._raw = StringIO()
        self._streamed_len = 0
        self._overlap = ""  # only these characters can begin a split marker
        self._trailing_ws: list[str] = []
        self._candidate: list[str] | None = None  # marker plus tag-line padding
        self._confirmed = False

    @property
    def full_text(self) -> str:
        """Return the complete raw response, including held tool-call content."""
        return self._raw.getvalue()

    def _append_visible(self, text: str, output: list[str]) -> None:
        """Commit text through its last visible character; keep whitespace pending."""
        if not text:
            return
        visible = text.rstrip()
        if visible:
            output.extend(self._trailing_ws)
            self._trailing_ws.clear()
            output.append(visible)
        if len(visible) < len(text):
            self._trailing_ws.append(text[len(visible) :])

    def feed(self, chunk: str) -> str:
        """Append one provider chunk and return its newly resolved visible text."""
        if not chunk:
            return ""
        self._raw.write(chunk)
        if self._confirmed:
            return ""

        text = self._overlap + chunk
        self._overlap = ""
        output: list[str] = []
        position = 0
        while True:
            if self._candidate is not None:
                # The marker is complete. Only whitespace may precede its
                # newline; scan the arriving padding once, even across chunks.
                end = _TAG_PADDING.match(text, position).end()
                if end > position:
                    self._candidate.append(text[position:end])
                if end == len(text):
                    break
                if text[end] in "\r\n":
                    self._confirmed = True
                    self._candidate = None
                    self._trailing_ws.clear()
                    break
                self._append_visible("".join(self._candidate), output)
                self._candidate = None
                position = end

            marker = text.find(FENCE_OPEN, position)
            if marker == -1:
                cutoff = max(position, len(text) - _HOLDBACK)
                self._append_visible(text[position:cutoff], output)
                self._overlap = text[cutoff:]
                break
            self._append_visible(text[position:marker], output)
            self._candidate = [FENCE_OPEN]
            position = marker + len(FENCE_OPEN)

        visible = "".join(output)
        self._streamed_len += len(visible)
        return visible

    def flush_tail(self) -> str:
        """Release outstanding visible text using the full-response fence parser."""
        visible, _call = self.result()
        tail = visible[self._streamed_len :]
        self._streamed_len = max(self._streamed_len, len(visible))
        return tail

    def result(self) -> tuple[str, ToolCall | None]:
        """Return the authoritative visible text and optional parsed tool call."""
        return split_visible_text_and_tool_call(self.full_text)
