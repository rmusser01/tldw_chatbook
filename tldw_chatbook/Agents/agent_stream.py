"""Incremental fence gate for text streamed by the Console model adapter.

A confirmed tool-call tag holds the rest of the response until the full fence
parser can validate its body. Incomplete tags and preceding whitespace stay
out of the live transcript. A look-alike tag resumes ordinary text delivery.
Other text leaves with the chunk that brought it.
"""

from __future__ import annotations

from io import StringIO

from .agent_models import ToolCall
from .agent_runtime import (  # _TAG_PADDING: the same padding rule as the cut
    _TAG_PADDING,
    FENCE_OPEN,
    split_visible_text_and_tool_call,
    strip_trailing_open_fence,
)

# The proper starts of the marker, longest first. Until its last character
# arrives, a marker split across chunks is one of these at the very end of the
# text received so far.
_SPLIT_MARKER_STARTS = tuple(
    FENCE_OPEN[:size] for size in range(len(FENCE_OPEN) - 1, 0, -1)
)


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
                # No complete marker. Text that ends with the start of one may
                # be a marker split across chunks: hold the longest such
                # ending, which contains every shorter one. The rest cannot
                # become part of a marker, so it does not wait.
                held = next(
                    (
                        len(start)
                        for start in _SPLIT_MARKER_STARTS
                        if text.endswith(start, position)
                    ),
                    0,
                )
                cutoff = len(text) - held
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
        """Return the authoritative visible text and optional parsed tool call.

        With no call parsed, a trailing fence that never closed is cut from
        the visible text (TASK-48402 review round 9), so the flush never
        releases it. The gate held that fence from its tag on, so nothing
        streamed is lost. With a call, the text is not cut (round 10): a tag
        released just before the call stays, so the live text is its prefix.
        """
        visible, call = split_visible_text_and_tool_call(self.full_text)
        return (strip_trailing_open_fence(visible) if call is None else visible), call
