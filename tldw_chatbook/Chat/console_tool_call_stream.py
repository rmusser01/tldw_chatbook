"""Native tool-call stream accumulation for the Console provider gateway.

Moved out of ``console_provider_gateway`` (TASK-47845) with the progress item
that lets a long streamed tool call count as activity for the stall watchdog;
the gateway re-exports these names.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from time import monotonic
from typing import Any

from tldw_chatbook.Provider_Contract import (
    ChatProviderError,
    ChatToolCallCutOffError,
    ChatToolCallTooLargeError,
)

#: TASK-47845: a streaming tool call reports its growth at most this often,
#: well inside any stall window; the live counter publishes once a second.
_TOOL_CALL_PROGRESS_INTERVAL_SECONDS = 1.0
#: TASK-47845 review: one call's streamed arguments may not grow past this.
#: Growth feeds the stall watchdog, so a server ignoring Max tokens could
#: otherwise stream one tool call forever.
MAX_TOOL_CALL_ARGUMENT_BYTES = 8 * 1024 * 1024
#: Review round 2: every call of one stream together, so a server cannot open
#: index after index at the per-call cap.
MAX_TOOL_CALL_STREAM_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class ProviderToolCallProgress:
    """A native tool call's arguments are still streaming (TASK-47845).

    Yielded by ``stream_chat`` for requests carrying tools, or whose caller
    accepts tool calls (``accept_tool_calls``, TASK-47849), at most once
    per ``_TOOL_CALL_PROGRESS_INTERVAL_SECONDS`` while the arguments grow, so
    the content-stall watchdog counts a long tool call as activity. It is
    never text and never traced; the merged call is still the final
    ``ProviderToolCalls`` item. ``argument_bytes`` is the named call's own
    arguments so far and ``stream_bytes`` every call's in this stream, for
    the live output estimate (PR #4319 review).
    """

    name: str
    argument_bytes: int
    stream_bytes: int


_PRESERVED_FRAGMENT_EXTRAS = frozenset(
    {
        # Gemini 3 thought signatures — must round-trip verbatim (task-266).
        "google_thought_signature",
        # Cohere v2 tool_plan text, echoed back on the request's assistant
        # tool_calls turn (task-267).
        "cohere_tool_plan",
    }
)


class _ToolCallAccumulator:
    """Merges OpenAI streaming ``delta.tool_calls`` fragments (and
    non-streaming ``message.tool_calls`` entries) into complete calls."""

    def __init__(self, provider: str | None = None) -> None:
        self._provider = provider  # named on a cut-off call (PR #4418 round 3)
        self._by_index: dict[int, dict] = {}
        # Argument fragments are joined once, in calls(): appending to one
        # string re-copied it on every delta (quadratic, TASK-47845 review).
        self._fragments: dict[int, list[str]] = {}
        self._argument_bytes: dict[int, int] = {}
        self._total_bytes = 0
        self._last_index = 0
        self._progress_seen = (0, 0)
        self._progress_at: float | None = None
        self._length_stopped = False

    def poll_progress(self) -> ProviderToolCallProgress | None:
        """TASK-47845: report growth since the last report, throttled."""
        seen = (len(self._by_index), self._total_bytes)
        now = monotonic()
        if seen == self._progress_seen or (
            self._progress_at is not None
            and now - self._progress_at < _TOOL_CALL_PROGRESS_INTERVAL_SECONDS
        ):
            return None
        self._progress_seen, self._progress_at = seen, now
        return ProviderToolCallProgress(
            self._by_index[self._last_index]["function"]["name"],
            self._argument_bytes[self._last_index],
            seen[1],
        )

    def feed_payload(self, payload: Any, *, native: bool = False) -> None:
        if not isinstance(payload, Mapping):
            return
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, Mapping):
            return
        self._length_stopped |= first.get("finish_reason") == "length"
        if native:
            for key in ("message", "delta"):
                row = first.get(key)
                calls = row.get("tool_calls") if isinstance(row, Mapping) else None
                if calls is not None and (
                    not isinstance(calls, list)
                    or any(not isinstance(call, Mapping) for call in calls)
                ):
                    raise ChatProviderError(
                        "Native local tool response is invalid.", provider="llama_cpp"
                    )
        message = first.get("message")
        if isinstance(message, Mapping):
            for i, raw in enumerate(message.get("tool_calls") or []):
                if isinstance(raw, Mapping):
                    self._merge(i, raw)
        delta = first.get("delta")
        if isinstance(delta, Mapping):
            for raw in delta.get("tool_calls") or []:
                if isinstance(raw, Mapping):
                    try:
                        index = int(raw.get("index", 0))
                    except (TypeError, ValueError):
                        index = 0
                    self._merge(index, raw)

    def _merge(self, index: int, fragment: Mapping[str, Any]) -> None:
        if index not in self._by_index:
            self._by_index[index] = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""},
            }
            self._fragments[index], self._argument_bytes[index] = [], 0
        entry = self._by_index[index]
        self._last_index = index
        if fragment.get("id"):
            entry["id"] = str(fragment["id"])
        if fragment.get("type"):
            entry["type"] = str(fragment["type"])
        function = fragment.get("function")
        if isinstance(function, Mapping):
            if function.get("name"):
                entry["function"]["name"] = str(function["name"])
            arguments = function.get("arguments")
            replaced = isinstance(arguments, Mapping)
            if replaced:
                arguments = json.dumps(arguments)
            if isinstance(arguments, str):
                before = self._argument_bytes[index]
                size = (0 if replaced else before) + len(arguments.encode("utf-8"))
                total = self._total_bytes - before + size
                if size > MAX_TOOL_CALL_ARGUMENT_BYTES:
                    raise ChatToolCallTooLargeError(MAX_TOOL_CALL_ARGUMENT_BYTES)
                if total > MAX_TOOL_CALL_STREAM_BYTES:
                    raise ChatToolCallTooLargeError(MAX_TOOL_CALL_STREAM_BYTES, total=True)
                if replaced:
                    self._fragments[index] = []
                self._fragments[index].append(arguments)
                self._argument_bytes[index], self._total_bytes = size, total
        # Preserve KNOWN provider-specific extra keys verbatim (last-wins;
        # falsy-but-present survives, None drops) — e.g. Gemini 3 thought
        # signatures, which the request converter must echo back (task-266
        # live gate). Allow-listed rather than open-ended so a quirky
        # provider can't inject arbitrary keys that get echoed into the
        # next request (PR #662 final-review minor).
        for key in _PRESERVED_FRAGMENT_EXTRAS:
            if key in fragment and fragment[key] is not None:
                entry[key] = fragment[key]

    def validated_native_calls(self) -> tuple[dict, ...]:
        """Refuse incomplete native output instead of treating it as empty."""
        calls = self.calls()
        valid = len(calls) == len(self._by_index)
        ids = set()
        for call in calls:
            valid = (
                valid
                and bool(call["id"])
                and call["id"] not in ids
                and call["type"] == "function"
            )
            ids.add(call["id"])
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (RecursionError, TypeError, ValueError):  # TASK-48414
                valid = False
            else:
                valid = valid and isinstance(arguments, dict)
        if not valid:
            raise ChatProviderError(
                "Native local tool response is invalid.", provider="llama_cpp"
            )
        return calls

    def calls(self) -> tuple[dict, ...]:
        """The merged calls; a call cut off by Max tokens raises instead.

        Raises:
            ChatToolCallCutOffError: The stream stopped on its token limit
                with a call's arguments incomplete JSON (PR #4319 review),
                for every route that reads the calls.
        """
        # Numeric index order, not first-seen order: the provider's index
        # field defines the batch's array position, and fragments may arrive
        # interleaved/out of order (PR #648 review).
        for index, entry in self._by_index.items():
            entry["function"]["arguments"] = "".join(self._fragments[index])
        calls = tuple(
            self._by_index[i]
            for i in sorted(self._by_index)
            if self._by_index[i]["function"]["name"]
        )
        for call in calls if self._length_stopped else ():
            try:
                json.loads(call["function"]["arguments"])
                continue
            except (RecursionError, ValueError):  # TASK-48414, PR #4418 round 2
                pass
            # Raised outside the except (round 3): the decoder's error holds
            # the argument text (.doc), so it must not ride as __context__.
            raise ChatToolCallCutOffError(call["function"]["name"], self._provider)
        return calls


def _decode_stream_item(item: Any) -> Any:
    """Best-effort payload decode for accumulator teeing: mappings pass
    through; SSE ``data: {...}`` strings/bytes are JSON-decoded; anything
    else (comments, [DONE], junk) yields None."""
    if isinstance(item, Mapping):
        return item
    if isinstance(item, bytes):
        try:
            item = item.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if not isinstance(item, str):
        return None
    data = item.strip()
    if data.startswith("data:"):
        data = data.removeprefix("data:").strip()
    if not data or data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None
