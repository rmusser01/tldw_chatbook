"""Assemble OpenAI-compatible provider tool calls before agent dispatch."""

import json
from collections.abc import Mapping
from typing import Any

from tldw_chatbook.Provider_Contract import ChatProviderError, ChatToolProtocolError


_PRESERVED_FRAGMENT_EXTRAS = frozenset(
    {
        # Gemini 3 thought signatures — must round-trip verbatim (task-266).
        "google_thought_signature",
        # Cohere v2 tool_plan text, echoed back on the request's assistant
        # tool_calls turn (task-267).
        "cohere_tool_plan",
    }
)


def decode_stream_item(item: Any) -> Any:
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


class ToolCallAccumulator:
    """Merges OpenAI streaming ``delta.tool_calls`` fragments (and
    non-streaming ``message.tool_calls`` entries) into complete calls."""

    def __init__(self, *, strict_vllm: bool = False) -> None:
        self._by_index: dict[int, dict] = {}
        self._strict_vllm = strict_vllm

    def feed_payload(self, payload: Any, *, native: bool = False) -> None:
        if not isinstance(payload, Mapping):
            return
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        first = choices[0]
        if not isinstance(first, Mapping):
            return
        if native or self._strict_vllm:
            for key in ("message", "delta"):
                row = first.get(key)
                calls = row.get("tool_calls") if isinstance(row, Mapping) else None
                if calls is not None and (
                    not isinstance(calls, list)
                    or any(not isinstance(call, Mapping) for call in calls)
                ):
                    if self._strict_vllm:
                        raise ChatToolProtocolError()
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
                    # An invalid index must never fall back to zero and
                    # overwrite the name or arguments of an earlier call.
                    position = raw.get("index", 0)
                    if self._strict_vllm and (
                        type(position) is not int or position < 0
                    ):
                        raise ChatToolProtocolError()
                    try:
                        index = int(position)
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
        entry = self._by_index[index]
        if fragment.get("id"):
            entry["id"] = str(fragment["id"])
        if fragment.get("type"):
            entry["type"] = str(fragment["type"])
        function = fragment.get("function")
        if isinstance(function, Mapping):
            if function.get("name"):
                prior = entry["function"]["name"]
                if self._strict_vllm and (
                    not isinstance(function["name"], str)
                    or (prior and prior != function["name"])
                ):
                    raise ChatToolProtocolError()
                entry["function"]["name"] = str(function["name"])
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                entry["function"]["arguments"] += arguments
            elif isinstance(arguments, Mapping):
                entry["function"]["arguments"] = json.dumps(arguments)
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
            except (ValueError, TypeError):
                valid = False
            else:
                valid = valid and isinstance(arguments, dict)
        if not valid:
            raise ChatProviderError(
                "Native local tool response is invalid.", provider="llama_cpp"
            )
        return calls

    def calls(self) -> tuple[dict, ...]:
        if self._strict_vllm and any(
            not item["function"]["name"] for item in self._by_index.values()
        ):
            # Never execute a subset of a partially decoded vLLM batch.
            raise ChatToolProtocolError()
        # Numeric index order, not first-seen order: the provider's index
        # field defines the batch's array position, and fragments may arrive
        # interleaved/out of order (PR #648 review).
        return tuple(
            self._by_index[i]
            for i in sorted(self._by_index)
            if self._by_index[i]["function"]["name"]
        )


def check_tool_format_error(payload: Mapping[str, Any]) -> None:
    """Recognize explicit server parser failures without echoing the payload."""
    error = payload.get("error")
    message = error.get("message") if isinstance(error, Mapping) else error
    if isinstance(message, str) and message.startswith(
        (
            "The model produced output that does not match the expected peg-",
            "Failed to parse tool call arguments as JSON",
            "Failed to parse tool calls",
        )
    ):
        raise ChatToolProtocolError()
