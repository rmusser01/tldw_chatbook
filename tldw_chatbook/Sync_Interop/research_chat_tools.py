"""Project completed Research Chat tool history without transferring replay state."""

import json
import math
import re
import sqlite3

_MAX_CALLS = 128
_MAX_JSON_BYTES = 1024 * 1024
_MAX_DEPTH = 32
_NAME = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")
_INVALID = "Invalid recorded Research Chat tool history"


def _object(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError(_INVALID)
    return data


def _validate_json(value: object, depth: int = 0) -> None:
    """Admit only bounded portable JSON, including inside encoded arguments."""
    if depth > _MAX_DEPTH:
        raise ValueError(_INVALID)
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError(_INVALID)
            _validate_json(key, depth + 1)
            _validate_json(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            _validate_json(child, depth + 1)
    elif isinstance(value, str):
        if "\0" in value or len(value.encode("utf-8")) > _MAX_JSON_BYTES:
            raise ValueError(_INVALID)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(_INVALID)
    elif value is not None and not isinstance(value, int):
        raise ValueError(_INVALID)


def _call(call: dict) -> tuple[str, str]:
    if (
        not isinstance(call, dict)
        or call.keys() != {"id", "type", "function"}
        or call["type"] != "function"
    ):
        raise ValueError(_INVALID)
    key, function = call["id"], call["function"]
    if (
        not isinstance(key, str)
        or not 0 < len(key) <= 1024
        or not key.isprintable()
        or key != key.strip()
        or not isinstance(function, dict)
        or function.keys() != {"name", "arguments"}
        or not isinstance(function["name"], str)
        or not _NAME.fullmatch(function["name"])
    ):
        raise ValueError(_INVALID)
    args = function["arguments"]
    if isinstance(args, str):
        try:
            args = json.loads(args, object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise ValueError(_INVALID) from None
        _validate_json(args)
    if not isinstance(args, dict):
        raise ValueError(_INVALID)
    return key, function["name"]


def _calls(tools: dict) -> dict[str, str]:
    if (
        tools.keys() - {"calls", "results", "failed", "content_placeholder_reason"}
        or tools.get("content_placeholder_reason", "tool_calls") != "tool_calls"
        or not isinstance(tools.get("calls"), list)
        or not 0 < len(tools["calls"]) <= _MAX_CALLS
    ):
        raise ValueError(_INVALID)
    calls = dict(_call(item) for item in tools["calls"])
    if len(calls) != len(tools["calls"]):
        raise ValueError(_INVALID)
    if "results" in tools and (
        not isinstance(tools["results"], dict)
        or tools["results"].keys() != calls.keys()
    ):
        raise ValueError(_INVALID)
    if "failed" in tools:
        failed = tools["failed"]
        if (
            "results" not in tools
            or not isinstance(failed, list)
            or not failed
            or not all(isinstance(key, str) and key in calls for key in failed)
            or len(set(failed)) != len(failed)
        ):
            raise ValueError(_INVALID)
    return calls


def validate_tools(messages: list[dict]) -> None:
    """Check inline results or pair each separate result with one call in this graph."""
    pending = {}
    results = {}
    inline = set()
    for row in messages:
        role = row["sender"].casefold()
        if row["deleted"]:
            if "tools" in row:
                raise ValueError(_INVALID)
            continue
        if role == "function":
            raise ValueError(_INVALID)
        if "tools" not in row and role != "tool":
            continue
        tools = row.get("tools")
        if not isinstance(tools, dict):
            raise ValueError(_INVALID)
        _validate_json(tools)
        if role == "tool":
            key = tools.get("tool_call_id")
            if (
                tools.keys()
                - {"tool_call_id", "tool_name", "content_placeholder_reason"}
                or tools.get("content_placeholder_reason", "empty_tool_result")
                != "empty_tool_result"
                or not isinstance(key, str)
                or key in results
            ):
                raise ValueError(_INVALID)
            results[key] = row
        elif role in {"assistant", "ai", "bot"}:
            calls = _calls(tools)
            if "results" in tools:
                inline.update(calls)
            else:
                for key, name in calls.items():
                    if key in pending:
                        raise ValueError(_INVALID)
                    pending[key] = row, name
        else:
            raise ValueError(_INVALID)

    # Native server tool replies can be roots, direct children, or a chain
    # following the assistant row. Parent IDs can sort after their children.
    if pending.keys() != results.keys() or not inline.isdisjoint(pending):
        raise ValueError(_INVALID)
    owners = {reply["id"]: pending[key][0]["id"] for key, reply in results.items()}
    for key, reply in results.items():
        assistant, name = pending[key]
        parent = reply["parent_message_id"]
        if (
            reply["tools"].get("tool_name", name) != name
            or reply.get("timestamp", "") < assistant.get("timestamp", "")
            or (parent is not None and owners.get(parent, parent) != assistant["id"])
        ):
            raise ValueError(_INVALID)


def _project(checkpoint_json: str) -> dict:
    from ..Provider_Contract.provider_continuation import (
        parse_provider_continuation_json,
    )

    checkpoint = parse_provider_continuation_json(checkpoint_json)
    if checkpoint.state != "complete":
        raise ValueError(_INVALID)
    calls, results, failed = [], {}, []
    for step in checkpoint.rounds:
        for call in step.calls:
            if call.result is None:
                raise ValueError(_INVALID)
            calls.append(
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
            )
            results[call.call_id] = call.result.value
            if call.state == "failed":
                failed.append(call.call_id)
    if not calls:
        raise ValueError(_INVALID)
    tools = {"calls": calls, "results": results}
    if failed:
        tools["failed"] = failed
    return tools


def capture_tools(chat: sqlite3.Cursor, mid: str) -> dict | None:
    """Read imported passive history or project completed calls on a native reply."""
    checkpoint, stored = chat.execute(
        """SELECT m.provider_continuation_json, d.tools_json FROM messages m
           LEFT JOIN research_chat_message_details d ON d.message_id=m.id
           WHERE m.id=?""",
        (mid,),
    ).fetchone()
    tools = None
    if stored is not None:
        try:
            tools = json.loads(stored, object_pairs_hook=_object)
        except (ValueError, RecursionError):
            raise ValueError(_INVALID) from None
        if not isinstance(tools, dict) or not tools:
            raise ValueError(_INVALID)
    if checkpoint is None:
        return tools
    projected = _project(checkpoint)
    if tools is not None and tools != projected:
        raise ValueError(_INVALID)
    return projected


def check_install_tools(chat: sqlite3.Cursor, mid: str, tools: dict | None) -> None:
    """Protect a local provider checkpoint from conflicting passive imports."""
    checkpoint = chat.execute(
        "SELECT provider_continuation_json FROM messages WHERE id=?", (mid,)
    ).fetchone()[0]
    if checkpoint is not None and _project(checkpoint) != tools:
        raise ValueError(_INVALID)
