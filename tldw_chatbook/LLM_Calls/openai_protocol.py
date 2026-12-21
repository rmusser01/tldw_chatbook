"""OpenAI function-call recognition, response projection and stream adapters."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


def _openai_has_chat_function_tools(tools: object) -> bool:
    """Recognize canonical Chat functions without translating or changing schemas."""
    if not isinstance(tools, list) or not tools:
        return False
    for tool in tools:
        if not isinstance(tool, Mapping) or set(tool) != {"type", "function"}:
            return False
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, Mapping):
            return False
        if set(function) - {"name", "description", "parameters", "strict"}:
            return False
        name = function.get("name")
        parameters = function.get("parameters")
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(parameters, Mapping)
            or parameters.get("type") != "object"
        ):
            return False
    return True


def _chat_tools_to_responses_tools(tools: Sequence[Any]) -> list[Any]:
    """Translate nested Chat Completions function tools into flat Responses tools.

    Caller-owned mappings and lists are never mutated. Already-flat function
    tools and non-function Responses tools (e.g. ``{"type": "web_search"}``)
    are preserved as shallow copies.
    """
    translated: list[Any] = []
    for tool in tools:
        if not isinstance(tool, Mapping):
            translated.append(tool)
            continue
        function = tool.get("function")
        if tool.get("type") == "function" and isinstance(function, Mapping):
            flat: dict[str, Any] = {"type": "function"}
            for key in ("name", "description", "parameters", "strict"):
                if key in function:
                    flat[key] = function[key]
            translated.append(flat)
        else:
            translated.append(dict(tool))
    return translated


def _chat_tool_choice_to_responses_tool_choice(tool_choice: Any) -> Any:
    """Translate a Chat Completions ``tool_choice`` into Responses wire shape."""
    if not isinstance(tool_choice, Mapping):
        return tool_choice
    function = tool_choice.get("function")
    if (
        tool_choice.get("type") == "function"
        and isinstance(function, Mapping)
        and isinstance(function.get("name"), str)
        and function["name"].strip()
    ):
        return {"type": "function", "name": function["name"]}
    return dict(tool_choice)


def _serialize_tool_arguments(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        return raw_args if raw_args else "{}"
    if isinstance(raw_args, Mapping):
        return json.dumps(dict(raw_args))
    if raw_args is None:
        return "{}"
    return str(raw_args)


def _serialize_tool_output(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (Mapping, list)):
        try:
            return json.dumps(content)
        except TypeError:
            return str(content)
    return str(content)


def _chat_messages_to_responses_input(
    api_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Translate Chat Completions history into Responses API ``input`` items.

    Plain ``system``/``developer``/``user``/``assistant`` turns without tool
    calls preserve their wire fields while stripping foreign provider-private
    extras (``anthropic_thinking_blocks``, ``reasoning_content``). Assistant
    ``tool_calls`` become ``function_call`` items (preceded by assistant text
    when non-empty), and ``role == "tool"`` messages become
    ``function_call_output`` items keyed by ``call_id``.
    """
    from tldw_chatbook.LLM_Calls.anthropic_thinking import (
        ANTHROPIC_THINKING_BLOCKS_KEY,
    )

    items: list[dict[str, Any]] = []
    for msg in api_messages:
        role = msg.get("role")
        if role == "tool":
            call_id = str(msg.get("tool_call_id") or msg.get("call_id") or "")
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _serialize_tool_output(msg.get("content")),
                }
            )
            continue

        tool_calls = msg.get("tool_calls") if role == "assistant" else None
        if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)) and tool_calls:
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                items.append({"role": "assistant", "content": content})
            elif isinstance(content, list) and content:
                items.append({"role": "assistant", "content": list(content)})
            for idx, call in enumerate(tool_calls):
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function")
                if not isinstance(function, Mapping):
                    continue
                name = str(function.get("name") or "").strip()
                if not name:
                    continue
                call_id = str(call.get("id") or call.get("call_id") or f"call_{idx}")
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": _serialize_tool_arguments(function.get("arguments")),
                    }
                )
            continue

        cleaned_msg = {
            k: v
            for k, v in msg.items()
            if k not in {ANTHROPIC_THINKING_BLOCKS_KEY, "reasoning_content"}
        }
        items.append(cleaned_msg)
    return items


def _extract_openai_responses_text(response_data: dict[str, Any]) -> str:
    output_text = response_data.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text
    text_parts: list[str] = []
    for item in response_data.get("output", []) or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content", []) or []:
            if isinstance(part, dict) and part.get("type") == "output_text":
                text_parts.append(str(part.get("text") or ""))
    return "\n".join(part for part in text_parts if part).strip()


def _extract_openai_responses_tool_calls(
    response_data: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Extract canonical Chat Completions ``tool_calls`` from Responses output."""
    calls: list[dict[str, Any]] = []
    for idx, item in enumerate(response_data.get("output", []) or []):
        if not isinstance(item, Mapping) or item.get("type") != "function_call":
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        call_id = str(item.get("call_id") or item.get("id") or f"call_{idx}")
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": _serialize_tool_arguments(item.get("arguments")),
                },
            }
        )
    return calls


def _extract_openai_responses_reasoning_summary(
    response_data: Mapping[str, Any],
) -> str:
    """Extract reasoning summary text from Responses ``reasoning`` output items."""
    parts: list[str] = []
    for item in response_data.get("output", []) or []:
        if not isinstance(item, Mapping) or item.get("type") != "reasoning":
            continue
        for summary in item.get("summary", []) or []:
            if isinstance(summary, Mapping) and summary.get("type") == "summary_text":
                text = summary.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
    return "\n".join(parts).strip()


def _normalize_openai_responses_payload(
    response_data: dict[str, Any],
    *,
    model: str,
) -> dict[str, Any]:
    """Normalize Responses API output to the chat-completions shape used by Console."""
    from . import LLM_API_Calls as api

    tool_calls = _extract_openai_responses_tool_calls(response_data)
    reasoning_summary = _extract_openai_responses_reasoning_summary(response_data)
    message: dict[str, Any] = {
        "role": "assistant",
        "content": api._extract_openai_responses_text(response_data),
    }
    if reasoning_summary:
        message["reasoning_content"] = reasoning_summary
    if tool_calls:
        message["tool_calls"] = tool_calls

    status = response_data.get("status")
    if status in {None, "completed"}:
        finish_reason: Any = "tool_calls" if tool_calls else "stop"
    elif status == "incomplete":
        finish_reason = "length"
    else:
        finish_reason = status

    return {
        "id": response_data.get("id", f"resp-openai-{api.time.time_ns()}"),
        "object": "chat.completion",
        "created": int(response_data.get("created_at") or api.time.time()),
        "model": response_data.get("model", model),
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": response_data.get("usage"),
    }


def _responses_stream_to_chat_sse(response, *, model: str):
    from . import LLM_API_Calls as _owner

    completion_id = f"chatcmpl-openai-responses-{_owner.time.time_ns()}"
    created_ts = int(_owner.time.time())
    item_id_to_tool_idx: dict[str, int] = {}
    output_index_to_tool_idx: dict[int, int] = {}
    call_id_seen: set[str] = set()
    args_streamed_by_idx: dict[int, bool] = {}
    next_tool_idx = 0

    def _chunk(delta: dict[str, Any], *, finish_reason: str | None = None, usage: dict | None = None) -> str:
        choice: dict[str, Any] = {"index": 0, "delta": delta}
        if finish_reason is not None:
            choice["finish_reason"] = finish_reason
        payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_ts,
            "model": model,
            "choices": [choice],
        }
        if usage is not None:
            payload["usage"] = usage
        return f"data: {_owner.json.dumps(payload)}\n\n"

    def _lookup_tool_idx(item_id: object, output_index: object) -> int | None:
        if isinstance(item_id, str) and item_id and item_id in item_id_to_tool_idx:
            return item_id_to_tool_idx[item_id]
        if isinstance(output_index, int) and output_index in output_index_to_tool_idx:
            return output_index_to_tool_idx[output_index]
        return None

    def _register_function_call(
        item: Mapping[str, Any], *, output_index: object = None
    ) -> tuple[int, str, str, str]:
        nonlocal next_tool_idx
        item_id = item.get("id")
        existing = _lookup_tool_idx(item_id, output_index)
        if existing is None:
            tool_idx = next_tool_idx
            next_tool_idx += 1
            if isinstance(item_id, str) and item_id:
                item_id_to_tool_idx[item_id] = tool_idx
            if isinstance(output_index, int):
                output_index_to_tool_idx[output_index] = tool_idx
        else:
            tool_idx = existing
        call_id = str(item.get("call_id") or item.get("id") or f"call_{tool_idx}")
        call_id_seen.add(call_id)
        name = str(item.get("name") or "")
        raw_args = item.get("arguments")
        args_str = raw_args if isinstance(raw_args, str) else ""
        return tool_idx, call_id, name, args_str

    try:
        # TASK-38589: iterate BYTES and decode UTF-8 explicitly. The previous
        # ``decode_unicode=True`` header-charset decode (ISO-8859-1 when the
        # endpoint omits ``charset=utf-8``) mojibake-ed non-ASCII text before
        # the defensive bytes branch below could ever run.
        for raw_line in response.iter_lines():
            line = (
                raw_line.decode("utf-8")
                if isinstance(raw_line, bytes)
                else str(raw_line)
            )
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            payload_text = line.removeprefix("data:").strip()
            try:
                event = _owner.json.loads(payload_text)
            except _owner.json.JSONDecodeError:
                continue
            event_type = event.get("type")
            if event_type == "response.output_text.delta":
                yield _chunk({"content": event.get("delta", "")})
            elif event_type == "response.reasoning_summary_text.delta":
                delta_text = event.get("delta", "")
                if isinstance(delta_text, str) and delta_text:
                    yield _chunk({"reasoning_content": delta_text})
            elif event_type == "response.output_item.added":
                item = event.get("item")
                if isinstance(item, Mapping) and item.get("type") == "function_call":
                    tool_idx, call_id, name, initial_args = _register_function_call(
                        item, output_index=event.get("output_index")
                    )
                    if initial_args:
                        args_streamed_by_idx[tool_idx] = True
                    yield _chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": tool_idx,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": name,
                                        "arguments": initial_args,
                                    },
                                }
                            ]
                        }
                    )
            elif event_type == "response.function_call_arguments.delta":
                tool_idx = _lookup_tool_idx(
                    event.get("item_id"), event.get("output_index")
                )
                delta_args = event.get("delta")
                if tool_idx is not None and isinstance(delta_args, str) and delta_args:
                    args_streamed_by_idx[tool_idx] = True
                    yield _chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": tool_idx,
                                    "function": {"arguments": delta_args},
                                }
                            ]
                        }
                    )
            elif event_type == "response.function_call_arguments.done":
                tool_idx = _lookup_tool_idx(
                    event.get("item_id"), event.get("output_index")
                )
                final_args = event.get("arguments")
                if (
                    tool_idx is not None
                    and not args_streamed_by_idx.get(tool_idx)
                    and isinstance(final_args, str)
                    and final_args
                ):
                    args_streamed_by_idx[tool_idx] = True
                    yield _chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": tool_idx,
                                    "function": {"arguments": final_args},
                                }
                            ]
                        }
                    )
            elif event_type == "response.output_item.done":
                item = event.get("item")
                if isinstance(item, Mapping) and item.get("type") == "function_call":
                    was_seen = (
                        _lookup_tool_idx(item.get("id"), event.get("output_index"))
                        is not None
                    )
                    tool_idx, call_id, name, final_args = _register_function_call(
                        item, output_index=event.get("output_index")
                    )
                    if not was_seen:
                        if final_args:
                            args_streamed_by_idx[tool_idx] = True
                        yield _chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tool_idx,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": final_args,
                                        },
                                    }
                                ]
                            }
                        )
                    elif not args_streamed_by_idx.get(tool_idx) and final_args:
                        args_streamed_by_idx[tool_idx] = True
                        yield _chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tool_idx,
                                        "function": {"arguments": final_args},
                                    }
                                ]
                            }
                        )
            elif event_type in {"response.completed", "response.incomplete"}:
                resp_obj = event.get("response") or {}
                if isinstance(resp_obj, Mapping):
                    for idx, item in enumerate(resp_obj.get("output") or []):
                        if not isinstance(item, Mapping) or item.get("type") != "function_call":
                            continue
                        candidate_call_id = str(
                            item.get("call_id") or item.get("id") or f"call_{idx}"
                        )
                        if (
                            candidate_call_id in call_id_seen
                            or _lookup_tool_idx(item.get("id"), None) is not None
                        ):
                            continue
                        tool_idx, call_id, name, final_args = _register_function_call(item)
                        if final_args:
                            args_streamed_by_idx[tool_idx] = True
                        yield _chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tool_idx,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": final_args,
                                        },
                                    }
                                ]
                            }
                        )
                status = (
                    resp_obj.get("status") if isinstance(resp_obj, Mapping) else None
                )
                if event_type == "response.incomplete" or status == "incomplete":
                    finish_reason = "length"
                elif next_tool_idx > 0:
                    finish_reason = "tool_calls"
                else:
                    finish_reason = "stop"
                completed_usage = (
                    resp_obj.get("usage") if isinstance(resp_obj, Mapping) else None
                )
                usage_payload: dict | None = None
                if isinstance(completed_usage, dict):
                    usage_payload = completed_usage
                    _owner._session_ledger().record_provider_payload(
                        completed_usage, provider="openai", model=model
                    )
                yield _chunk({}, finish_reason=finish_reason, usage=usage_payload)
            elif event_type in {"error", "response.failed", "response.cancelled"}:
                resp_obj = event.get("response")
                nested_err = (
                    resp_obj.get("error") if isinstance(resp_obj, Mapping) else None
                )
                err_obj = (
                    event.get("error")
                    or nested_err
                    or {
                        "message": f"OpenAI Responses stream terminated with {event_type}",
                        "type": event_type,
                    }
                )
                if not isinstance(err_obj, Mapping):
                    err_obj = {"message": str(err_obj), "type": event_type}
                yield f"data: {_owner.json.dumps({'error': dict(err_obj)})}\n\n"
    except _owner.requests.exceptions.RequestException as exc:
        _owner.logger.opt(exception=True).error(
            "OpenAI Responses: stream connection error (error_type={})",
            type(exc).__name__,
        )
        yield (
            "data: "
            + _owner.json.dumps(
                {"error": {"message": f"Stream connection error: {exc}"}}
            )
            + "\n\n"
        )
    finally:
        if response is not None:
            response.close()
    yield "data: [DONE]\n\n"


def _openai_stream_line_usage(line: str) -> dict | None:
    """Extract a usage dict from an OpenAI SSE line, best-effort.

    ``stream_options.include_usage`` is requested for chat-completions
    streams, so the final chunk carries usage; the substring guard at the
    call site avoids parsing every delta chunk (a false substring hit
    parses to a payload without a usage dict and returns None). The caller
    keeps the LAST seen usage and records once at normal loop end --
    OpenAI-compatible gateways sometimes emit cumulative usage per chunk.
    """
    from . import LLM_API_Calls as _owner

    try:
        data = line.removeprefix("data:").strip()
        if not data or data == "[DONE]":
            return None
        payload = _owner.json.loads(data)
        usage = payload.get("usage")
        if isinstance(usage, dict) and usage:
            return usage
    except Exception:
        pass
    return None
