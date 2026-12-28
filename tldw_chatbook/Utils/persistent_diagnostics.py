"""Strict admission boundary for metadata written to persistent diagnostics.

Chatbook's ordinary log lines may be descriptive, and since 2026-09-08 the log
file holds them too, with credentials and PII masked. A record written through
:func:`log_persistent_metadata` promises more: it accepts a small schema and
serializes values without arbitrary ``repr`` or exception text.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_PERSISTENT_METADATA_MARKER = "_tldw_metadata_only_record"
_SOURCE_PATH_FIELD = "_tldw_source_path"
_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]{0,127}$")
_EVENT_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_PRIVATE_TOKEN_MARKERS = (
    "api-key",
    "api_key",
    "apikey",
    "bearer",
    "password",
    "secret",
    "sentinel",
    "sk-",
)

_TOKEN_FIELDS = frozenset(
    {
        "provider",
        # TASK-2110: the provider the user configured that was NOT available,
        # recorded beside `provider` (the substitute actually running) whenever
        # the STT stack silently fell back -- `status=ok provider=<substitute>`
        # with no mention of the configured name is exactly the report that
        # made a 2026-08-03 degraded run read as healthy.
        "configured_provider",
        "model",
        "operation",
        "status",
        "tool_name",
        "result_type",
        "exception_type",
        "error_category",
        "server_key",
        "initiator",
        "decision",
        "phase",
        "transport",
        # TASK-1240. Names the subsystem an operational event came from
        # (`scheduling`, `app`, `logging`). Code-side identifiers only, held to
        # the same token regex as every other field here. Chosen to match the
        # label vocabulary in Metrics/metrics_logger.py rather than inventing a
        # second dialect for the same idea.
        "component",
        "attempt_id",
        "app_version",
        "python_version",
        "sqlite_version",
        # TASK-32533: the DOM id of the message pump whose handler raised an
        # `unhandled_exception`. A Textual widget that fails while mounting
        # leaves no Chatbook frame on the stack (the compose that created it
        # has already returned), so the id is what makes the site greppable.
        # Hyphenated, like every other id in this app's CSS -- a token, not an
        # identifier.
        "widget_id",
        "surface_refusal_kind",
    }
)
# TASK-32533: the raising frame of an `unhandled_exception` record -- module
# and function name of the frame that raised (`raise_*`) and of the deepest
# Chatbook frame on the stack (`site_*`), plus the class name of the pump that
# was dispatching. Dotted Python identifiers, which the token regex cannot
# hold: most handlers in this codebase are `_private`, and a leading underscore
# is not a token start. Never the message, never a path.
_IDENTIFIER_FIELDS = frozenset(
    {
        "raise_module",
        "raise_function",
        "site_module",
        "site_function",
        "widget_type",
        # TASK-32920: an `event_loop_stall` record's sampled stack -- the
        # innermost frame (`leaf_*`, often library code) and the Chatbook
        # frame above `site_*`. Same identifier-only contract as above.
        "leaf_module",
        "leaf_function",
        "caller_module",
        "caller_function",
    }
)
_INTEGER_FIELDS = frozenset(
    {
        "surface_prefix",
        "surface_suffix",
        "surface_incoming_changed",
        "surface_active_changed",
        "surface_replacement_span",
        "surface_start_sequence",
        "surface_end_sequence",
        "status_code",
        "payload_length",
        "duration_ms",
        "latency_ms",
        "retry_count",
        "unknown_argument_count",
        "result_size",
        "item_count",
        "batch_size",
        "chunk_count",
        # TASK-18908: UIResponsivenessMonitor stall telemetry -- observed
        # event-loop lag, the threshold it breached, and mount/remove churn
        # counts at the time of the stall.
        "lag_ms",
        "threshold_ms",
        "mounts",
        "removes",
        "sqlite_code",
        "native_callback_count",
        "native_fatal_status_bits",
        "native_capture_overflows",
        "native_invalid_frames",
        "native_invalid_timing",
        "native_capture_occupancy",
        "native_render_occupancy",
        # TASK-32533: line numbers of the `raise_*` / `site_*` frames.
        "raise_line",
        "site_line",
        "caller_line",
        "leaf_line",
    }
)
_BOOLEAN_FIELDS = frozenset({"cache_hit", "streaming", "cancelled", "capture_enabled"})
_LIST_FIELDS = frozenset(
    {
        "surface_domains",
        "argument_names",
        # TASK-18908: active timer/worker diagnostic names at stall time.
        # Values are the same code-side token names record_timer_created /
        # record_worker_started already hold, so the existing token list
        # serialization applies unchanged.
        "active_timers",
        "active_workers",
    }
)
_ALLOWED_FIELDS = (
    _TOKEN_FIELDS
    | _IDENTIFIER_FIELDS
    | _INTEGER_FIELDS
    | _BOOLEAN_FIELDS
    | _LIST_FIELDS
)


def _is_chatbook_record(record: logging.LogRecord) -> bool:
    """Return whether a record originated in installed Chatbook code."""

    if record.name == "tldw_chatbook" or record.name.startswith("tldw_chatbook."):
        return True
    source_path = Path(
        getattr(record, _SOURCE_PATH_FIELD, None) or getattr(record, "pathname", "")
    )
    try:
        source_path.resolve().relative_to(_PACKAGE_ROOT)
    except (OSError, ValueError):
        return False
    return True


def _safe_token(value: Any) -> str:
    """Serialize an approved identity value without retaining arbitrary text."""

    if isinstance(value, str):
        normalized = value.strip()
        lowered = normalized.casefold()
        if _TOKEN_RE.fullmatch(normalized) and not any(
            marker in lowered for marker in _PRIVATE_TOKEN_MARKERS
        ):
            return normalized
    return "invalid"


def safe_metadata_token(value: Any) -> str:
    """Return the same bounded token serialization used by persistent logs."""

    return _safe_token(value)


def _safe_identifier(value: Any) -> str:
    """Serialize a dotted ASCII Python identifier (a module or function name)."""

    if isinstance(value, str):
        normalized = value.strip()
        # TASK-32533 (review, Minor #3): CPython names synthetic frames
        # `<lambda>`, `<module>`, `<genexpr>`, `<listcomp>`. Those are not
        # identifiers, so they used to serialize to "invalid" -- the same dead
        # end this field exists to remove. Keep the name, drop the brackets.
        if len(normalized) > 2 and normalized[0] == "<" and normalized[-1] == ">":
            normalized = normalized[1:-1]
        if (
            0 < len(normalized) <= 128
            and normalized.isascii()
            and all(part.isidentifier() for part in normalized.split("."))
            and not any(
                marker in normalized.casefold() for marker in _PRIVATE_TOKEN_MARKERS
            )
        ):
            return normalized
    return "invalid"


def _safe_integer(value: Any) -> str:
    if isinstance(value, bool):
        return "invalid"
    if isinstance(value, int):
        return str(max(0, value))
    if isinstance(value, float) and math.isfinite(value):
        return str(max(0, int(value)))
    return "invalid"


def _safe_list(value: Any) -> str:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return "invalid"
    names = sorted({_safe_token(item) for item in value})
    if "invalid" in names:
        return "invalid"
    return ",".join(names) if names else "-"


def _format_metadata_value(field: str, value: Any) -> str:
    if field in _TOKEN_FIELDS:
        return _safe_token(value)
    if field in _IDENTIFIER_FIELDS:
        return _safe_identifier(value)
    if field in _INTEGER_FIELDS:
        return _safe_integer(value)
    if field in _BOOLEAN_FIELDS:
        return "true" if value is True else "false" if value is False else "invalid"
    if field in _LIST_FIELDS:
        return _safe_list(value)
    raise ValueError(f"unsupported persistent metadata field: {field}")


def log_persistent_metadata(
    target_logger: logging.Logger,
    level: int,
    event: str,
    **metadata: Any,
) -> None:
    """Emit one schema-validated record eligible for the persistent file sink.

    Arbitrary values, paths, exception strings, and object representations are
    deliberately unsupported. Invalid values for an approved field are
    represented as ``invalid`` instead of being echoed.
    """

    if not _EVENT_RE.fullmatch(event):
        raise ValueError("persistent diagnostic event must be a lowercase token")
    unsupported = sorted(set(metadata) - _ALLOWED_FIELDS)
    if unsupported:
        raise ValueError(
            "unsupported persistent metadata field(s): " + ", ".join(unsupported)
        )
    fields = [f"event={event}"]
    fields.extend(
        f"{field}={_format_metadata_value(field, metadata[field])}"
        for field in sorted(metadata)
    )
    target_logger.log(
        level,
        " ".join(fields),
        extra={_PERSISTENT_METADATA_MARKER: True},
    )


def persist_event(
    component: str,
    event: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Record one operational event in the persistent log.

    Uses stdlib logging deliberately. The persistent marker does not survive
    `Logging_Config._forward_loguru_to_standard`, which rebuilds `extra` from
    scratch -- and it must not: if the marker crossed that boundary, any code
    could write `logger.bind(_tldw_metadata_only_record=True).info(secret)` and
    bypass this module's schema entirely.

    The rest of the codebase uses `from loguru import logger`, and a record sent
    that way loses the marker and with it this module's schema. This wrapper
    exists so no call site has to know that.

    The logger is namespaced `tldw_chatbook.diagnostics.*` rather than the
    caller's module: naming it after the module would interleave persisted
    events with that module's descriptive records and expose them to any
    per-logger level configuration aimed at it. The prefix still satisfies
    `_is_chatbook_record`.

    `component` must be a bounded metadata token -- a code-side subsystem name
    such as `app`, `logging` or `scheduling`. It is used twice: as a schema
    field *and* raw, to build the logger name. The persistent formatter writes
    `%(name)s`, so an unvalidated `component` would put its text on disk while
    the schema field beside it read `invalid` and every guard reported success.
    A caller-derived value -- `persist_event(f"tool.{tool_name}", ...)` or
    `persist_event(f"provider.{provider}", ...)` -- is therefore rejected with
    `ValueError` rather than substituted: a non-token `component` means the
    caller has misunderstood the contract, and silently writing `invalid` would
    hide that.

    Args:
        component: Code-side subsystem name owning the event -- `app`,
            `logging`, `scheduling`. Must be a bounded metadata token; it is
            written to disk both as a schema field and inside the logger name.
        event: Event name, recorded as the `event` field. Validated against the
            persistent metadata schema.
        level: Standard `logging` level for the emitted record. Defaults to
            `logging.INFO`. Use `logging.ERROR` for failures; do not raise it
            to push a record past a handler or logger level gate, since these
            records also reach the terminal and the in-app Logs screen.
        **fields: Additional schema fields for the record (for example
            `status`, `operation`, `exception_type`). Each is validated and
            formatted by `log_persistent_metadata`; values outside the schema
            are rejected rather than written.

    Raises:
        ValueError: If `component` is not a bounded metadata token, or if
            `event`/`fields` violate the persistent metadata schema.
    """

    safe_component = safe_metadata_token(component)
    if safe_component == "invalid":
        raise ValueError("persist_event component must be a bounded metadata token")
    log_persistent_metadata(
        logging.getLogger(f"tldw_chatbook.diagnostics.{safe_component}"),
        level,
        event,
        component=safe_component,
        **fields,
    )


def exception_frames(error: BaseException) -> list[tuple[str, str, int | None]]:
    """Return ``(module, function, line)`` for each traceback frame, outermost first.

    TASK-32533. Identifiers only -- module ``__name__``, ``co_name`` and the
    line number -- so the result can be persisted through the metadata-only
    diagnostics schema without ever carrying the message or a file path.

    Args:
        error: A caught exception.

    Returns:
        The frames, or an empty list for an exception with no traceback.
    """
    frames: list[tuple[str, str, int | None]] = []
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        module = str(frame.f_globals.get("__name__", ""))
        frames.append((module, frame.f_code.co_name, trace.tb_lineno))
        trace = trace.tb_next
    return frames


def persist_failure(
    component: str,
    event: str,
    error: BaseException | None,
    *,
    level: int = logging.ERROR,
) -> None:
    """Record why something failed: each error's type and place, never its text.

    An error's message can quote a conversation or hold a path, so none is
    read. An error raised while handling another hides the real cause, so up
    to three errors behind the caught one get a record each, after its own.

    Args:
        component: As for :func:`persist_event`.
        event: Event name every record carries.
        error: The caught exception.
        level: Standard ``logging`` level. Pass ``logging.WARNING`` for a
            refusal the product makes on purpose.
    """
    for _ in range(4):
        if error is None:
            return
        frames = exception_frames(error)
        fields: dict[str, Any] = {}
        if frames:
            own = [f for f in frames if f[0].startswith("tldw_chatbook.")]
            for prefix, frame in (("raise", frames[-1]), ("site", (own or frames)[-1])):
                for part, value in zip(
                    ("module", "function", "line"), frame, strict=True
                ):
                    fields[f"{prefix}_{part}"] = value
        # A private class's leading underscore is not a token start.
        name = type(error).__name__.lstrip("_")
        persist_event(component, event, level=level, exception_type=name, **fields)
        cause = error.__cause__
        error = cause if cause is not None else error.__context__


class PersistentDiagnosticFilter(logging.Filter):
    """Admit only metadata-only Chatbook records to a persistent handler."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _is_chatbook_record(record):
            return getattr(record, _PERSISTENT_METADATA_MARKER, False) is True
        # Third-party diagnostics often include URLs, bodies, exception text,
        # or object reprs. They remain available to UI/terminal handlers but
        # have no trusted schema for persistent admission.
        return False


__all__ = [
    "PersistentDiagnosticFilter",
    "exception_frames",
    "log_persistent_metadata",
    "persist_event",
    "persist_failure",
    "safe_metadata_token",
]
