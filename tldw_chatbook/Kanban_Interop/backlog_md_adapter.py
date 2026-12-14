"""In-tree Backlog.md Kanban adapter implementing ``KanbanBoardSource`` (ADR-383).

Reads and mutates ``backlog/config.yml`` and ``backlog/tasks/*.md`` directly
using only stdlib + Chatbook's existing base dependencies (``PyYAML``,
``portalocker``, ``tldw_chatbook.Utils.path_validation``).

Key invariants:
- Cross-process write locks live under ``<user_data_dir>/kanban_locks/`` (or an
  injected ``lock_dir``) and are NEVER created inside the user's git repo.
- Every ``backlog/`` and ``.md`` access enforces strict path containment inside
  ``<project_root>/backlog``.
- Listing scans (``load_snapshot`` / ``load_column_preview``) parse YAML
  frontmatter only and reuse an in-memory ``(mtime_ns, size)`` cache so repos
  with 6,000+ tasks stay responsive.
- Writes are atomic (temp file + ``fsync`` + mode preservation + ``os.replace``)
  and surgical (untouched frontmatter keys/order and untouched Markdown bodies
  remain intact).
"""

from __future__ import annotations

import asyncio
import bisect
import hashlib
import logging
import math
import os
import re
import stat
import tempfile
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import portalocker
import yaml

from .board_models import (
    BoardCapabilities,
    BoardRef,
    BoardSnapshot,
    CardView,
    ChecklistItemView,
)
from tldw_chatbook.Utils.path_validation import (
    fold_path_part,
    validate_filename,
    validate_path,
)

from .board_source import (
    CardCreatePayload,
    CardUpdatePayload,
    ReadOnlyBoardError,
    StaleCardConflictError,
)

logger = logging.getLogger(__name__)

_YAML_SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_YAML_SAFE_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def _yaml_safe_load(text: str) -> Any:
    return yaml.load(text, Loader=_YAML_SAFE_LOADER)


def _yaml_safe_dump(data: Any) -> str:
    return yaml.dump(
        data,
        Dumper=_YAML_SAFE_DUMPER,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=4096,
    )

DEFAULT_STATUSES: tuple[str, ...] = ("To Do", "In Progress", "Done")
DEFAULT_PRIORITIES: tuple[str, ...] = ("high", "medium", "low")
DEFAULT_TASK_PREFIX = "task"
DEFAULT_FILE_MODE = 0o644

_BACKLOG_BOARD_KEY_PREFIX = "backlog_md:"

_CONFIG_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "project_name": ("project_name", "projectName"),
    "statuses": ("statuses",),
    "default_status": ("default_status", "defaultStatus"),
    "include_datetime_in_dates": (
        "include_datetime_in_dates",
        "include_date_time_in_dates",
        "includeDateTimeInDates",
        "includeDatetimeInDates",
    ),
    "task_prefix": ("task_prefix", "taskPrefix"),
    "zero_padded_ids": ("zero_padded_ids", "zeroPaddedIds"),
    "priorities": ("priorities",),
    "labels": ("labels",),
}

_SECTION_BEGIN_RE = re.compile(r"^<!-- SECTION:(?P<name>[A-Z0-9_ -]+):BEGIN -->\s*$")
_SECTION_END_RE = re.compile(r"^<!-- SECTION:(?P<name>[A-Z0-9_ -]+):END -->\s*$")
_MARKER_BEGIN_RE = re.compile(r"^<!-- (?P<name>[A-Z0-9_]+):BEGIN -->\s*$")
_MARKER_END_RE = re.compile(r"^<!-- (?P<name>[A-Z0-9_]+):END -->\s*$")
_CHECKLIST_LINE_RE = re.compile(
    r"^(?P<prefix>\s*[-*]\s+\[)(?P<mark>[ xX])(?P<mid>\]\s+)"
    r"(?:(?P<item_id>#[A-Za-z0-9_.-]+)\s+)?(?P<text>.*?)(?P<eol>\r?\n?)$"
)
_RAW_ID_LINE_RE = re.compile(r"^id:(?P<value>.*)$")
_NUMERIC_ID_RE = re.compile(r"^(?P<prefix>.+-)(?P<nums>\d+(?:\.\d+)*)$")
_HEADING_RE = re.compile(r"^##\s+(?P<title>.+?)\s*$")
_SLUG_UNSAFE_RE = re.compile(r"[^A-Za-z0-9]+")

_CHECKLIST_NAMES: dict[str, str] = {
    "AC": "Acceptance Criteria",
    "DOD": "Definition of Done",
}


class _TaskParseError(ValueError):
    """Internal parse error converted into a snapshot warning on scan."""


@dataclass(frozen=True)
class _DescTuple:
    """Sort-key wrapper that orders tuples in strict descending order."""

    value: tuple[int, ...]

    def __lt__(self, other: _DescTuple) -> bool:
        return self.value > other.value

    def __gt__(self, other: _DescTuple) -> bool:
        return self.value < other.value

    def __le__(self, other: _DescTuple) -> bool:
        return self.value >= other.value

    def __ge__(self, other: _DescTuple) -> bool:
        return self.value <= other.value


@dataclass(frozen=True)
class BacklogProjectConfig:
    """Normalized configuration parsed from ``backlog/config.yml``."""

    project_name: str
    statuses: tuple[str, ...]
    default_status: str
    task_prefix: str
    zero_padded_ids: int | None
    include_datetime_in_dates: bool
    priorities: tuple[str, ...]


@dataclass(frozen=True)
class _CachedScanEntry:
    fingerprint: tuple[int, int]
    card: CardView | None
    raw_status: str
    ordinal: float
    updated_sort_key: float
    numeric_id_tuple: tuple[int, ...]
    warning: str | None = None


@dataclass(frozen=True)
class _CachedDetailEntry:
    fingerprint: tuple[int, int]
    description: str
    checklists: tuple[ChecklistItemView, ...]
    checklist_done: int
    checklist_total: int


def _resolve_backlog_dir(project_root: Path) -> Path:
    """Validate and return ``<project_root>/backlog`` with strict containment."""
    resolved_root = project_root.expanduser().resolve()
    raw_backlog = resolved_root / "backlog"
    if raw_backlog.is_symlink():
        target = raw_backlog.resolve()
        if not target.is_relative_to(resolved_root):
            raise ValueError(
                f"Backlog directory symlink escapes project root: {project_root}"
            )
    return validate_path(raw_backlog, resolved_root, allow_hidden=True)


def _validate_backlog_subpath(
    path: Path, base_dir: Path, *, reject_symlink: bool = False
) -> Path:
    """Ensure ``path`` resolves strictly inside ``base_dir``."""
    if reject_symlink and path.is_symlink():
        raise ValueError(f"Refusing to operate through symlink: {path.name}")
    resolved_base = base_dir.resolve()
    return validate_path(path, resolved_base, allow_hidden=False)


def _lookup_config_value(raw: dict[str, Any], canonical_key: str) -> Any:
    """Fetch a config key supporting snake_case, camelCase, and case-insensitive match."""
    aliases = _CONFIG_KEY_ALIASES.get(canonical_key, (canonical_key,))
    for alias in aliases:
        if alias in raw:
            return raw[alias]
    folded_map = {str(k).casefold(): v for k, v in raw.items()}
    for alias in aliases:
        if alias.casefold() in folded_map:
            return folded_map[alias.casefold()]
    return None


def _coerce_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "1", "on"}:
            return True
        if lowered in {"false", "no", "0", "off"}:
            return False
    return default


def _coerce_optional_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            parsed = int(text)
            return parsed if parsed > 0 else None
    return None


def _coerce_string_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else ()
    if isinstance(value, (list, tuple)):
        items: list[str] = []
        for entry in value:
            if entry is None:
                continue
            text = str(entry).strip()
            if text:
                items.append(text)
        return tuple(items)
    text = str(value).strip()
    return (text,) if text else ()


def _dedupe_preserving_order(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for item in values:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return tuple(result)


def _load_raw_config_dict(project_root: Path) -> dict[str, Any]:
    """Read ``backlog/config.yml`` safely inside ``<project_root>/backlog``."""
    backlog_dir = _resolve_backlog_dir(project_root)
    config_path = backlog_dir / "config.yml"
    _validate_backlog_subpath(config_path, backlog_dir)
    if not config_path.exists():
        return {}
    text = config_path.read_text(encoding="utf-8-sig")
    loaded = _yaml_safe_load(text)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        logger.warning("Ignoring non-mapping backlog config at %s", config_path)
        return {}
    return loaded


def _parse_backlog_config_and_labels(
    project_root: Path,
) -> tuple[BacklogProjectConfig, tuple[str, ...]]:
    """Parse ``backlog/config.yml`` once, returning config and declared labels."""
    resolved_root = Path(project_root).expanduser().resolve()
    raw = _load_raw_config_dict(resolved_root)

    raw_name = _lookup_config_value(raw, "project_name")
    project_name = (
        str(raw_name).strip()
        if raw_name is not None and str(raw_name).strip()
        else (resolved_root.name or "Backlog")
    )

    raw_statuses = _dedupe_preserving_order(
        _coerce_string_tuple(_lookup_config_value(raw, "statuses"))
    )
    statuses = raw_statuses if raw_statuses else DEFAULT_STATUSES

    status_by_cf = {s.casefold(): s for s in statuses}
    raw_default_status = _lookup_config_value(raw, "default_status")
    if raw_default_status is not None and str(raw_default_status).strip():
        candidate = str(raw_default_status).strip()
        default_status = status_by_cf.get(candidate.casefold(), candidate)
    else:
        default_status = statuses[0]

    raw_prefix = _lookup_config_value(raw, "task_prefix")
    if raw_prefix is None and isinstance(raw.get("prefixes"), dict):
        raw_prefix = raw["prefixes"].get("task")
    task_prefix = (
        str(raw_prefix).strip()
        if raw_prefix is not None and str(raw_prefix).strip()
        else DEFAULT_TASK_PREFIX
    )

    zero_padded_ids = _coerce_optional_positive_int(
        _lookup_config_value(raw, "zero_padded_ids")
    )
    include_datetime = _coerce_bool(
        _lookup_config_value(raw, "include_datetime_in_dates"), True
    )

    raw_priorities = _dedupe_preserving_order(
        _coerce_string_tuple(_lookup_config_value(raw, "priorities"))
    )
    priorities = raw_priorities if raw_priorities else DEFAULT_PRIORITIES
    declared_labels = _coerce_string_tuple(_lookup_config_value(raw, "labels"))

    return (
        BacklogProjectConfig(
            project_name=project_name,
            statuses=statuses,
            default_status=default_status,
            task_prefix=task_prefix,
            zero_padded_ids=zero_padded_ids,
            include_datetime_in_dates=include_datetime,
            priorities=priorities,
        ),
        declared_labels,
    )


def parse_backlog_config(project_root: Path) -> BacklogProjectConfig:
    """Parse ``<project_root>/backlog/config.yml`` into a ``BacklogProjectConfig``.

    Args:
        project_root: Path to the project root containing ``backlog/``.

    Returns:
        Normalized ``BacklogProjectConfig`` with defaults applied for omitted fields.

    Raises:
        ValueError: If ``backlog/`` or ``backlog/config.yml`` escapes containment.
    """
    config, _ = _parse_backlog_config_and_labels(project_root)
    return config


def _format_utc_now(include_datetime: bool) -> str:
    now = datetime.now(timezone.utc)
    if include_datetime:
        return now.strftime("%Y-%m-%d %H:%M")
    return now.strftime("%Y-%m-%d")


def _format_frontmatter_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc) if value.tzinfo else value
        return dt.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    return text or None


def _parse_date_sort_key(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, datetime):
        dt = (
            value.astimezone(timezone.utc)
            if value.tzinfo
            else value.replace(tzinfo=timezone.utc)
        )
        return dt.timestamp()
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).timestamp()
    text = str(value).strip()
    if not text:
        return 0.0
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).timestamp()
    except ValueError:
        return 0.0


def _parse_ordinal(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return float("inf")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("inf")
    return numeric if math.isfinite(numeric) else float("inf")


def _parse_numeric_id_tuple(card_id: str) -> tuple[int, ...]:
    match = _NUMERIC_ID_RE.fullmatch(card_id.strip())
    if match is not None:
        return tuple(int(part) for part in match.group("nums").split("."))
    digits = re.findall(r"\d+", card_id)
    return tuple(int(part) for part in digits)


def _numeric_id_key(identifier: str) -> tuple[str, tuple[int, ...]] | None:
    match = _NUMERIC_ID_RE.fullmatch(identifier.strip())
    if match is None:
        return None
    prefix = match.group("prefix").casefold()
    nums = tuple(int(part) for part in match.group("nums").split("."))
    return (prefix, nums)


def _ids_match(left: str, right: str) -> bool:
    if left.strip().casefold() == right.strip().casefold():
        return True
    left_key = _numeric_id_key(left)
    return left_key is not None and left_key == _numeric_id_key(right)


def _infer_id_from_filename(filename: str) -> str | None:
    stem = Path(filename).stem
    head = stem.split(" - ", 1)[0].strip()
    match = _NUMERIC_ID_RE.fullmatch(head)
    if match is not None:
        return f"{match.group('prefix').upper()}{match.group('nums')}"
    return None


def _extract_top_level_id_int(identifier: str, task_prefix: str) -> int | None:
    pattern = re.compile(
        rf"^{re.escape(task_prefix)}-(\d+)(?:\.\d+)*$", re.IGNORECASE
    )
    match = pattern.fullmatch(identifier.strip())
    if match is not None:
        return int(match.group(1))
    return None


def _slugify_title(title: str) -> str:
    cleaned = _SLUG_UNSAFE_RE.sub("-", title.strip()).strip("-")
    if not cleaned:
        cleaned = "task"
    return cleaned[:80].rstrip("-") or "task"


def _split_frontmatter_and_body(
    source: str,
) -> tuple[bool, dict[str, Any], str, str]:
    had_bom = source.startswith("\ufeff")
    clean = source.lstrip("\ufeff")
    eol = "\r\n" if clean.startswith("---\r\n") else "\n"
    lines = clean.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        raise _TaskParseError("Missing YAML frontmatter")

    closing_index: int | None = None
    for idx, line in enumerate(lines[1:], start=1):
        if line.rstrip("\r\n") == "---":
            closing_index = idx
            break
    if closing_index is None:
        raise _TaskParseError("Unterminated YAML frontmatter")

    yaml_text = "".join(lines[1:closing_index])
    try:
        loaded = _yaml_safe_load(yaml_text)
    except yaml.YAMLError as exc:
        raise _TaskParseError(f"Invalid YAML frontmatter: {exc}") from exc
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise _TaskParseError("Frontmatter must be a YAML mapping")

    body = "".join(lines[closing_index + 1 :])
    return had_bom, loaded, body, eol


def _serialize_task_markdown(
    frontmatter: dict[str, Any],
    body: str,
    *,
    eol: str = "\n",
    had_bom: bool = False,
) -> str:
    dumped = _yaml_safe_dump(frontmatter)
    if eol != "\n":
        dumped = dumped.replace("\n", eol)
    if dumped and not dumped.endswith(eol):
        dumped += eol
    prefix = "\ufeff" if had_bom else ""
    return f"{prefix}---{eol}{dumped}---{eol}{body}"


def _atomic_write_text(
    target: Path,
    content: str,
    *,
    base_dir: Path,
    default_mode: int = DEFAULT_FILE_MODE,
) -> None:
    resolved_target = _validate_backlog_subpath(target, base_dir, reject_symlink=True)
    resolved_parent = _validate_backlog_subpath(
        resolved_target.parent, base_dir, reject_symlink=False
    )
    resolved_parent.mkdir(parents=True, exist_ok=True)

    mode = (
        stat.S_IMODE(resolved_target.stat().st_mode)
        if resolved_target.exists()
        else default_mode
    )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=resolved_parent,
            prefix=f".{resolved_target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, resolved_target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _salvage_frontmatter_id(path: Path) -> str | None:
    """Best-effort frontmatter ``id:`` read for next-ID allocation."""
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            if fh.readline().rstrip("\r\n") != "---":
                return None
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                if line == "---":
                    return None
                match = _RAW_ID_LINE_RE.match(line)
                if match is not None:
                    val = match.group("value").strip().strip("\"'").strip()
                    return val or None
    except OSError:
        return None
    return None


def _parse_body_details(
    body: str,
) -> tuple[str, tuple[ChecklistItemView, ...], int, int]:
    """Parse description and AC/DOD checklist items from a Markdown task body."""
    lines = body.splitlines(keepends=True)
    desc_lines: list[str] | None = None
    checklists: list[ChecklistItemView] = []

    open_kind: str | None = None  # "SECTION" or marker name
    open_name: str | None = None
    buffer: list[str] = []

    for line in lines:
        if open_kind is None:
            sec_begin = _SECTION_BEGIN_RE.match(line)
            if sec_begin is not None:
                open_kind = "SECTION"
                open_name = sec_begin.group("name").strip().upper()
                buffer = []
                continue
            mark_begin = _MARKER_BEGIN_RE.match(line)
            if mark_begin is not None:
                open_kind = mark_begin.group("name").strip().upper()
                open_name = open_kind
                buffer = []
                continue
            continue

        if open_kind == "SECTION":
            sec_end = _SECTION_END_RE.match(line)
            if (
                sec_end is not None
                and sec_end.group("name").strip().upper() == open_name
            ):
                if open_name == "DESCRIPTION" and desc_lines is None:
                    desc_lines = list(buffer)
                open_kind = None
                open_name = None
                buffer = []
                continue
        else:
            mark_end = _MARKER_END_RE.match(line)
            if (
                mark_end is not None
                and mark_end.group("name").strip().upper() == open_name
            ):
                if open_name in _CHECKLIST_NAMES:
                    checklist_name = _CHECKLIST_NAMES[open_name]
                    ordinal = 0
                    for raw_item in buffer:
                        match = _CHECKLIST_LINE_RE.match(raw_item)
                        if match is None:
                            continue
                        ordinal += 1
                        raw_item_id = match.group("item_id")
                        item_id = raw_item_id if raw_item_id else str(ordinal)
                        checklists.append(
                            ChecklistItemView(
                                checklist_id=open_name,
                                checklist_name=checklist_name,
                                item_id=item_id,
                                text=match.group("text").strip(),
                                checked=match.group("mark").lower() == "x",
                            )
                        )
                open_kind = None
                open_name = None
                buffer = []
                continue

        buffer.append(line)

    if desc_lines is not None:
        description = "".join(desc_lines).strip()
    else:
        description = _extract_legacy_description(lines)

    checklist_tuple = tuple(checklists)
    done_count = sum(1 for item in checklist_tuple if item.checked)
    return description, checklist_tuple, done_count, len(checklist_tuple)


def _extract_legacy_description(lines: list[str]) -> str:
    """Fallback description extraction for tasks without DESCRIPTION markers."""
    in_desc_heading = False
    collected: list[str] = []
    saw_any_heading_or_marker = False

    for line in lines:
        stripped = line.strip()
        heading_match = _HEADING_RE.match(stripped)
        if heading_match is not None:
            saw_any_heading_or_marker = True
            if heading_match.group("title").strip().casefold() == "description":
                in_desc_heading = True
                continue
            if in_desc_heading:
                break
            continue
        if _MARKER_BEGIN_RE.match(line) or _SECTION_BEGIN_RE.match(line):
            saw_any_heading_or_marker = True
            if in_desc_heading:
                break
            continue
        if in_desc_heading:
            collected.append(line)

    if collected:
        return "".join(collected).strip()
    if not saw_any_heading_or_marker:
        return "".join(lines).strip()
    return ""


def _normalize_newlines(text: str, eol: str) -> str:
    """Normalize internal line breaks in ``text`` to ``eol`` (LF or CRLF)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.replace("\n", eol) if eol != "\n" else normalized


def _plan_surgical_ordinals(
    items: Sequence[tuple[float, tuple[Any, ...]]],
) -> dict[int, int]:
    """Compute the minimal map ``{index: new_int_ordinal}`` to achieve ``items`` order.

    Each element of ``items`` is ``(current_ordinal, sort_tail)`` where cards
    without an explicit ``ordinal`` use ``float("inf")``.

    Guarantees:
    - If ``items`` is already strictly sorted under ``(ordinal, sort_tail)``,
      returns ``{}`` (zero disk writes).
    - Preserves the longest trailing ``inf``-ordinal suffix whose ``sort_tail``
      is already strictly increasing so untouched trailing tasks never gain an
      ``ordinal`` or ``updated_date`` diff.
    - Inside the remaining prefix, keeps a longest strictly increasing
      subsequence of existing finite ordinals as anchors and assigns strictly
      increasing integer ordinals only to the cards that must move (dropping
      tightly packed anchors only when no integer gap exists between them).
    """
    n = len(items)
    if n <= 1:
        return {}

    if all(items[i] < items[i + 1] for i in range(n - 1)):
        return {}

    # Longest trailing inf-ordinal suffix that is already strictly sorted.
    suffix_start = n
    for idx in range(n - 1, -1, -1):
        ord_val, tail = items[idx]
        if not math.isinf(ord_val):
            break
        if suffix_start < n and not (tail < items[suffix_start][1]):
            break
        suffix_start = idx

    prefix_len = suffix_start
    if prefix_len == 0:
        return {}

    # Longest strictly increasing subsequence of finite ordinals in [0, prefix_len).
    tails_val: list[float] = []
    tails_idx: list[int] = []
    prev_link: dict[int, int] = {}
    for idx in range(prefix_len):
        ord_val = items[idx][0]
        if math.isinf(ord_val):
            continue
        pos = bisect.bisect_left(tails_val, ord_val)
        if pos == len(tails_val):
            tails_val.append(ord_val)
            tails_idx.append(idx)
        else:
            tails_val[pos] = ord_val
            tails_idx[pos] = idx
        if pos > 0:
            prev_link[idx] = tails_idx[pos - 1]

    anchors: list[int] = []
    if tails_idx:
        cur: int | None = tails_idx[-1]
        while cur is not None:
            anchors.append(cur)
            cur = prev_link.get(cur)
        anchors.reverse()

    # Drop colliding anchors whenever a bounded gap cannot fit k strict integers.
    changed = True
    while changed and len(anchors) >= 2:
        changed = False
        for pos in range(len(anchors) - 1):
            left_idx = anchors[pos]
            right_idx = anchors[pos + 1]
            k = right_idx - left_idx - 1
            if k <= 0:
                continue
            lo = math.floor(items[left_idx][0])
            hi = math.ceil(items[right_idx][0])
            if lo + k >= hi:
                # Drop the right anchor (re-space the minimal tight cluster).
                anchors.pop(pos + 1)
                changed = True
                break

    updates: dict[int, int] = {}
    boundaries: list[tuple[int, float | None]] = [(-1, None)]
    for anchor_idx in anchors:
        boundaries.append((anchor_idx, items[anchor_idx][0]))
    boundaries.append((prefix_len, None))

    for b_pos in range(len(boundaries) - 1):
        left_idx, left_ord = boundaries[b_pos]
        right_idx, right_ord = boundaries[b_pos + 1]
        k = right_idx - left_idx - 1
        if k <= 0:
            continue

        if left_ord is None and right_ord is None:
            assigned = [(offset + 1) * 1000 for offset in range(k)]
        elif left_ord is not None and right_ord is None:
            base = math.floor(left_ord)
            assigned = [base + (offset + 1) * 1000 for offset in range(k)]
        elif left_ord is None and right_ord is not None:
            hi = math.ceil(right_ord)
            if hi > k * 1000:
                assigned = [(offset + 1) * 1000 for offset in range(k)]
            elif hi > k:
                step = hi / (k + 1)
                assigned = []
                prev_v = 0
                for offset in range(k):
                    rem = k - offset
                    candidate = int(round(step * (offset + 1)))
                    v = max(prev_v + 1, min(hi - rem, candidate))
                    assigned.append(v)
                    prev_v = v
            else:
                assigned = [hi - (k - offset) * 1000 for offset in range(k)]
        else:
            lo = math.floor(left_ord)
            hi = math.ceil(right_ord)
            step = (hi - lo) / (k + 1)
            assigned = []
            prev_v = lo
            for offset in range(k):
                rem = k - offset
                candidate = lo + int(round(step * (offset + 1)))
                v = max(prev_v + 1, min(hi - rem, candidate))
                assigned.append(v)
                prev_v = v

        for offset, new_ord in enumerate(assigned):
            target_idx = left_idx + 1 + offset
            updates[target_idx] = new_ord

    return updates


def _splice_description(body: str, description: str, *, eol: str) -> str:
    """Surgically replace the owned DESCRIPTION section in ``body``."""
    lines = body.splitlines(keepends=True)
    begin_idx: int | None = None
    end_idx: int | None = None

    for idx, line in enumerate(lines):
        if begin_idx is None:
            match = _SECTION_BEGIN_RE.match(line)
            if match is not None and match.group("name").strip().upper() == "DESCRIPTION":
                begin_idx = idx
        else:
            match = _SECTION_END_RE.match(line)
            if match is not None and match.group("name").strip().upper() == "DESCRIPTION":
                end_idx = idx
                break

    cleaned = _normalize_newlines(description.strip(), eol)
    replacement_lines = [f"{cleaned}{eol}"] if cleaned else []

    if begin_idx is not None and end_idx is not None:
        return "".join(lines[: begin_idx + 1] + replacement_lines + lines[end_idx:])

    desc_block = (
        f"## Description{eol}{eol}"
        f"<!-- SECTION:DESCRIPTION:BEGIN -->{eol}"
        + (f"{cleaned}{eol}" if cleaned else "")
        + f"<!-- SECTION:DESCRIPTION:END -->{eol}"
    )

    # Check if an unmarked `## Description` heading already exists.
    heading_idx: int | None = None
    next_section_idx: int = len(lines)
    for idx, line in enumerate(lines):
        match = _HEADING_RE.match(line.strip())
        if heading_idx is None:
            if match is not None and match.group("title").strip().casefold() == "description":
                heading_idx = idx
        else:
            if (
                match is not None
                or _MARKER_BEGIN_RE.match(line)
                or _SECTION_BEGIN_RE.match(line)
            ):
                next_section_idx = idx
                break

    if heading_idx is not None:
        suffix = "".join(lines[next_section_idx:])
        sep = eol if suffix and not suffix.startswith(eol) else ""
        return "".join(lines[:heading_idx]) + desc_block + sep + suffix

    if not body.strip():
        return f"{eol}{desc_block}"
    leading = eol if not body.startswith(eol) else ""
    return f"{eol}{desc_block}{leading}{body}"


def _find_checklist_block_bounds(
    lines: list[str], checklist_id: str
) -> tuple[int, int] | None:
    target = checklist_id.strip().upper()
    begin_idx: int | None = None
    for idx, line in enumerate(lines):
        if begin_idx is None:
            match = _MARKER_BEGIN_RE.match(line)
            if match is not None and match.group("name").strip().upper() == target:
                begin_idx = idx
        else:
            match = _MARKER_END_RE.match(line)
            if match is not None and match.group("name").strip().upper() == target:
                return begin_idx, idx
    return None


def _toggle_checklist_line_in_body(
    body: str,
    *,
    checklist_id: str,
    item_id: str,
    checked: bool,
) -> str:
    """Flip ONLY the single target ``[ ]`` / ``[x]`` line in ``body``."""
    target_block = checklist_id.strip().upper()
    if target_block not in _CHECKLIST_NAMES:
        raise ValueError(f"Unsupported Backlog.md checklist_id: {checklist_id!r}")

    lines = body.splitlines(keepends=True)
    bounds = _find_checklist_block_bounds(lines, target_block)
    if bounds is None:
        raise ValueError(f"Checklist section {target_block!r} not found")

    begin_idx, end_idx = bounds
    wanted_raw = item_id.strip()
    wanted_bare = wanted_raw.lstrip("#")
    new_mark = "x" if checked else " "

    ordinal = 0
    matched_idx: int | None = None
    matched_groups: re.Match[str] | None = None

    for idx in range(begin_idx + 1, end_idx):
        match = _CHECKLIST_LINE_RE.match(lines[idx])
        if match is None:
            continue
        ordinal += 1
        raw_id = match.group("item_id")
        if raw_id is not None:
            if raw_id == wanted_raw or raw_id.lstrip("#") == wanted_bare:
                matched_idx = idx
                matched_groups = match
                break
        elif str(ordinal) == wanted_bare:
            matched_idx = idx
            matched_groups = match
            break

    if matched_idx is None or matched_groups is None:
        raise ValueError(
            f"Checklist item {item_id!r} not found in {target_block!r} section"
        )

    old_line = lines[matched_idx]
    mark_start, mark_end = matched_groups.span("mark")
    lines[matched_idx] = old_line[:mark_start] + new_mark + old_line[mark_end:]
    return "".join(lines)


def _add_checklist_line_in_body(
    body: str,
    *,
    checklist_id: str,
    text: str,
    eol: str,
) -> str:
    """Append ``- [ ] #<next_idx> <text>`` inside AC/DOD block (creating if absent)."""
    target_block = checklist_id.strip().upper()
    if target_block not in _CHECKLIST_NAMES:
        raise ValueError(f"Unsupported Backlog.md checklist_id: {checklist_id!r}")

    cleaned = " ".join(text.strip().splitlines()).strip()
    if not cleaned:
        raise ValueError("Checklist item text cannot be empty")

    lines = body.splitlines(keepends=True)
    bounds = _find_checklist_block_bounds(lines, target_block)
    if bounds is not None:
        begin_idx, end_idx = bounds
        max_num = 0
        count = 0
        for idx in range(begin_idx + 1, end_idx):
            match = _CHECKLIST_LINE_RE.match(lines[idx])
            if match is None:
                continue
            count += 1
            raw_id = match.group("item_id")
            if raw_id is not None:
                bare = raw_id.lstrip("#")
                if bare.isdigit():
                    max_num = max(max_num, int(bare))
        next_idx = max(max_num, count) + 1
        new_line = f"- [ ] #{next_idx} {cleaned}{eol}"
        if end_idx > 0 and not lines[end_idx - 1].endswith(("\n", "\r\n")):
            lines[end_idx - 1] += eol
        lines.insert(end_idx, new_line)
        return "".join(lines)

    heading = _CHECKLIST_NAMES[target_block]
    section_text = (
        f"## {heading}{eol}"
        f"<!-- {target_block}:BEGIN -->{eol}"
        f"- [ ] #1 {cleaned}{eol}"
        f"<!-- {target_block}:END -->{eol}"
    )
    if not body:
        return f"{eol}{section_text}"
    if body.endswith(f"{eol}{eol}"):
        return f"{body}{section_text}"
    if body.endswith(("\n", "\r\n")):
        return f"{body}{eol}{section_text}"
    return f"{body}{eol}{eol}{section_text}"


def _read_exact_text(path: Path, *, errors: str = "strict") -> str:
    """Read UTF-8 text without newline translation so CRLF/LF stay byte-exact."""
    with path.open("r", encoding="utf-8", errors=errors, newline="") as handle:
        return handle.read()


def _require_backlog_board_ref(
    board_ref: BoardRef, *, expected_root: Path | None = None
) -> None:
    if board_ref.source_kind != "backlog_md":
        raise ValueError(
            f"BacklogMdBoardAdapter cannot handle source_kind={board_ref.source_kind!r}"
        )
    if expected_root is not None and board_ref.project_root is not None:
        if Path(board_ref.project_root).expanduser().resolve() != expected_root:
            raise ValueError(
                f"BoardRef project_root {board_ref.project_root!r} does not match "
                f"adapter root {str(expected_root)!r}"
            )


def _require_writable(
    board_ref: BoardRef, *, expected_root: Path | None = None
) -> None:
    _require_backlog_board_ref(board_ref, expected_root=expected_root)
    if board_ref.read_only:
        raise ReadOnlyBoardError(f"Board {board_ref.name!r} is read-only")


class BacklogMdBoardAdapter:
    """In-tree ``KanbanBoardSource`` adapter for a Backlog.md project root."""

    def __init__(
        self,
        project_root: Path | str,
        *,
        lock_dir: Path | str | None = None,
        excluded_rel_paths: Sequence[Sequence[str]] = (),
    ) -> None:
        self.project_root: Path = Path(project_root).expanduser().resolve()
        self.backlog_dir: Path = self.project_root / "backlog"
        self._lock_dir: Path | None = (
            Path(lock_dir).expanduser().resolve() if lock_dir is not None else None
        )
        self._excluded_rel_paths: tuple[tuple[str, ...], ...] = tuple(
            sorted(
                {
                    tuple(fold_path_part(str(part)) for part in entry if str(part))
                    for entry in excluded_rel_paths
                    if entry
                }
            )
        )
        self._io_lock = threading.RLock()
        self._cache_lock = threading.RLock()
        self._scan_cache: dict[Path, _CachedScanEntry] = {}
        self._detail_cache: dict[Path, _CachedDetailEntry] = {}
        self._path_by_card_id: dict[str, Path] = {}

    def _is_path_excluded(self, path: Path) -> bool:
        """Return True if ``path`` matches or lies under any binding exclusion."""
        if not self._excluded_rel_paths:
            return False
        try:
            rel = path.resolve().relative_to(self.project_root)
        except (OSError, RuntimeError, ValueError):
            return False
        rel_parts = tuple(fold_path_part(part) for part in rel.parts)
        for excl in self._excluded_rel_paths:
            if len(excl) <= len(rel_parts) and rel_parts[: len(excl)] == excl:
                return True
        return False

    def _get_lock_path(self) -> Path:
        digest = hashlib.sha256(str(self.project_root).encode("utf-8")).hexdigest()[:16]
        if self._lock_dir is not None:
            lock_base = self._lock_dir
        else:
            from tldw_chatbook.Utils.paths import get_user_data_dir

            lock_base = get_user_data_dir() / "kanban_locks"
        lock_base.mkdir(parents=True, exist_ok=True)
        return lock_base / f"project-{digest}.lock"

    @contextmanager
    def _acquire_project_lock(self) -> Iterator[None]:
        with self._io_lock:
            with portalocker.Lock(
                str(self._get_lock_path()), mode="a+", timeout=15.0
            ):
                yield

    def _resolved_backlog_dir(self) -> Path:
        return _resolve_backlog_dir(self.project_root)

    def _resolved_tasks_dir(self, *, create: bool = False) -> Path:
        backlog_dir = self._resolved_backlog_dir()
        tasks_dir = backlog_dir / "tasks"
        if create and not tasks_dir.exists():
            _validate_backlog_subpath(tasks_dir, backlog_dir, reject_symlink=True)
            tasks_dir.mkdir(parents=True, exist_ok=True)
        return _validate_backlog_subpath(tasks_dir, backlog_dir)

    def make_board_ref(
        self,
        *,
        read_only: bool = False,
        origin: Literal["config", "workspace"] = "config",
    ) -> BoardRef:
        """Build a canonical ``BoardRef`` for this Backlog.md project root."""
        config = parse_backlog_config(self.project_root)
        return BoardRef(
            board_key=f"{_BACKLOG_BOARD_KEY_PREFIX}{self.project_root}",
            source_kind="backlog_md",
            name=config.project_name,
            read_only=read_only,
            origin=origin,
            project_root=str(self.project_root),
        )

    def get_card_fingerprint(self, card_id: str) -> tuple[int, int] | None:
        """Return ``(mtime_ns, size)`` for ``card_id``, or ``None`` if absent."""
        path = self._find_card_path_sync(card_id)
        if path is None:
            return None
        try:
            st = path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _read_frontmatter_file(self, path: Path) -> dict[str, Any]:
        """Read and parse ONLY the leading YAML frontmatter block of ``path``."""
        yaml_lines: list[str] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            first_line = handle.readline()
            if not first_line or first_line.rstrip("\r\n") != "---":
                raise _TaskParseError("Missing YAML frontmatter")
            closed = False
            for line in handle:
                if line.rstrip("\r\n") == "---":
                    closed = True
                    break
                yaml_lines.append(line)
            if not closed:
                raise _TaskParseError("Unterminated YAML frontmatter")

        try:
            loaded = _yaml_safe_load("".join(yaml_lines))
        except yaml.YAMLError as exc:
            raise _TaskParseError(f"Invalid YAML frontmatter: {exc}") from exc
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise _TaskParseError("Frontmatter must be a YAML mapping")
        return loaded

    def _build_scan_entry(
        self,
        resolved_path: Path,
        fingerprint: tuple[int, int],
        frontmatter: dict[str, Any],
    ) -> _CachedScanEntry:
        raw_id = frontmatter.get("id")
        card_id = (
            str(raw_id).strip()
            if raw_id is not None and str(raw_id).strip()
            else (_infer_id_from_filename(resolved_path.name) or "")
        )
        raw_title = frontmatter.get("title")
        title = str(raw_title).strip() if raw_title is not None else ""
        if not card_id and not title:
            raise _TaskParseError("Missing both 'id' and 'title' in frontmatter")
        if not card_id:
            card_id = resolved_path.stem
        if not title:
            title = card_id

        raw_status = str(frontmatter.get("status") or "").strip()
        raw_priority = frontmatter.get("priority")
        priority = (
            str(raw_priority).strip()
            if raw_priority is not None and str(raw_priority).strip()
            else None
        )
        labels = _coerce_string_tuple(frontmatter.get("labels"))
        raw_assignees = frontmatter.get("assignee")
        if raw_assignees is None:
            raw_assignees = frontmatter.get("assignees")
        assignees = _coerce_string_tuple(raw_assignees)

        raw_milestone = frontmatter.get("milestone")
        milestone = (
            str(raw_milestone).strip()
            if raw_milestone is not None and str(raw_milestone).strip()
            else None
        )

        ordinal = _parse_ordinal(frontmatter.get("ordinal"))
        updated_raw = frontmatter.get("updated_date")
        created_raw = frontmatter.get("created_date")
        updated_at = _format_frontmatter_date(
            updated_raw if updated_raw is not None else created_raw
        )
        updated_sort_key = _parse_date_sort_key(
            updated_raw if updated_raw is not None else created_raw
        )

        card = CardView(
            id=card_id,
            list_id=raw_status,
            title=title,
            status=raw_status,
            description="",
            priority=priority,
            due_date=None,
            labels=labels,
            assignees=assignees,
            milestone=milestone,
            checklists=(),
            checklist_done=0,
            checklist_total=0,
            position=ordinal if math.isfinite(ordinal) else 0.0,
            updated_at=updated_at,
            source_path=str(resolved_path),
            details_loaded=False,
        )
        return _CachedScanEntry(
            fingerprint=fingerprint,
            card=card,
            raw_status=raw_status,
            ordinal=ordinal,
            updated_sort_key=updated_sort_key,
            numeric_id_tuple=_parse_numeric_id_tuple(card_id),
            warning=None,
        )

    def _scan_tasks_sync(
        self,
    ) -> tuple[list[tuple[Path, _CachedScanEntry]], list[str]]:
        """Scan ``backlog/tasks/*.md`` using the ``(mtime_ns, size)`` cache."""
        backlog_dir = self._resolved_backlog_dir()
        tasks_dir_raw = backlog_dir / "tasks"
        if not tasks_dir_raw.exists():
            with self._cache_lock:
                self._scan_cache.clear()
                self._detail_cache.clear()
                self._path_by_card_id.clear()
            return [], []

        tasks_dir = _validate_backlog_subpath(tasks_dir_raw, backlog_dir)
        entries: list[tuple[Path, _CachedScanEntry]] = []
        warnings: list[str] = []
        seen_paths: set[Path] = set()
        seen_card_ids: dict[str, Path] = {}
        new_id_map: dict[str, Path] = {}

        with os.scandir(tasks_dir) as it:
            dir_entries = sorted(it, key=lambda item: item.name)

        for entry in dir_entries:
            name = entry.name
            if (
                name.startswith(".")
                or not name.lower().endswith(".md")
                or name in {".", ".."}
                or "/" in name
                or "\\" in name
                or "\x00" in name
            ):
                continue

            try:
                if entry.is_symlink():
                    resolved_path = _validate_backlog_subpath(
                        Path(entry.path), tasks_dir
                    )
                    _validate_backlog_subpath(resolved_path, backlog_dir)
                    if not resolved_path.is_file():
                        continue
                    st = resolved_path.stat()
                else:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    resolved_path = tasks_dir / name
                    st = entry.stat(follow_symlinks=False)
            except ValueError:
                logger.warning("Skipping task file outside backlog root: %s", name)
                warnings.append(f"Skipped unsafe path: {name}")
                continue
            except OSError as exc:
                logger.warning("Unable to stat task file %s: %s", name, exc)
                warnings.append(f"Unreadable task file {name}: {exc}")
                continue

            if resolved_path in seen_paths or self._is_path_excluded(resolved_path):
                continue
            fingerprint = (st.st_mtime_ns, st.st_size)
            seen_paths.add(resolved_path)

            with self._cache_lock:
                cached = self._scan_cache.get(resolved_path)

            if cached is not None and cached.fingerprint == fingerprint:
                scan_entry = cached
            else:
                try:
                    frontmatter = self._read_frontmatter_file(resolved_path)
                    scan_entry = self._build_scan_entry(
                        resolved_path, fingerprint, frontmatter
                    )
                except (OSError, UnicodeDecodeError, _TaskParseError) as exc:
                    logger.warning("Skipping malformed task file %s: %s", name, exc)
                    scan_entry = _CachedScanEntry(
                        fingerprint=fingerprint,
                        card=None,
                        raw_status="",
                        ordinal=float("inf"),
                        updated_sort_key=0.0,
                        numeric_id_tuple=(),
                        warning=f"{name}: {exc}",
                    )
                with self._cache_lock:
                    self._scan_cache[resolved_path] = scan_entry
                    detail_cached = self._detail_cache.get(resolved_path)
                    if (
                        detail_cached is not None
                        and detail_cached.fingerprint != fingerprint
                    ):
                        self._detail_cache.pop(resolved_path, None)

            if scan_entry.warning is not None:
                warnings.append(scan_entry.warning)
            elif scan_entry.card is not None:
                canonical_id = scan_entry.card.id.casefold()
                existing_path = seen_card_ids.get(canonical_id)
                if existing_path is not None:
                    logger.warning(
                        "Skipping duplicate task id %r in %s (already defined in %s)",
                        scan_entry.card.id,
                        name,
                        existing_path.name,
                    )
                    warnings.append(
                        f"{name}: duplicate task id {scan_entry.card.id!r} "
                        f"(already defined in {existing_path.name})"
                    )
                else:
                    seen_card_ids[canonical_id] = resolved_path
                    entries.append((resolved_path, scan_entry))
                    new_id_map[scan_entry.card.id] = resolved_path

        with self._cache_lock:
            stale_paths = [p for p in self._scan_cache if p not in seen_paths]
            for stale in stale_paths:
                self._scan_cache.pop(stale, None)
                self._detail_cache.pop(stale, None)
            self._path_by_card_id = new_id_map

        return entries, warnings

    def _find_card_path_sync(self, card_id: str) -> Path | None:
        """Locate the validated task file path for ``card_id``."""
        backlog_dir = self._resolved_backlog_dir()
        tasks_dir_raw = backlog_dir / "tasks"
        if not tasks_dir_raw.exists():
            return None
        tasks_dir = _validate_backlog_subpath(tasks_dir_raw, backlog_dir)

        with self._cache_lock:
            cached_path = self._path_by_card_id.get(card_id)
            if cached_path is None:
                for known_id, known_path in self._path_by_card_id.items():
                    if _ids_match(known_id, card_id):
                        cached_path = known_path
                        break

        if cached_path is not None and cached_path.exists():
            try:
                resolved = _validate_backlog_subpath(cached_path, tasks_dir)
                _validate_backlog_subpath(resolved, backlog_dir)
                if not self._is_path_excluded(resolved):
                    return resolved
            except ValueError:
                pass

        # Fallback: scan tasks directory (also picks up externally added files).
        self._scan_tasks_sync()
        with self._cache_lock:
            direct = self._path_by_card_id.get(card_id)
            if direct is not None and direct.exists():
                return direct
            for known_id, known_path in self._path_by_card_id.items():
                if _ids_match(known_id, card_id) and known_path.exists():
                    return known_path
        return None

    def _normalize_status(
        self,
        raw_status: str,
        config: BacklogProjectConfig,
    ) -> tuple[str, bool]:
        """Return ``(canonical_status, is_known_configured_status)``."""
        status_by_cf = {s.casefold(): s for s in config.statuses}
        stripped = raw_status.strip()
        if not stripped:
            return (
                config.default_status,
                config.default_status.casefold() in status_by_cf,
            )
        matched = status_by_cf.get(stripped.casefold())
        if matched is not None:
            return matched, True
        return stripped, False

    def _normalize_priority(
        self,
        priority: str | None,
        config: BacklogProjectConfig,
    ) -> str | None:
        if priority is None:
            return None
        stripped = priority.strip()
        if not stripped:
            return None
        prio_by_cf = {p.casefold(): p for p in config.priorities}
        return prio_by_cf.get(stripped.casefold(), stripped)

    def _build_columns_sync(
        self,
        config: BacklogProjectConfig,
        declared_labels: tuple[str, ...] = (),
    ) -> tuple[
        tuple[str, ...],
        dict[str, tuple[CardView, ...]],
        tuple[str, ...],
        tuple[str, ...],
    ]:
        entries, warnings = self._scan_tasks_sync()

        grouped: dict[str, list[tuple[_CachedScanEntry, CardView]]] = {
            status: [] for status in config.statuses
        }
        unknown_statuses_by_cf: dict[str, str] = {}
        label_set: set[str] = set(declared_labels)

        with self._cache_lock:
            detail_cache_snapshot = dict(self._detail_cache)

        for resolved_path, scan_entry in entries:
            base_card = scan_entry.card
            if base_card is None:
                continue

            canonical_status, is_known = self._normalize_status(
                scan_entry.raw_status, config
            )
            if not is_known:
                cf = canonical_status.casefold()
                canonical_status = unknown_statuses_by_cf.setdefault(
                    cf, canonical_status
                )
                grouped.setdefault(canonical_status, [])

            detail = detail_cache_snapshot.get(resolved_path)
            if detail is not None and detail.fingerprint == scan_entry.fingerprint:
                checklist_done = detail.checklist_done
                checklist_total = detail.checklist_total
            else:
                checklist_done = 0
                checklist_total = 0

            normalized_priority = self._normalize_priority(base_card.priority, config)
            card = replace(
                base_card,
                list_id=canonical_status,
                status=canonical_status,
                priority=normalized_priority,
                checklist_done=checklist_done,
                checklist_total=checklist_total,
                details_loaded=False,
            )
            grouped.setdefault(canonical_status, []).append((scan_entry, card))
            label_set.update(card.labels)

        trailing_statuses = tuple(
            sorted(unknown_statuses_by_cf.values(), key=lambda s: (s.casefold(), s))
        )
        all_statuses = config.statuses + trailing_statuses

        columns: dict[str, tuple[CardView, ...]] = {}
        for status in all_statuses:
            bucket = grouped.get(status, [])
            bucket.sort(
                key=lambda item: (
                    item[0].ordinal,
                    -item[0].updated_sort_key,
                    _DescTuple(item[0].numeric_id_tuple),
                    item[1].id,
                )
            )
            columns[status] = tuple(card for _, card in bucket)

        available_labels = tuple(sorted(label_set, key=lambda s: (s.casefold(), s)))
        return all_statuses, columns, available_labels, tuple(warnings)

    def _load_snapshot_sync(self, board_ref: BoardRef) -> BoardSnapshot:
        _require_backlog_board_ref(board_ref, expected_root=self.project_root)
        config, declared_labels = _parse_backlog_config_and_labels(self.project_root)
        all_statuses, columns, available_labels, warnings = self._build_columns_sync(
            config, declared_labels
        )
        return BoardSnapshot(
            board_id=None,
            board_name=config.project_name,
            statuses=all_statuses,
            columns=columns,
            list_ids={},
            board_ref=board_ref,
            column_ids={status: status for status in all_statuses},
            available_labels=available_labels,
            available_priorities=config.priorities,
            capabilities=BoardCapabilities.backlog_md(read_only=board_ref.read_only),
            parse_warnings=warnings,
        )

    async def load_snapshot(self, board_ref: BoardRef) -> BoardSnapshot:
        """Load the full column/card snapshot off the UI thread."""
        return await asyncio.to_thread(self._load_snapshot_sync, board_ref)

    def _load_column_preview_sync(
        self, board_ref: BoardRef, column_name: str, limit: int
    ) -> tuple[str, int, tuple[CardView, ...]]:
        _require_backlog_board_ref(board_ref, expected_root=self.project_root)
        config, declared_labels = _parse_backlog_config_and_labels(self.project_root)
        all_statuses, columns, _, _ = self._build_columns_sync(config, declared_labels)
        target_cf = column_name.strip().casefold()
        for status in all_statuses:
            if status.casefold() == target_cf:
                cards = columns.get(status, ())
                capped = cards[: max(0, limit)]
                return status, len(cards), capped
        return column_name, 0, ()

    async def load_column_preview(
        self, board_ref: BoardRef, column_name: str, limit: int = 8
    ) -> tuple[str, int, tuple[CardView, ...]]:
        """Fast column preview helper reusing the in-memory scan cache."""
        return await asyncio.to_thread(
            self._load_column_preview_sync, board_ref, column_name, limit
        )

    def _load_card_detail_from_path_sync(
        self,
        resolved_path: Path,
        config: BacklogProjectConfig,
    ) -> CardView:
        st = resolved_path.stat()
        fingerprint = (st.st_mtime_ns, st.st_size)

        with self._cache_lock:
            scan_entry = self._scan_cache.get(resolved_path)
            detail_entry = self._detail_cache.get(resolved_path)

        if (
            scan_entry is not None
            and scan_entry.fingerprint == fingerprint
            and scan_entry.card is not None
            and detail_entry is not None
            and detail_entry.fingerprint == fingerprint
        ):
            base_card = scan_entry.card
        else:
            raw_text = _read_exact_text(resolved_path, errors="replace")
            _, frontmatter, body, _ = _split_frontmatter_and_body(raw_text)
            scan_entry = self._build_scan_entry(resolved_path, fingerprint, frontmatter)
            description, checklists, done_count, total_count = _parse_body_details(body)
            detail_entry = _CachedDetailEntry(
                fingerprint=fingerprint,
                description=description,
                checklists=checklists,
                checklist_done=done_count,
                checklist_total=total_count,
            )
            with self._cache_lock:
                self._scan_cache[resolved_path] = scan_entry
                self._detail_cache[resolved_path] = detail_entry
                if scan_entry.card is not None:
                    self._path_by_card_id[scan_entry.card.id] = resolved_path
            assert scan_entry.card is not None
            base_card = scan_entry.card

        canonical_status, _ = self._normalize_status(scan_entry.raw_status, config)
        normalized_priority = self._normalize_priority(base_card.priority, config)
        return replace(
            base_card,
            list_id=canonical_status,
            status=canonical_status,
            priority=normalized_priority,
            description=detail_entry.description,
            checklists=detail_entry.checklists,
            checklist_done=detail_entry.checklist_done,
            checklist_total=detail_entry.checklist_total,
            details_loaded=True,
        )

    def _load_card_detail_sync(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView | None:
        _require_backlog_board_ref(board_ref, expected_root=self.project_root)
        config = parse_backlog_config(self.project_root)
        path = self._find_card_path_sync(card_id)
        if path is None:
            return None
        try:
            return self._load_card_detail_from_path_sync(path, config)
        except (OSError, UnicodeDecodeError, _TaskParseError) as exc:
            logger.warning("Failed to load detail for %s (%s): %s", card_id, path, exc)
            return None

    async def load_card_detail(
        self, board_ref: BoardRef, card_id: str
    ) -> CardView | None:
        """Load full description and AC/DOD checklist items for ``card_id``."""
        return await asyncio.to_thread(self._load_card_detail_sync, board_ref, card_id)

    def _allocate_next_task_id_sync(
        self, config: BacklogProjectConfig
    ) -> tuple[str, int]:
        """Scan tasks/, drafts/, and archive/tasks/ for highest top-level task ID."""
        backlog_dir = self._resolved_backlog_dir()
        max_num = 0
        scan_dirs = (
            backlog_dir / "tasks",
            backlog_dir / "drafts",
            backlog_dir / "archive" / "tasks",
        )
        for directory in scan_dirs:
            if not directory.exists():
                continue
            try:
                safe_dir = _validate_backlog_subpath(directory, backlog_dir)
            except ValueError:
                continue
            if not safe_dir.is_dir():
                continue

            with os.scandir(safe_dir) as it:
                for entry in it:
                    name = entry.name
                    if (
                        name.startswith(".")
                        or not name.lower().endswith(".md")
                        or name in {".", ".."}
                        or "/" in name
                        or "\\" in name
                        or "\x00" in name
                    ):
                        continue
                    try:
                        if entry.is_symlink():
                            safe_file = _validate_backlog_subpath(
                                Path(entry.path), safe_dir
                            )
                        else:
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            safe_file = safe_dir / name
                    except (OSError, ValueError):
                        continue

                    inferred = _infer_id_from_filename(name)
                    if inferred is not None:
                        top = _extract_top_level_id_int(inferred, config.task_prefix)
                        if top is not None:
                            max_num = max(max_num, top)

                    fm_id = _salvage_frontmatter_id(safe_file)
                    if fm_id is not None:
                        top = _extract_top_level_id_int(fm_id, config.task_prefix)
                        if top is not None:
                            max_num = max(max_num, top)

        next_num = max_num + 1
        if config.zero_padded_ids:
            num_str = f"{next_num:0{config.zero_padded_ids}d}"
        else:
            num_str = str(next_num)
        task_id = f"{config.task_prefix.upper()}-{num_str}"
        return task_id, next_num

    def _create_card_sync(
        self, board_ref: BoardRef, payload: CardCreatePayload
    ) -> CardView:
        _require_writable(board_ref, expected_root=self.project_root)
        title = payload.title.strip()
        if not title:
            raise ValueError("Task title cannot be empty")

        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            tasks_dir = self._resolved_tasks_dir(create=True)

            task_id, _ = self._allocate_next_task_id_sync(config)
            canonical_status, _ = self._normalize_status(payload.status, config)
            now_str = _format_utc_now(config.include_datetime_in_dates)

            assignees = [a.strip() for a in payload.assignees if a and a.strip()]
            labels = [lbl.strip() for lbl in payload.labels if lbl and lbl.strip()]

            frontmatter: dict[str, Any] = {
                "id": task_id,
                "title": title,
                "status": canonical_status,
                "assignee": assignees,
                "created_date": now_str,
                "updated_date": now_str,
                "labels": labels,
                "dependencies": [],
            }
            if payload.priority is not None and payload.priority.strip():
                frontmatter["priority"] = self._normalize_priority(
                    payload.priority, config
                )
            if payload.milestone is not None and payload.milestone.strip():
                frontmatter["milestone"] = payload.milestone.strip()

            description = _normalize_newlines(payload.description.strip(), "\n")
            body = (
                "\n## Description\n\n"
                "<!-- SECTION:DESCRIPTION:BEGIN -->\n"
                + (f"{description}\n" if description else "")
                + "<!-- SECTION:DESCRIPTION:END -->\n\n"
                "## Acceptance Criteria\n"
                "<!-- AC:BEGIN -->\n"
                "<!-- AC:END -->\n"
            )

            slug = _slugify_title(title)
            filename = f"{task_id.lower()} - {slug}.md"
            validate_filename(filename)
            target_path = tasks_dir / filename
            if target_path.exists():
                suffix = 2
                while (tasks_dir / f"{task_id.lower()} - {slug}-{suffix}.md").exists():
                    suffix += 1
                filename = f"{task_id.lower()} - {slug}-{suffix}.md"
                validate_filename(filename)
                target_path = tasks_dir / filename

            content = _serialize_task_markdown(frontmatter, body, eol="\n")
            _atomic_write_text(
                target_path,
                content,
                base_dir=backlog_dir,
                default_mode=DEFAULT_FILE_MODE,
            )
            resolved_target = _validate_backlog_subpath(target_path, tasks_dir)
            return self._load_card_detail_from_path_sync(resolved_target, config)

    async def create_card(
        self, board_ref: BoardRef, payload: CardCreatePayload
    ) -> CardView:
        """Create a new Backlog.md task file with the next allocated top-level ID."""
        return await asyncio.to_thread(self._create_card_sync, board_ref, payload)

    def _require_card_path_locked(self, card_id: str) -> Path:
        path = self._find_card_path_sync(card_id)
        if path is None:
            raise ValueError(
                f"Card {card_id!r} not found in project {self.project_root}"
            )
        return path

    def _update_card_sync(
        self, board_ref: BoardRef, card_id: str, payload: CardUpdatePayload
    ) -> CardView:
        _require_writable(board_ref, expected_root=self.project_root)
        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            target_path = self._require_card_path_locked(card_id)

            st = target_path.stat()
            current_fp = (st.st_mtime_ns, st.st_size)
            if (
                payload.expected_fingerprint is not None
                and current_fp != payload.expected_fingerprint
            ):
                raise StaleCardConflictError(
                    f"Card {card_id!r} changed on disk since it was opened"
                )

            raw_text = _read_exact_text(target_path)
            had_bom, frontmatter, body, eol = _split_frontmatter_and_body(raw_text)

            if payload.title is not None:
                cleaned_title = payload.title.strip()
                if not cleaned_title:
                    raise ValueError("Task title cannot be empty")
                frontmatter["title"] = cleaned_title

            if payload.status is not None:
                canonical_status, _ = self._normalize_status(payload.status, config)
                frontmatter["status"] = canonical_status

            if payload.clear_priority:
                frontmatter.pop("priority", None)
            elif payload.priority is not None:
                normalized_priority = self._normalize_priority(payload.priority, config)
                if normalized_priority is None:
                    frontmatter.pop("priority", None)
                else:
                    frontmatter["priority"] = normalized_priority

            if payload.labels is not None:
                frontmatter["labels"] = [
                    lbl.strip() for lbl in payload.labels if lbl and lbl.strip()
                ]

            if payload.assignees is not None:
                frontmatter["assignee"] = [
                    a.strip() for a in payload.assignees if a and a.strip()
                ]
                frontmatter.pop("assignees", None)

            if payload.clear_milestone:
                frontmatter.pop("milestone", None)
            elif payload.milestone is not None:
                cleaned_ms = payload.milestone.strip()
                if cleaned_ms:
                    frontmatter["milestone"] = cleaned_ms
                else:
                    frontmatter.pop("milestone", None)

            frontmatter["updated_date"] = _format_utc_now(
                config.include_datetime_in_dates
            )

            new_body = (
                _splice_description(body, payload.description, eol=eol)
                if payload.description is not None
                else body
            )

            content = _serialize_task_markdown(
                frontmatter, new_body, eol=eol, had_bom=had_bom
            )
            _atomic_write_text(target_path, content, base_dir=backlog_dir)
            return self._load_card_detail_from_path_sync(target_path, config)

    async def update_card(
        self, board_ref: BoardRef, card_id: str, payload: CardUpdatePayload
    ) -> CardView:
        """Apply partial edits to ``card_id`` with optimistic conflict checking."""
        return await asyncio.to_thread(
            self._update_card_sync, board_ref, card_id, payload
        )

    def _move_card_sync(
        self,
        board_ref: BoardRef,
        card_id: str,
        target_status: str,
        *,
        position: int | None = None,
    ) -> CardView:
        _require_writable(board_ref, expected_root=self.project_root)
        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            target_path = self._require_card_path_locked(card_id)

            raw_text = _read_exact_text(target_path)
            had_bom, frontmatter, body, eol = _split_frontmatter_and_body(raw_text)

            canonical_status, _ = self._normalize_status(target_status, config)
            frontmatter["status"] = canonical_status
            if position is not None:
                frontmatter["ordinal"] = (max(0, position) + 1) * 1000
            frontmatter["updated_date"] = _format_utc_now(
                config.include_datetime_in_dates
            )

            content = _serialize_task_markdown(
                frontmatter, body, eol=eol, had_bom=had_bom
            )
            _atomic_write_text(target_path, content, base_dir=backlog_dir)
            return self._load_card_detail_from_path_sync(target_path, config)

    async def move_card(
        self,
        board_ref: BoardRef,
        card_id: str,
        target_status: str,
        *,
        position: int | None = None,
    ) -> CardView:
        """Surgically move ``card_id`` to ``target_status`` preserving body bytes."""
        return await asyncio.to_thread(
            self._move_card_sync, board_ref, card_id, target_status, position=position
        )

    def _reorder_cards_sync(
        self,
        board_ref: BoardRef,
        status: str,
        ordered_card_ids: Sequence[str],
    ) -> None:
        _require_writable(board_ref, expected_root=self.project_root)
        if not ordered_card_ids:
            return
        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            now_str = _format_utc_now(config.include_datetime_in_dates)

            # Inspect current ordinals/sort keys first so only the minimal set
            # of moved cards are written on disk (preserving git diffs on large repos).
            resolved_targets: list[tuple[Path, tuple[int, int], _CachedScanEntry]] = []
            plan_items: list[tuple[float, tuple[Any, ...]]] = []
            for cid in ordered_card_ids:
                target_path = self._require_card_path_locked(str(cid))
                pre_st = target_path.stat()
                pre_fp = (pre_st.st_mtime_ns, pre_st.st_size)
                with self._cache_lock:
                    cached = self._scan_cache.get(target_path)
                if cached is not None and cached.fingerprint == pre_fp and cached.card is not None:
                    scan_entry = cached
                else:
                    frontmatter = self._read_frontmatter_file(target_path)
                    scan_entry = self._build_scan_entry(
                        target_path, pre_fp, frontmatter
                    )
                resolved_targets.append((target_path, pre_fp, scan_entry))
                card_id_str = (
                    scan_entry.card.id if scan_entry.card is not None else str(cid)
                )
                plan_items.append(
                    (
                        scan_entry.ordinal,
                        (
                            -scan_entry.updated_sort_key,
                            _DescTuple(scan_entry.numeric_id_tuple),
                            card_id_str,
                        ),
                    )
                )

            planned_updates = _plan_surgical_ordinals(plan_items)
            if not planned_updates:
                return

            for idx, desired_ordinal in planned_updates.items():
                target_path, pre_fp, _ = resolved_targets[idx]
                raw_text = _read_exact_text(target_path)
                had_bom, frontmatter, body, eol = _split_frontmatter_and_body(raw_text)

                if frontmatter.get("ordinal") == desired_ordinal:
                    continue

                frontmatter["ordinal"] = desired_ordinal
                frontmatter["updated_date"] = now_str
                content = _serialize_task_markdown(
                    frontmatter, body, eol=eol, had_bom=had_bom
                )
                _atomic_write_text(target_path, content, base_dir=backlog_dir)
                # Keep cache hot only when cached details matched the pre-write file.
                st = target_path.stat()
                fp = (st.st_mtime_ns, st.st_size)
                scan_entry = self._build_scan_entry(target_path, fp, frontmatter)
                with self._cache_lock:
                    self._scan_cache[target_path] = scan_entry
                    detail = self._detail_cache.get(target_path)
                    if detail is not None:
                        if detail.fingerprint == pre_fp:
                            self._detail_cache[target_path] = replace(
                                detail, fingerprint=fp
                            )
                        else:
                            self._detail_cache.pop(target_path, None)

    async def reorder_cards(
        self,
        board_ref: BoardRef,
        status: str,
        ordered_card_ids: Sequence[str],
    ) -> None:
        """Surgically update ``ordinal`` values for the minimal cards needed to match ``ordered_card_ids``."""
        await asyncio.to_thread(
            self._reorder_cards_sync, board_ref, status, ordered_card_ids
        )

    def _archive_card_sync(self, board_ref: BoardRef, card_id: str) -> None:
        _require_writable(board_ref, expected_root=self.project_root)
        with self._acquire_project_lock():
            backlog_dir = self._resolved_backlog_dir()
            tasks_dir = self._resolved_tasks_dir()
            source_path = self._require_card_path_locked(card_id)
            _validate_backlog_subpath(source_path, tasks_dir, reject_symlink=True)
            if (
                source_path.name in {"", ".", ".."}
                or "/" in source_path.name
                or "\\" in source_path.name
                or "\x00" in source_path.name
            ):
                raise ValueError(f"Invalid task filename: {source_path.name!r}")

            archive_dir_raw = backlog_dir / "archive" / "tasks"
            _validate_backlog_subpath(archive_dir_raw, backlog_dir)
            if self._is_path_excluded(archive_dir_raw):
                raise ReadOnlyBoardError(
                    "Archive directory is excluded by workspace binding"
                )
            archive_dir_raw.mkdir(parents=True, exist_ok=True)
            archive_dir = _validate_backlog_subpath(archive_dir_raw, backlog_dir)

            dest_name = source_path.name
            dest_path = _validate_backlog_subpath(
                archive_dir / dest_name, archive_dir, reject_symlink=True
            )
            if dest_path.exists():
                stem = source_path.stem
                ext = source_path.suffix
                suffix = 2
                while True:
                    candidate_name = f"{stem}-{suffix}{ext}"
                    validate_filename(candidate_name)
                    candidate_path = _validate_backlog_subpath(
                        archive_dir / candidate_name, archive_dir, reject_symlink=True
                    )
                    if not candidate_path.exists():
                        dest_path = candidate_path
                        break
                    suffix += 1
            if self._is_path_excluded(dest_path):
                raise ReadOnlyBoardError(
                    "Archive destination is excluded by workspace binding"
                )
            os.replace(source_path, dest_path)

            with self._cache_lock:
                self._scan_cache.pop(source_path, None)
                self._detail_cache.pop(source_path, None)
                stale_ids = [
                    cid
                    for cid, known_path in self._path_by_card_id.items()
                    if known_path == source_path or _ids_match(cid, card_id)
                ]
                for cid in stale_ids:
                    self._path_by_card_id.pop(cid, None)

    async def archive_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Move ``card_id``'s Markdown file to ``backlog/archive/tasks/<filename>``."""
        await asyncio.to_thread(self._archive_card_sync, board_ref, card_id)

    async def delete_card(self, board_ref: BoardRef, card_id: str) -> None:
        """Refuse hard deletion; Backlog.md tasks archive instead."""
        _require_writable(board_ref, expected_root=self.project_root)
        raise NotImplementedError(
            "Backlog.md tasks archive with archive_card rather than hard-deleting."
        )

    def _toggle_checklist_item_sync(
        self,
        board_ref: BoardRef,
        card_id: str,
        checklist_id: str,
        item_id: str,
        checked: bool,
    ) -> CardView:
        _require_writable(board_ref, expected_root=self.project_root)
        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            target_path = self._require_card_path_locked(card_id)

            raw_text = _read_exact_text(target_path)
            had_bom, frontmatter, body, eol = _split_frontmatter_and_body(raw_text)

            new_body = _toggle_checklist_line_in_body(
                body,
                checklist_id=checklist_id,
                item_id=item_id,
                checked=checked,
            )
            frontmatter["updated_date"] = _format_utc_now(
                config.include_datetime_in_dates
            )
            content = _serialize_task_markdown(
                frontmatter, new_body, eol=eol, had_bom=had_bom
            )
            _atomic_write_text(target_path, content, base_dir=backlog_dir)
            return self._load_card_detail_from_path_sync(target_path, config)

    async def toggle_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        checklist_id: str,
        item_id: str,
        checked: bool,
    ) -> CardView:
        """Surgically toggle one ``AC`` or ``DOD`` checklist item line."""
        return await asyncio.to_thread(
            self._toggle_checklist_item_sync,
            board_ref,
            card_id,
            checklist_id,
            item_id,
            checked,
        )

    def _add_checklist_item_sync(
        self,
        board_ref: BoardRef,
        card_id: str,
        text: str,
        *,
        checklist_id: str | None = None,
    ) -> CardView:
        _require_writable(board_ref, expected_root=self.project_root)
        target_checklist = checklist_id or "AC"
        with self._acquire_project_lock():
            config = parse_backlog_config(self.project_root)
            backlog_dir = self._resolved_backlog_dir()
            target_path = self._require_card_path_locked(card_id)

            raw_text = _read_exact_text(target_path)
            had_bom, frontmatter, body, eol = _split_frontmatter_and_body(raw_text)

            new_body = _add_checklist_line_in_body(
                body,
                checklist_id=target_checklist,
                text=text,
                eol=eol,
            )
            frontmatter["updated_date"] = _format_utc_now(
                config.include_datetime_in_dates
            )
            content = _serialize_task_markdown(
                frontmatter, new_body, eol=eol, had_bom=had_bom
            )
            _atomic_write_text(target_path, content, base_dir=backlog_dir)
            return self._load_card_detail_from_path_sync(target_path, config)

    async def add_checklist_item(
        self,
        board_ref: BoardRef,
        card_id: str,
        text: str,
        *,
        checklist_id: str | None = None,
    ) -> CardView:
        """Append ``- [ ] #<next_idx> <text>`` to an ``AC`` or ``DOD`` block."""
        return await asyncio.to_thread(
            self._add_checklist_item_sync,
            board_ref,
            card_id,
            text,
            checklist_id=checklist_id,
        )


__all__ = [
    "BacklogMdBoardAdapter",
    "BacklogProjectConfig",
    "DEFAULT_PRIORITIES",
    "DEFAULT_STATUSES",
    "DEFAULT_TASK_PREFIX",
    "parse_backlog_config",
]
