# Console Inspector Tool Toggles and Review Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a collapsible, bounded-scroll `Tools` section to the Console Right (Inspector) rail with per-session narrow-only tool toggles, per-group bulk toggles, quick filter, a `ConsoleToolDetailsModal` review dialog, local-only ChaChaNotes v92 persistence, and narrow-only inheritance across subagents, fleet runs, skills, goals, workflows, and live previews.

**Architecture:** Sparse `disabled_tools` overrides keyed by authoritative canonical tool IDs (`ToolCatalogEntry.id` for non-MCP, `mcp:<server_key>::<raw_name>` for MCP) are stored in a local-only ChaChaNotes v92 satellite table (`console_tool_override_preferences`), frozen at Send intake, and subtracted at the end of every advertising and dispatch seam. A pure off-loop projection (`ConsoleToolInventorySnapshot`) gathers orthogonal `session_disabled` and `lock_reason` state under ADR-126/230 admission fences for the collapsible `ConsoleToolsInspectorSection` and `ConsoleToolDetailsModal`.

**Tech Stack:** Python ≥3.12, Textual 8.x, SQLite (ChaChaNotes DB schema v92), pytest, `$ds-*` design tokens (`tldw_chatbook/css/build_css.py`).

**Spec:** `Docs/superpowers/specs/2026-12-05-console-inspector-tool-toggles-design.md`

```text
ADR required: yes
ADR path: backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md
Reason: Adds a local-only conversation schema table (ChaChaNotes schema v92), a new narrow-only per-session tool-override boundary inherited by subagents/fleet/skills/goals/workflows, and a new Console Inspector tool-review surface.
```

## Global Constraints

- Narrow-only invariant: session `disabled_tools` may only remove tools from advertising and dispatch; it must NEVER widen `[tools]` config gates, ephemeral restrictions, ADR-317 workspace roots/read-only bindings, MCP kill switches, MCP permission denies, or ADR-325 persona policies.
- Non-toggleable plumbing: `runtime:find_tools` and `runtime:load_tools` are always rejected from `disabled_tools` and displayed as `availability == "plumbing"`.
- Fail-closed persistence: `read_status == UNHYDRATED` fences Send until off-loop hydration finishes; `read_status == CORRUPT` refuses Send and surfaces `"Recovery required"` in `ConsoleSendAuthoritySummary` (never falls back to empty `disabled_tools`).
- Local-only storage: `console_tool_override_preferences` must have zero sync triggers, be excluded from sync outbox payloads, and participate in ADR-126 backup/restore (`recovery_core_schema.py` / `recovery_operations.py`) and `sql_validation.py`.
- Off-loop reads only: every DB, MCP, permission, and skill read for the Inspector must run off the UI loop via `run_preparation_read` + `service._producer_lifetime.operation()`. Display snapshots never act as execution authority (ADR-230).
- UI & CSS governance: all visual values must use `$ds-*` tokens from `tldw_chatbook/css/core/_variables.tcss` (ADR-150/161); all new CSS classes must be `console-`-prefixed in `tldw_chatbook/css/features/_console_panels.tcss` (ADR-097); rebuild `tldw_cli_modular.tcss` with `python tldw_chatbook/css/build_css.py`.
- Layout & focus contracts: `Tools` mounts below `Environment`, `Tasks`, and `Agents` with default `tools_open = False` (preserving 80×24 `test_environment_at_rest_shows_its_four_top_level_rows_unscrolled`), wraps its list in `ConsoleBoundedSection(section_id="tools", max_content_lines=14)`, uses roving single-Tab-stop rows, escapes all dynamic Rich markup via `escape_markup`, and obeys ADR-299 keybinding rules.
- Targeted tests only during implementation (ask user before any full test suite sweep).

---

## File Structure

| File | Responsibility |
| --- | --- |
| `tldw_chatbook/Chat/console_tool_overrides.py` (create) | Pure value types (`ToolOverrideReadStatus`, `ConsoleSessionToolOverrides`), canonical tool key validation (`is_valid_canonical_tool_id`, `mcp_canonical_tool_id`), strict JSON codec (`encode_tool_overrides`, `decode_tool_overrides`), and immutable toggle/bulk-toggle/reset helpers. |
| `tldw_chatbook/DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql` (create) | Schema v92 DDL for local-only `console_tool_override_preferences` satellite table. |
| `tldw_chatbook/DB/console_tool_overrides.py` (create) | Transaction-borrowing SQLite repository (`read_tool_overrides`, `save_tool_overrides`, `reset_tool_overrides`, `copy_tool_overrides_for_fork`) with CAS `expected_revision` and fail-closed `CORRUPT` detection. |
| `tldw_chatbook/DB/ChaChaNotes_DB.py` (modify) | Raise `_CURRENT_SCHEMA_VERSION` from 91 to 92 and apply `chachanotes_v91_to_v92_tool_overrides.sql` on fresh installs and upgrades. |
| `tldw_chatbook/DB/sql_validation.py` (modify) | Allowlist `console_tool_override_preferences`. |
| `tldw_chatbook/DB/recovery_core_schema.py`, `recovery_core.py`, `recovery_operations.py`, and `tldw_chatbook/Backup_Recovery/sqlite_validation.py` (modify) | Support v92 schema validation and the v91 to v92 upgrade during recovery (ADR-126). |
| `tldw_chatbook/Chat/console_chat_store.py`, `chat_persistence_service.py`, `console_chat_fork.py` (modify) | Hold `tool_overrides` + `tool_overrides_durable_revision` on `ConsoleChatSession`, flush atomically on first durable turn, preserve across rewind/model/workspace/archive, copy on fork, keep ephemeral memory-only. |
| `tldw_chatbook/Chat/console_received_intent.py`, `console_received_dispatch.py`, `console_configuration_capture.py` (modify) | Capture frozen `(tool_overrides, revision)` on Send receipt; fence `UNHYDRATED`/`CORRUPT`; recheck revision before claim promotion. |
| `tldw_chatbook/Agents/agent_models.py` (modify) | Add `disabled_runtime_tools: frozenset[str] = frozenset()` to `AgentConfig`. |
| `tldw_chatbook/Agents/mcp_tool_provider.py` (modify) | Add `disabled_tool_ids` filtering in `compose_catalog()` and `invoke()`, and include it in `composition_key()`. |
| `tldw_chatbook/Agents/first_request_schemas.py` & `agent_service.py` (modify) | Filter disabled runtime schemas and companion prompt instructions (`READ_INSTRUCTIONS`/`REPORT_INSTRUCTIONS`/`PEER_INSTRUCTIONS`/`log_active`). |
| `tldw_chatbook/Agents/agent_runtime.py` (modify) | Add pre-dispatch guard at `SPECIAL_TOOL_HANDLERS` refusing `disabled_runtime_tools` and unallowed provider-backed special tools (`archive_recovery:*`). |
| `tldw_chatbook/Chat/console_agent_bridge.py` & `console_provider_composition.py` (modify) | Apply `disabled_tools` after persona policy in `_compose_run_allowed_tools`, narrow returned `builtin_names`/`local_names`, thread `disabled_mcp_tool_ids` & `disabled_runtime_tools`, refuse disabled explicit `$skill` bindings. |
| `tldw_chatbook/Agents/agent_native_execution.py` & `agent_run_tools.py` (modify) | Intersect child `allowed_tools` with parent ceiling and propagate `disabled_runtime_tools` on both fresh spawns and resumed fleet children. |
| `tldw_chatbook/Agents/plain_chat_tool_surface.py`, `Chat/console_tool_surface_preview.py`, `console_agent_reply.py`, `console_goal_runs.py`, `console_workflow_preparation.py` (modify) | Filter light surface, retain pre-override `SchemaCatalog` in `ToolSurfaceMemory` for dynamic ON↔OFF preview sizing, and propagate overrides into goals and workflows. |
| `tldw_chatbook/Chat/console_tool_inventory.py` (create) | Pure `ToolLockReason`, `ConsoleToolItem`, `ConsoleToolGroup`, `ConsoleToolInventorySnapshot` models and builder combining provider specs, MCP catalog (`BUILTIN_SERVER_KEY` labeling, `SHADOWED_BY_PROVIDER`), permissions, and orthogonal `session_disabled`. |
| `tldw_chatbook/UI/Console_Modules/tools_inspector.py` (create) | Pure off-loop orchestrator (`ConsoleToolsInspectorController`) with `run_preparation_read`, ADR-126 `_producer_lifetime.operation()`, monotonic dispatch tokens, serialized latest-wins writer, and on-demand single-tool token estimator. |
| `tldw_chatbook/Widgets/Console/console_tool_details_modal.py` (create) | `ConsoleToolDetailsModal` with bounded 16 KiB JSON schema view, permission/lock provenance, lazy token estimate, and typed `ToolDetailsModalResult` dismiss handoff. |
| `tldw_chatbook/Widgets/Console/console_tools_inspector_section.py` (create) | Collapsible `ConsoleToolsInspectorSection` wrapping `ConsoleBoundedSection(section_id="tools", max_content_lines=14)`, utility banner, quick filter, per-group bulk toggle, roving single-Tab-stop `_ConsoleToolRow` widgets, and in-place patching. |
| `tldw_chatbook/css/features/_console_panels.tcss` & `tldw_cli_modular.tcss` (modify) | Tokenized `console-tools-*` and `console-tool-details-*` rules + CSS rebuild. |
| `tldw_chatbook/Chat/console_rail_state.py`, `Widgets/Console/console_send_authority_summary.py`, `UI/Console_Modules/right_rail.py`, `UI/Screens/chat_screen.py` (modify) | Add `tools_open` disclosure preference, `CORRUPT` rollup in `ConsoleSendAuthoritySummary`, mount section in `ConsoleInspectorRail`, wire toggle/reset/filter/modal/settings-handoff handlers in `ChatScreen`. |
| `Docs/Architecture/console.md`, `Docs/Architecture/tool-catalog.md`, `backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md` (modify) | Living architecture doc updates and ADR implementation status link. |

---

### Task 1: Override Value Model, Canonical Key Validator & Strict JSON Codec

**Files:**
- Create: `tldw_chatbook/Chat/console_tool_overrides.py`
- Test: `Tests/Chat/test_console_tool_overrides.py`

**Interfaces:**
- Consumes: `tldw_chatbook.Utils.input_validation.strict_json_loads`
- Produces:
  - `NON_TOGGLEABLE_TOOL_IDS: frozenset[str] = frozenset({"runtime:find_tools", "runtime:load_tools"})`
  - `ToolOverrideReadStatus(Enum)` (`ABSENT`, `VALID`, `UNHYDRATED`, `CORRUPT`)
  - `ConsoleSessionToolOverrides(disabled_tools: frozenset[str] = frozenset(), revision: int = 0, read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT, error_detail: str | None = None)`
  - `ToolOverrideConflictError(RuntimeError)`
  - `mcp_canonical_tool_id(server_key: str, raw_tool_name: str) -> str`
  - `is_valid_canonical_tool_id(tool_id: str) -> bool`
  - `split_disabled_tool_ids(disabled_tools: Collection[str]) -> tuple[frozenset[str], frozenset[str], frozenset[str]]` (returns `(all_ids, mcp_hub_tool_ids, runtime_tool_names)`)
  - `encode_tool_overrides(overrides: ConsoleSessionToolOverrides) -> str`
  - `decode_tool_overrides(raw_json: str | None, *, revision: int = 0) -> ConsoleSessionToolOverrides`
  - `with_tool_toggled(overrides: ConsoleSessionToolOverrides, canonical_id: str, *, disabled: bool | None = None) -> ConsoleSessionToolOverrides`
  - `with_group_toggled(overrides: ConsoleSessionToolOverrides, canonical_ids: Collection[str], *, disabled: bool) -> ConsoleSessionToolOverrides`
  - `reset_tool_overrides(overrides: ConsoleSessionToolOverrides) -> ConsoleSessionToolOverrides`

- [ ] **Step 1: Write the failing tests**

Create `Tests/Chat/test_console_tool_overrides.py`:

```python
from __future__ import annotations

import json
import pytest

from tldw_chatbook.Chat.console_tool_overrides import (
    MAX_DISABLED_TOOLS,
    NON_TOGGLEABLE_TOOL_IDS,
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
    decode_tool_overrides,
    encode_tool_overrides,
    is_valid_canonical_tool_id,
    mcp_canonical_tool_id,
    reset_tool_overrides,
    split_disabled_tool_ids,
    with_group_toggled,
    with_tool_toggled,
)


def test_canonical_tool_id_validation_allows_colon_in_mcp_server_key():
    assert is_valid_canonical_tool_id("local:fs_write")
    assert is_valid_canonical_tool_id("raw_shell:shell_exec")
    assert is_valid_canonical_tool_id("runtime:spawn_subagent")
    assert is_valid_canonical_tool_id(
        mcp_canonical_tool_id("builtin:tldw_chatbook", "search_notes")
    )
    assert is_valid_canonical_tool_id(
        mcp_canonical_tool_id("local:image-mcp", "generate_image")
    )
    assert not is_valid_canonical_tool_id("")
    assert not is_valid_canonical_tool_id("bare_name_without_source")
    assert not is_valid_canonical_tool_id("mcp:missing_double_colon")
    assert not is_valid_canonical_tool_id("mcp::missing_server")
    assert not is_valid_canonical_tool_id("mcp:server::")
    for plumbing in NON_TOGGLEABLE_TOOL_IDS:
        assert not is_valid_canonical_tool_id(plumbing)


def test_encode_and_decode_roundtrip_is_sorted_and_strict():
    overrides = ConsoleSessionToolOverrides(
        disabled_tools=frozenset(
            {
                "runtime:spawn_subagent",
                "local:fs_write",
                "mcp:builtin:tldw_chatbook::list_notes",
            }
        ),
        revision=3,
        read_status=ToolOverrideReadStatus.VALID,
    )
    raw = encode_tool_overrides(overrides)
    parsed = json.loads(raw)
    assert parsed == {
        "v": 1,
        "disabled": [
            "local:fs_write",
            "mcp:builtin:tldw_chatbook::list_notes",
            "runtime:spawn_subagent",
        ],
    }
    decoded = decode_tool_overrides(raw, revision=3)
    assert decoded == overrides


@pytest.mark.parametrize(
    "bad_raw",
    [
        "{not json",
        "[]",
        '{"v": 2, "disabled": []}',
        '{"v": 1, "disabled": [], "extra": true}',
        '{"v": 1, "disabled": "local:fs_write"}',
        '{"v": 1, "disabled": ["local:fs_write", "local:fs_write"]}',
        '{"v": 1, "disabled": ["runtime:find_tools"]}',
        '{"v": 1, "disabled": ["bad_id"]}',
        json.dumps({"v": 1, "disabled": [f"local:t{i}" for i in range(MAX_DISABLED_TOOLS + 1)]}),
    ],
)
def test_decode_corrupt_payloads_fail_closed(bad_raw: str):
    decoded = decode_tool_overrides(bad_raw, revision=2)
    assert decoded.read_status is ToolOverrideReadStatus.CORRUPT
    assert decoded.disabled_tools == frozenset()
    assert decoded.error_detail


def test_decode_none_is_absent():
    decoded = decode_tool_overrides(None)
    assert decoded.read_status is ToolOverrideReadStatus.ABSENT
    assert decoded.disabled_tools == frozenset()
    assert decoded.revision == 0


def test_toggle_group_toggle_and_reset_bump_revision():
    base = ConsoleSessionToolOverrides()
    t1 = with_tool_toggled(base, "local:fs_write")
    assert t1.disabled_tools == frozenset({"local:fs_write"})
    assert t1.revision == 1
    assert t1.read_status is ToolOverrideReadStatus.VALID

    t2 = with_group_toggled(
        t1, ["local:fs_write", "local:fs_edit", "runtime:find_tools"], disabled=True
    )
    assert t2.disabled_tools == frozenset({"local:fs_write", "local:fs_edit"})
    assert t2.revision == 2

    t3 = reset_tool_overrides(t2)
    assert t3.disabled_tools == frozenset()
    assert t3.revision == 3
    assert t3.read_status is ToolOverrideReadStatus.ABSENT


def test_split_disabled_tool_ids():
    all_ids, mcp_ids, runtime_names = split_disabled_tool_ids(
        [
            "local:fs_write",
            "mcp:builtin:tldw_chatbook::list_notes",
            "runtime:spawn_subagent",
            "runtime:find_tools",
        ]
    )
    assert all_ids == frozenset(
        {"local:fs_write", "mcp:builtin:tldw_chatbook::list_notes", "runtime:spawn_subagent"}
    )
    assert mcp_ids == frozenset({"builtin:tldw_chatbook::list_notes"})
    assert runtime_names == frozenset({"spawn_subagent"})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Chat/test_console_tool_overrides.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Chat.console_tool_overrides'`

- [ ] **Step 3: Implement `tldw_chatbook/Chat/console_tool_overrides.py`**

```python
"""Pure per-session narrow-only Console tool override contracts and codec."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
import json
import re

from tldw_chatbook.Utils.input_validation import strict_json_loads

TOOL_OVERRIDES_SCHEMA_VERSION = 1
MAX_DISABLED_TOOLS = 512
MAX_TOOL_ID_LENGTH = 256
NON_TOGGLEABLE_TOOL_IDS: frozenset[str] = frozenset(
    {"runtime:find_tools", "runtime:load_tools"}
)

_ALLOWED_NON_MCP_SOURCES: frozenset[str] = frozenset(
    {
        "builtin",
        "local",
        "raw_shell",
        "virtual_cli",
        "canvas",
        "library",
        "library_rag",
        "profile",
        "code_review",
        "archive_recovery",
        "skill",
        "runtime",
    }
)
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._/@:-]+$")


class ToolOverrideReadStatus(Enum):
    """Hydration and integrity state of a session's stored tool overrides."""

    ABSENT = "absent"
    VALID = "valid"
    UNHYDRATED = "unhydrated"
    CORRUPT = "corrupt"


class ToolOverrideConflictError(RuntimeError):
    """Raised when a CAS write sees a stale revision or invalid override state."""


@dataclass(frozen=True, slots=True)
class ConsoleSessionToolOverrides:
    """Immutable per-session narrow-only tool disable overrides."""

    disabled_tools: frozenset[str] = frozenset()
    revision: int = 0
    read_status: ToolOverrideReadStatus = ToolOverrideReadStatus.ABSENT
    error_detail: str | None = None

    @property
    def blocks_send(self) -> bool:
        """True when persistence state must fail closed before Send."""
        return self.read_status in {
            ToolOverrideReadStatus.UNHYDRATED,
            ToolOverrideReadStatus.CORRUPT,
        }


def mcp_canonical_tool_id(server_key: str, raw_tool_name: str) -> str:
    """Build the canonical override key for an MCP hub tool."""
    return f"mcp:{server_key}::{raw_tool_name}"


def is_valid_canonical_tool_id(tool_id: str) -> bool:
    """Return True when ``tool_id`` is a valid toggleable canonical tool key."""
    if not isinstance(tool_id, str) or not tool_id or len(tool_id) > MAX_TOOL_ID_LENGTH:
        return False
    if tool_id in NON_TOGGLEABLE_TOOL_IDS:
        return False
    if any(ch.isspace() or ord(ch) < 32 for ch in tool_id):
        return False
    if tool_id.startswith("mcp:"):
        body = tool_id[4:]
        if "::" not in body:
            return False
        server_key, raw_name = body.split("::", 1)
        return bool(
            server_key
            and raw_name
            and "::" not in raw_name
            and _SEGMENT_RE.match(server_key)
            and _SEGMENT_RE.match(raw_name)
        )
    if "::" in tool_id or ":" not in tool_id:
        return False
    source, name = tool_id.split(":", 1)
    return bool(
        source in _ALLOWED_NON_MCP_SOURCES
        and name
        and ":" not in name
        and _SEGMENT_RE.match(name)
    )


def split_disabled_tool_ids(
    disabled_tools: Collection[str],
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Partition valid disabled keys into ``(all_ids, mcp_hub_tool_ids, runtime_names)``."""
    valid = frozenset(k for k in disabled_tools if is_valid_canonical_tool_id(k))
    mcp_hub_ids = frozenset(k[4:] for k in valid if k.startswith("mcp:"))
    runtime_names = frozenset(k[8:] for k in valid if k.startswith("runtime:"))
    return valid, mcp_hub_ids, runtime_names


def encode_tool_overrides(overrides: ConsoleSessionToolOverrides) -> str:
    """Serialize validated overrides to deterministic JSON."""
    if overrides.read_status in {
        ToolOverrideReadStatus.UNHYDRATED,
        ToolOverrideReadStatus.CORRUPT,
    }:
        raise ValueError("Cannot serialize unhydrated or corrupt tool overrides")
    disabled = sorted(overrides.disabled_tools)
    if len(disabled) > MAX_DISABLED_TOOLS:
        raise ValueError(f"Too many disabled tools (max {MAX_DISABLED_TOOLS})")
    for item in disabled:
        if not is_valid_canonical_tool_id(item):
            raise ValueError(f"Invalid canonical tool id: {item!r}")
    return json.dumps(
        {"v": TOOL_OVERRIDES_SCHEMA_VERSION, "disabled": disabled},
        separators=(",", ":"),
        ensure_ascii=True,
    )


def decode_tool_overrides(
    raw_json: str | None, *, revision: int = 0
) -> ConsoleSessionToolOverrides:
    """Strictly parse stored override JSON; malformed payloads fail closed as CORRUPT."""
    if raw_json is None:
        return ConsoleSessionToolOverrides(
            disabled_tools=frozenset(),
            revision=revision,
            read_status=ToolOverrideReadStatus.ABSENT,
        )
    if not isinstance(raw_json, str):
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Stored tool overrides must be a JSON string.",
        )
    try:
        payload = strict_json_loads(raw_json)
    except Exception as exc:  # noqa: BLE001
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail=f"Invalid tool overrides JSON: {exc}",
        )
    if not isinstance(payload, dict) or set(payload.keys()) != {"v", "disabled"}:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unexpected tool overrides JSON structure.",
        )
    if payload.get("v") != TOOL_OVERRIDES_SCHEMA_VERSION or isinstance(
        payload.get("v"), bool
    ):
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Unsupported tool overrides schema version.",
        )
    disabled_raw = payload.get("disabled")
    if not isinstance(disabled_raw, list) or len(disabled_raw) > MAX_DISABLED_TOOLS:
        return ConsoleSessionToolOverrides(
            revision=revision,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="Invalid disabled tool list.",
        )
    seen: set[str] = set()
    for entry in disabled_raw:
        if not is_valid_canonical_tool_id(entry) or entry in seen:
            return ConsoleSessionToolOverrides(
                revision=revision,
                read_status=ToolOverrideReadStatus.CORRUPT,
                error_detail=f"Invalid or duplicate tool override entry: {entry!r}",
            )
        seen.add(entry)
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(seen),
        revision=revision,
        read_status=ToolOverrideReadStatus.VALID,
    )


def with_tool_toggled(
    overrides: ConsoleSessionToolOverrides,
    canonical_id: str,
    *,
    disabled: bool | None = None,
) -> ConsoleSessionToolOverrides:
    """Return a new override snapshot with ``canonical_id`` toggled or set."""
    if overrides.blocks_send:
        raise ValueError("Cannot toggle while tool overrides are unhydrated or corrupt")
    if not is_valid_canonical_tool_id(canonical_id):
        raise ValueError(f"Non-toggleable or invalid tool id: {canonical_id!r}")
    currently_disabled = canonical_id in overrides.disabled_tools
    target = (not currently_disabled) if disabled is None else bool(disabled)
    if target == currently_disabled:
        return overrides
    updated = (
        overrides.disabled_tools | {canonical_id}
        if target
        else overrides.disabled_tools - {canonical_id}
    )
    return ConsoleSessionToolOverrides(
        disabled_tools=updated,
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.VALID if updated else ToolOverrideReadStatus.ABSENT,
    )


def with_group_toggled(
    overrides: ConsoleSessionToolOverrides,
    canonical_ids: Collection[str],
    *,
    disabled: bool,
) -> ConsoleSessionToolOverrides:
    """Bulk-disable or bulk-enable all valid toggleable IDs in a group."""
    if overrides.blocks_send:
        raise ValueError("Cannot toggle while tool overrides are unhydrated or corrupt")
    valid = frozenset(k for k in canonical_ids if is_valid_canonical_tool_id(k))
    updated = (
        overrides.disabled_tools | valid
        if disabled
        else overrides.disabled_tools - valid
    )
    if updated == overrides.disabled_tools:
        return overrides
    return ConsoleSessionToolOverrides(
        disabled_tools=updated,
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.VALID if updated else ToolOverrideReadStatus.ABSENT,
    )


def reset_tool_overrides(
    overrides: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """Clear all disabled tools (also clears CORRUPT recovery state)."""
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(),
        revision=overrides.revision + 1,
        read_status=ToolOverrideReadStatus.ABSENT,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/Chat/test_console_tool_overrides.py -v`
Expected: PASS (all tests green)

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_tool_overrides.py Tests/Chat/test_console_tool_overrides.py
git commit -m "feat(console): add session tool override value model and strict codec"
```

---

### Task 2: ChaChaNotes Schema v92 Satellite Table, CAS DB Layer, SQL Validation & Backup/Recovery

**Files:**
- Create: `tldw_chatbook/DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql`
- Create: `tldw_chatbook/DB/console_tool_overrides.py`
- Modify: `tldw_chatbook/DB/ChaChaNotes_DB.py` (`_CURRENT_SCHEMA_VERSION`, `_migrate_from_v91_to_v92`, and the migration map in `_initialize_schema`)
- Modify: `tldw_chatbook/DB/sql_validation.py` (ChaChaNotes table allowlist)
- Modify: `tldw_chatbook/DB/recovery_core_schema.py` and `tldw_chatbook/DB/recovery_core.py` (v92 schemas and migration registration)
- Modify: `tldw_chatbook/DB/recovery_operations.py` (subscription schema stamps) and `tldw_chatbook/Backup_Recovery/sqlite_validation.py` (backup validation)
- Test: `Tests/DB/test_chachanotes_tool_overrides_migration.py`

**Interfaces:**
- Consumes: `ConsoleSessionToolOverrides`, `ToolOverrideReadStatus`, `ToolOverrideConflictError`, `encode_tool_overrides`, `decode_tool_overrides` from `tldw_chatbook.Chat.console_tool_overrides`
- Produces:
  - SQLite table `console_tool_override_preferences(conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE, schema_version INTEGER NOT NULL CHECK(schema_version = 1), revision INTEGER NOT NULL CHECK(revision >= 0), overrides_json TEXT NOT NULL CHECK(length(CAST(overrides_json AS BLOB)) <= 131072))`
  - `read_tool_overrides(cursor: sqlite3.Cursor, conversation_id: str) -> ConsoleSessionToolOverrides`
  - `save_tool_overrides(cursor: sqlite3.Cursor, conversation_id: str, *, expected_revision: int, value: ConsoleSessionToolOverrides) -> ConsoleSessionToolOverrides`
  - `reset_tool_overrides_row(cursor: sqlite3.Cursor, conversation_id: str) -> ConsoleSessionToolOverrides`
  - `copy_tool_overrides_for_fork(cursor: sqlite3.Cursor, source_conversation_id: str, target_conversation_id: str) -> ConsoleSessionToolOverrides`

- [ ] **Step 1: Write the failing tests**

Create `Tests/DB/test_chachanotes_tool_overrides_migration.py`:

```python
from __future__ import annotations

import sqlite3
import pytest

from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
)
from tldw_chatbook.DB.ChaChaNotes_DB import CharactersRAGDB
from tldw_chatbook.DB.console_tool_overrides import (
    copy_tool_overrides_for_fork,
    read_tool_overrides,
    reset_tool_overrides_row,
    save_tool_overrides,
)
from tldw_chatbook.DB.sql_validation import validate_table_name


def _make_db() -> CharactersRAGDB:
    return CharactersRAGDB(db_path=":memory:", client_id="test-client")


def _create_conv(db: CharactersRAGDB, conv_id: str = "conv-1") -> str:
    db.add_conversation(
        {
            "id": conv_id,
            "root_id": conv_id,
            "character_id": None,
            "title": "Test",
        }
    )
    return conv_id


def test_schema_version_is_92_and_table_is_valid_and_unsynced():
    db = _make_db()
    assert db._CURRENT_SCHEMA_VERSION == 92
    assert validate_table_name("console_tool_override_preferences", "chachanotes") is True
    with db.transaction() as cur:
        triggers = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='console_tool_override_preferences'"
        ).fetchall()
        assert triggers == []


def test_crud_cas_corrupt_reset_fork_and_cascade():
    db = _make_db()
    c1 = _create_conv(db, "conv-1")
    c2 = _create_conv(db, "conv-2")

    with db.transaction() as cur:
        assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT
        saved = save_tool_overrides(
            cur,
            c1,
            expected_revision=0,
            value=ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_write", "mcp:local:img::gen"}),
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        assert saved.revision == 1
        assert read_tool_overrides(cur, c1) == saved

        with pytest.raises(ToolOverrideConflictError):
            save_tool_overrides(
                cur,
                c1,
                expected_revision=0,
                value=ConsoleSessionToolOverrides(
                    disabled_tools=frozenset({"local:fs_edit"}),
                    read_status=ToolOverrideReadStatus.VALID,
                ),
            )

        copied = copy_tool_overrides_for_fork(cur, c1, c2)
        assert copied.disabled_tools == saved.disabled_tools
        assert copied.revision == 1

        # Corrupt payload fails closed and reset recovers cleanly
        cur.execute(
            "UPDATE console_tool_override_preferences SET overrides_json='{bad' WHERE conversation_id=?",
            (c1,),
        )
        corrupt = read_tool_overrides(cur, c1)
        assert corrupt.read_status is ToolOverrideReadStatus.CORRUPT
        assert corrupt.blocks_send is True

        cleared = reset_tool_overrides_row(cur, c1)
        assert cleared.read_status is ToolOverrideReadStatus.ABSENT
        assert read_tool_overrides(cur, c1).read_status is ToolOverrideReadStatus.ABSENT

        # Hard delete cascades
        cur.execute("DELETE FROM conversations WHERE id=?", (c2,))
        row = cur.execute(
            "SELECT 1 FROM console_tool_override_preferences WHERE conversation_id=?",
            (c2,),
        ).fetchone()
        assert row is None
```

Also cover the upgrade in `test_upgrade_from_v91_to_v92_preserves_data_and_installs_table`. Create a conversation in a v91 database, reopen it at v92, and verify that the conversation survives and its initially absent overrides can be saved and read back.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/DB/test_chachanotes_tool_overrides_migration.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.DB.console_tool_overrides'`

- [ ] **Step 3: Create migration SQL, repository, and wire DB/validation/recovery**

Create `tldw_chatbook/DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql`:

```sql
CREATE TABLE IF NOT EXISTS console_tool_override_preferences (
    conversation_id TEXT PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
    schema_version INTEGER NOT NULL CHECK(schema_version = 1),
    revision INTEGER NOT NULL CHECK(revision >= 0),
    overrides_json TEXT NOT NULL CHECK(length(CAST(overrides_json AS BLOB)) <= 131072)
);
```

Create `tldw_chatbook/DB/console_tool_overrides.py`:

```python
"""Local-only conversation tool override persistence; writes borrow caller's cursor."""

from __future__ import annotations

import sqlite3

from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
    ToolOverrideReadStatus,
    decode_tool_overrides,
    encode_tool_overrides,
)


def _require_transaction(cursor: sqlite3.Cursor) -> None:
    if not cursor.connection.in_transaction:
        raise RuntimeError("tool_overrides_parent_transaction_required")


def read_tool_overrides(
    cursor: sqlite3.Cursor, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Read stored overrides without turning unknown or corrupt rows into an empty set."""
    row = cursor.execute(
        "SELECT schema_version, revision, overrides_json "
        "FROM console_tool_override_preferences WHERE conversation_id=?",
        (conversation_id,),
    ).fetchone()
    if row is None:
        return decode_tool_overrides(None, revision=0)
    schema_version, revision, raw_json = row[0], row[1], row[2]
    if schema_version != 1 or type(revision) is not int or revision < 0:
        return ConsoleSessionToolOverrides(
            revision=revision if isinstance(revision, int) and revision >= 0 else 0,
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail=f"Unsupported tool override row metadata (schema_version={schema_version!r}).",
        )
    return decode_tool_overrides(raw_json, revision=revision)


def save_tool_overrides(
    cursor: sqlite3.Cursor,
    conversation_id: str,
    *,
    expected_revision: int,
    value: ConsoleSessionToolOverrides,
) -> ConsoleSessionToolOverrides:
    """CAS-write one conversation's tool overrides inside caller's transaction."""
    _require_transaction(cursor)
    if (
        type(expected_revision) is not int
        or expected_revision < 0
        or type(value) is not ConsoleSessionToolOverrides
        or value.blocks_send
    ):
        raise ToolOverrideConflictError("tool_override_invalid_argument")
    current = read_tool_overrides(cursor, conversation_id)
    if current.blocks_send or current.revision != expected_revision:
        raise ToolOverrideConflictError("tool_override_revision_conflict")
    next_revision = expected_revision + 1
    if not value.disabled_tools:
        if current.read_status is ToolOverrideReadStatus.ABSENT:
            return ConsoleSessionToolOverrides(
                disabled_tools=frozenset(),
                revision=expected_revision,
                read_status=ToolOverrideReadStatus.ABSENT,
            )
        result = cursor.execute(
            "DELETE FROM console_tool_override_preferences WHERE conversation_id=? AND revision=? AND schema_version=1",
            (conversation_id, expected_revision),
        )
        if result.rowcount != 1:
            raise ToolOverrideConflictError("tool_override_revision_conflict")
        return ConsoleSessionToolOverrides(
            disabled_tools=frozenset(),
            revision=next_revision,
            read_status=ToolOverrideReadStatus.ABSENT,
        )
    saved = ConsoleSessionToolOverrides(
        disabled_tools=value.disabled_tools,
        revision=next_revision,
        read_status=ToolOverrideReadStatus.VALID,
    )
    raw = encode_tool_overrides(saved)
    if current.read_status is ToolOverrideReadStatus.ABSENT:
        cursor.execute(
            "INSERT INTO console_tool_override_preferences"
            "(conversation_id, schema_version, revision, overrides_json) VALUES (?, ?, ?, ?)",
            (conversation_id, 1, saved.revision, raw),
        )
    else:
        result = cursor.execute(
            "UPDATE console_tool_override_preferences "
            "SET revision=?, overrides_json=? WHERE conversation_id=? AND revision=? AND schema_version=1",
            (saved.revision, raw, conversation_id, expected_revision),
        )
        if result.rowcount != 1:
            raise ToolOverrideConflictError("tool_override_revision_conflict")
    return saved


def reset_tool_overrides_row(
    cursor: sqlite3.Cursor, conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Explicit recovery action: delete any valid or corrupt override row."""
    _require_transaction(cursor)
    cursor.execute(
        "DELETE FROM console_tool_override_preferences WHERE conversation_id=?",
        (conversation_id,),
    )
    return ConsoleSessionToolOverrides(
        disabled_tools=frozenset(),
        revision=0,
        read_status=ToolOverrideReadStatus.ABSENT,
    )


def copy_tool_overrides_for_fork(
    cursor: sqlite3.Cursor, source_conversation_id: str, target_conversation_id: str
) -> ConsoleSessionToolOverrides:
    """Copy valid overrides onto a forked conversation; refuse if source is CORRUPT."""
    _require_transaction(cursor)
    source = read_tool_overrides(cursor, source_conversation_id)
    if source.blocks_send:
        raise ToolOverrideConflictError("cannot_fork_corrupt_tool_overrides")
    if not source.disabled_tools:
        return ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.ABSENT)
    return save_tool_overrides(
        cursor,
        target_conversation_id,
        expected_revision=0,
        value=source,
    )
```

Wire into:
- `tldw_chatbook/DB/ChaChaNotes_DB.py`: set `_CURRENT_SCHEMA_VERSION = 92` and register `_migrate_from_v91_to_v92()` for source version 91. Use `_run_sql_step` to apply `migrations/chachanotes_v91_to_v92_tool_overrides.sql` during upgrades and fresh initialization.
- `tldw_chatbook/DB/sql_validation.py`: add `"console_tool_override_preferences"` beside `"console_prompt_mixin_preferences"`.
- Define `CHACHANOTES_V92_SCHEMAS` and `CHACHANOTES_TOOL_OVERRIDES_V91_TO_V92_SQL` in `DB/recovery_core_schema.py`. Register the upgrade in `DB/recovery_core.py`. Match v92 subscription schemas in `DB/recovery_operations.py` and validate the migration in `Backup_Recovery/sqlite_validation.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/DB/test_chachanotes_tool_overrides_migration.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/DB/migrations/chachanotes_v91_to_v92_tool_overrides.sql tldw_chatbook/DB/console_tool_overrides.py tldw_chatbook/DB/ChaChaNotes_DB.py tldw_chatbook/DB/sql_validation.py tldw_chatbook/DB/recovery_core_schema.py tldw_chatbook/DB/recovery_core.py tldw_chatbook/DB/recovery_operations.py tldw_chatbook/Backup_Recovery/sqlite_validation.py Tests/DB/test_chachanotes_tool_overrides_migration.py
git commit -m "feat(db): add local-only schema v92 console_tool_override_preferences table"
```

---

### Task 3: Session Store, Durable Commit, Fork/Lifecycle & Send-Time Capture Fence

**Files:**
- Modify: `tldw_chatbook/Chat/console_chat_store.py` (`ConsoleChatSession` fields + `set_tool_overrides`, `hydrate_tool_overrides`, `reset_tool_overrides`)
- Modify: `tldw_chatbook/Chat/chat_persistence_service.py` (flush non-empty overrides atomically inside `commit_durable_turn`; read/save/reset helpers)
- Modify: `tldw_chatbook/Chat/console_chat_fork.py` (copy `tool_overrides` on memory + durable fork; refuse if `CORRUPT`)
- Modify: `tldw_chatbook/Chat/console_received_intent.py:19-44` & `240-285` (capture `tool_overrides: ConsoleSessionToolOverrides` in `ConsoleSessionInputSnapshot` and verify revision equality)
- Modify: `tldw_chatbook/Chat/console_received_dispatch.py` & `console_configuration_capture.py` (refuse Send when `tool_overrides.blocks_send`; carry frozen `disabled_tools` into `ConsoleTurnConfiguration`)
- Test: `Tests/Chat/test_console_tool_overrides_lifecycle.py`

**Interfaces:**
- Consumes: `ConsoleSessionToolOverrides`, `ToolOverrideReadStatus`, `read_tool_overrides`, `save_tool_overrides`, `copy_tool_overrides_for_fork`
- Produces:
  - `ConsoleChatSession.tool_overrides: ConsoleSessionToolOverrides`
  - `ConsoleChatSession.tool_overrides_durable_revision: int`
  - `ConsoleChatStore.set_tool_overrides(session_id: str, overrides: ConsoleSessionToolOverrides) -> ConsoleSessionToolOverrides`
  - `ConsoleSessionInputSnapshot.tool_overrides: ConsoleSessionToolOverrides`
  - `ConsoleTurnConfiguration.disabled_tools: frozenset[str]`

- [ ] **Step 1: Write the failing tests**

Create `Tests/Chat/test_console_tool_overrides_lifecycle.py`:

```python
from __future__ import annotations

import pytest

from tldw_chatbook.Chat.console_chat_store import ConsoleChatStore
from tldw_chatbook.Chat.console_received_intent import (
    capture_console_session_inputs,
    inputs_still_match_session,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
    with_tool_toggled,
)


def test_store_tool_overrides_update_and_send_snapshot_revision_fence():
    store = ConsoleChatStore()
    session = store.active_session()
    assert session.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT

    snap = capture_console_session_inputs(store, session.id, draft="hello")
    assert snap.tool_overrides == session.tool_overrides
    assert inputs_still_match_session(snap)

    updated = with_tool_toggled(session.tool_overrides, "local:fs_write")
    store.set_tool_overrides(session.id, updated)
    # Toggling after capture invalidates the pending received-input revision
    assert not inputs_still_match_session(snap)


def test_corrupt_or_unhydrated_overrides_flag_blocks_send():
    store = ConsoleChatStore()
    session = store.active_session()
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(
            read_status=ToolOverrideReadStatus.CORRUPT,
            error_detail="corrupt",
        ),
    )
    assert store.active_session().tool_overrides.blocks_send is True
    store.set_tool_overrides(
        session.id,
        ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.UNHYDRATED),
    )
    assert store.active_session().tool_overrides.blocks_send is True


def test_new_session_starts_clean_and_ephemeral_stays_memory_only():
    store = ConsoleChatStore()
    s1 = store.active_session()
    store.set_tool_overrides(
        s1.id, with_tool_toggled(s1.tool_overrides, "raw_shell:shell_exec")
    )
    s2 = store.create_session(title="Fresh chat")
    assert s2.tool_overrides.disabled_tools == frozenset()
    assert s2.tool_overrides.read_status is ToolOverrideReadStatus.ABSENT
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Chat/test_console_tool_overrides_lifecycle.py -v`
Expected: FAIL with `AttributeError: 'ConsoleChatSession' object has no attribute 'tool_overrides'`

- [ ] **Step 3: Wire session state, durable commit, fork, and send-capture fence**

- On `ConsoleChatSession`: add `tool_overrides: ConsoleSessionToolOverrides = field(default_factory=ConsoleSessionToolOverrides)` and `tool_overrides_durable_revision: int = 0`. When hydrating a persisted conversation from DB, set `read_status=ToolOverrideReadStatus.UNHYDRATED` until off-loop `read_tool_overrides` lands.
- On `ConsoleChatStore`: add `set_tool_overrides(session_id, overrides)` and `mark_tool_overrides_durable(session_id, revision)`. Keep `tool_overrides` intact on rewind, model/workspace/character switch, and archive restore.
- In `ChatPersistenceService.commit_durable_turn()`: when creating the durable conversation row for a non-ephemeral session with `tool_overrides.disabled_tools`, call `save_tool_overrides(cursor, conversation_id, expected_revision=0, value=tool_overrides)` inside the existing `BEGIN IMMEDIATE` transaction.
- In `console_chat_fork.py`: copy `source_session.tool_overrides` onto the forked session (refusing if `CORRUPT`) and call `copy_tool_overrides_for_fork` on durable fork.
- In `console_received_intent.py`: add `tool_overrides: ConsoleSessionToolOverrides = field(default_factory=ConsoleSessionToolOverrides)` to `ConsoleSessionInputSnapshot`, capture `session.tool_overrides`, and check `session.tool_overrides == snapshot.tool_overrides` in `inputs_still_match_session`.
- In `console_received_dispatch.py` & `console_configuration_capture.py`: refuse dispatch when `intent.inputs.tool_overrides.blocks_send` (distinct refusal copy for `UNHYDRATED` vs `CORRUPT`), and attach `disabled_tools=intent.inputs.tool_overrides.disabled_tools` onto `ConsoleTurnConfiguration`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/Chat/test_console_tool_overrides_lifecycle.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_chat_store.py tldw_chatbook/Chat/chat_persistence_service.py tldw_chatbook/Chat/console_chat_fork.py tldw_chatbook/Chat/console_received_intent.py tldw_chatbook/Chat/console_received_dispatch.py tldw_chatbook/Chat/console_configuration_capture.py Tests/Chat/test_console_tool_overrides_lifecycle.py
git commit -m "feat(console): wire tool overrides into session store, fork, and send capture fence"
```

---

### Task 4: Runtime Enforcement — MCP Provider, Registry Composition, Runtime Schemas & `SPECIAL_TOOL_HANDLERS`

**Files:**
- Modify: `tldw_chatbook/Agents/agent_models.py:1207-1340` (`AgentConfig.disabled_runtime_tools`)
- Modify: `tldw_chatbook/Agents/mcp_tool_provider.py` (`__init__`, `compose_catalog`, `invoke`, `composition_key`)
- Modify: `tldw_chatbook/Agents/first_request_schemas.py:80-180` & `Agents/agent_service.py:890-980`
- Modify: `tldw_chatbook/Agents/agent_runtime.py:3640-3665`
- Modify: `tldw_chatbook/Chat/console_agent_bridge.py:4280-4330` & `console_provider_composition.py:8-140`
- Test: `Tests/Agents/test_session_tool_override_enforcement.py`

**Interfaces:**
- Consumes: `split_disabled_tool_ids`, `NON_TOGGLEABLE_TOOL_IDS` from `tldw_chatbook.Chat.console_tool_overrides`
- Produces:
  - `AgentConfig.disabled_runtime_tools: frozenset[str] = frozenset()`
  - `MCPToolProvider(..., disabled_tool_ids: Collection[str] | None = None)` with `self._disabled_tool_ids` included in `composition_key()`
  - `_compose_run_allowed_tools(..., session_disabled_tools: Collection[str] = ())` returning narrowed `(registry, allowed_tools, builtin_names, local_names)`
  - `build_runtime_schema_plan(...)` reading `config.disabled_runtime_tools` (excluding `find_tools` / `load_tools`)

- [ ] **Step 1: Write the failing tests**

Create `Tests/Agents/test_session_tool_override_enforcement.py`:

```python
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from tldw_chatbook.Agents.agent_models import (
    AGENT_KIND_PRIMARY,
    AgentConfig,
    RunBudget,
    ToolCall,
    ToolSchema,
)
from tldw_chatbook.Agents.agent_runtime import run_agent_loop
from tldw_chatbook.Agents.first_request_schemas import build_runtime_schema_plan
from tldw_chatbook.Agents.mcp_tool_provider import MCPToolProvider
from tldw_chatbook.Chat.console_agent_bridge import _compose_run_allowed_tools


def test_compose_run_allowed_tools_narrow_only_and_narrows_builtin_and_local_names():
    class FakeProvider:
        def __init__(self, source: str, names: tuple[str, ...]):
            self._source = source
            self._names = names

        def list_catalog(self):
            from tldw_chatbook.Agents.agent_models import ToolCatalogEntry

            return [
                ToolCatalogEntry(id=f"{self._source}:{n}", name=n, one_line_description=n, source=self._source)
                for n in self._names
            ]

        def load_schema(self, tool_id: str):
            name = tool_id.split(":", 1)[1]
            return ToolSchema(id=tool_id, name=name, description=name, parameters={})

        def invoke(self, tool_id: str, args: dict):
            raise AssertionError("not invoked")

    reg, allowed, builtin_names, local_names = _compose_run_allowed_tools(
        builtin_provider=FakeProvider("builtin", ("calculator", "get_current_datetime")),
        local_provider=FakeProvider("local", ("fs_read", "fs_write")),
        session_disabled_tools=frozenset({"local:fs_write", "builtin:calculator", "runtime:spawn_subagent"}),
    )
    assert "fs_write" not in allowed
    assert "calculator" not in allowed
    assert "spawn_subagent" not in allowed
    assert "fs_read" in allowed
    assert "get_current_datetime" in allowed
    # Skill child intersection safety: returned builtin_names/local_names are narrowed too
    assert "fs_write" not in local_names
    assert "calculator" not in builtin_names


def test_mcp_provider_composition_key_changes_with_disabled_tool_ids():
    svc = MagicMock()
    loop = MagicMock()
    p_none = MCPToolProvider(service=svc, main_loop=loop, disabled_tool_ids=())
    p_one = MCPToolProvider(
        service=svc,
        main_loop=loop,
        disabled_tool_ids=("builtin:tldw_chatbook::list_notes",),
    )
    assert p_none.composition_key() != p_one.composition_key()


def test_first_request_schemas_drops_disabled_runtime_tools_and_prompt_instructions():
    cfg = AgentConfig(
        model="gpt-4o",
        system_prompt="base",
        allowed_tools=(),
        budget=RunBudget(max_subagents=2),
        disabled_runtime_tools=frozenset(
            {
                "spawn_subagent",
                "wait_agents",
                "read_agent_messages",
                "fork_chat",
                "search_run_log",
                "run_log_stats",
                "run_log_slice",
            }
        ),
    )
    plan = build_runtime_schema_plan(
        active=(),
        offer_find_load=False,
        system_prompt="base",
        config=cfg,
        agent_definitions=None,
        fleet_max_live=2,
        agent_kind=AGENT_KIND_PRIMARY,
        fleet_active=True,
        progress_available=True,
        reporting_available=False,
        peers_available=False,
        worktree_merge_enabled=False,
        spawn_override_enabled=False,
        spawn_override_targets=(),
        skill_file_enabled=False,
        install_skill_enabled=False,
        managed_skill_promotion_enabled=False,
        run_skill_script_enabled=False,
        fork_chat_enabled=True,
        new_chat_enabled=True,
        run_log_active=True,
        deferred_names=lambda: (),
    )
    names = {s.name for s in plan.runtime_schemas}
    assert "spawn_subagent" not in names
    assert "wait_agents" not in names
    assert "read_agent_messages" not in names
    assert "fork_chat" not in names
    assert "new_chat" in names
    assert "search_run_log" not in names
    assert plan.log_active is False
    # Companion READ_INSTRUCTIONS must not leak when read_agent_messages is disabled
    assert "read_agent_messages" not in plan.system_prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Agents/test_session_tool_override_enforcement.py -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'session_disabled_tools'`

- [ ] **Step 3: Implement enforcement across the four seams**

1. **`Agents/agent_models.py`**: add `disabled_runtime_tools: frozenset[str] = frozenset()` to `AgentConfig`.
2. **`Agents/mcp_tool_provider.py`**:
   - Accept `disabled_tool_ids: Collection[str] | None = None`, store `self._disabled_tool_ids: frozenset[str] = frozenset(disabled_tool_ids or ())`.
   - In `compose_catalog()`, drop any `HubTool` whose `tool.tool_id in self._disabled_tool_ids` before deduplication.
   - In `invoke()`, refuse fail-closed if `tool.tool_id in self._disabled_tool_ids`.
   - Append `self._disabled_tool_ids` to `composition_key()`.
3. **`Agents/first_request_schemas.py` & `Agents/agent_service.py`**:
   - Read `disabled_runtime = config.disabled_runtime_tools - {FIND_TOOLS_NAME, LOAD_TOOLS_NAME}` inside `build_runtime_schema_plan(...)`.
   - Gate every runtime schema append (`spawn_subagent`, fleet tools, `read_agent_messages` + `READ_INSTRUCTIONS`, `report_to_supervisor` + `REPORT_INSTRUCTIONS`, `list_peer_agents`/`send_to_peer` + `PEER_INSTRUCTIONS`, `skill_file`, `install_skill`, `prepare_managed_skill_promotion`, `run_skill_script`, `fork_chat`, `new_chat`, `search_run_log`/`run_log_stats`/`run_log_slice` + `log_active`) on `name not in disabled_runtime`.
4. **`Agents/agent_runtime.py`** (right before `handler = SPECIAL_TOOL_HANDLERS.get(call.name)` at line 3648):
   - Add guard:
     ```python
     elif call.name in config.disabled_runtime_tools and call.name not in {
         FIND_TOOLS_NAME,
         LOAD_TOOLS_NAME,
     }:
         result = ToolResult(
             ok=False,
             error=f"Tool disabled for this chat session: {call.name}",
             outcome=TOOL_OUTCOME_BLOCKED,
             dispatch_state="not_started",
         )
     elif call.name in {
         "search_archived_conversations",
         "request_conversation_restore",
     } and call.name not in config.allowed_tools:
         result = ToolResult(
             ok=False,
             error=f"Tool not permitted: {call.name}",
             outcome=TOOL_OUTCOME_BLOCKED,
             dispatch_state="not_started",
         )
     ```
5. **`Chat/console_agent_bridge.py` & `console_provider_composition.py`**:
   - In `_compose_run_allowed_tools(..., session_disabled_tools=())`: after persona policy filtering, build `id_by_name = {e.name: e.id for e in registry.list_catalog()}`, remove any `name` whose `id_by_name.get(name) in valid_disabled` or `(name == SPAWN_TOOL_NAME and "runtime:spawn_subagent" in valid_disabled)`. Narrow `builtin_names = tuple(n for n in builtin_names if n in allowed_set)` and `local_names = tuple(n for n in local_names if n in allowed_set)`.
   - Thread `disabled_mcp_tool_ids` into `_compose_mcp_provider` → `MCPToolProvider(..., disabled_tool_ids=disabled_mcp_tool_ids)`.
   - At send preflight for explicit `$skill` bindings, refuse visibly if `f"skill:{skill_name}" in valid_disabled` with copy: `"Skill '{skill_name}' is disabled for this chat — re-enable it in Inspector → Tools to run it."`

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/Agents/test_session_tool_override_enforcement.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/agent_models.py tldw_chatbook/Agents/mcp_tool_provider.py tldw_chatbook/Agents/first_request_schemas.py tldw_chatbook/Agents/agent_service.py tldw_chatbook/Agents/agent_runtime.py tldw_chatbook/Chat/console_agent_bridge.py tldw_chatbook/Chat/console_provider_composition.py Tests/Agents/test_session_tool_override_enforcement.py
git commit -m "feat(agents): enforce session disabled_tools across MCP, registry, runtime schemas, and special dispatch"
```

---

### Task 5: Subagent/Fleet (Fresh & Resumed), Goals, Workflows, Light Surface & Dynamic Preview

**Files:**
- Modify: `tldw_chatbook/Agents/agent_native_execution.py:735-815` (fresh subagent spawn: unconditional parent `allowed_tools` intersection + propagate `disabled_runtime_tools`)
- Modify: `tldw_chatbook/Agents/agent_run_tools.py:1255-1350` (resumed fleet child via `send_to_agent`: propagate `disabled_runtime_tools`)
- Modify: `tldw_chatbook/Agents/plain_chat_tool_surface.py:151-190` & `338-385` (accept `disabled_tools` narrowing)
- Modify: `tldw_chatbook/Chat/console_tool_surface_preview.py` (store pre-override `SchemaCatalog` in `ToolSurfaceMemory`; apply live session `disabled_tools` in `preview_tool_surface`)
- Modify: `tldw_chatbook/Chat/console_agent_reply.py`, `console_goal_runs.py`, `console_workflow_preparation.py` (pass captured `disabled_tools` into bridge, goal runs, and workflow phases)
- Test: `Tests/Agents/test_session_tool_override_propagation.py`

**Interfaces:**
- Consumes: `AgentConfig.disabled_runtime_tools`, `split_disabled_tool_ids`
- Produces:
  - Both fresh (`agent_native_execution.py`) and resumed (`agent_run_tools.py`) child `AgentConfig` inherit `disabled_runtime_tools=parent_config.disabled_runtime_tools` and never exceed `parent_config.allowed_tools`.
  - `preview_tool_surface(..., disabled_tools: Collection[str] = ())` dynamically filters pre-override remembered schemas and light-surface schemas.

- [ ] **Step 1: Write the failing tests**

Create `Tests/Agents/test_session_tool_override_propagation.py`:

```python
from __future__ import annotations

from tldw_chatbook.Agents.agent_models import AgentConfig, RunBudget, ToolSchema
from tldw_chatbook.Agents.plain_chat_tool_surface import light_surface_tool_schemas
from tldw_chatbook.Chat.console_tool_surface_preview import (
    SchemaCatalog,
    ToolSurfacePlanInputs,
    light_surface_plan_inputs,
)


def test_light_surface_tool_schemas_honors_session_disabled_tools():
    base = light_surface_tool_schemas(local_tools_available=True)
    base_names = {s.name for s in base}
    assert "calculator" in base_names

    filtered = light_surface_tool_schemas(
        local_tools_available=True,
        disabled_tools=frozenset({"builtin:calculator"}),
    )
    assert "calculator" not in {s.name for s in filtered}


def test_preview_re_enabling_disabled_tool_restores_schema_immediately():
    s_read = ToolSchema(id="local:fs_read", name="fs_read", description="read", parameters={})
    s_write = ToolSchema(id="local:fs_write", name="fs_write", description="write", parameters={})
    pre_override_catalog = SchemaCatalog.from_schemas((s_read, s_write), source="local")
    inputs = ToolSurfacePlanInputs(
        catalog=pre_override_catalog,
        allowed_tools=("fs_read", "fs_write"),
        config=AgentConfig(
            model="gpt-4o",
            provider="openai",
            system_prompt="base",
            allowed_tools=("fs_read", "fs_write"),
            budget=RunBudget(),
        ),
        schema_flags={},
    )
    off = inputs.preview(
        None, native_tools=True, disabled_tools=frozenset({"local:fs_write"})
    )
    off_names = {t["function"]["name"] for t in off.tools}
    assert off_names == {"fs_read"}

    on_again = inputs.preview(None, native_tools=True, disabled_tools=frozenset())
    on_names = {t["function"]["name"] for t in on_again.tools}
    assert on_names == {"fs_read", "fs_write"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/Agents/test_session_tool_override_propagation.py -v`
Expected: FAIL with `TypeError: light_surface_tool_schemas() got an unexpected keyword argument 'disabled_tools'`

- [ ] **Step 3: Implement propagation and dynamic preview filtering**

- **`Agents/agent_native_execution.py` (~line 738 & 792)**:
  - Intersect explicit `allowed_tools` with `frozenset(config.allowed_tools)` unconditionally so a model-supplied allow-list can never re-admit a parent-disabled tool.
  - Set `disabled_runtime_tools=config.disabled_runtime_tools` on `child_config`.
- **`Agents/agent_run_tools.py` (~line 1326)**:
  - Set `disabled_runtime_tools=self.config.disabled_runtime_tools` on `child_config` for resumed fleet children.
- **`Agents/plain_chat_tool_surface.py`**:
  - Add `disabled_tools: Collection[str] = ()` to `light_surface_tool_schemas`; filter out any schema whose `schema.id in valid_disabled`.
- **`Chat/console_tool_surface_preview.py`**:
  - Record pre-session-override `SchemaCatalog` in `ToolSurfaceMemory.remember_full(...)`.
  - Add `disabled_tools: Collection[str] = ()` to `ToolSurfacePlanInputs.preview(...)` and `preview_tool_surface(...)`: dynamically subtract matching `entry.id` from `allowed_tools` and attach `disabled_runtime_tools=disabled_runtime` on `config` via `dataclasses.replace(config, ...)` before calling `build_first_request_schema_plan`.
- **`Chat/console_agent_reply.py`, `console_goal_runs.py`, `console_workflow_preparation.py`**:
  - Pass captured session `disabled_tools` into `bridge.run_reply`, goal iteration bridge calls, and workflow phase tool-scope preparation (narrow-only).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/Agents/test_session_tool_override_propagation.py Tests/Agents/test_session_tool_override_enforcement.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Agents/agent_native_execution.py tldw_chatbook/Agents/agent_run_tools.py tldw_chatbook/Agents/plain_chat_tool_surface.py tldw_chatbook/Chat/console_tool_surface_preview.py tldw_chatbook/Chat/console_agent_reply.py tldw_chatbook/Chat/console_goal_runs.py tldw_chatbook/Chat/console_workflow_preparation.py Tests/Agents/test_session_tool_override_propagation.py
git commit -m "feat(agents): propagate session tool overrides to subagents, workflows, light surface, and preview"
```

---

### Task 6: Pure Off-Loop Tool Inventory Projection & Controller

**Files:**
- Create: `tldw_chatbook/Chat/console_tool_inventory.py`
- Create: `tldw_chatbook/UI/Console_Modules/tools_inspector.py`
- Test: `Tests/UI/test_console_tool_inventory.py`

**Interfaces:**
- Consumes: `ConsoleSessionToolOverrides`, `ToolOverrideReadStatus`, `mcp_canonical_tool_id`, `NON_TOGGLEABLE_TOOL_IDS`, `MCP/readiness.BUILTIN_SERVER_KEY`, `MCP/permission_store.resolve_builtin_state`, `Agents/persona_policy.evaluate_tool_policy`, `Chat/console_preparation_reads.run_preparation_read`
- Produces:
  - `ToolLockReason(Enum)` (`EPHEMERAL_SESSION`, `KILL_SWITCH`, `AGENT_TOOLS_DISABLED`, `CONFIG_GATE_OFF`, `NO_ADMITTED_ROOTS`, `READ_ONLY_BINDING`, `SHELL_NOT_ARMED`, `LIGHT_SURFACE`, `MCP_DISCONNECTED`, `SHADOWED_BY_PROVIDER`, `PERMISSION_DENY`, `PERSONA_POLICY_DENY`)
  - `ConsoleToolItem` (with orthogonal `session_disabled: bool` and `lock_reason: ToolLockReason | None`, plus `.availability`)
  - `ConsoleToolGroup` (`group_id`, `title`, `items`, `empty_notice`, `degraded_notice`)
  - `ConsoleToolInventorySnapshot` (`status`, `surface_banner`, `groups`, `active_count`, `toggleable_count`, `override_count`, `stale_override_count`, `override_read_status`, `save_error`, `warnings`, `apply_overrides(overrides)` optimistic helper)
  - `estimate_tool_schema_tokens(item: ConsoleToolItem, *, tokenizer_fn=None) -> tuple[int, bool]` (`(tokens, is_estimated)`)
  - `ConsoleToolsInspectorController` (pure orchestration with injected worker/UI-marshal/read/save seams, monotonic dispatch tokens, lazy collapsed behavior, serialized latest-wins save queue)

- [ ] **Step 1: Write the failing tests**

Create `Tests/UI/test_console_tool_inventory.py`:

```python
from __future__ import annotations

from tldw_chatbook.Chat.console_tool_inventory import (
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
    apply_overrides_to_snapshot,
    estimate_tool_schema_tokens,
    format_mcp_server_group_title,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.MCP.readiness import BUILTIN_SERVER_KEY
from tldw_chatbook.UI.Console_Modules.tools_inspector import (
    ConsoleToolsInspectorController,
)


def _item(
    canonical_id: str,
    *,
    lock_reason: ToolLockReason | None = None,
    session_disabled: bool = False,
    is_plumbing: bool = False,
) -> ConsoleToolItem:
    return ConsoleToolItem(
        canonical_id=canonical_id,
        display_name=canonical_id.split(":")[-1],
        group_id="local",
        source_label="Local",
        session_disabled=session_disabled,
        lock_reason=lock_reason,
        lock_detail="Read-only binding" if lock_reason else None,
        settings_editable=False,
        is_plumbing=is_plumbing,
        permission_verdict="ask",
        permission_origin="default",
        risk_tags=("mutates",),
        admitted_roots=("repo",),
        description="Write a file",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
    )


def test_orthogonal_lock_and_session_disabled_plus_optimistic_apply():
    snap = ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Full",
        groups=(
            ConsoleToolGroup(
                group_id="local",
                title="Workspace / Local",
                items=(
                    _item("local:fs_read"),
                    _item("local:fs_write", lock_reason=ToolLockReason.READ_ONLY_BINDING),
                    _item("runtime:find_tools", is_plumbing=True),
                ),
            ),
        ),
        active_count=1,
        toggleable_count=1,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )
    overrides = ConsoleSessionToolOverrides(
        disabled_tools=frozenset({"local:fs_read", "local:fs_write", "mcp:gone::tool"}),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    updated = apply_overrides_to_snapshot(snap, overrides)
    items = {i.canonical_id: i for i in updated.groups[0].items}
    assert items["local:fs_read"].availability == "disabled_by_session"
    assert items["local:fs_write"].availability == "locked"
    assert items["local:fs_write"].session_disabled is True  # orthogonal, not hidden!
    assert items["runtime:find_tools"].availability == "plumbing"
    assert updated.active_count == 0
    assert updated.toggleable_count == 1
    assert updated.override_count == 3
    assert updated.stale_override_count == 1


def test_builtin_mcp_server_label_and_on_demand_token_estimate():
    assert format_mcp_server_group_title(BUILTIN_SERVER_KEY) == "MCP — Built-in Server"
    assert format_mcp_server_group_title("local:image-mcp") == "MCP — image-mcp"
    tokens, estimated = estimate_tool_schema_tokens(_item("local:fs_write"))
    assert tokens > 0
    assert estimated is True


def test_controller_does_no_io_while_collapsed_and_drops_stale_landings():
    dispatched: list[int] = []
    landed: list[ConsoleToolInventorySnapshot] = []
    open_flag = [False]

    ctrl = ConsoleToolsInspectorController(
        is_visible=lambda: open_flag[0],
        dispatch_gather=lambda token: dispatched.append(token),
        on_snapshot=lambda snap: landed.append(snap),
    )
    ctrl.request_refresh(reason="session_changed")
    assert dispatched == []  # lazy while collapsed

    open_flag[0] = True
    ctrl.request_refresh(reason="section_opened")
    ctrl.request_refresh(reason="workspace_changed")
    assert len(dispatched) == 2

    stale_snap = ConsoleToolInventorySnapshot(status="ready", surface_banner="stale")
    fresh_snap = ConsoleToolInventorySnapshot(status="ready", surface_banner="fresh")
    ctrl.land_gather(dispatched[0], stale_snap)
    assert landed == []  # stale dropped
    ctrl.land_gather(dispatched[1], fresh_snap)
    assert [s.surface_banner for s in landed] == ["fresh"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_console_tool_inventory.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Chat.console_tool_inventory'`

- [ ] **Step 3: Implement `Chat/console_tool_inventory.py` and `UI/Console_Modules/tools_inspector.py`**

Implement `tldw_chatbook/Chat/console_tool_inventory.py` with:
- `ToolLockReason`, `ConsoleToolItem`, `ConsoleToolGroup`, `ConsoleToolInventorySnapshot`.
- `format_mcp_server_group_title(server_key: str) -> str` mapping `BUILTIN_SERVER_KEY` → `"MCP — Built-in Server"` and `local:<name>` → `"MCP — <name>"`.
- `apply_overrides_to_snapshot(snapshot, overrides)` recomputing `session_disabled`, `active_count`, `toggleable_count`, `override_count`, `stale_override_count`, and `override_read_status` in memory with zero I/O.
- `estimate_tool_schema_tokens(item, *, tokenizer_fn=None)` formatting description + schema JSON and returning `(count, is_estimated)` lazily for a single tool.
- `build_console_tool_inventory(...)` gathering Workspace/Local, Builtin & App, Agent/Runtime, Skills, and MCP (including disconnected servers with 0 cached tools, `SHADOWED_BY_PROVIDER`, `AGENT_TOOLS_DISABLED`, partial degradation on per-source errors, and ADR-126 `service._producer_lifetime.operation()` entry).

Implement `tldw_chatbook/UI/Console_Modules/tools_inspector.py` with:
- `ConsoleToolsInspectorController` (zero Textual imports; pure orchestration matching `UI/Console_Modules/environment.py`):
  - `request_refresh(reason, *, force=False)` — skips when `not is_visible()`, bumps monotonic token when visible.
  - `land_gather(token, snapshot)` — drops stale tokens cleanly.
  - `apply_local_override(overrides)` — updates current snapshot optimistically without I/O and enqueues coalesced latest-wins persistence via injected `dispatch_save`.
  - `collapsed_header_summary(overrides)` — returns `f"{len(overrides.disabled_tools)} disabled"` when unloaded & non-empty, `""` when unloaded & empty (never fabricates `"0/0"`), or `f"{snap.active_count}/{snap.toggleable_count} active"` when loaded.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest Tests/UI/test_console_tool_inventory.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_tool_inventory.py tldw_chatbook/UI/Console_Modules/tools_inspector.py Tests/UI/test_console_tool_inventory.py
git commit -m "feat(console): add off-loop tool inventory projection and inspector controller"
```

---

### Task 7: `ConsoleToolDetailsModal`, `ConsoleToolsInspectorSection` & `$ds-*` CSS

**Files:**
- Create: `tldw_chatbook/Widgets/Console/console_tool_details_modal.py`
- Create: `tldw_chatbook/Widgets/Console/console_tools_inspector_section.py`
- Modify: `tldw_chatbook/css/features/_console_panels.tcss` (add `console-tools-*` and `console-tool-details-*` rules using `$ds-*` tokens only)
- Rebuild: `tldw_chatbook/css/tldw_cli_modular.tcss` via `python tldw_chatbook/css/build_css.py`
- Test: `Tests/UI/test_console_tools_inspector_section.py`

**Interfaces:**
- Consumes: `ConsoleToolInventorySnapshot`, `ConsoleToolGroup`, `ConsoleToolItem`, `estimate_tool_schema_tokens`, `ConsoleBoundedSection`, `resolve_glyph`, `escape_markup`
- Produces:
  - `ToolDetailsModalResult(action: Literal["toggle", "clear_override", "open_settings"] | None, canonical_id: str)`
  - `ConsoleToolDetailsModal(item: ConsoleToolItem, *, active_subagents_warning: str | None = None, tokenizer_fn=None)` (dismisses with `ToolDetailsModalResult | None`)
  - `ConsoleToolsInspectorSection` posting typed messages: `SectionToggled`, `ToolToggleRequested(canonical_id)`, `GroupToggleRequested(group_id, canonical_ids, disabled)`, `ToolDetailsRequested(canonical_id)`, `ResetOverridesRequested`, `RetrySaveRequested`, `RefreshRequested`
  - `sync_state(snapshot: ConsoleToolInventorySnapshot)` patching row glyph/classes/counts **in-place** when structure is unchanged (preserving scroll & roving focus)

- [ ] **Step 1: Write the failing Textual Pilot & governance tests**

Create `Tests/UI/test_console_tools_inspector_section.py`:

```python
from __future__ import annotations

import pytest
from textual.app import App, ComposeResult

from tldw_chatbook.Chat.console_tool_inventory import (
    ConsoleToolGroup,
    ConsoleToolInventorySnapshot,
    ConsoleToolItem,
    ToolLockReason,
    apply_overrides_to_snapshot,
)
from tldw_chatbook.Chat.console_tool_overrides import (
    ConsoleSessionToolOverrides,
    ToolOverrideReadStatus,
)
from tldw_chatbook.Widgets.Console.console_tool_details_modal import (
    MAX_SCHEMA_JSON_BYTES,
    ConsoleToolDetailsModal,
    format_bounded_schema_json,
)
from tldw_chatbook.Widgets.Console.console_tools_inspector_section import (
    ConsoleToolsInspectorSection,
)


def _sample_snapshot() -> ConsoleToolInventorySnapshot:
    items = (
        ConsoleToolItem(
            canonical_id="local:fs_read",
            display_name="fs_read",
            group_id="local",
            source_label="Local",
            session_disabled=False,
            lock_reason=None,
            lock_detail=None,
            settings_editable=True,
            is_plumbing=False,
            permission_verdict="allow",
            permission_origin="default",
            risk_tags=(),
            admitted_roots=("repo",),
            description="Read a file",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}},
        ),
        ConsoleToolItem(
            canonical_id="local:fs_write",
            display_name="fs_write",
            group_id="local",
            source_label="Local",
            session_disabled=False,
            lock_reason=ToolLockReason.READ_ONLY_BINDING,
            lock_detail="Workspace binding is read-only.",
            settings_editable=False,
            is_plumbing=False,
            permission_verdict="ask",
            permission_origin="default",
            risk_tags=("mutates",),
            admitted_roots=("repo",),
            description="Write a file",
            input_schema={"type": "object", "properties": {}},
        ),
    )
    return ConsoleToolInventorySnapshot(
        status="ready",
        surface_banner="Local: repo (ro) · Full",
        groups=(ConsoleToolGroup(group_id="local", title="Workspace / Local", items=items),),
        active_count=1,
        toggleable_count=1,
        override_count=0,
        stale_override_count=0,
        override_read_status=ToolOverrideReadStatus.ABSENT,
    )


def test_bounded_schema_json_truncates_at_16_kib():
    huge = {"type": "object", "description": "x" * (MAX_SCHEMA_JSON_BYTES + 2000)}
    rendered = format_bounded_schema_json(huge)
    assert len(rendered.encode("utf-8")) <= MAX_SCHEMA_JSON_BYTES + 128
    assert "truncated" in rendered


@pytest.mark.asyncio
async def test_inspector_section_in_place_toggle_preserves_roving_focus():
    events: list[str] = []

    class Harness(App):
        def compose(self) -> ComposeResult:
            yield ConsoleToolsInspectorSection(
                _sample_snapshot(),
                open=True,
                id="console-tools-section",
            )

        def on_console_tools_inspector_section_tool_toggle_requested(self, msg):
            events.append(f"toggle:{msg.canonical_id}")

        def on_console_tools_inspector_section_tool_details_requested(self, msg):
            events.append(f"details:{msg.canonical_id}")

    async with Harness().run_test(size=(34, 30)) as pilot:
        section = pilot.app.query_one(ConsoleToolsInspectorSection)
        rows = list(section.query(".console-tools-row"))
        assert len(rows) == 2
        # Only one roving Tab stop across the list
        assert sum(1 for r in section.query(".console-tools-roving-target") if r.can_focus) == 1
        rows[0].focus()
        await pilot.press("space")
        await pilot.press("d")
        assert events == ["toggle:local:fs_read", "details:local:fs_read"]

        # In-place sync must keep the same row focused
        updated = apply_overrides_to_snapshot(
            _sample_snapshot(),
            ConsoleSessionToolOverrides(
                disabled_tools=frozenset({"local:fs_read"}),
                revision=1,
                read_status=ToolOverrideReadStatus.VALID,
            ),
        )
        section.sync_state(updated)
        assert pilot.app.focused is rows[0]


@pytest.mark.asyncio
async def test_tool_details_modal_open_settings_dismiss_result():
    results = []

    class Harness(App):
        def on_mount(self) -> None:
            item = _sample_snapshot().groups[0].items[0]
            self.push_screen(
                ConsoleToolDetailsModal(item),
                callback=results.append,
            )

    async with Harness().run_test(size=(90, 32)) as pilot:
        await pilot.click("#console-tool-details-settings")
        await pilot.pause()
        assert len(results) == 1
        assert results[0].action == "open_settings"
        assert results[0].canonical_id == "local:fs_read"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_console_tools_inspector_section.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Widgets.Console.console_tool_details_modal'`

- [ ] **Step 3: Implement widgets, add `$ds-*` CSS rules, and rebuild CSS**

- Implement `tldw_chatbook/Widgets/Console/console_tool_details_modal.py`:
  - `MAX_SCHEMA_JSON_BYTES = 16384`, `format_bounded_schema_json(schema)` capping output at 16 KiB with `"… truncated (N bytes total)"`.
  - `ToolDetailsModalResult(action, canonical_id)`.
  - `ConsoleToolDetailsModal(ModalScreen[ToolDetailsModalResult | None])`: displays escaped title, canonical ID, status badge, exact lock detail + orthogonal `"Also disabled in this chat's overrides (stays off if unlocked)"` notice, active-subagents warning, permission verdict + origin, risk tags, admitted roots, lazy token estimate via `estimate_tool_schema_tokens`, description, parameter summary, collapsible raw JSON schema, and buttons `#console-tool-details-toggle` (or `#console-tool-details-clear-override`), `#console-tool-details-settings`, `#console-tool-details-close` (`Esc`).
- Implement `tldw_chatbook/Widgets/Console/console_tools_inspector_section.py`:
  - Inherits `RecomposeCaptureGuard`, `Vertical`; honors `hidden_by_console_rail`.
  - Header toggle button (chevron + `"Tools"` + right-aligned summary).
  - Expanded body: 1-line root/surface banner, utility buttons (`Hide locked`, `Refresh`, conditional `Reset`), conditional quick filter `Input` (shown when total tools > 12), conditional `CORRUPT` / save-error / warning strip, and `ConsoleBoundedSection(section_id="tools", max_content_lines=14)` containing collapsible group headers (`Shift+Space` / `[all off]`/`[all on]` bulk toggle on unlocked items) and single-focus roving `_ConsoleToolRow` widgets (34-col safe `[●]`/`[○]`/`[×]` with ASCII fallback via `resolve_glyph`, ellipsized name, trailing `[…]` widening to `details` at ≥46 cols).
  - `sync_state(snapshot)` patches existing `_ConsoleToolRow` widgets in-place whenever the structural key (group/row IDs + filter + hide-locked + open state) is unchanged.
- Add `console-tools-*` and `console-tool-details-*` rules in `tldw_chatbook/css/features/_console_panels.tcss` using only `$ds-*` tokens from `core/_variables.tcss`.
- Rebuild compiled stylesheet: `python tldw_chatbook/css/build_css.py`.

- [ ] **Step 4: Run UI & design-token governance tests**

Run: `pytest Tests/UI/test_console_tools_inspector_section.py Tests/UI/test_design_token_governance.py Tests/UI/test_component_pattern_governance.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Widgets/Console/console_tool_details_modal.py tldw_chatbook/Widgets/Console/console_tools_inspector_section.py tldw_chatbook/css/features/_console_panels.tcss tldw_chatbook/css/tldw_cli_modular.tcss Tests/UI/test_console_tools_inspector_section.py
git commit -m "feat(ui): add ConsoleToolsInspectorSection and ConsoleToolDetailsModal"
```

---

### Task 8: Wire `ConsoleInspectorRail`, `ConsoleRailPreferences`, `ConsoleSendAuthoritySummary` & `ChatScreen`

**Files:**
- Modify: `tldw_chatbook/Chat/console_rail_state.py:35-50`, `123-140`, `485-535`, `1085-1095` (`CONSOLE_TOOLS_DISCLOSURE_ID = "tools"`, `tools_open: bool = False`)
- Modify: `tldw_chatbook/Chat/console_display_state.py` (`ConsoleInspectorState.tool_overrides_corrupt: bool = False`)
- Modify: `tldw_chatbook/Widgets/Console/console_send_authority_summary.py:150-175` (include `tool_overrides_corrupt` in `"Recovery required"` `Run` rollup)
- Modify: `tldw_chatbook/UI/Console_Modules/right_rail.py:440-570` & `1750-1765` (mount `ConsoleToolsInspectorSection` below `Agents`)
- Modify: `tldw_chatbook/UI/Screens/chat_screen.py` (connect `ConsoleToolsInspectorController`, handle toggle/group-toggle/reset/retry/refresh/details modal + `NavigateToScreen(TAB_SETTINGS, screen_context={"category": "tools"})` handoff, invalidate on session/workspace/settings/MCP/turn changes)
- Test: `Tests/UI/test_console_tools_inspector_wiring.py`

**Interfaces:**
- Consumes: `ConsoleToolsInspectorController`, `ConsoleToolsInspectorSection`, `ConsoleToolDetailsModal`, `ToolDetailsModalResult`, `ConsoleChatStore.set_tool_overrides`
- Produces:
  - Persisted `ConsoleRailPreferences.tools_open` (default `False`)
  - `ConsoleInspectorRail` exposing `#console-tools-section`
  - `ConsoleSendAuthoritySummary` surfacing `"Recovery required"` when `state.tool_overrides_corrupt` is `True`

- [ ] **Step 1: Write the failing tests**

Create `Tests/UI/test_console_tools_inspector_wiring.py`:

```python
from __future__ import annotations

from tldw_chatbook.Chat.console_display_state import ConsoleInspectorState
from tldw_chatbook.Chat.console_rail_state import (
    CONSOLE_RAIL_PREFERENCE_DISCLOSURE_IDS,
    CONSOLE_TOOLS_DISCLOSURE_ID,
    ConsoleRailPreferences,
    coerce_console_rail_preferences,
    serialize_console_rail_preferences,
)
from tldw_chatbook.Widgets.Console.console_send_authority_summary import (
    project_console_send_authority,
)


def test_tools_open_rail_preference_defaults_false_and_roundtrips():
    assert CONSOLE_TOOLS_DISCLOSURE_ID in CONSOLE_RAIL_PREFERENCE_DISCLOSURE_IDS
    default_prefs = ConsoleRailPreferences()
    assert default_prefs.tools_open is False

    raw = serialize_console_rail_preferences(ConsoleRailPreferences(tools_open=True))
    restored = coerce_console_rail_preferences(raw)
    assert restored.tools_open is True


def test_send_authority_rollup_reports_recovery_required_on_corrupt_tool_overrides():
    state = ConsoleInspectorState(tool_overrides_corrupt=True)
    projection = project_console_send_authority(state)
    assert projection.run == "Recovery required"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest Tests/UI/test_console_tools_inspector_wiring.py -v`
Expected: FAIL with `ImportError: cannot import name 'CONSOLE_TOOLS_DISCLOSURE_ID'`

- [ ] **Step 3: Wire rail state, authority summary, right rail, and ChatScreen**

- Add `CONSOLE_TOOLS_DISCLOSURE_ID = "tools"` and `tools_open: bool = False` in `console_rail_state.py` (dataclass, serialize, coerce, resolved rail state).
- Add `tool_overrides_corrupt: bool = False` on `ConsoleInspectorState`, and check it in `project_console_send_authority` so `run = "Recovery required"` even when `Tools` is collapsed.
- Mount `ConsoleToolsInspectorSection` in `ConsoleInspectorRail.compose()` right after `fleet_section` (`#console-agent-section-subagents`), passing `open=self._tools_open`.
- In `ChatScreen`:
  - Instantiate `ConsoleToolsInspectorController` backed by `run_preparation_read` off-loop worker (`_gather_console_tool_inventory`) and coalesced off-loop DB save worker (`_save_console_tool_overrides`).
  - Handle `ConsoleToolsInspectorSection` messages (`SectionToggled` → persist `tools_open` + trigger refresh on expand; `ToolToggleRequested` / `GroupToggleRequested` / `ResetOverridesRequested` → update store synchronously + optimistic UI update + trigger preview/context-meter refresh + enqueue off-loop DB write; `ToolDetailsRequested` → push `ConsoleToolDetailsModal` and handle `ToolDetailsModalResult` post-dismissal, including `NavigateToScreen(TAB_SETTINGS, screen_context={"category": "tools"})`).
  - Trigger `tools_controller.request_refresh(...)` on session switch, workspace/binding/persona change, settings/MCP update, and turn completion.

- [ ] **Step 4: Run wiring + existing 80×24 Inspector regression tests**

Run: `pytest Tests/UI/test_console_tools_inspector_wiring.py Tests/UI/test_console_environment_section.py::test_environment_at_rest_shows_its_four_top_level_rows_unscrolled -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Chat/console_rail_state.py tldw_chatbook/Chat/console_display_state.py tldw_chatbook/Widgets/Console/console_send_authority_summary.py tldw_chatbook/UI/Console_Modules/right_rail.py tldw_chatbook/UI/Screens/chat_screen.py Tests/UI/test_console_tools_inspector_wiring.py
git commit -m "feat(console): wire Tools Inspector section and details modal into ConsoleInspectorRail"
```

---

### Task 9: Living Architecture Docs, ADR Status & Targeted Verification Sweep

**Files:**
- Modify: `Docs/Architecture/console.md` (document Inspector `Tools` section, `console_tool_override_preferences`, and Send capture fence)
- Modify: `Docs/Architecture/tool-catalog.md` (document session `disabled_tools` narrowing seam, canonical keying, and subagent/runtime enforcement)
- Modify: `backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md` (update implementation status & verification note)

**Interfaces:**
- Consumes: Final module paths and symbol names from Tasks 1–8.
- Produces: Up-to-date code-anchored living docs per `Docs/Architecture/README.md`.

- [ ] **Step 1: Update `Docs/Architecture/console.md` and `Docs/Architecture/tool-catalog.md`**

Add concise, code-anchored paragraphs naming:
- `Chat/console_tool_overrides.py`, `DB/console_tool_overrides.py` (schema v92 `console_tool_override_preferences`, local-only, fail-closed `UNHYDRATED`/`CORRUPT`, ADR-126 backup/restore)
- `Chat/console_tool_inventory.py`, `UI/Console_Modules/tools_inspector.py`, `Widgets/Console/console_tools_inspector_section.py`, `Widgets/Console/console_tool_details_modal.py`
- Narrow-only enforcement order, `SPECIAL_TOOL_HANDLERS` pre-dispatch guard, fresh + resumed subagent propagation, and pre-override `ToolSurfaceMemory` preview sizing.

- [ ] **Step 2: Run the full targeted verification sweep**

Run:
```bash
pytest \
  Tests/Chat/test_console_tool_overrides.py \
  Tests/Chat/test_console_tool_overrides_lifecycle.py \
  Tests/DB/test_chachanotes_tool_overrides_migration.py \
  Tests/Agents/test_session_tool_override_enforcement.py \
  Tests/Agents/test_session_tool_override_propagation.py \
  Tests/UI/test_console_tool_inventory.py \
  Tests/UI/test_console_tools_inspector_section.py \
  Tests/UI/test_console_tools_inspector_wiring.py \
  Tests/UI/test_console_environment_section.py \
  Tests/UI/test_design_token_governance.py \
  Tests/UI/test_component_pattern_governance.py \
  -v
```
Expected: All PASS (0 failures).

- [ ] **Step 3: Commit docs and ADR status update**

```bash
git add Docs/Architecture/console.md Docs/Architecture/tool-catalog.md backlog/decisions/375-console-session-tool-overrides-and-inspector-review.md
git commit -m "docs: update Console and tool-catalog architecture docs for ADR-375"
```
