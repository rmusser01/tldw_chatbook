from __future__ import annotations

import json
import pytest

from tldw_chatbook.Chat.console_tool_overrides import (
    MAX_DISABLED_TOOLS,
    NON_TOGGLEABLE_TOOL_IDS,
    ConsoleSessionToolOverrides,
    ToolOverrideConflictError,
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
    assert is_valid_canonical_tool_id("personal-context:profile_propose")
    assert is_valid_canonical_tool_id("plugin_mcp:example_tool")
    assert is_valid_canonical_tool_id("profile:get_profile")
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
    assert not is_valid_canonical_tool_id("mcp:server::tool::extra")
    assert not is_valid_canonical_tool_id("unknown_source:tool")
    assert not is_valid_canonical_tool_id("local:has space")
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
        '{"v": true, "disabled": []}',
        '{"v": 1.0, "disabled": []}',
        '{"v": 1, "disabled": [], "extra": true}',
        '{"v": 1, "v": 1, "disabled": []}',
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
    assert decoded.blocks_send is True
    assert decoded.error_detail


def test_decode_non_string_and_none():
    absent = decode_tool_overrides(None)
    assert absent.read_status is ToolOverrideReadStatus.ABSENT
    assert absent.disabled_tools == frozenset()
    assert absent.revision == 0
    assert absent.blocks_send is False

    corrupt = decode_tool_overrides(123, revision=4)  # type: ignore[arg-type]
    assert corrupt.read_status is ToolOverrideReadStatus.CORRUPT
    assert corrupt.revision == 4
    assert corrupt.blocks_send is True
    assert corrupt.error_detail


def test_toggle_group_toggle_and_reset_bump_revision():
    base = ConsoleSessionToolOverrides()
    t1 = with_tool_toggled(base, "local:fs_write")
    assert t1.disabled_tools == frozenset({"local:fs_write"})
    assert t1.revision == 1
    assert t1.read_status is ToolOverrideReadStatus.VALID

    # Idempotent set does not bump revision
    assert with_tool_toggled(t1, "local:fs_write", disabled=True) is t1

    t2 = with_group_toggled(
        t1, ["local:fs_write", "local:fs_edit", "runtime:find_tools"], disabled=True
    )
    assert t2.disabled_tools == frozenset({"local:fs_write", "local:fs_edit"})
    assert t2.revision == 2

    # Enable one via group toggle
    t2b = with_group_toggled(t2, ["local:fs_write"], disabled=False)
    assert t2b.disabled_tools == frozenset({"local:fs_edit"})
    assert t2b.revision == 3
    assert t2b.read_status is ToolOverrideReadStatus.VALID

    # No-op group toggle returns same instance
    assert with_group_toggled(t2b, ["local:fs_write"], disabled=False) is t2b

    t3 = reset_tool_overrides(t2b)
    assert t3.disabled_tools == frozenset()
    assert t3.revision == 4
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


def test_fail_closed_blocks_encode_and_toggles_and_reset_recovers():
    unhydrated = ConsoleSessionToolOverrides(read_status=ToolOverrideReadStatus.UNHYDRATED)
    corrupt = ConsoleSessionToolOverrides(
        revision=5,
        read_status=ToolOverrideReadStatus.CORRUPT,
        error_detail="bad json",
    )
    assert unhydrated.blocks_send is True
    assert corrupt.blocks_send is True

    for blocked in (unhydrated, corrupt):
        with pytest.raises(ValueError):
            encode_tool_overrides(blocked)
        with pytest.raises(ValueError):
            with_tool_toggled(blocked, "local:fs_write")
        with pytest.raises(ValueError):
            with_group_toggled(blocked, ["local:fs_write"], disabled=True)

    with pytest.raises(ValueError):
        with_tool_toggled(ConsoleSessionToolOverrides(), "runtime:find_tools")

    recovered = reset_tool_overrides(corrupt)
    assert recovered.read_status is ToolOverrideReadStatus.ABSENT
    assert recovered.disabled_tools == frozenset()
    assert recovered.revision == 6
    assert recovered.blocks_send is False
    assert issubclass(ToolOverrideConflictError, RuntimeError)


def test_toggle_enforces_max_disabled_tools_cap():
    full = ConsoleSessionToolOverrides(
        disabled_tools=frozenset(f"local:t{i}" for i in range(MAX_DISABLED_TOOLS)),
        revision=1,
        read_status=ToolOverrideReadStatus.VALID,
    )
    with pytest.raises(ValueError, match="Too many disabled tools"):
        with_tool_toggled(full, "local:overflow_tool", disabled=True)
    with pytest.raises(ValueError, match="Too many disabled tools"):
        with_group_toggled(full, ["local:overflow_tool"], disabled=True)
