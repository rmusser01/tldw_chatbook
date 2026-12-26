"""Every tool gate's default, pinned in one table (TASK-47893).

A fresh profile (no ``[tools]``/``[console]`` keys) starts with these. Each
choice and its reason is recorded in TASK-47893's notes and in
Docs/User_Guide/mcp.md; changing one is a product decision that needs a
migration note, so this test fails on any silent flip.
"""

from tldw_chatbook.Agents.builtin_tool_gate import all_tool_gates

#: (section, key) -> default. Read file, List directory and the other file,
#: note and document tools start off: each is a new way for a model to touch
#: your data, and an off default is the policy for a new gate (CLAUDE.md, New
#: Tool step 4). Multi-model code review starts on: its guide tool alone
#: starts no paid work (code_review_models.py). ask_user (it touches only your
#: attention) and character cards (owner decision, every save still asks)
#: start on, as does the local master. Full agent tools starts off, so plain
#: chat keeps the light tool set.
EXPECTED_DEFAULTS = {
    ("tools", "read_file_enabled"): False,
    ("tools", "list_directory_enabled"): False,
    ("tools", "write_file_enabled"): False,
    ("tools", "create_note_enabled"): False,
    ("tools", "update_note_enabled"): False,
    ("tools", "glob_files_enabled"): False,
    ("tools", "grep_files_enabled"): False,
    ("tools", "expand_document_enabled"): False,
    ("tools", "code_review_enabled"): True,
    ("console", "local_tools_enabled"): True,
    ("tools", "web_deep_search_enabled"): False,
    ("tools", "ask_user_enabled"): True,
    ("tools", "character_tools_enabled"): True,
    ("tools", "full_agent_tools_enabled"): False,
}


def test_fresh_profile_gate_defaults_match_the_recorded_table() -> None:
    actual = {(gate.section, gate.key): gate.enabled for gate in all_tool_gates({})}
    assert actual == EXPECTED_DEFAULTS


def test_write_file_and_full_agent_tools_copy_tell_the_two_write_paths_apart() -> None:
    """AC1: Write file (plain chat, one tool) vs fs_write (Full agent tools)."""
    gates = {gate.key: gate for gate in all_tool_gates({})}
    write_file = gates["write_file_enabled"].description
    full_agent = gates["full_agent_tools_enabled"].description

    assert "fs_write" in write_file and "Full agent tools" in write_file
    assert "fs_write" in full_agent and "Write file" in full_agent
