"""Bundled verification-first playbook skills (TASK-45713)."""

from __future__ import annotations

import asyncio
import hashlib
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.Agents.agent_models import (
    PluginContextOrigin,
    PluginContextText,
    plugin_tool_ceiling,
)
from tldw_chatbook.Skills_Interop import builtin_skills as bs
from tldw_chatbook.Skills_Interop.local_skills_service import LocalSkillsService

REPO = Path(__file__).resolve().parents[2]
PLAYBOOK_SKILLS = (
    "reproduce-first-bugfix",
    "verify-before-done",
    "independent-diff-audit",
)
FORBIDDEN_VENDOR_TERMS = (
    "openai",
    "anthropic",
    "claude",
    "gpt-",
    "gemini",
    "deepseek",
    "mistral",
    "cursor",
    "windsurf",
)
MUTATING_TOOLS = frozenset(
    {"fs_write", "fs_edit", "fs_patch", "fs_mkdir", "shell_exec"}
)
BACKTICKED_TOOL_RE = re.compile(
    r"`((?:fs|git|shell|character|library|web)_[a-z0-9_]+)`"
)


class _RaisingTrust:
    """Any trust-service call for a built-in skill fails immediately."""

    def status_for_skill(self, *_a, **_k):
        raise AssertionError("trust read for a built-in playbook skill")

    def ensure_skill_trusted(self, *_a, **_k):
        raise AssertionError("trust read for a built-in playbook skill")

    def verify_skill_content(self, *_a, **_k):
        raise AssertionError("trust read for a built-in playbook skill")

    def trusted_file_paths(self, *_a, **_k):
        raise AssertionError("trust read for a built-in playbook skill")

    def current_fingerprint_digest(self, *_a, **_k):
        raise AssertionError("trust read for a built-in playbook skill")


def _svc(tmp_path: Path, disabled: frozenset[str] = frozenset()) -> LocalSkillsService:
    return LocalSkillsService(
        store_dir=tmp_path,
        trust_service=_RaisingTrust(),
        builtin_disabled_loader=lambda: disabled,
    )


def _parsed_metadata(name: str) -> dict:
    skill_dir = bs.builtin_skill_dir(name)
    content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    return LocalSkillsService._metadata_from_content(
        name=name,
        content=content,
        skill_dir=skill_dir,
    )


@pytest.mark.parametrize("name", PLAYBOOK_SKILLS)
def test_playbook_digest_pin_zero_scripts_lf_and_gitattributes(name: str):
    assert name in bs.BUILTIN_SKILL_DIGESTS
    skill_dir = bs.builtin_skill_dir(name)
    skill_file = skill_dir / "SKILL.md"
    assert skill_file.is_file()

    shipped = {
        p.relative_to(skill_dir).as_posix()
        for p in skill_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    assert shipped == {"SKILL.md"}
    assert not any(
        Path(rel).suffix.lower() in bs._SCRIPT_SUFFIXES for rel in shipped
    )

    raw = skill_file.read_bytes()
    assert b"\r\n" not in raw and b"\r" not in raw
    assert hashlib.sha256(raw).hexdigest() == bs.BUILTIN_SKILL_DIGESTS[name]["SKILL.md"]
    assert bs.verify_builtin_skill(name) is None

    gitattributes_lines = (REPO / ".gitattributes").read_text(
        encoding="utf-8"
    ).splitlines()
    assert "tldw_chatbook/assets/skills/** -text" in gitattributes_lines
    rel_path = f"tldw_chatbook/assets/skills/{name}/SKILL.md"
    out = subprocess.run(
        ["git", "check-attr", "text", "--", rel_path],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode == 0:
        assert out.stdout.strip().endswith("text: unset")


@pytest.mark.parametrize("name", PLAYBOOK_SKILLS)
def test_playbook_frontmatter_schema_budget_and_vendor_neutrality(name: str):
    skill_file = bs.builtin_skill_dir(name) / "SKILL.md"
    raw = skill_file.read_bytes()
    text = raw.decode("utf-8")
    meta = _parsed_metadata(name)

    assert meta["validation_status"] == "valid"
    assert meta["validation_errors"] == []
    assert meta["name"] == name
    assert meta.get("agent_skill_name") == name
    assert isinstance(meta["description"], str) and 0 < len(meta["description"]) <= 120
    assert (
        isinstance(meta["argument_hint"], str)
        and 0 < len(meta["argument_hint"]) <= 45
    )
    assert meta["user_invocable"] is True
    assert meta["disable_model_invocation"] is False

    assert len(text.splitlines()) < 90
    assert len(raw) < 4500
    assert "{{args}}" in text, f"{name} must include {{{{args}}}} so arguments propagate"

    lowered = text.lower()
    found_vendors = [term for term in FORBIDDEN_VENDOR_TERMS if term in lowered]
    assert not found_vendors, f"{name} contains provider/model lock-in: {found_vendors}"


def test_playbook_explicit_evidence_mandates():
    repro = (
        bs.builtin_skill_dir("reproduce-first-bugfix") / "SKILL.md"
    ).read_text(encoding="utf-8")
    repro_low = repro.lower()
    assert "reproduce" in repro_low
    assert "exit code" in repro_low
    assert "regression test" in repro_low
    assert "observed evidence" in repro_low
    assert "# noqa" in repro and "# type: ignore" in repro

    verify = (
        bs.builtin_skill_dir("verify-before-done") / "SKILL.md"
    ).read_text(encoding="utf-8")
    verify_low = verify.lower()
    assert "fresh" in verify_low
    assert "exit code" in verify_low
    assert "observed evidence" in verify_low
    assert "not run / blocked" in verify_low
    assert "diff hygiene" in verify_low

    audit = (
        bs.builtin_skill_dir("independent-diff-audit") / "SKILL.md"
    ).read_text(encoding="utf-8")
    audit_low = audit.lower()
    assert "read-only" in audit_low
    assert "surrounding context" in audit_low
    assert "escape hatches" in audit_low
    assert "file:line" in audit_low
    for severity in ("Critical", "Important", "Minor"):
        assert severity in audit


def test_playbook_allowed_tools_metadata_and_plugin_ceiling_narrowing():
    assert _parsed_metadata("reproduce-first-bugfix")["allowed_tools"] is None
    assert _parsed_metadata("verify-before-done")["allowed_tools"] is None

    audit_tools = _parsed_metadata("independent-diff-audit")["allowed_tools"]
    assert isinstance(audit_tools, list) and audit_tools
    assert MUTATING_TOOLS.isdisjoint(audit_tools)

    origin = PluginContextOrigin(
        installation_id="builtin",
        component_id="independent-diff-audit",
        revision="pinned",
        byte_count=12,
        allowed_tools=tuple(audit_tools),
    )
    msg = [{"role": "user", "content": PluginContextText("audit prompt", (origin,))}]

    wide_session = ("fs_read", "fs_write", "fs_edit", "git_diff", "shell_exec")
    narrowed = plugin_tool_ceiling(msg, wide_session)
    assert narrowed == ("fs_read", "git_diff")
    assert MUTATING_TOOLS.isdisjoint(narrowed)

    # Never widens a session that only permits one tool (or none).
    assert plugin_tool_ceiling(msg, ("fs_read",)) == ("fs_read",)
    assert plugin_tool_ceiling(msg, ()) == ()


@pytest.mark.bootstrap_profile
def test_playbook_tools_match_registered_local_specs_and_intersect_narrowing(
    tmp_path: Path,
):
    from tldw_chatbook.Agents.local_tool_provider import (
        LocalApprovalEffect,
        LocalToolProvider,
    )
    from tldw_chatbook.Agents.tool_catalog import intersect_skill_tools

    full_provider = LocalToolProvider(workspace_root=tmp_path, allow_write=True)
    readonly_provider = LocalToolProvider(workspace_root=tmp_path, allow_write=False)
    registered_names = set(full_provider._specs)
    readonly_specs = readonly_provider._specs

    # Every backticked tool identifier in all 3 playbooks must be registered.
    for name in PLAYBOOK_SKILLS:
        text = (bs.builtin_skill_dir(name) / "SKILL.md").read_text(encoding="utf-8")
        referenced = sorted(set(BACKTICKED_TOOL_RE.findall(text)))
        assert referenced, f"{name} should reference at least one registered tool"
        unknown = sorted(set(referenced) - registered_names)
        assert not unknown, f"{name} references unregistered tools: {unknown}"

    # independent-diff-audit's allowed_tools must be strictly registered & read-only.
    audit_tools = _parsed_metadata("independent-diff-audit")["allowed_tools"]
    assert audit_tools
    for tool_name in audit_tools:
        assert tool_name in readonly_specs, f"{tool_name} is not a read-only local tool"
        spec = readonly_specs[tool_name]
        assert "mutates" not in spec.tags
        assert "process" not in spec.tags
        assert LocalApprovalEffect.MUTATES_LOCAL not in spec.approval_effects
        assert spec.worktree_effect in {"none", "read"}

    session_tools = ("fs_read", "fs_write", "fs_edit", "git_status", "git_diff")
    assert intersect_skill_tools(audit_tools, session_tools) == (
        "fs_read",
        "git_status",
        "git_diff",
    )
    assert intersect_skill_tools(audit_tools, ("git_diff",)) == ("git_diff",)
    assert intersect_skill_tools(audit_tools, ()) == ()

    # Other two playbooks request no extra authority (allowed_tools is None).
    for name in ("reproduce-first-bugfix", "verify-before-done"):
        assert intersect_skill_tools(
            _parsed_metadata(name)["allowed_tools"], ("fs_read",)
        ) == ("fs_read",)


@pytest.mark.parametrize(
    ("name", "sample_args"),
    [
        ("reproduce-first-bugfix", "pytest Tests/Skills/test_builtin_skills.py"),
        ("verify-before-done", "changed files under tldw_chatbook/assets/skills"),
        ("independent-diff-audit", "HEAD~1..HEAD"),
    ],
)
def test_fresh_profile_discover_list_read_execute_without_trust(
    tmp_path: Path, name: str, sample_args: str
):
    svc = _svc(tmp_path)

    ctx = asyncio.run(svc.get_context())
    by_name = {row["name"]: row for row in ctx["available_skills"]}
    assert name in by_name
    assert by_name[name]["source"] == "builtin"
    assert by_name[name]["trust_status"] == "builtin"
    assert by_name[name]["trust_blocked"] is False

    listing = asyncio.run(svc.list_skills())
    row = next(s for s in listing["skills"] if s["name"] == name)
    assert row["source"] == "builtin"

    skill_file = asyncio.run(svc.read_skill_file(name, "SKILL.md"))
    assert f"name: {name}" in skill_file["content"]

    execution = asyncio.run(svc.execute_skill(name, args=sample_args))
    assert execution["skill_name"] == name
    assert sample_args in execution["rendered_prompt"]
    assert "{{args}}" not in execution["rendered_prompt"]
    assert execution["allowed_tools"] == _parsed_metadata(name)["allowed_tools"]

    blank_execution = asyncio.run(svc.execute_skill(name, args=""))
    assert "{{args}}" not in blank_execution["rendered_prompt"]


def test_bridge_skill_runner_propagates_args_and_narrows_allowed_tools(
    tmp_path: Path,
):
    from tldw_chatbook.Agents.agent_models import ToolResult
    from tldw_chatbook.Chat.console_agent_bridge import _BridgeSkillRunner
    from tldw_chatbook.Skills_Interop.skills_scope_service import SkillsScopeService

    scope_svc = SkillsScopeService(local_service=_svc(tmp_path))
    parent_builtins = ("datetime",)
    parent_locals = ("fs_read", "fs_write", "fs_edit", "git_status", "git_diff")
    runner = _BridgeSkillRunner(
        skills_service=scope_svc,
        skill_names=frozenset(PLAYBOOK_SKILLS),
        builtin_names=parent_builtins,
        local_names=parent_locals,
    )

    spawned: list[tuple[str, tuple[str, ...] | None]] = []

    def _spawn(rendered: str, *, allowed_tools=None, **_kwargs) -> ToolResult:
        spawned.append((rendered, allowed_tools))
        return ToolResult(ok=True, content="ok")

    samples = {
        "reproduce-first-bugfix": "pytest Tests/Skills/test_builtin_skills.py",
        "verify-before-done": "changed files under tldw_chatbook/assets/skills",
        "independent-diff-audit": "HEAD~1..HEAD",
    }
    for name, sample_args in samples.items():
        spawned.clear()
        res = runner.run(name, sample_args, _spawn)
        assert res.ok is True
        assert len(spawned) == 1
        rendered, allowed_tools = spawned[0]
        assert sample_args in rendered
        assert "{{args}}" not in rendered
        if name == "independent-diff-audit":
            assert allowed_tools == ("fs_read", "git_status", "git_diff")
            assert MUTATING_TOOLS.isdisjoint(allowed_tools)
        else:
            assert allowed_tools == parent_builtins + parent_locals


@pytest.mark.parametrize("name", PLAYBOOK_SKILLS)
def test_customize_override_and_delete_restores_readonly_builtin(
    tmp_path: Path, name: str
):
    editable = LocalSkillsService(
        store_dir=tmp_path,
        builtin_disabled_loader=frozenset,
        allow_untrusted_without_trust_service=True,
    )
    pkg_file = bs.builtin_skill_dir(name) / "SKILL.md"
    pkg_before = pkg_file.read_bytes()

    seeded = asyncio.run(editable.seed_builtin_skills(names=[name]))
    assert seeded["seeded"] == [name]
    assert not seeded.get("blocked")

    records = editable._visible_records()
    assert records[name].get("overrides_builtin") is True
    assert records[name].get("source") != "builtin"

    user_skill = asyncio.run(editable.get_skill(name))
    assert user_skill.get("source") != "builtin"
    asyncio.run(
        editable.update_skill(name, content=user_skill["content"] + "\nLocal note.\n")
    )
    assert asyncio.run(editable.delete_skill(name)) is True

    # Deleting the user override restores the read-only built-in (no trust read).
    restored = asyncio.run(_svc(tmp_path).get_skill(name))
    assert restored["source"] == "builtin"
    assert pkg_file.read_bytes() == pkg_before
    assert bs.verify_builtin_skill(name) is None


def test_disabled_builtins_hides_selected_playbooks_only(tmp_path: Path):
    disabled = bs.disabled_builtins_from_config(
        {"skills": {"disabled_builtins": ["verify-before-done"]}}
    )
    svc = _svc(tmp_path, disabled=disabled)

    ctx = asyncio.run(svc.get_context())
    available = {row["name"] for row in ctx["available_skills"]}
    blocked = {row["name"] for row in ctx["blocked_skills"]}

    assert "verify-before-done" not in available
    assert "verify-before-done" not in blocked
    assert {"reproduce-first-bugfix", "independent-diff-audit"} <= available


def test_loading_and_executing_playbooks_leaves_workspace_and_permissions_untouched(
    tmp_path: Path,
):
    from tldw_chatbook.MCP.permission_store import MCPPermissionStore

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sentinel = workspace / "README.txt"
    sentinel.write_text("clean workspace\n", encoding="utf-8")

    perm_path = tmp_path / "permissions.json"
    perm_store = MCPPermissionStore(perm_path)
    before_perms = perm_store.load()

    svc = _svc(tmp_path / "skills_store")
    asyncio.run(svc.get_context())
    for name in PLAYBOOK_SKILLS:
        asyncio.run(svc.read_skill_file(name, "SKILL.md"))
        asyncio.run(svc.execute_skill(name, args="check workspace"))

    workspace_files = sorted(
        p.relative_to(workspace).as_posix() for p in workspace.rglob("*")
    )
    assert workspace_files == ["README.txt"]
    assert sentinel.read_text(encoding="utf-8") == "clean workspace\n"
    assert not perm_path.exists()
    assert perm_store.load() == before_perms


def test_console_skill_capture_includes_playbooks_with_compact_budget(tmp_path: Path):
    from tldw_chatbook.Chat.console_chat_controller import (
        capture_skill_context_maximum,
    )

    enabled_svc = _svc(tmp_path)
    captured = capture_skill_context_maximum(
        SimpleNamespace(local_skills_service=enabled_svc)
    )
    names = {item["name"] for item in captured["available_skills"]}
    for name in PLAYBOOK_SKILLS:
        assert name in names
        assert f"- {name}" in captured["context_text"]

    # Measure exact prompt-context delta added by the 3 playbook skills.
    baseline_svc = _svc(tmp_path, disabled=frozenset(PLAYBOOK_SKILLS))
    baseline = capture_skill_context_maximum(
        SimpleNamespace(local_skills_service=baseline_svc)
    )
    added_capture_chars = len(captured["context_text"]) - len(
        baseline["context_text"]
    )
    assert 0 < added_capture_chars < 120, (
        f"console capture added {added_capture_chars} chars (budget < 120)"
    )

    full_enabled = asyncio.run(enabled_svc.get_context())
    full_baseline = asyncio.run(baseline_svc.get_context())
    added_full_chars = len(full_enabled["context_text"]) - len(
        full_baseline["context_text"]
    )
    assert 0 < added_full_chars < 650, (
        f"full skill context added {added_full_chars} chars (budget < 650)"
    )
