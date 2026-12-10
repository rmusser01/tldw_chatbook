import os

import pytest
import yaml

import tldw_chatbook.Skills_Interop.skill_script_runner as skill_script_runner
from tldw_chatbook.Skills_Interop.local_skills_service import (
    LocalSkillsService,
    describe_supporting_file_runnability,
)
from tldw_chatbook.tldw_api.skills_schemas import (
    SkillCreate,
    SkillUpdate,
    render_skill_markdown,
)


@pytest.mark.asyncio
async def test_get_skill_with_nested_and_binary_never_raises(tmp_path):
    svc = LocalSkillsService(store_dir=tmp_path)
    await svc.create_skill(name="demo", content="---\nname: demo\n---\nbody\n")
    d = svc._skill_dir("demo")
    (d / "references").mkdir(parents=True, exist_ok=True)
    (d / "references" / "api.md").write_text("# api\n", encoding="utf-8")
    (d / "assets").mkdir(parents=True, exist_ok=True)
    (d / "assets" / "logo.png").write_bytes(b"\x89PNG\x00binary")
    skill = await svc.get_skill("demo")  # must NOT raise
    assert skill["supporting_files"]["references/api.md"] == "# api\n"
    assert (
        "assets/logo.png" not in skill["supporting_files"]
    )  # binary excluded from text view
    paths = {b["path"]: b for b in skill["bundle_files"]}
    assert paths["assets/logo.png"]["is_text"] is False
    assert paths["references/api.md"]["is_text"] is True


@pytest.mark.asyncio
async def test_get_skill_with_toplevel_binary_never_raises(tmp_path):
    # Pin the literal bug this task fixes: a TOP-LEVEL binary sibling of
    # SKILL.md must not crash get_skill (previously raised UnicodeDecodeError).
    svc = LocalSkillsService(store_dir=tmp_path)
    await svc.create_skill(name="demo", content="---\nname: demo\n---\nbody\n")
    d = svc._skill_dir("demo")
    (d / "logo.png").write_bytes(b"\x89PNG\x00bin")
    skill = await svc.get_skill("demo")  # must NOT raise
    assert "logo.png" not in (skill["supporting_files"] or {})
    paths = {b["path"]: b for b in skill["bundle_files"]}
    assert paths["logo.png"]["is_text"] is False


def test_apply_supporting_files_rejects_traversal(tmp_path):
    svc = LocalSkillsService(store_dir=tmp_path)
    d = svc._skill_dir("demo")
    d.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError):
        svc._apply_supporting_files(d, {"../escape.md": "x"})


def test_apply_supporting_files_rejects_symlink_escape(tmp_path):
    # Exercise ONLY the containment guard: every path segment ("link",
    # "evil.md") is individually valid, so validate_supporting_file_path does
    # NOT reject the key. The write still escapes skill_dir because "link" is a
    # symlink to a directory outside it. This must be caught by the resolve()
    # within-skill_dir containment block, not by segment validation.
    svc = LocalSkillsService(store_dir=tmp_path)
    skill_dir = svc._skill_dir("demo")
    skill_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(outside_dir, skill_dir / "link")
    with pytest.raises(ValueError):
        svc._apply_supporting_files(skill_dir, {"link/evil.md": "x"})


def test_skill_schemas_reject_nul_bytes_in_supporting_files():
    with pytest.raises(
        ValueError, match="Supporting file refs/bad.md cannot contain NUL bytes"
    ):
        SkillCreate(
            name="demo",
            content="---\nname: demo\ndescription: d\n---\nbody\n",
            supporting_files={"refs/bad.md": "hello\x00world"},
        )

    with pytest.raises(
        ValueError, match="Supporting file refs/bad.md cannot contain NUL bytes"
    ):
        SkillUpdate(supporting_files={"refs/bad.md": "hello\x00world"})


def test_skill_schemas_reject_case_insensitive_collisions():
    with pytest.raises(
        ValueError,
        match=r"Supporting file paths collide case-insensitively: 'Refs/Guide\.md' vs 'refs/guide\.md'",
    ):
        SkillCreate(
            name="demo",
            content="---\nname: demo\ndescription: d\n---\nbody\n",
            supporting_files={"Refs/Guide.md": "a", "refs/guide.md": "b"},
        )

    with pytest.raises(
        ValueError,
        match=r"Supporting file paths collide case-insensitively: 'Refs/Guide\.md' vs 'refs/guide\.md'",
    ):
        SkillUpdate(supporting_files={"Refs/Guide.md": "a", "refs/guide.md": None})


def test_render_skill_markdown_emits_expected_frontmatter_and_roundtrips():
    rendered = render_skill_markdown(
        name="demo-skill",
        description="Helpful summary",
        body="Do the thing.\n",
        argument_hint="<query>",
        allowed_tools=("fs_read", "fs_grep"),
        user_invocable=True,
        disable_model_invocation=False,
        context="fork",
        model="gpt-4o",
    )
    assert rendered.startswith("---\n")
    assert rendered.endswith("---\nDo the thing.\n")
    fm, body = LocalSkillsService._parse_front_matter(rendered)
    assert body == "Do the thing.\n"
    assert list(fm.keys()) == [
        "name",
        "description",
        "argument_hint",
        "allowed_tools",
        "user_invocable",
        "disable_model_invocation",
        "context",
        "model",
    ]
    assert fm["allowed_tools"] == ["fs_read", "fs_grep"]
    assert fm["model"] == "gpt-4o"

    rendered_no_model = render_skill_markdown(
        name="demo-skill",
        description="Helpful summary",
        body="Body only",
        allowed_tools=[],
    )
    fm2, body2 = LocalSkillsService._parse_front_matter(rendered_no_model)
    assert body2 == "Body only"
    assert "model" not in fm2
    assert fm2["allowed_tools"] is None
    assert yaml.safe_load(rendered_no_model.split("---\n")[1])["context"] == "inline"


@pytest.mark.asyncio
async def test_create_skill_refuses_orphan_directory_and_cleans_up_on_failure(
    tmp_path, monkeypatch
):
    svc = LocalSkillsService(store_dir=tmp_path)
    orphan_dir = svc._skill_dir("orphan-skill")
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "SKILL.md").write_text("stale", encoding="utf-8")

    with pytest.raises(ValueError, match="local_skill_exists:orphan-skill"):
        await svc.create_skill(
            name="orphan-skill",
            content="---\nname: orphan-skill\ndescription: d\n---\nbody\n",
        )
    assert (orphan_dir / "SKILL.md").read_text(encoding="utf-8") == "stale"

    failing_dir = svc._skill_dir("atomic-fail")

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(svc, "_save_index", boom)
    with pytest.raises(OSError, match="disk full"):
        await svc.create_skill(
            name="atomic-fail",
            content="---\nname: atomic-fail\ndescription: d\n---\nbody\n",
            supporting_files={"references/a.md": "hello"},
        )
    assert not failing_dir.exists()


def test_apply_supporting_files_prevalidates_before_mutating_and_checks_disk_case_collisions(
    tmp_path,
):
    svc = LocalSkillsService(store_dir=tmp_path)
    skill_dir = svc._skill_dir("demo")
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo\n---\nbody\n", encoding="utf-8")
    (skill_dir / "Refs").mkdir(parents=True, exist_ok=True)
    (skill_dir / "Refs" / "Existing.md").write_text("orig", encoding="utf-8")

    # Failure on later entry (traversal) must not write entry #1 or unlink existing
    with pytest.raises(ValueError):
        svc._apply_supporting_files(
            skill_dir,
            {
                "new/first.md": "should not be written",
                "Refs/Existing.md": None,
                "../escape.md": "boom",
            },
        )
    assert not (skill_dir / "new" / "first.md").exists()
    assert (skill_dir / "Refs" / "Existing.md").read_text(encoding="utf-8") == "orig"

    # Case-insensitive collision against existing file on disk must fail before mutating entry #1
    with pytest.raises(ValueError, match="collide case-insensitively"):
        svc._apply_supporting_files(
            skill_dir,
            {
                "new/first.md": "should not be written",
                "refs/existing.md": "case collision",
            },
        )
    assert not (skill_dir / "new" / "first.md").exists()
    assert (skill_dir / "Refs" / "Existing.md").read_text(encoding="utf-8") == "orig"


def test_apply_supporting_files_prunes_empty_ancestor_dirs_on_delete(tmp_path):
    svc = LocalSkillsService(store_dir=tmp_path)
    skill_dir = svc._skill_dir("demo")
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text("---\nname: demo\n---\nbody\n", encoding="utf-8")
    svc._apply_supporting_files(
        skill_dir,
        {
            "a/b/c/only.md": "one",
            "a/keep.md": "stay",
            "x/y/solo.md": "two",
        },
    )

    svc._apply_supporting_files(
        skill_dir,
        {
            "a/b/c/only.md": None,
            "x/y/solo.md": None,
        },
    )

    assert not (skill_dir / "a" / "b" / "c").exists()
    assert not (skill_dir / "a" / "b").exists()
    assert (skill_dir / "a" / "keep.md").exists()
    assert not (skill_dir / "x" / "y").exists()
    assert not (skill_dir / "x").exists()
    assert skill_dir.exists()


def test_describe_supporting_file_runnability(monkeypatch):
    # Reference / non-script suffix
    assert describe_supporting_file_runnability("references/guide.md") == (
        False,
        "Reference / supporting file",
    )

    # Windows / sandbox unsupported
    monkeypatch.setattr(skill_script_runner, "sandbox_supported", lambda: False)
    assert describe_supporting_file_runnability("scripts/run.py") == (
        False,
        "Reference file (script execution is POSIX-only)",
    )
    assert describe_supporting_file_runnability("references/guide.md") == (
        False,
        "Reference / supporting file",
    )

    # POSIX with resolved interpreter
    monkeypatch.setattr(skill_script_runner, "sandbox_supported", lambda: True)
    monkeypatch.setattr(
        skill_script_runner,
        "resolve_interpreter",
        lambda name: f"/usr/bin/{name}" if name == "python3" else None,
    )
    assert describe_supporting_file_runnability("scripts/run.py") == (
        True,
        "Runnable via /usr/bin/python3 (stdlib, POSIX sandbox)",
    )

    # POSIX with missing interpreter on /usr/bin:/bin
    assert describe_supporting_file_runnability("scripts/run.js") == (
        False,
        "Not runnable here (node not found on /usr/bin:/bin)",
    )


@pytest.mark.asyncio
async def test_update_skill_prevalidates_supporting_files_before_mutating_skill_md(
    tmp_path,
):
    svc = LocalSkillsService(store_dir=tmp_path)
    original_content = "---\nname: atomic-update\ndescription: Original\n---\nOriginal body.\n"
    created = await svc.create_skill(
        name="atomic-update",
        content=original_content,
        supporting_files={"Refs/Guide.md": "original guide\n"},
    )
    skill_md_path = svc._skill_dir("atomic-update") / "SKILL.md"
    before_bytes = skill_md_path.read_bytes()

    mutated_content = "---\nname: atomic-update\ndescription: Mutated\n---\nShould not land.\n"
    with pytest.raises(ValueError, match="collide case-insensitively"):
        await svc.update_skill(
            "atomic-update",
            content=mutated_content,
            supporting_files={"refs/guide.md": "colliding guide\n"},
        )

    assert skill_md_path.read_bytes() == before_bytes
    after = await svc.get_skill("atomic-update")
    assert after["version"] == created["version"]
    assert after["content"] == original_content
    assert after["supporting_files"] == {"Refs/Guide.md": "original guide\n"}
