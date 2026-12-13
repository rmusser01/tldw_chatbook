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


@pytest.mark.asyncio
async def test_prefix_collisions_directory_delete_refusal_and_atomic_file_dir_swap(
    tmp_path,
):
    # Schema-level prefix collision rejections
    with pytest.raises(ValueError, match="prefix collision"):
        SkillCreate(
            name="demo",
            content="---\nname: demo\ndescription: d\n---\nbody\n",
            supporting_files={"scripts": "a", "scripts/tool.py": "b"},
        )
    with pytest.raises(ValueError, match="prefix collision"):
        SkillCreate(
            name="demo",
            content="---\nname: demo\ndescription: d\n---\nbody\n",
            supporting_files={"Scripts": "a", "scripts/tool.py": "b"},
        )
    with pytest.raises(ValueError, match="prefix collision"):
        SkillUpdate(supporting_files={"a/b": "file", "a/b/c.txt": "nested"})
    # Non-colliding sibling prefix is permitted
    SkillCreate(
        name="demo",
        content="---\nname: demo\ndescription: d\n---\nbody\n",
        supporting_files={"scripts": "a", "scripts-extra/tool.py": "b"},
    )

    svc = LocalSkillsService(store_dir=tmp_path)
    await svc.create_skill(
        name="swap-skill",
        content="---\nname: swap-skill\ndescription: d\n---\nbody\n",
        supporting_files={"scripts/tool.py": "print(1)\n"},
    )
    skill_dir = svc._skill_dir("swap-skill")
    (skill_dir / "assets").mkdir(parents=True, exist_ok=True)
    (skill_dir / "assets" / "logo.png").write_bytes(b"\x89PNG\x00bin")

    # Prefix collision against existing text file (exact and case-folded)
    with pytest.raises(ValueError, match="prefix collision"):
        await svc.update_skill("swap-skill", supporting_files={"scripts": "file"})
    with pytest.raises(ValueError, match="prefix collision"):
        await svc.update_skill("swap-skill", supporting_files={"Scripts": "file"})
    with pytest.raises(ValueError, match="prefix collision"):
        await svc.update_skill(
            "swap-skill", supporting_files={"scripts/tool.py/sub.txt": "nested"}
        )

    # Prefix collision against existing binary file
    with pytest.raises(ValueError, match="prefix collision"):
        await svc.update_skill("swap-skill", supporting_files={"assets": "file"})
    with pytest.raises(ValueError, match="prefix collision"):
        await svc.update_skill("swap-skill", supporting_files={"ASSETS": "file"})

    # Refusing directory deletion via None
    with pytest.raises(ValueError, match="Cannot delete directory"):
        await svc.update_skill("swap-skill", supporting_files={"scripts": None})
    assert (skill_dir / "scripts" / "tool.py").is_file()

    # Replacing scripts/tool.py with a file named scripts in ONE update_skill call
    # works even when the write key precedes the delete key in dict iteration order.
    swapped = await svc.update_skill(
        "swap-skill",
        supporting_files={"scripts": "now-a-file\n", "scripts/tool.py": None},
    )
    assert swapped["supporting_files"] == {"scripts": "now-a-file\n"}
    assert (skill_dir / "scripts").is_file()

    # And replacing the file back with a nested path in ONE update_skill call works too.
    swapped_back = await svc.update_skill(
        "swap-skill",
        supporting_files={"scripts/tool.py": "print(2)\n", "scripts": None},
    )
    assert swapped_back["supporting_files"] == {"scripts/tool.py": "print(2)\n"}
    assert (skill_dir / "scripts" / "tool.py").is_file()


@pytest.mark.asyncio
async def test_update_skill_rolls_back_on_midway_supporting_file_write_failure(
    tmp_path, monkeypatch
):
    svc = LocalSkillsService(store_dir=tmp_path)
    original_content = "---\nname: rollback-demo\ndescription: v1\n---\nOriginal.\n"
    created = await svc.create_skill(
        name="rollback-demo",
        content=original_content,
        supporting_files={
            "references/keep.md": "keep-v1\n",
            "scripts/drop.py": "drop-v1\n",
        },
    )
    skill_dir = svc._skill_dir("rollback-demo")
    original_skill_md = (skill_dir / "SKILL.md").read_bytes()

    real_write_text = LocalSkillsService._write_text_atomic

    def flaky_write(path, text):
        if path.name == "fail.md":
            raise OSError("simulated disk error")
        return real_write_text(path, text)

    monkeypatch.setattr(LocalSkillsService, "_write_text_atomic", staticmethod(flaky_write))

    with pytest.raises(OSError, match="simulated disk error"):
        await svc.update_skill(
            "rollback-demo",
            content="---\nname: rollback-demo\ndescription: v2\n---\nUpdated.\n",
            supporting_files={
                "scripts/drop.py": None,
                "references/keep.md": "keep-v2\n",
                "added/first.md": "should-be-removed\n",
                "added/fail.md": "boom\n",
            },
        )

    assert (skill_dir / "SKILL.md").read_bytes() == original_skill_md
    assert (skill_dir / "references" / "keep.md").read_text(encoding="utf-8") == "keep-v1\n"
    assert (skill_dir / "scripts" / "drop.py").read_text(encoding="utf-8") == "drop-v1\n"
    assert not (skill_dir / "added").exists()
    after = await svc.get_skill("rollback-demo")
    assert after["version"] == created["version"]
    assert after["content"] == original_content
    assert after["supporting_files"] == {
        "references/keep.md": "keep-v1\n",
        "scripts/drop.py": "drop-v1\n",
    }


@pytest.mark.asyncio
async def test_update_skill_enforces_cumulative_count_and_total_bytes_with_untouched_files(
    tmp_path, monkeypatch
):
    import tldw_chatbook.tldw_api.skills_schemas as skills_schemas

    svc = LocalSkillsService(store_dir=tmp_path)
    await svc.create_skill(
        name="quota-skill",
        content="---\nname: quota-skill\ndescription: q\n---\nbody\n",
        supporting_files={"references/a.md": "12345"},
    )
    skill_dir = svc._skill_dir("quota-skill")
    (skill_dir / "assets").mkdir(parents=True, exist_ok=True)
    (skill_dir / "assets" / "blob.bin").write_bytes(b"\x00" * 20)

    # Currently 2 files on disk (1 text + 1 binary). Cap count at 3.
    monkeypatch.setattr(skills_schemas, "MAX_SUPPORTING_FILES_COUNT", 3)
    with pytest.raises(ValueError, match="Too many supporting files"):
        await svc.update_skill(
            "quota-skill",
            supporting_files={"references/b.md": "x", "references/c.md": "y"},
        )
    # Adding 1 file reaches exactly 3 and succeeds.
    await svc.update_skill("quota-skill", supporting_files={"references/b.md": "x"})

    # Currently 26 bytes on disk (5 + 20 + 1). Cap total bytes at 30.
    monkeypatch.setattr(skills_schemas, "MAX_SUPPORTING_FILES_COUNT", 10)
    monkeypatch.setattr(skills_schemas, "MAX_SUPPORTING_FILES_TOTAL_BYTES", 30)
    with pytest.raises(ValueError, match="Total supporting files size exceeds bundle limit"):
        await svc.update_skill(
            "quota-skill", supporting_files={"references/c.md": "12345"}
        )
    # Deleting references/a.md (5 bytes) frees room for 9 bytes (20 + 1 + 9 == 30).
    updated = await svc.update_skill(
        "quota-skill",
        supporting_files={"references/a.md": None, "references/c.md": "123456789"},
    )
    assert "references/a.md" not in updated["supporting_files"]
    assert updated["supporting_files"]["references/c.md"] == "123456789"


def test_local_skills_service_concurrent_multi_loop_threads_do_not_deadlock(tmp_path):
    import asyncio
    import concurrent.futures
    import threading

    svc = LocalSkillsService(store_dir=tmp_path)
    barrier = threading.Barrier(2)

    def worker(idx: int) -> dict:
        async def _run():
            barrier.wait(timeout=5)
            created = await svc.create_skill(
                name=f"threaded-skill-{idx}",
                content=f"---\nname: threaded-skill-{idx}\ndescription: t{idx}\n---\nbody {idx}\n",
                supporting_files={f"references/f{idx}.md": f"v1-{idx}\n"},
            )
            return await svc.update_skill(
                f"threaded-skill-{idx}",
                supporting_files={f"references/f{idx}.md": f"v2-{idx}\n"},
                expected_version=created["version"],
            )

        return asyncio.run(_run())

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(worker, 0)
        f1 = pool.submit(worker, 1)
        r0 = f0.result(timeout=15)
        r1 = f1.result(timeout=15)

    assert r0["version"] == 2
    assert r1["version"] == 2
    assert r0["supporting_files"] == {"references/f0.md": "v2-0\n"}
    assert r1["supporting_files"] == {"references/f1.md": "v2-1\n"}
