"""Packaging, dependency, native builder, and documentation contract tests."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from Packaging import check_manifest
from Packaging.macos import build_app
from Packaging.windows import build_exe, build_windows

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _parse_requirements_txt() -> list[Requirement]:
    reqs: list[Requirement] = []
    for raw_line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        candidate = raw_line.split("#", 1)[0].strip()
        if candidate:
            reqs.append(Requirement(candidate))
    return reqs


def _serve_referenced_static_assets() -> set[str]:
    """Extract every static asset filename declared by Web_Server/serve.py."""
    source = (REPO_ROOT / "tldw_chatbook" / "Web_Server" / "serve.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    assets: set[str] = {"static/served_shell.html"}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id == "_SERVED_SHELL_ASSETS" and isinstance(node.value, ast.Dict):
            for val in node.value.values:
                assert isinstance(val, ast.Tuple)
                filename = ast.literal_eval(val.elts[1])
                assets.add(f"static/{filename}")
        elif target.id == "_MOBILE_STATIC_ASSETS" and isinstance(node.value, ast.Dict):
            for val in node.value.values:
                assert isinstance(val, ast.Tuple)
                filename = ast.literal_eval(val.elts[1])
                assets.add(f"static/mobile/{filename}")
    return assets


# --- P0-4: Web_Server static asset packaging contract ---


def test_web_server_static_assets_declared_in_pyproject_and_manifest_checker() -> None:
    """Every static asset referenced by serve.py must be in package-data and check_manifest."""
    expected_relative = _serve_referenced_static_assets()
    assert len(expected_relative) >= 13

    for rel in expected_relative:
        assert (REPO_ROOT / "tldw_chatbook" / "Web_Server" / rel).is_file(), rel

    pyproject = _load_pyproject()
    declared_pkg_data = set(
        pyproject["tool"]["setuptools"]["package-data"]["tldw_chatbook.Web_Server"]
    )
    assert expected_relative <= declared_pkg_data, (
        f"Missing from pyproject.toml package-data: {sorted(expected_relative - declared_pkg_data)}"
    )

    expected_archive_paths = {f"tldw_chatbook/Web_Server/{rel}" for rel in expected_relative}
    assert expected_archive_paths <= check_manifest.REQUIRED_WHEEL_PATHS, (
        f"Missing from check_manifest.REQUIRED_WHEEL_PATHS: "
        f"{sorted(expected_archive_paths - check_manifest.REQUIRED_WHEEL_PATHS)}"
    )
    assert expected_archive_paths <= check_manifest.REQUIRED_SDIST_PATHS


# --- P1-16a: requirements.txt & [project.optional-dependencies].all-tools parity ---


def test_requirements_txt_matches_pyproject_core_dependencies() -> None:
    """requirements.txt base deps must stay in lockstep with pyproject.toml [project].dependencies."""
    pyproject = _load_pyproject()
    pyproject_deps = {
        canonicalize_name(req.name): req
        for req in (Requirement(entry) for entry in pyproject["project"]["dependencies"])
    }
    req_txt_deps = {canonicalize_name(req.name): req for req in _parse_requirements_txt()}

    missing = sorted(set(pyproject_deps) - set(req_txt_deps))
    extra = sorted(set(req_txt_deps) - set(pyproject_deps))
    assert not missing, f"Missing from requirements.txt: {missing}"
    assert not extra, f"Optional/non-core deps leaked into requirements.txt: {extra}"

    mismatches = []
    for name in sorted(pyproject_deps):
        p_req = pyproject_deps[name]
        r_req = req_txt_deps[name]
        if str(p_req.specifier) != str(r_req.specifier) or str(p_req.marker) != str(
            r_req.marker
        ):
            mismatches.append((name, str(p_req), str(r_req)))
    assert not mismatches, f"Specifier/marker drift: {mismatches}"


def test_all_tools_extra_excludes_dropped_includes_active_and_marks_platforms() -> None:
    """all-tools must drop retired packages, cover active optional deps, and gate OS-only engines."""
    pyproject = _load_pyproject()
    base_names = {
        canonicalize_name(Requirement(entry).name)
        for entry in pyproject["project"]["dependencies"]
    }
    optional = pyproject["project"]["optional-dependencies"]
    all_tools_reqs = {
        canonicalize_name(req.name): req
        for req in (Requirement(entry) for entry in optional["all-tools"])
    }

    for dropped in ("markdown", "schedule", "feedparser"):
        assert dropped not in all_tools_reqs, f"Dropped package still in all-tools: {dropped}"

    active_optional_names: set[str] = set()
    for group, entries in optional.items():
        if group in {"all-tools", "dev"}:
            continue
        for entry in entries:
            name = canonicalize_name(Requirement(entry).name)
            if name not in base_names:
                active_optional_names.add(name)

    missing_from_all_tools = sorted(active_optional_names - set(all_tools_reqs))
    assert not missing_from_all_tools, (
        f"Active optional packages missing from all-tools: {missing_from_all_tools}"
    )

    assert all_tools_reqs["mlx-lm"].marker is not None
    assert "darwin" in str(all_tools_reqs["mlx-lm"].marker)
    assert all_tools_reqs["vllm"].marker is not None
    assert "linux" in str(all_tools_reqs["vllm"].marker)


# --- P1-16b: Native builders, clean.sh, and package_dmg.sh ---


def test_windows_build_exe_includes_profile_core_runtime_dirs_and_drops_pkg_resources() -> None:
    builder = build_exe.NuitkaBuilder(build_mode="standard")
    args = builder.get_nuitka_args(builder.project_root / "tldw_chatbook" / "app.py")

    assert "--enable-plugin=pkg-resources" not in args
    assert "--include-package=tldw_profile_core" in args

    joined = "\n".join(args)
    for target in (
        "tldw_chatbook/css",
        "tldw_chatbook/Config_Files",
        "tldw_chatbook/DB/migrations",
        "tldw_chatbook/Canvas/static",
        "tldw_chatbook/Web_Server/static",
        "tldw_chatbook/assets/tiktoken_cache",
        "tldw_profile_core/schemas",
        "tldw_profile_core/fixtures/v1",
    ):
        assert f"={target}" in joined, f"Missing data dir mapping for {target}"


def test_macos_build_app_nuitka_includes_profile_core_and_runtime_dirs(monkeypatch) -> None:
    builder = build_app.MacOSBuilder(build_mode="standard", use_nuitka=True)
    captured: dict[str, list[str]] = {}
    monkeypatch.setattr(builder, "create_app_icon", lambda: None)

    def fake_run(args, *, cwd):
        captured["args"] = args
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build_app.subprocess, "run", fake_run)
    assert builder.build_with_nuitka() is True

    args = captured["args"]
    assert "--include-package=tldw_profile_core" in args
    joined = "\n".join(args)
    for target in (
        "tldw_chatbook/css",
        "tldw_chatbook/Config_Files",
        "tldw_chatbook/DB/migrations",
        "tldw_chatbook/Canvas/static",
        "tldw_chatbook/Web_Server/static",
        "tldw_chatbook/assets/tiktoken_cache",
        "tldw_profile_core/schemas",
        "tldw_profile_core/fixtures/v1",
    ):
        assert f"={target}" in joined, f"Missing data dir mapping for {target}"


def test_windows_build_continues_with_warning_when_icon_missing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(build_windows, "check_requirements", lambda: True)
    monkeypatch.setattr(build_windows, "create_icon", lambda: False)
    monkeypatch.setattr(build_windows, "create_license", lambda: None)
    monkeypatch.setattr(build_windows, "build_executables", lambda mode: True)
    archive = Mock(return_value=True)
    monkeypatch.setattr(build_windows, "create_portable_zip", archive)
    monkeypatch.setattr(sys, "argv", ["build_windows.py", "--portable"])

    build_windows.main()

    archive.assert_called_once_with("standard")
    out = capsys.readouterr().out
    assert "warning" in out.lower()


@pytest.mark.skipif(os.name == "nt", reason="Bash shell script check")
def test_clean_sh_uses_strict_mode_and_removes_capitalized_tests_snapshots(
    tmp_path: Path,
) -> None:
    script_text = (REPO_ROOT / "Packaging" / "clean.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in script_text
    assert 'cd "$(dirname "$0")/.." || exit 1' in script_text
    assert "Tests/__snapshots__/" in script_text
    assert "tests/__snapshots__/" not in script_text

    packaging_dir = tmp_path / "Packaging"
    packaging_dir.mkdir()
    cleaner = packaging_dir / "clean.sh"
    shutil.copyfile(REPO_ROOT / "Packaging" / "clean.sh", cleaner)
    snapshots = tmp_path / "Tests" / "__snapshots__"
    snapshots.mkdir(parents=True)
    (snapshots / "sample.svg").write_text("<svg/>", encoding="utf-8")

    subprocess.run(["bash", str(cleaner)], cwd=tmp_path, check=True, capture_output=True)
    assert not snapshots.exists()


def test_package_dmg_sh_enables_pipefail_and_handles_security_check_safely() -> None:
    script = (REPO_ROOT / "Packaging" / "macos" / "scripts" / "package_dmg.sh").read_text(
        encoding="utf-8"
    )
    assert re.search(r"(?m)^set -[a-z]*o pipefail\b", script)
    assert "security find-identity -p basic -v |" not in script


# --- P1-16d + Doc P2s: AGENTS.md, README.md, Docs/Architecture, root config.toml ---


def test_readme_optional_capabilities_table_covers_all_pyproject_extras() -> None:
    pyproject = _load_pyproject()
    extras = set(pyproject["project"]["optional-dependencies"].keys())
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Optional capabilities", 1)[1].split(
        "### Speech and transcription choices", 1
    )[0]
    documented = set(re.findall(r"^\|\s*`([^`]+)`\s*\|", section, re.MULTILINE))
    assert documented == extras


def test_agents_md_reflects_live_architecture_facts() -> None:
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "AES-256-GCM with scrypt" in agents
    assert "AES-256 with PBKDF2" not in agents
    assert "get_name()" not in agents
    assert "async def execute" in agents
    assert "AUTO_REFRESH_PROVIDER_LIST_KEYS" in agents
    assert "textual==8.2.8" in agents
    assert "comfyui_video_adapter.py" in agents
    assert "minimax_video_adapter.py" in agents
    assert "video backends land in task-3401.3/.6/.7" not in agents
    assert "Helper_Scripts/fixed_auto_review.py" in agents
    assert "tldw_chatbook/DB/sql_validation.py" in agents
    assert "tldw_chatbook/model_capabilities.py" in agents
    assert "ADR-163" in agents


def test_architecture_docs_match_live_code_counts_and_versions() -> None:
    arch_dir = REPO_ROOT / "Docs" / "Architecture"
    subsystem_docs = [p.name for p in arch_dir.glob("*.md") if p.name != "README.md"]
    arch_readme = (arch_dir / "README.md").read_text(encoding="utf-8")
    assert f"({len(subsystem_docs)} subsystem docs plus this README)" in arch_readme

    llm_doc = (arch_dir / "llm-providers.md").read_text(encoding="utf-8")
    assert "58 records" in llm_doc
    assert "56 records" not in llm_doc
    assert "30" in llm_doc and "AUTO_REFRESH_PROVIDER_LIST_KEYS" in llm_doc

    db_doc = (arch_dir / "database-layer.md").read_text(encoding="utf-8")
    assert "Schema v10" in db_doc
    assert "Schema v9" not in db_doc
    assert "(schema v33)" in db_doc


def test_repo_root_config_toml_has_no_dead_or_contradictory_keys() -> None:
    raw = (REPO_ROOT / "config.toml").read_text(encoding="utf-8")
    assert "tldw_chatbook/Config_Files/default_config.toml" in raw

    parsed = tomllib.loads(raw)
    assert parsed["web_server"]["font_size"] == 16

    for dead_db_key in ("prompts_db", "rag_qa_db", "character_chat_db"):
        assert dead_db_key not in parsed.get("database", {})

    for dead_log_key in (
        "log_file",
        "console_log_level",
        "log_rotation",
        "log_retention",
        "log_compression",
    ):
        assert dead_log_key not in parsed.get("logging", {})

    for dead_note_key in ("auto_save_interval", "sync_with_filesystem"):
        assert dead_note_key not in parsed.get("notes", {})

    for dead_tts_key in (
        "ALLTALK_TTS_URL_DEFAULT",
        "KOKORO_TTS_MODEL_DEFAULT",
        "ELEVENLABS_DEFAULT_VOICE",
        "CHATTERBOX_DEVICE",
        "HIGGS_MODEL_PATH",
    ):
        assert dead_tts_key not in parsed.get("TTSSettings", {})
