"""Tests for TASK-48314: zero-Textual --version, opt-in managed update checks, and fleet manifest rendering."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

from Packaging.fleet.render_fleet_manifests import render_fleet_manifests
from tldw_chatbook.Utils import fleet_version_and_updates as fvu


def test_cli_version_flag_runs_without_importing_textual_or_config():
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root
    env["TLDW_BUILD_COMMIT"] = "abcdef1234567890"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "sys.argv = ['tldw-cli', '--version']\n"
                "from tldw_chatbook.cli import main_cli_runner\n"
                "try:\n"
                "    main_cli_runner()\n"
                "except SystemExit as e:\n"
                "    assert e.code == 0\n"
                "assert not any(m == 'textual' or m.startswith('textual.') for m in sys.modules)\n"
                "assert 'tldw_chatbook.config' not in sys.modules\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "tldw-cli " in proc.stdout
    assert "(abcdef123456)" in proc.stdout


def test_managed_update_check_is_opt_in_and_non_blocking():
    called = False

    def should_not_call(_url, _timeout):
        nonlocal called
        called = True
        return {}

    # Disabled by default -> zero network calls:
    res_off = fvu.check_managed_update(
        fvu.UpdateChannelConfig(enabled=False, feed_url="https://releases.corp.internal/feed.json"),
        current_version="0.2.3",
        http_get=should_not_call,
    )
    assert called is False
    assert res_off.checked is False
    assert res_off.update_available is False

    # Enabled with newer approved version -> emits clean non-blocking notice:
    res_new = fvu.check_managed_update(
        fvu.UpdateChannelConfig(
            enabled=True,
            feed_url="https://releases.corp.internal/feed.json",
            channel="stable",
        ),
        current_version="0.2.3",
        http_get=lambda _u, _t: {
            "channels": {
                "stable": {
                    "version": "0.3.0",
                    "release_notes_url": "https://releases.corp.internal/0.3.0",
                }
            }
        },
    )
    assert res_new.checked is True
    assert res_new.update_available is True
    assert res_new.latest_version == "0.3.0"
    assert res_new.notice is not None and "0.3.0" in res_new.notice

    # Network failure degrades gracefully without raising:
    def boom(_u, _t):
        raise TimeoutError("offline")

    res_err = fvu.check_managed_update(
        fvu.UpdateChannelConfig(enabled=True, feed_url="https://releases.corp.internal/feed.json"),
        current_version="0.2.3",
        http_get=boom,
    )
    assert res_err.checked is False
    assert res_err.update_available is False
    assert "TimeoutError" in (res_err.error or "")


def test_render_fleet_manifests_generates_homebrew_winget_and_uv_scripts(tmp_path: Path):
    out = render_fleet_manifests(
        output_dir=tmp_path / "dist-fleet",
        version="0.2.3",
        source_url="https://releases.corp.internal/tldw_chatbook-0.2.3.tar.gz",
        source_sha256="a" * 64,
        windows_installer_url="https://releases.corp.internal/tldw-cli-0.2.3-setup.exe",
        windows_sha256="b" * 64,
    )
    assert 'sha256 "' + ("a" * 64) + '"' in out["homebrew"].read_text(encoding="utf-8")
    assert "PackageVersion: 0.2.3" in out["winget"].read_text(encoding="utf-8")
    assert "BBBB" in out["winget"].read_text(encoding="utf-8")
    assert "tldw_chatbook==0.2.3" in out["uv"].read_text(encoding="utf-8")


def test_semver_prerelease_ordering_and_fleet_manifest_input_validation(tmp_path: Path):
    import pytest

    assert fvu.parse_semver("0.3.0-rc.1") < fvu.parse_semver("0.3.0")
    assert fvu.parse_semver("0.3.0rc1") < fvu.parse_semver("0.3.0")

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "render_fleet_manifests_check",
        Path(__file__).resolve().parents[2] / "Packaging" / "fleet" / "render_fleet_manifests.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with pytest.raises(ValueError, match="Invalid release version"):
        mod.render_fleet_manifests(
            output_dir=tmp_path,
            version="0.3.0; rm -rf /",
            source_url="https://example.com/a.tar.gz",
            source_sha256="a" * 64,
            windows_installer_url="https://example.com/a.exe",
            windows_sha256="b" * 64,
        )
    with pytest.raises(ValueError, match="Invalid HTTPS URL"):
        mod.render_fleet_manifests(
            output_dir=tmp_path,
            version="0.3.0",
            source_url="http://insecure.example.com/a.tar.gz",
            source_sha256="a" * 64,
            windows_installer_url="https://example.com/a.exe",
            windows_sha256="b" * 64,
        )
    out = mod.render_fleet_manifests(
        output_dir=tmp_path / "ok",
        version="0.3.0",
        source_url="https://example.com/a.tar.gz",
        source_sha256="a" * 64,
        windows_installer_url="https://example.com/a.exe",
        windows_sha256="b" * 64,
        uv_index_url="https://pypi.acme.internal/simple",
    )
    assert "linux_tarball" in out and out["linux_tarball"].is_file()
    assert "--index-url 'https://pypi.acme.internal/simple'" in out["uv"].read_text(encoding="utf-8")

    # Block YAML/Ruby/shell metacharacters in URLs:
    for bad_url in (
        "https://example.com/a#comment",
        "https://example.com/a;rm",
        "https://example.com/{inject}",
        "https://example.com/a\\b",
    ):
        with pytest.raises(ValueError, match="Invalid HTTPS URL"):
            mod.render_fleet_manifests(
                output_dir=tmp_path / "bad",
                version="0.3.0",
                source_url=bad_url,
                source_sha256="a" * 64,
                windows_installer_url="https://example.com/a.exe",
                windows_sha256="b" * 64,
            )


def test_parse_semver_orders_large_prerelease_numbers_below_next_stage():
    from tldw_chatbook.Utils.fleet_version_and_updates import parse_semver

    assert parse_semver("1.0.0-alpha.99999") < parse_semver("1.0.0-beta.0")
    assert parse_semver("1.0.0-rc.99999") < parse_semver("1.0.0")
