"""Tests for TASK-48306: Docker/Podman, Seatbelt, bwrap, Win32 sandbox tiers, fail-closed preflight, and review boundary."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

from tldw_chatbook.Tools import sandbox_executor as sb


def test_docker_and_podman_argv_enforces_hardening_mounts_exclusions_and_network_none(
    tmp_path: Path,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "secrets").mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    policy = sb.SandboxPolicy(
        backend="docker",
        image="python:3.12-slim",
        mounts=(
            sb.WorkspaceMountSpec(
                host_path=repo,
                container_path="/workspace",
                read_only=False,
                excluded_relpaths=(".env", "secrets"),
            ),
        ),
        scratch_dir=scratch,
        network_mode="none",
        cpu_limit=2.0,
        memory_limit="2g",
        pids_limit=128,
    )
    argv = sb.build_container_run_argv(policy, ["pytest", "-q"], executable="/usr/bin/docker")
    assert argv[0:3] == ("/usr/bin/docker", "run", "--rm")
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--network=none" in argv
    assert "--pids-limit=128" in argv
    assert f"{repo.resolve()}:/workspace:rw" in argv
    assert f"{scratch.resolve()}:/scratch:rw" in argv
    # Regular files use /dev/null read-only bind-masks; directories use tmpfs:
    assert "/dev/null:/workspace/.env:ro" in argv
    assert "type=tmpfs,destination=/workspace/secrets,readonly,tmpfs-size=1m" in argv


def test_seatbelt_and_bwrap_confine_writes_exclusions_and_network(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    sb_policy = sb.SandboxPolicy(
        backend="seatbelt",
        mounts=(
            sb.WorkspaceMountSpec(
                host_path=repo, read_only=False, excluded_relpaths=(".env",)
            ),
        ),
        scratch_dir=scratch,
        network_mode="none",
    )
    profile = sb.build_seatbelt_profile(sb_policy)
    assert "(deny file-write*)" in profile
    assert f'(allow file-write* (subpath "{repo.resolve()}"))' in profile
    assert f'(deny file-read* file-write* (subpath "{(repo / ".env").resolve()}"))' in profile
    assert "(deny network*)" in profile

    (repo / "secrets").mkdir()
    bw_policy = sb.SandboxPolicy(
        backend="bwrap",
        mounts=(
            sb.WorkspaceMountSpec(
                host_path=repo, read_only=True, excluded_relpaths=("secrets",)
            ),
        ),
        scratch_dir=scratch,
        network_mode="none",
    )
    bw_argv = sb.build_bwrap_argv(bw_policy, ["pytest"])
    assert "--unshare-all" in bw_argv
    assert "--die-with-parent" in bw_argv
    assert "--share-net" not in bw_argv
    assert "--ro-bind" in bw_argv
    assert str((repo / "secrets").resolve()) in bw_argv


def test_sandbox_preflight_fails_closed_and_controls_auto_allow_badge(tmp_path: Path):
    # Unavailable Docker binary MUST fail closed and never permit auto-allow:
    policy = sb.SandboxPolicy(backend="docker", sandbox_auto_allow=True)
    executor = sb.SandboxExecutor(policy, executable_lookup=lambda _name: None)
    pf = executor.preflight()
    assert pf.available is False
    assert sb.allows_auto_approval(pf, policy) is False
    with pytest.raises(sb.SandboxUnavailableError, match="refusing silent fallback"):
        executor.build_argv(["pytest"])

    # Working Podman daemon reports truthful badge and enables opted-in sandbox_auto_allow:
    pod_policy = sb.SandboxPolicy(backend="podman", sandbox_auto_allow=True)
    pod_exec = sb.SandboxExecutor(
        pod_policy,
        executable_lookup=lambda name: "/usr/bin/podman" if name == "podman" else None,
        probe_runner=lambda _argv: True,
    )
    pf_ok, argv = pod_exec.build_argv(["pytest"])
    assert pf_ok.available is True
    assert "Podman" in pf_ok.badge_label
    assert sb.allows_auto_approval(pf_ok, pod_policy) is True
    assert argv[0] == "/usr/bin/podman"

    # Windows restricted sandbox fails closed (never unlocks sandbox_auto_allow without AppContainer FS/net isolation):
    win_policy = sb.SandboxPolicy(backend="windows_restricted", sandbox_auto_allow=True)
    pf_win_bad = sb.preflight_sandbox(
        win_policy, platform_name="win32", windows_job_probe=lambda: False
    )
    assert pf_win_bad.available is False
    pf_win_no_appcontainer = sb.preflight_sandbox(
        win_policy, platform_name="win32", windows_job_probe=lambda: True
    )
    assert pf_win_no_appcontainer.available is False
    assert sb.allows_auto_approval(pf_win_no_appcontainer, win_policy) is False


def test_reserve_review_boundary_enforces_quotas_and_cleans_up(tmp_path: Path):
    executor = sb.SandboxExecutor(sb.SandboxPolicy(backend="docker"))
    parent = tmp_path / "reviews"

    # Exceeding max_bytes rejects BEFORE materializing any directory:
    with pytest.raises(sb.ReviewBoundaryQuotaError, match="max_bytes"):
        executor.reserve_review_boundary(
            parent=parent,
            sources={"a.py": b"x" * 100},
            max_bytes=50,
            max_files=10,
        )
    assert not parent.exists() or list(parent.iterdir()) == []

    # Exceeding max_files rejects BEFORE materializing:
    with pytest.raises(sb.ReviewBoundaryQuotaError, match="max_files"):
        executor.reserve_review_boundary(
            parent=parent,
            sources={"a.py": b"1", "b.py": b"2"},
            max_bytes=1024,
            max_files=1,
        )

    # Valid sources materialize privately and release cleanly:
    lease = executor.reserve_review_boundary(
        parent=parent,
        sources={"src/app.py": b"print('ok')\n", "tests/test_app.py": b"assert True\n"},
        max_bytes=1024,
        max_files=10,
    )
    assert (lease.root / "src/app.py").read_bytes() == b"print('ok')\n"
    assert lease.release() is True
    assert not lease.root.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS Seatbelt live smoke test")
def test_seatbelt_live_executes_and_confines_write_outside_admitted_root(tmp_path: Path):
    allowed = tmp_path / "allowed"
    forbidden = tmp_path / "forbidden"
    allowed.mkdir()
    forbidden.mkdir()
    policy = sb.SandboxPolicy(
        backend="seatbelt",
        mounts=(sb.WorkspaceMountSpec(host_path=allowed, read_only=False),),
        network_mode="none",
    )
    executor = sb.SandboxExecutor(policy)
    from tldw_chatbook.Tools.raw_cli_executor import RawCliRequest

    req = RawCliRequest(
        invocation_id="sb-1",
        caller="model",
        command="python",
        shell="auto",
        initial_directory=allowed,
        timeout_seconds=10.0,
        console_session_id="sess-sb",
    )
    # Write inside allowed succeeds; write to forbidden fails with EPERM under Seatbelt:
    probe_code = (
        f"open({str(allowed / 'ok.txt')!r}, 'w').write('yes')\n"
        "try:\n"
        f"    open({str(forbidden / 'nope.txt')!r}, 'w').write('no')\n"
        "    print('ESCAPED')\n"
        "except PermissionError:\n"
        "    print('CONFINED')\n"
    )
    res = executor.execute_command(req, [sys.executable, "-c", probe_code])
    if res.exit_code == 71 and "sandbox_apply: Operation not permitted" in res.stderr_preview:
        pytest.skip("host is already inside a non-nestable Seatbelt sandbox")
    assert res.exit_code == 0
    assert "CONFINED" in res.stdout_preview
    assert (allowed / "ok.txt").read_text() == "yes"
    assert not (forbidden / "nope.txt").exists()


def test_seatbelt_places_home_credential_denies_after_mount_and_scratch_allows(tmp_path: Path):
    from tldw_chatbook.Tools import sandbox_executor as sb

    policy = sb.SandboxPolicy(
        backend="seatbelt",
        mounts=(sb.WorkspaceMountSpec(host_path=tmp_path, container_path="/workspace", read_only=False),),
        scratch_dir=tmp_path / "scratch",
    )
    profile = sb.build_seatbelt_profile(policy)
    lines = profile.splitlines()
    last_allow_idx = max(i for i, line in enumerate(lines) if line.startswith("(allow file-write*"))
    ssh_deny_idx = next(i for i, line in enumerate(lines) if ".ssh" in line and line.startswith("(deny file-read*"))
    assert ssh_deny_idx > last_allow_idx


def test_docker_and_bwrap_skip_missing_exclusions_on_readonly_mounts(tmp_path: Path):
    from tldw_chatbook.Tools import sandbox_executor as sb

    policy = sb.SandboxPolicy(
        backend="docker",
        mounts=(
            sb.WorkspaceMountSpec(
                host_path=tmp_path,
                container_path="/workspace",
                read_only=True,
                excluded_relpaths=("does-not-exist.env",),
            ),
        ),
    )
    docker_argv = sb.build_container_run_argv(policy, ["true"])
    bwrap_argv = sb.build_bwrap_argv(policy, ["true"])
    assert not any("does-not-exist.env" in tok for tok in docker_argv)
    assert not any("does-not-exist.env" in tok for tok in bwrap_argv)
