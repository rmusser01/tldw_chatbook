"""Transactions for verified managed llama.cpp installs."""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Requires POSIX private files"
)


@pytest.fixture
def install_case(tmp_path, monkeypatch):
    from tldw_chatbook.LLM_Management import llamacpp_runtime_install as install
    from Tests.LLM_Management.test_llamacpp_runtime_bundle import make_bundle_archive
    from tldw_chatbook.LLM_Management import llamacpp_runtime_bundle as bundle
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    pin, archive = make_bundle_archive(tmp_path)
    monkeypatch.setattr(bundle.ReleasePin, "host_supported", lambda _: True)
    repo = RuntimeRepository(tmp_path / "runtimes")
    external = tmp_path / "current-server"
    external.write_bytes(b"manual current runtime")
    external.chmod(0o700)
    selected = repo.register_custom(external, expected_revision=0)
    repo.select_next(selected, expected_revision=1)

    async def download(pin, destination, cancel, on_bytes):
        shutil.copyfile(archive, destination)
        on_bytes(pin.archive_size)

    monkeypatch.setattr(install, "download_pinned_release", download)
    return install, install.RuntimeInstaller(repo, pins=(pin,)), pin, repo, selected


def test_install_is_idempotent_without_selecting_or_probing(install_case):
    module, installer, pin, repo, selected = install_case
    phases = []
    ref = installer.install_release(
        pin.pin_id, Event(), lambda *args: phases.append(args)
    )
    assert ref == installer.install_release(pin.pin_id, Event(), lambda *_: None)
    assert ref.fingerprint == pin.fingerprint
    catalog = repo.load()
    assert catalog.selected == selected
    assert [row.release_tag for row in catalog.records] == [None, pin.tag]
    assert catalog.records[1].build is None
    assert "Downloading" in [phase for phase, *_ in phases]
    with pytest.raises(module.RuntimeRegistryError, match="owned runtime"):
        repo.register_custom(
            repo.root / "installs" / ref.runtime_id / pin.executable,
            expected_revision=catalog.revision,
        )
    with pytest.raises(module.RuntimeRegistryError, match="Installed runtimes"):
        repo.unregister(ref, expected_revision=catalog.revision)
    lease = repo.resolve_for_launch(ref)
    try:
        assert lease.working_directory == repo.root / "installs" / ref.runtime_id
        assert lease.executable.read_bytes()
        env = lease.launch_environment(
            {
                "DYLD_INSERT_LIBRARIES": "/tmp/untrusted",
                "GGML_BACKEND_PATH": "/tmp/untrusted",
                "HF_TOKEN": "secret",
                "LLAMA_ARG_THREADS": "6",
            }
        )
        assert env["LLAMA_ARG_THREADS"] == "6"
        assert (
            not {"DYLD_INSERT_LIBRARIES", "GGML_BACKEND_PATH", "HF_TOKEN"} & env.keys()
        )
        assert installer.install_release(pin.pin_id, Event(), lambda *_: None) == ref
    finally:
        lease.close()
    assert repo.load().revision == catalog.revision
    assert not list((repo.root / "staging").iterdir())


@pytest.mark.parametrize("mode", ["cancel", "corrupt", "truncated", "no-space"])
def test_failed_candidate_preserves_selected_runtime(install_case, monkeypatch, mode):
    module, installer, pin, repo, selected = install_case
    cancel = Event()
    if mode == "no-space":
        usage = shutil.disk_usage(repo.root)
        monkeypatch.setattr(
            module.shutil, "disk_usage", lambda _: usage._replace(free=1)
        )
    else:

        async def fail_download(_pin, destination, event, _on_bytes):
            data = bytes(pin.archive_size) if mode == "corrupt" else b"partial"
            destination.write_bytes(data)
            if mode == "cancel":
                event.set()

        monkeypatch.setattr(module, "download_pinned_release", fail_download)

    expected = (
        module.RuntimeInstallCancelled
        if mode == "cancel"
        else module.RuntimeInstallError
    )
    with pytest.raises(expected):
        installer.install_release(pin.pin_id, cancel, lambda *_: None)
    assert repo.load().selected == selected
    assert repo.load().revision == 2
    assert not list((repo.root / "installs").glob("*"))
    assert not list((repo.root / "staging").glob("*"))
    use = repo.resolve_for_launch(selected, require_selected=True)
    use.close()


class SimulatedCrash(BaseException):
    pass


@pytest.mark.parametrize("point", ["before-rename", "after-rename", "after-registry"])
def test_crash_recovery_respects_registry_commit(install_case, monkeypatch, point):
    _, installer, pin, repo, selected = install_case
    original_commit = repo._commit

    def crash_before(*args, **kwargs):
        raise SimulatedCrash

    def crash_after_commit(*args, **kwargs):
        original_commit(*args, **kwargs)
        raise SimulatedCrash

    with monkeypatch.context() as faults:
        if point == "before-rename":
            faults.setattr(repo, "_publish_install", crash_before)
        elif point == "after-rename":
            faults.setattr(repo, "_commit", crash_before)
        else:
            faults.setattr(repo, "_commit", crash_after_commit)
        with pytest.raises(SimulatedCrash):
            installer.install_release(pin.pin_id, Event(), lambda *_: None)
    assert list((repo.root / "staging").iterdir())
    unknown = repo.root / "installs" / "unknown"
    unknown.mkdir()
    installer.recover_installs()
    assert unknown.is_dir()
    assert not list((repo.root / "staging").iterdir())
    catalog = repo.load()
    assert catalog.selected == selected
    installed = [row for row in catalog.records if row.release_tag]
    assert len(installed) == int(point == "after-registry")
    ref = installer.install_release(pin.pin_id, Event(), lambda *_: None)
    if installed:
        assert ref == installed[0].ref
    assert repo.load().selected == selected
    assert len(list((repo.root / "installs").iterdir())) == 2


def test_installers_serialize_without_pinning_registry_lock(
    install_case, monkeypatch, tmp_path
):
    module, installer, pin, repo, selected = install_case
    real_download = module.download_pinned_release
    started, finish = Event(), Event()
    alternate = tmp_path / "alternate"
    alternate.write_bytes(b"other runtime")
    alternate.chmod(0o700)

    async def delay(*args):
        started.set()
        assert finish.wait(10)
        await real_download(*args)

    monkeypatch.setattr(module, "download_pinned_release", delay)
    with ThreadPoolExecutor(max_workers=1) as pool:
        candidate = pool.submit(
            installer.install_release, pin.pin_id, Event(), lambda *_: None
        )
        try:
            assert started.wait(5)
            with pytest.raises(module.RuntimeInstallError, match="already"):
                module.RuntimeInstaller(repo, pins=(pin,)).install_release(
                    pin.pin_id, Event(), lambda *_: None
                )
            use = repo.resolve_for_launch(selected, require_selected=True)
            use.close()
            other = repo.register_custom(alternate, expected_revision=2)
            repo.select_next(other, expected_revision=3)
        finally:
            finish.set()
        ref = candidate.result(10)
    assert repo.load().selected == other
    assert ref != other


def test_changed_bundle_library_fences_the_exact_generation(install_case):
    module, installer, pin, repo, selected = install_case
    ref = installer.install_release(pin.pin_id, Event(), lambda *_: None)
    use = repo.resolve_for_launch(ref)
    try:
        library = next(use.working_directory.glob("*.dylib"))
        original = library.read_bytes()
        modified = bytes([original[0] ^ 1]) + original[1:]
        previous = library.stat()
        library.chmod(0o600)
        library.write_bytes(modified)
        library.chmod(0o400)
        os.utime(library, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        with pytest.raises(module.RuntimeRegistryError, match="installed runtime"):
            use.revalidate()
        assert repo.load().records[1].status == "changed"
        assert repo.load().selected == selected
    finally:
        use.close()


def test_empty_store_can_install_and_reload(tmp_path, install_case):
    module, _, pin, _, _ = install_case
    repo = module.RuntimeRepository(tmp_path / "empty-runtimes")
    installer = module.RuntimeInstaller(repo, pins=(pin,))
    assert not repo.root.exists()
    installer.recover_installs()
    assert not repo.root.exists()
    ref = installer.install_release(pin.pin_id, Event(), lambda *_: None)

    result = module.RuntimeRepository(repo.root).load()
    assert result.selected is None
    assert tuple(row.ref for row in result.records) == (ref,)
    assert result.records[0].release_tag == pin.tag
    assert not list((repo.root / "staging").iterdir())


def test_recovery_keeps_an_install_referenced_by_previous_revision(
    install_case, monkeypatch
):
    _, installer, pin, repo, selected = install_case
    original_commit = repo._commit

    def crash_after_commit(*args, **kwargs):
        original_commit(*args, **kwargs)
        raise SimulatedCrash

    with monkeypatch.context() as faults:
        faults.setattr(repo, "_commit", crash_after_commit)
        with pytest.raises(SimulatedCrash):
            installer.install_release(pin.pin_id, Event(), lambda *_: None)
    catalog = repo.load()
    ref = next(row.ref for row in catalog.records if row.release_tag)
    target = repo.root / "installs" / ref.runtime_id
    # Simulate a later registry transaction that retained this generation only
    # in the rollback copy; TASK-32731 owns the production removal operation.
    with repo._lock(create=False) as root:
        document = repo._read_registry(root)
        repo._commit(
            root,
            document,
            records=[row.model_dump() for row in document.records if row.ref != ref],
        )
    installer.recover_installs()
    assert target.is_dir()
    assert repo.load().selected == selected
    assert not list((repo.root / "staging").iterdir())


@pytest.mark.allow_network
@pytest.mark.bootstrap_profile
def test_opt_in_official_release_install(tmp_path):
    from tldw_chatbook.LLM_Management.llamacpp_runtime_install import RuntimeInstaller
    from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import RuntimeRepository

    pin_id = os.environ.get("CHATBOOK_TEST_INSTALL_LLAMA_RELEASE")
    if not pin_id:
        pytest.skip("set CHATBOOK_TEST_INSTALL_LLAMA_RELEASE to a reviewed pin ID")
    repo = RuntimeRepository(tmp_path / "runtimes")
    installer = RuntimeInstaller(repo)
    release = next(
        pin for pin in installer.available_releases() if pin.pin_id == pin_id
    )
    ref = installer.install_release(pin_id, Event(), lambda *_: None)
    catalog = repo.load()
    assert catalog.selected is None
    assert catalog.records[0].flags is None and catalog.records[0].build is None
    assert ref.fingerprint == release.fingerprint
    use = repo.resolve_for_launch(ref)
    try:
        assert use.executable.name == "llama-server"
        assert use.working_directory is not None
        assert (use.working_directory / "LICENSE").is_file()
    finally:
        use.close()
    evidence = probe_runtime(repo, ref, Event(), expected_revision=catalog.revision)
    assert evidence.build is not None and release.tag in evidence.build
    assert evidence.flags and "--help" in evidence.flags
    print(
        f"Installed {release.tag} from release {release.release_id}, asset {release.asset_id}"
    )
    print(f"Archive SHA-256 {release.archive_sha256}")
    print(f"Bundle SHA-256 {ref.fingerprint}")
    print(f"Executable build {evidence.build}")


@pytest.mark.parametrize(
    "override",
    [None, "--video_ffmpeg_dir=/unreviewed", "--mcp-servers-config=/unreviewed.json"],
)
def test_managed_start_uses_the_verified_bundle_and_admitted_environment(
    install_case, monkeypatch, tmp_path, override
):
    from Tests.LLM_Management.test_gguf_server_sources import _App, _reserve, _selection
    from Tests.Model_Artifacts.gguf_test_helpers import make_gguf
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llm_management_events as events,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
        GGUFSourceMode,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.server_lifecycle import (
        release_server_claim,
    )

    _, installer, pin, repo, _ = install_case
    ref = installer.install_release(pin.pin_id, Event(), lambda *_: None)
    repo.select_next(ref, expected_revision=repo.load().revision)
    model = tmp_path / "external.gguf"
    model.write_bytes(make_gguf(architecture="llama"))
    source = _selection(GGUFSourceMode.EXTERNAL, external_path=model)
    app = _App()
    claim = _reserve(app, "llamacpp", source)
    claim._runtime_ref = ref
    monkeypatch.setattr(events, "_preflight_llamacpp_listener", lambda *_: None)
    from tldw_chatbook.LLM_Management import llamacpp_comparison_lock

    monkeypatch.setattr(
        llamacpp_comparison_lock, "comparison_root", lambda: tmp_path / "launch-lock"
    )

    launches = []

    def capture_launch(_app, _provider, command, _claim, _process_module, **kwargs):
        launches.append((command, kwargs))
        return "recorded"

    monkeypatch.setattr(events, "run_server_subprocess", capture_launch)
    result = events.run_llamacpp_server_worker(
        app,
        "",
        "127.0.0.1",
        "8080",
        ("--n-gpu-layers", "0", *((override,) if override else ())),
        source,
        claim,
        {
            "CUDA_VISIBLE_DEVICES": "1",
            "DYLD_LIBRARY_PATH": "/unreviewed",
            "LLAMA_API_KEY": "explicit-server-setting",
            "HF_TOKEN": "ambient-secret",
        },
        runtime_repository=repo,
    )
    if override is not None:
        assert result == "llamacpp source preparation failed"
        assert not launches
        assert not list((repo.root / "claims").iterdir())
        return
    try:
        assert result == "recorded"
        ((argv, kwargs),) = launches
        expected = repo.root / "installs" / ref.runtime_id
        assert argv[0] == str(expected / pin.executable)
        assert kwargs["cwd"] == expected
        assert kwargs["env"]["LLAMA_API_KEY"] == "explicit-server-setting"
        assert (
            not {"CUDA_VISIBLE_DEVICES", "DYLD_LIBRARY_PATH", "HF_TOKEN"}
            & kwargs["env"].keys()
        )
        assert claim._runtime_revalidate is not None
        claim._runtime_revalidate()
    finally:
        assert release_server_claim(app, "llamacpp", claim)
    assert not list((repo.root / "claims").iterdir())


def test_cancel_after_directory_rename_does_not_commit_a_runtime(
    install_case, monkeypatch
):
    module, installer, pin, repo, selected = install_case
    publish = repo._publish_install
    cancel = Event()

    def publish_then_cancel(bundle, target):
        publish(bundle, target)
        if target.parent.name == "installs":
            cancel.set()

    monkeypatch.setattr(repo, "_publish_install", publish_then_cancel)
    with pytest.raises(module.RuntimeInstallCancelled):
        installer.install_release(pin.pin_id, cancel, lambda *_: None)
    assert repo.load().selected == selected
    assert repo.load().revision == 2
    assert not list((repo.root / "installs").iterdir())
    assert not list((repo.root / "staging").iterdir())


def test_body_damage_requires_new_install_and_preserves_claimed_bundle(install_case):
    _, installer, pin, repo, _ = install_case
    first = installer.install_release(pin.pin_id, Event(), lambda *_: None)
    repo.select_next(first, expected_revision=repo.load().revision)
    active = repo.resolve_for_launch(first, require_selected=True)
    try:
        library = next(active.working_directory.glob("*.dylib"))
        library.chmod(0o600)
        library.write_bytes(b"damaged")
        library.chmod(0o400)
        second = installer.install_release(pin.pin_id, Event(), lambda *_: None)
        assert second != first
        assert second.fingerprint == first.fingerprint
        catalog = repo.load()
        assert catalog.selected == first
        assert [row.status for row in catalog.records[1:]] == ["changed", "registered"]
        assert library.read_bytes() == b"damaged"
        assert len(list((repo.root / "claims").glob("*.json"))) == 1
    finally:
        active.close()


@pytest.mark.parametrize(
    "raw, environment",
    [
        ("--mmproj 'relative dir/proj.gguf'", {}),
        ("--chat-template-file=local.jinja", {}),
        ("--ssl-key-file local.pem", {}),
        ("", {"LLAMA_ARG_API_KEY_FILE": "local.txt"}),
    ],
)
def test_managed_preview_requires_absolute_expert_file_paths(
    install_case, raw, environment
):
    from tldw_chatbook.LLM_Management.llamacpp_launch_preview import (
        LlamaCppLaunchValidationError,
        RuntimeLaunchDraft,
        prepare_launch_options,
    )
    from tldw_chatbook.LLM_Management.llamacpp_profiles import LlamaCppTuning

    _, installer, pin, repo, _ = install_case
    ref = installer.install_release(pin.pin_id, Event(), lambda *_: None)
    installed = next(row for row in repo.load().records if row.ref == ref)
    with pytest.raises(LlamaCppLaunchValidationError, match="absolute"):
        prepare_launch_options(
            "127.0.0.1",
            "8080",
            raw,
            LlamaCppTuning(),
            snapshots_enabled=False,
            environment=environment,
            runtime=RuntimeLaunchDraft(installed),
        )
    assert (
        prepare_launch_options(
            "127.0.0.1",
            "8080",
            raw,
            LlamaCppTuning(),
            snapshots_enabled=False,
            environment=environment,
        ).runtime_ref
        is None
    )


def test_reinstall_reuses_intact_generation_without_launch_claim(
    install_case, monkeypatch
):
    module, installer, pin, repo, _ = install_case
    first = installer.install_release(pin.pin_id, Event(), lambda *_: None)

    def missing_claim_capacity(*_args, **_kwargs):
        raise module.RuntimeRegistryError("Runtime process claim limit reached.")

    async def unexpected_fetch(*_args):
        pytest.fail("Reinstall tried to fetch an already intact bundle.")

    monkeypatch.setattr(repo, "resolve_for_launch", missing_claim_capacity)
    monkeypatch.setattr(module, "download_pinned_release", unexpected_fetch)
    assert installer.install_release(pin.pin_id, Event(), lambda *_: None) == first


@pytest.mark.parametrize("location", ["stage", "bundle", "published"])
def test_recovery_preserves_unknown_contents_within_owned_operations(
    install_case, monkeypatch, location
):
    module, installer, pin, repo, selected = install_case

    def crash(*_args, **_kwargs):
        raise SimulatedCrash

    with monkeypatch.context() as failure:
        if location == "published":
            failure.setattr(repo, "_commit", crash)
        else:
            failure.setattr(repo, "_publish_install", crash)
        with pytest.raises(SimulatedCrash):
            installer.install_release(pin.pin_id, Event(), lambda *_: None)
    (stage,) = (repo.root / "staging").iterdir()
    directory = {
        "stage": stage,
        "bundle": stage / "bundle",
        "published": repo.root / "installs" / stage.name,
    }[location]
    old_mode = directory.stat().st_mode & 0o777
    directory.chmod(0o700)
    unowned = directory / "unrecognized"
    unowned.write_bytes(b"keep")
    directory.chmod(old_mode)

    with pytest.raises(module.RuntimeInstallError, match="unrecognized"):
        installer.recover_installs()
    assert unowned.read_bytes() == b"keep"
    assert repo.load().selected == selected
    assert len(repo.load().records) == 1


def test_cancellation_releases_staging_while_dns_is_still_blocked(
    install_case, monkeypatch
):
    import asyncio

    module, installer, pin, repo, selected = install_case
    from tldw_chatbook.LLM_Management import llamacpp_runtime_download as download

    started, release = Event(), Event()
    cancel = Event()

    def slow_dns():
        started.set()
        release.wait(10)

    async def waiting_for_dns(*_args):
        await asyncio.to_thread(slow_dns)

    monkeypatch.setattr(download, "_transfer", waiting_for_dns)
    monkeypatch.setattr(
        module,
        "download_pinned_release",
        download.download_pinned_release,
    )
    with ThreadPoolExecutor(max_workers=1) as workers:
        result = workers.submit(
            installer.install_release, pin.pin_id, cancel, lambda *_: None
        )
        try:
            assert started.wait(4)
            cancel.set()
            with pytest.raises(
                module.RuntimeInstallCancelled, match="Installation cancelled"
            ):
                result.result(timeout=3)
            assert not list((repo.root / "staging").iterdir())
            installer.recover_installs()
            assert repo.load().selected == selected
        finally:
            release.set()
