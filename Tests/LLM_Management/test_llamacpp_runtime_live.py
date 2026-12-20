"""Opt-in native release gate through the mounted llama.cpp Lab and Console."""

from __future__ import annotations

import asyncio
import hashlib
import os
import platform
import shutil
import socket
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Event

import pytest

_ENABLE = "CHATBOOK_TEST_RUNTIME_LIVE"
_CPU_ARGS = (
    "--ctx-size 512 --parallel 1 --gpu-layers 0 --threads 2 --flash-attn off "
    "--batch-size 64 --ubatch-size 64 --fit off --device none --no-mmproj"
)
_ALIAS = "chatbook-llamacpp"


def _sha256(path: Path) -> str:
    with path.open("rb") as body:
        return hashlib.file_digest(body, "sha256").hexdigest()


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        pytest.fail(f"Set {name} for the native release gate", pytrace=False)
    return value


async def _wait_for(predicate, description, *, seconds=35):
    try:
        async with asyncio.timeout(seconds):
            while not (result := predicate()):  # noqa: ASYNC110 - observe Textual and native child state
                await asyncio.sleep(0.05)
            return result
    except TimeoutError:
        pytest.fail(f"Timed out waiting for {description}", pytrace=False)


def _free_loopback_port() -> str:
    with closing(socket.socket()) as listener:
        listener.bind(("127.0.0.1", 0))
        return str(listener.getsockname()[1])


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.loopback_network
@pytest.mark.skipif(os.environ.get(_ENABLE) != "1", reason=f"opt in with {_ENABLE}=1")
async def test_native_macos_arm64_cpu_release_gate(tmp_path, monkeypatch):
    """Install two native builds, serve real inference and recover via Lab rollback."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        pytest.fail("The required native gate needs macOS on arm64", pytrace=False)

    import httpx
    from textual.widgets import Button, Collapsible, Input, Select, Static

    from Tests.UI.test_console_provider_apply_defaults_flow import _console_app
    from Tests.UI.test_llm_gguf_source_modes import _deterministic_models_mount
    from tldw_chatbook.Constants import TAB_LLM
    from tldw_chatbook.Event_Handlers.LLM_Management_Events import (
        llm_management_events,
        server_lifecycle,
    )
    from tldw_chatbook.Event_Handlers.LLM_Management_Events.gguf_source_modes import (
        GGUFSourceMode,
    )
    from tldw_chatbook.LLM_Management import llamacpp_runtime_install
    from tldw_chatbook.LLM_Management.llamacpp_diagnostics import DiagnosticPump
    from tldw_chatbook.LLM_Management.llamacpp_runtime_bundle import (
        extract_verified_bundle,
        load_release_pins,
    )
    from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
        INSTALLS_DIRECTORY,
        RuntimeRegistryError,
        managed_launch_environment,
    )
    from tldw_chatbook.Model_Artifacts import ArtifactInUseError, ModelArtifactService
    from tldw_chatbook.UI import LLM_Management_Window as lab
    from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView
    from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
    from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog

    ids = (
        _required_env("CHATBOOK_TEST_RUNTIME_A"),
        _required_env("CHATBOOK_TEST_RUNTIME_B"),
    )
    reviewed = {pin.pin_id: pin for pin in load_release_pins()}
    assert ids[0] != ids[1] and all(pin_id in reviewed for pin_id in ids)
    first, second = (reviewed[pin_id] for pin_id in ids)
    assert first.commit != second.commit and first.fingerprint != second.fingerprint
    assert first.host_supported() and second.host_supported()
    archive_dir = await asyncio.to_thread(
        Path(_required_env("CHATBOOK_TEST_RUNTIME_ARCHIVES")).resolve, strict=True
    )
    archives = {pin.pin_id: archive_dir / pin.asset_name for pin in (first, second)}
    for pin in (first, second):
        archive = archives[pin.pin_id]
        assert archive.stat().st_size == pin.archive_size
        assert _sha256(archive) == pin.archive_sha256
        print(
            f"Approved {pin.tag} release={pin.release_id} asset={pin.asset_id} "
            f"commit={pin.commit} archive={pin.archive_sha256} bundle={pin.fingerprint}",
            flush=True,
        )
    source = await asyncio.to_thread(
        Path(_required_env("CHATBOOK_TEST_LLAMA_MODEL")).resolve, strict=True
    )
    model_sha = _sha256(source)
    assert model_sha == _required_env("CHATBOOK_TEST_LLAMA_MODEL_SHA256")
    print(
        f"Native macOS {platform.mac_ver()[0]} arm64; model SHA-256 {model_sha}",
        flush=True,
    )

    # Transport uses explicit, independently verified official archives. The
    # ordinary Lab installer still hashes, extracts and publishes both bundles.
    corrupt_next = Event()

    async def stage_archive(pin, destination, cancel, on_bytes):
        assert not cancel.is_set()
        shutil.copyfile(archives[pin.pin_id], destination)
        if corrupt_next.is_set():
            corrupt_next.clear()
            with destination.open("r+b") as staged:
                staged.write(b"\x00")
        on_bytes(pin.archive_size)

    monkeypatch.setattr(
        llamacpp_runtime_install, "download_pinned_release", stage_archive
    )
    models = ModelArtifactService(tmp_path / "models", lease_timeout_seconds=0.01)
    model_ref = models.import_local_gguf(source).reference
    models.activate(model_ref)
    monkeypatch.setattr(lab, "managed_service", lambda: models)
    monkeypatch.setattr(llm_management_events, "managed_service", lambda: models)
    _deterministic_models_mount.__wrapped__(monkeypatch)
    app = _console_app()
    saved_defaults = dict(app.app_config["api_settings"]["llama_cpp"])
    native_worker = None
    run_worker = app.run_worker
    monitor_fault = Event()
    drain = DiagnosticPump._drain_round

    def capture_native_worker(*args, **kwargs):
        nonlocal native_worker
        worker = run_worker(*args, **kwargs)
        if kwargs.get("group") == "llamacpp_server":
            native_worker = worker
        return worker

    def drain_native_child(pump):
        if monitor_fault.is_set():
            raise RuntimeError("Injected native monitor failure")
        return drain(pump)

    monkeypatch.setattr(app, "run_worker", capture_native_worker)
    monkeypatch.setattr(DiagnosticPump, "_drain_round", drain_native_child)

    async with app.run_test(size=(124, 43)):

        @asynccontextmanager
        async def independent_server(executable):
            # This control has its own process group, source GGUF and endpoint.
            # No process handle or connection is registered with Chatbook.
            port = _free_loopback_port()
            process = await asyncio.create_subprocess_exec(
                str(executable),
                "--model",
                str(source),
                "--host",
                "127.0.0.1",
                "--port",
                port,
                *_CPU_ARGS.split(),
                cwd=executable.parent,
                env=managed_launch_environment({}),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                url = f"http://127.0.0.1:{port}/health"
                async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                    async with asyncio.timeout(25):
                        while True:
                            assert process.returncode is None
                            try:
                                if (await client.get(url)).status_code == 200:
                                    break
                            except httpx.ConnectError:
                                pass
                            await asyncio.sleep(0.1)
                    yield client, url, process
            finally:
                if process.returncode is None:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), 5)
                    except TimeoutError:
                        process.kill()
                        await process.wait()

        async def open_lab():
            await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
            await _wait_for(
                lambda: (
                    app.screen.query("#llamacpp-start-server-button")
                    and app.screen.query("#llamacpp-runtime-picker")
                ),
                "Lab launch controls",
            )
            view = app.screen.query_one(LlamaCppSetupView)
            controls = view.runtime_controls()
            assert controls is not None
            await _wait_for(
                lambda: controls.available_revision is not None, "registry view"
            )
            controls.query_one(
                "#llamacpp-runtime-picker", Collapsible
            ).collapsed = False
            return view, controls

        async def press(owner, button_id):
            button = owner.query_one(button_id, Button)
            await _wait_for(lambda: not button.disabled, button_id)
            button.press()

        async def install(view, pin, *, corrupt=False):
            view.query_one("#llamacpp-install-release", Collapsible).collapsed = False
            selector = view.query_one("#llamacpp-install-pin", Select)
            await _wait_for(lambda: not selector.disabled, "release choices")
            selector.value = pin.pin_id
            if corrupt:
                corrupt_next.set()
            await press(view, "#llamacpp-install-start")
            status = view.query_one("#llamacpp-install-status", Static)
            if corrupt:
                await _wait_for(
                    lambda: (
                        "retry"
                        in str(
                            view.query_one("#llamacpp-install-start", Button).label
                        ).lower()
                    ),
                    "integrity refusal",
                )
                assert "sha-256" in str(status.renderable).lower()
            else:
                await _wait_for(
                    lambda: "Installed" in str(status.renderable), "verified install"
                )

        def selected(controls, ref):
            return (
                controls.available_revision is not None
                and controls.selected_ref() == ref
            )

        async def select_runtime(controls, ref):
            selector = controls.query_one("#llamacpp-runtime-select", Select)
            await _wait_for(lambda: not selector.disabled, "runtime choices")
            selector.value = ref.runtime_id
            await press(controls, "#llamacpp-runtime-use")
            await _wait_for(lambda: selected(controls, ref), "next Start selection")

        async def launch(view, ref, *, options=_CPU_ARGS, fails=False):
            nonlocal native_worker
            screen = view.screen
            port = _free_loopback_port()
            screen.query_one("#llamacpp-host", Input).value = "127.0.0.1"
            screen.query_one("#llamacpp-port", Input).value = port
            screen.query_one("#llamacpp-additional-args", Input).value = options
            screen.query_one(
                "#llamacpp-gguf-source-mode", Select
            ).value = GGUFSourceMode.MANAGED.value
            model = screen.query_one("#llamacpp-gguf-managed-select", Select)
            await _wait_for(lambda: not model.disabled, "managed GGUF choices")
            model.value = model_ref
            native_worker = None
            await press(screen, "#llamacpp-start-server-button")
            worker = await _wait_for(
                lambda: native_worker,
                "native launch worker",
            )
            if fails:
                result = await asyncio.wait_for(worker.wait(), 20)
                assert (
                    result.startswith("llamacpp server exited (code=")
                    and "(code=0)" not in result
                )
                await _wait_for(
                    lambda: (
                        server_lifecycle.current_server_claim(app, "llamacpp") is None
                    ),
                    "failed candidate cleanup",
                )
                assert view.owner.snapshot().target is None
                return None, None, worker
            claim = await _wait_for(
                lambda: server_lifecycle.current_server_claim(app, "llamacpp"),
                "native claim",
            )
            assert claim._runtime_ref == ref
            target = await _wait_for(
                lambda: view.owner.snapshot().target, "health and alias"
            )
            assert target.runtime_owner == "lab_process" and target.model_id == _ALIAS
            assert target.base_url == f"http://127.0.0.1:{port}"
            observed = await _wait_for(
                claim._diagnostics.cpu_qualification_settings, "observed CPU settings"
            )
            assert dict(observed) == {
                "batch_size": 64,
                "cache_type_k": "f16",
                "cache_type_v": "f16",
                "flash_attention": "off",
                "threads": 2,
                "threads_batch": 2,
                "ubatch_size": 64,
            }
            return claim, target, worker

        async def qualify(view, claim, ref, pin):
            await press(view, "#llamacpp-qualify")
            status = view.query_one("#llamacpp-qualification-status", Static)
            await _wait_for(
                lambda: "Model response verified" in str(status.renderable),
                "bounded native completion receipt",
                seconds=80,
            )
            catalog = await asyncio.to_thread(repository.load)
            receipt = next(
                item.receipts[0]
                for item in catalog.history
                if item.receipts[0].claim_id
                == claim._runtime_resources.runtime.marker.claim_id
            )
            build, commit = receipt.build.removesuffix(")").split(" (")
            assert build == pin.tag and pin.commit.startswith(commit)
            assert (
                len(commit) >= 7
                and receipt.ref == ref
                and receipt.context.model_sha256 == model_sha
            )
            assert receipt.context_tokens == 512 and receipt.slots == 1
            print(
                f"CPU inference passed {receipt.build}; settings={receipt.context.settings_sha256}",
                flush=True,
            )
            return receipt

        async def adopt(view, target):
            await press(view, "#llamacpp-use-console")
            console = await _wait_for(
                lambda: app.screen if isinstance(app.screen, ChatScreen) else None,
                "actual Console navigation",
            )

            def adopted():
                if app.pending_handoffs.has_pending(HandoffChannel.LLAMACPP_CONSOLE):
                    return False
                store = console._ensure_console_chat_store()
                if store.active_session_id is None:
                    return False
                settings = store.effective_session_settings(store.active_session_id)
                return (
                    settings.provider == "llama_cpp"
                    and settings.model == _ALIAS
                    and settings.base_url == target.base_url
                )

            await _wait_for(adopted, "Console session adoption")
            assert app.app_config["api_settings"]["llama_cpp"] == saved_defaults
            print("Applied exact endpoint and alias in Console session", flush=True)
            return await open_lab()

        async def stop(view, claim):
            assert server_lifecycle.current_server_claim(app, "llamacpp") is claim
            process = server_lifecycle.server_process(app, "llamacpp")
            assert process is not None
            await press(view.screen, "#llamacpp-stop-server-button")
            await _wait_for(
                lambda: (
                    server_lifecycle.current_server_claim(app, "llamacpp") is None
                    and view.owner.snapshot().target is None
                    and not list((repository.root / "claims").glob("*.json"))
                    and not list(
                        (models.locks_path / "local-server-claims").glob("*.json")
                    )
                ),
                "exact Stop and released claims",
            )
            assert process.poll() is not None
            await _wait_for(
                lambda: all(
                    stream is not None and stream.closed
                    for stream in (process.stdout, process.stderr)
                ),
                "closed native diagnostic pipes",
            )

        async def rollback(controls, receipt):
            controls.query_one(
                "#llamacpp-runtime-history", Collapsible
            ).collapsed = False
            selector = controls.query_one("#llamacpp-runtime-context", Select)
            await _wait_for(lambda: not selector.disabled, "qualified history")
            selector.value = receipt.context.key
            await press(controls, "#llamacpp-runtime-rollback")
            await _wait_for(
                lambda: selected(controls, receipt.ref), "rollback selection"
            )

        async def fenced_deletion(ref):
            with pytest.raises(ArtifactInUseError):
                await asyncio.to_thread(models.delete, model_ref)
            revision = (await asyncio.to_thread(repository.load)).revision
            with pytest.raises(RuntimeRegistryError, match="still in use"):
                await asyncio.to_thread(
                    repository.remove_owned, ref, expected_revision=revision
                )

        async def confirm(controls, action, *expected_labels):
            await press(controls, action)
            dialog = await _wait_for(
                lambda: (
                    app.screen if isinstance(app.screen, ConfirmationDialog) else None
                ),
                "Lab confirmation",
            )
            assert all(label in dialog.message for label in expected_labels)
            await press(dialog, "#confirm-button")
            await _wait_for(lambda: app.screen is controls.screen, "return to Lab")

        view, controls = await open_lab()
        repository = controls.repository
        assert not (repository.root / "registry.json").exists()
        external = tmp_path / "external-bundle"
        await asyncio.to_thread(
            extract_verified_bundle, first, archives[first.pin_id], external, Event()
        )
        try:
            await install(view, first)
            (a,) = (await asyncio.to_thread(repository.load)).records
            assert a.ref.fingerprint == first.fingerprint
            await select_runtime(controls, a.ref)
            launched, target, _ = await launch(view, a.ref)
            qualified_a = await qualify(view, launched, a.ref, first)
            view, controls = await adopt(view, target)
            await stop(view, launched)

            before_failed_install = await asyncio.to_thread(repository.load)
            await install(view, second, corrupt=True)
            assert await asyncio.to_thread(repository.load) == before_failed_install
            print(
                "Corrupt staged update refused; A remained selected and qualified",
                flush=True,
            )
            await install(view, second)
            b = next(
                row
                for row in (await asyncio.to_thread(repository.load)).records
                if row.release_tag == second.tag
            )
            assert b.ref.fingerprint == second.fingerprint
            await select_runtime(controls, b.ref)
            await launch(
                view,
                b.ref,
                options=_CPU_ARGS + " --chatbook-release-gate-invalid-option",
                fails=True,
            )
            assert (
                await asyncio.to_thread(repository.load)
            ).history == before_failed_install.history
            await rollback(controls, qualified_a)
            print(
                "Native candidate rejected an invalid launch; Lab selected qualified A",
                flush=True,
            )

            await select_runtime(controls, b.ref)
            launched, target, monitored = await launch(view, b.ref)
            qualified_b = await qualify(view, launched, b.ref, second)
            assert qualified_b.context == qualified_a.context
            catalog = await asyncio.to_thread(repository.load)
            assert [item.ref for item in catalog.history[0].receipts] == [b.ref, a.ref]
            view, controls = await adopt(view, target)
            await rollback(controls, qualified_a)
            assert server_lifecycle.snapshot_claim_is_live(app, launched)
            async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                response = await client.get(f"{target.base_url}/props")
            response.raise_for_status()
            assert response.json()["build_info"].startswith(second.tag + "-")
            await fenced_deletion(b.ref)
            print(
                "Selected A for next Start while native B still served; both deletes refused",
                flush=True,
            )

            async with independent_server(external / first.executable) as unrelated:
                client, health_url, other_process = unrelated
                monitor_fault.set()
                result = await asyncio.wait_for(monitored.wait(), 10)
                monitor_fault.clear()
                assert "category=RuntimeError" in result
                assert server_lifecycle.snapshot_claim_is_live(app, launched)
                await fenced_deletion(b.ref)
                await stop(view, launched)
                assert (await client.get(health_url)).status_code == 200
                assert other_process.returncode is None
            revision = (await asyncio.to_thread(repository.load)).revision
            with pytest.raises(RuntimeRegistryError, match="retained for rollback"):
                await asyncio.to_thread(
                    repository.remove_owned, b.ref, expected_revision=revision
                )
            print(
                "Monitor failed; claims held until exact Stop, and rollback retention remained",
                flush=True,
            )
            print(
                "The independently launched server stayed healthy through Stop",
                flush=True,
            )

            restarted, new_target, _ = await launch(view, a.ref)
            repeated_a = await qualify(view, restarted, a.ref, first)
            assert (
                repeated_a.context == qualified_a.context
                and repeated_a.claim_id != qualified_a.claim_id
            )
            assert new_target != target and new_target.base_url != target.base_url
            view, controls = await adopt(view, new_target)
            await stop(view, restarted)
            print(
                "Rollback A served a fresh completion and was adopted again", flush=True
            )

            view.screen.query_one("#llamacpp-exec-path", Input).value = str(
                external / first.executable
            )
            await press(controls, "#llamacpp-runtime-register")
            custom = await _wait_for(
                lambda: next(
                    (
                        entry
                        for entry in repository.observe().records
                        if entry.release_tag is None
                    ),
                    None,
                ),
                "registered external runtime",
            )
            assert custom.ref.fingerprint == first.executable_sha256

            # Forget only the evidence created by this temporary profile.
            controls.query_one(
                "#llamacpp-runtime-history", Collapsible
            ).collapsed = False
            await confirm(
                controls,
                "#llamacpp-runtime-forget",
                f"GGUF {model_sha[:8]}",
                first.tag,
                second.tag,
            )
            await _wait_for(
                lambda: (
                    controls.available_revision is not None
                    and not controls.qualification_history
                ),
                "cleared qualification history",
            )
            selector = controls.query_one("#llamacpp-runtime-select", Select)
            selector.value = b.ref.runtime_id
            await confirm(controls, "#llamacpp-runtime-remove", second.tag)
            install_dir = repository.root / INSTALLS_DIRECTORY
            await _wait_for(
                lambda: not (install_dir / b.ref.runtime_id).exists(),
                "removed the unused exact bundle",
            )
            catalog = await asyncio.to_thread(repository.load)
            assert {row.ref for row in catalog.records} == {a.ref, custom.ref}
            assert (install_dir / a.ref.runtime_id / first.executable).is_file()
            assert _sha256(external / first.executable) == first.executable_sha256

            await select_runtime(controls, custom.ref)
            launched, _, _ = await launch(
                view, custom.ref, options=_CPU_ARGS + " --verbosity 4"
            )
            qualified_custom = await qualify(view, launched, custom.ref, first)
            assert qualified_custom.context == qualified_a.context
            await stop(view, launched)
            assert _sha256(external / first.executable) == first.executable_sha256
            print("External registration and CPU inference passed", flush=True)

            await asyncio.to_thread(models.delete, model_ref)
            assert _sha256(source) == model_sha
            print(
                "Removed only the unused B bundle and temporary managed GGUF after Stop",
                flush=True,
            )
        finally:
            monitor_fault.clear()
            active = server_lifecycle.current_server_claim(app, "llamacpp")
            if active is not None:
                await server_lifecycle.stop_server_process(
                    app, "llamacpp", "llama.cpp", expected_claim=active
                )
