"""Profile comparisons through the mounted Lab and the fixed native CPU lane."""

from __future__ import annotations

import asyncio
import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest
from textual.widgets import Button, Input, Select

from Tests.LLM_Management.test_llamacpp_profile_comparison import (
    make_valid_comparison_result,
)
from Tests.UI.app_factory import _build_test_app
from Tests.UI.test_llamacpp_fit import (
    _MODEL_SHA,
    _free_port,
    _release,
    _sha256,
    _text,
    _until,
)
from Tests.UI.test_llm_gguf_source_modes import _deterministic_models_mount
from Tests.app_module_patches import set_app_global
from tldw_chatbook.Constants import TAB_LLM
from tldw_chatbook.Event_Handlers.LLM_Management_Events import server_lifecycle
from tldw_chatbook.Event_Handlers.LLM_Management_Events import llamacpp_comparison_owner
from tldw_chatbook.LLM_Management import llamacpp_runtime_install
from tldw_chatbook.LLM_Management.llamacpp_comparison_lock import (
    ComparisonRunLock,
    comparison_host_supported,
)
from tldw_chatbook.LLM_Management.llamacpp_comparison_store import ComparisonRepository
from tldw_chatbook.LLM_Management.llamacpp_profile_comparison import (
    SAMPLE_ORDER,
    ComparisonOutcome,
    ComparisonProgress,
)
from tldw_chatbook.LLM_Management.llamacpp_profiles import (
    LlamaCppLaunchProfileV1,
    LlamaCppProfileRepository,
)
from tldw_chatbook.LLM_Management.llamacpp_runtime_probe import probe_runtime
from tldw_chatbook.LLM_Management.llamacpp_runtimes import (
    RuntimeRepository,
    RuntimeView,
)
from tldw_chatbook.Model_Artifacts import ModelArtifactService
from tldw_chatbook.UI import LLM_Management_Window as lab
from tldw_chatbook.UI.LLM_Management import llamacpp_comparison_panel as ui
from tldw_chatbook.UI.LLM_Management.llamacpp_setup_view import LlamaCppSetupView
from tldw_chatbook.UI.Navigation.main_navigation import NavigateToScreen
from tldw_chatbook.Widgets.confirmation_dialog import ConfirmationDialog
from tldw_chatbook.config import get_user_data_dir, save_settings_to_cli_config

pytestmark = pytest.mark.bootstrap_profile


async def _profile(tmp_path, monkeypatch):
    root = tmp_path / "profile"
    root.mkdir(mode=0o700)
    settings = {
        "paths": {"data_dir": str(root)},
        "splash_screen": {"enabled": False},
    }
    assert await asyncio.to_thread(save_settings_to_cli_config, settings)
    data_dir = await asyncio.to_thread(get_user_data_dir)
    assert data_dir.is_relative_to(root)
    set_app_global(monkeypatch, "get_user_data_dir", lambda: data_dir)
    _deterministic_models_mount.__wrapped__(monkeypatch)
    return data_dir


async def _open(app):
    await _until(lambda: app._ui_ready, "initial app screen")
    await app.handle_screen_navigation(NavigateToScreen(TAB_LLM))
    window = await _until(
        lambda: next(iter(app.screen.query(lab.LLMManagementWindow)), None), "Lab route"
    )
    panel = await _until(
        lambda: next(iter(window.query(ui.LlamaCppComparisonPanel)), None),
        "comparison panel",
    )
    panel.collapsed = False
    await _until(
        lambda: panel.is_mounted and panel.panel_open, "visible comparison panel"
    )
    return window, window.query_one(LlamaCppSetupView), panel


async def _confirmation(app):
    return await _until(
        lambda: (
            app.screen
            if isinstance(app.screen, ConfirmationDialog)
            and app.screen.query("#confirm-button")
            else None
        ),
        "mounted comparison confirmation",
    )


async def _review(app, panel):
    review = panel.query_one("#llamacpp-comparison-start", Button)
    await _until(lambda: not review.disabled, "enabled Review comparison")
    review.press()
    return await _confirmation(app)


def _save_a(profile: LlamaCppLaunchProfileV1) -> None:
    profiles = LlamaCppProfileRepository()
    profiles.save(profile, expected_revision=profiles.load().revision)


async def _choose_arms(window, panel, profile, tuning_b):
    a = panel.query_one("#llamacpp-comparison-a", Select)
    await _until(
        lambda: profile.profile_id in a._legal_values, "saved profile in A picker"
    )
    a.value = profile.profile_id
    # B captures the current draft. Edits after Capture cannot change it.
    for field, value in asdict(tuning_b).items():
        window.query_one(f"#llamacpp-{field.replace('_', '-')}", Input).value = str(
            value
        )
    panel.query_one("#llamacpp-comparison-capture-b", Button).press()
    b = panel.query_one("#llamacpp-comparison-b", Select)
    await _until(lambda: b.selection == "draft", "frozen draft for B")
    window.query_one("#llamacpp-threads", Input).value = str(profile.tuning.threads)
    window.query_one("#llamacpp-batch-size", Input).value = str(
        profile.tuning.batch_size
    )


@pytest.mark.asyncio
async def test_lab_refuses_stale_confirmation_and_drops_late_results_on_departure(
    tmp_path, monkeypatch
):
    root = await _profile(tmp_path, monkeypatch)
    result = make_valid_comparison_result()
    runtime = RuntimeView(
        ref=result.runtime_ref,
        status="executable",
        build=result.runtime_build,
        flags=None,
        release_tag="b13144",
    )
    source = ui.ComparisonSource(runtime, result.model_ref, "Managed [stories]")
    monkeypatch.setattr(ui, "comparison_host_supported", lambda: True)
    monkeypatch.setattr(
        lab.LLMManagementWindow, "_llamacpp_comparison_selection", lambda _: source
    )
    a = LlamaCppLaunchProfileV1(str(uuid4()), "CPU [baseline]", result.a.profile.tuning)
    await asyncio.to_thread(_save_a, a)
    submitted = asyncio.Queue()
    finish = asyncio.Event()

    async def run(request, owner, submission, *, progress, publish):
        await submitted.put((request, submission))
        progress(ComparisonProgress(1, "A", "measuring"))
        await finish.wait()
        return ComparisonOutcome(
            code="workload_mismatch", reason="Workload evidence disagreed."
        )

    monkeypatch.setattr(ui, "run_comparison", run)
    app = _build_test_app(user_data_dir=root)
    async with app.run_test(size=(118, 38)) as pilot:
        window, _setup, panel = await _open(app)
        await _choose_arms(window, panel, a, result.b.profile.tuning)
        dialog = await _review(app, panel)
        assert "Managed [stories]" in dialog.message
        assert (
            "Profile differences" in dialog.message
            and "Logical batch" in dialog.message
        )
        assert "8 fresh launches in order AB / BA / BA / AB" in dialog.message
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        await pilot.press("escape")
        await _until(lambda: panel.panel_open, "Lab after dismiss")
        assert submitted.empty()

        serving = server_lifecycle.reserve_server_launch(app, "llamacpp")
        server_lifecycle.sync_current_llm_destination(app, "llamacpp")
        assert panel.query_one("#llamacpp-comparison-start", Button).disabled
        assert serving is not None
        assert server_lifecycle.release_server_claim(app, "llamacpp", serving)
        server_lifecycle.sync_current_llm_destination(app, "llamacpp")

        dialog = await _review(app, panel)
        old = source
        source = replace(
            source, model_ref=replace(source.model_ref, artifact_id="other-model")
        )
        dialog.query_one("#confirm-button", Button).press()
        await _until(
            lambda: "selection changed" in _text(panel, "#llamacpp-comparison-status"),
            "stale shared model rejected",
        )
        assert submitted.empty()
        assert server_lifecycle.current_server_claim(app, "llamacpp") is None
        source = old

        async def admitted():
            dialog = await _review(app, panel)
            dialog.query_one("#confirm-button", Button).press()
            async with asyncio.timeout(10):
                request, submission = await submitted.get()
            assert request.a.profile_id == a.profile_id
            assert request.b.profile_id is None
            assert request.b.tuning == result.b.profile.tuning
            assert (
                request.model_ref == result.model_ref
                and request.runtime_ref == runtime.ref
            )
            return submission

        await admitted()
        finish.set()
        await _until(
            lambda: (
                "Measurements unavailable"
                in _text(panel, "#llamacpp-comparison-status")
            ),
            "failure displayed without a delta",
        )
        assert _text(panel, "#llamacpp-comparison-result") == ""
        finish.clear()
        submission = await admitted()
        try:
            window.active_view = "ollama"
            await _until(
                submission.is_cancelled, "pane departure cancels the exact run"
            )
        finally:
            finish.set()
        await _until(
            lambda: server_lifecycle.current_server_claim(app, "llamacpp") is None,
            "failed run settled its claim",
        )
        window.active_view = "llama-cpp"
        await _until(lambda: panel.panel_open, "comparison pane re-entered")
        assert _text(panel, "#llamacpp-comparison-status") == ""
        assert not (await asyncio.to_thread(ComparisonRepository().list)).results


def _asset(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        pytest.fail(f"Set {name} for the native comparison gate", pytrace=False)
    return Path(value).resolve(strict=True)


@pytest.mark.asyncio
@pytest.mark.loopback_network
@pytest.mark.timeout(480)
@pytest.mark.skipif(
    os.environ.get("CHATBOOK_TEST_LLAMA_COMPARISON_LIVE") != "1",
    reason="opt in with CHATBOOK_TEST_LLAMA_COMPARISON_LIVE=1",
)
async def test_native_lab_compares_profiles_and_cancels(tmp_path, monkeypatch):
    """Run the reviewed eight-child protocol, cancel a live child and delete history."""
    assert comparison_host_supported() and (os.cpu_count() or 1) >= 4
    root = await _profile(tmp_path, monkeypatch)
    release = _release()
    archive = _asset("CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE")
    source = _asset("CHATBOOK_TEST_LLAMA_MODEL")
    assert _sha256(archive) == release.archive_sha256
    assert _sha256(source) == _MODEL_SHA

    async def local_archive(pin, destination, cancel, on_bytes):
        assert pin == release and not cancel.is_set()
        await asyncio.to_thread(shutil.copyfile, archive, destination)
        on_bytes(pin.archive_size)

    monkeypatch.setattr(
        llamacpp_runtime_install, "download_pinned_release", local_archive
    )
    runtimes = RuntimeRepository()
    runtime_ref = await asyncio.to_thread(
        llamacpp_runtime_install.RuntimeInstaller(runtimes).install_release,
        release.pin_id,
        Event(),
        lambda *_: None,
    )
    assert runtime_ref.fingerprint == release.fingerprint
    await asyncio.to_thread(
        runtimes.select_next, runtime_ref, expected_revision=runtimes.load().revision
    )
    checked = await asyncio.to_thread(
        probe_runtime,
        runtimes,
        runtime_ref,
        Event(),
        expected_revision=runtimes.load().revision,
    )
    assert checked.build == "b13144 (279ba5e94)"
    models = ModelArtifactService(root / "models" / "managed")
    model = await asyncio.to_thread(models.import_local_gguf, source)
    await asyncio.to_thread(models.activate, model.reference)
    monkeypatch.setattr(lab, "managed_service", lambda: models)
    tuning = make_valid_comparison_result().a.profile.tuning
    tuning = replace(tuning, context_size=512, threads=2, batch_size=64, ubatch_size=64)
    a = LlamaCppLaunchProfileV1(str(uuid4()), "CPU 2-thread [baseline]", tuning)
    await asyncio.to_thread(_save_a, a)
    history = ComparisonRepository()

    native_ready = llamacpp_comparison_owner._ComparisonChild.ready
    processes = []
    endpoints = set()
    credentials = set()
    cancel_child_ready = asyncio.Event()
    continue_child = asyncio.Event()

    async def observe_child(child, deadline):
        process = child.process
        assert process is not None
        processes.append(process)
        assert len(set(p.pid for p in processes)) == len(processes)
        assert all(p.poll() is not None for p in processes[:-1])
        assert process.poll() is None
        endpoints.add(child.base_url)
        credentials.add(child.credential)
        await native_ready(child, deadline)
        if len(processes) == 9:
            cancel_child_ready.set()
            await continue_child.wait()

    monkeypatch.setattr(
        llamacpp_comparison_owner._ComparisonChild, "ready", observe_child
    )

    app = _build_test_app(user_data_dir=root)
    old_defaults = app.app_config.get("api_settings", {}).get("llama_cpp", {}).copy()
    async with app.run_test(size=(128, 40)):
        window, setup, panel = await _open(app)
        runtime = setup.runtime_controls()
        await _until(
            lambda: (
                runtime.available_revision is not None
                and runtime.association_catalog.selected == runtime_ref
            ),
            "checked runtime restored in the Lab",
        )
        await _until(
            lambda: any(
                c.reference == model.reference for c in window._managed_gguf_choices
            ),
            "managed model inventory",
        )
        window.query_one("#llamacpp-gguf-source-mode", Select).value = "managed"
        window.query_one(
            "#llamacpp-gguf-managed-select", Select
        ).value = model.reference
        await _choose_arms(window, panel, a, replace(tuning, threads=4))
        before = await asyncio.to_thread(setup.repository.load)
        # Serving-only form values must never be used in the comparison.
        window.query_one(
            "#llamacpp-additional-args", Input
        ).value = "--api-key private-lab-token"
        dialog = await _review(app, panel)
        assert model.reference.artifact_id in dialog.message
        assert (
            checked.build in dialog.message
            and "private-lab-token" not in dialog.message
        )
        dialog.query_one("#confirm-button", Button).press()
        await _until(
            lambda: (
                "completed" in _text(panel, "#llamacpp-comparison-status").lower()
                or "unavailable" in _text(panel, "#llamacpp-comparison-status").lower()
            ),
            "eight real comparison launches",
            seconds=180,
        )
        assert "Result saved" in _text(panel, "#llamacpp-comparison-status"), _text(
            panel, "#llamacpp-comparison-status"
        )
        await _until(
            lambda: (
                "First-token latency" in _text(panel, "#llamacpp-comparison-result")
            ),
            "rendered median, range and delta",
        )
        catalog = await asyncio.to_thread(history.list)
        (result,) = catalog.results
        assert result.runtime_ref == runtime_ref and result.model_ref == model.reference
        assert result.model_sha256 == _MODEL_SHA
        assert result.a.profile.profile_id == a.profile_id
        assert (result.a.effective.threads, result.b.effective.threads) == (2, 4)
        assert (result.a.effective.threads_batch, result.b.effective.threads_batch) == (
            2,
            4,
        )
        assert result.a.effective.device == result.b.effective.device == "none"
        assert len(endpoints) == len(credentials) == len(processes) == 8
        assert tuple(s.arm for s in result.samples) == SAMPLE_ORDER
        for sample in result.samples:
            for completion in (sample.warmup, sample.measured):
                assert (
                    completion.prompt_tokens,
                    completion.generated_tokens,
                    completion.cached_tokens,
                ) == (79, 64, 0)
            measured = sample.measured
            assert min(measured.ttft_us, measured.prompt_us, measured.decode_us) > 0
        assert all(p.poll() is not None for p in processes)
        stored = (history.root / "results.json").read_text()
        for secret in (
            *endpoints,
            *credentials,
            "private-lab-token",
            str(source),
            str(root),
            "gardener labels",
        ):
            assert secret not in stored

        dialog = await _review(app, panel)
        dialog.query_one("#confirm-button", Button).press()
        try:
            async with asyncio.timeout(60):
                await cancel_child_ready.wait()
            claim = server_lifecycle.current_server_claim(app, "llamacpp")
            assert claim.purpose == "comparison"
            assert server_lifecycle.server_process(app, "llamacpp") is None
            assert setup.owner.snapshot().target is None
            assert window.query_one("#llamacpp-use-console", Button).disabled
            assert window.query_one("#llamacpp-qualify", Button).disabled
            assert window.query_one("#llamacpp-start-server-button", Button).disabled
            assert processes[-1].poll() is None
            panel.query_one("#llamacpp-comparison-cancel", Button).press()
            await _until(
                lambda: (
                    "Cancelling comparison"
                    in _text(panel, "#llamacpp-comparison-status")
                ),
                "explicit Cancel accepted",
            )
        finally:
            continue_child.set()
        await _until(
            lambda: server_lifecycle.current_server_claim(app, "llamacpp") is None,
            "exact child and claim settled on Cancel",
        )
        assert all(p.poll() is not None for p in processes)
        await _until(
            lambda: (
                "Comparison cancelled" in _text(panel, "#llamacpp-comparison-status")
            ),
            "settled cancellation shown",
        )
        assert not window.query_one("#llamacpp-start-server-button", Button).disabled
        assert (await asyncio.to_thread(history.list)).results == (result,)
        assert (await asyncio.to_thread(setup.repository.load)) == before
        assert (
            app.app_config.get("api_settings", {}).get("llama_cpp", {}) == old_defaults
        )
        assert not await asyncio.to_thread(
            runtimes.has_retained_server, include_serving=True
        )
        assert not await asyncio.to_thread(models.has_retained_local_server)
        lock = await asyncio.to_thread(ComparisonRunLock.acquire, exclusive=False)
        lock.close()

        # Exercise the ordinary serving entry point after comparison cleanup.
        port = _free_port()
        window.query_one("#llamacpp-port", Input).value = port
        window.query_one(
            "#llamacpp-additional-args", Input
        ).value = "--fit off --device none --offline"
        window.query_one("#llamacpp-start-server-button", Button).press()
        stop = window.query_one("#llamacpp-stop-server-button", Button)
        try:
            await _until(
                lambda: (
                    (target := setup.owner.snapshot().target) is not None
                    and target.base_url == f"http://127.0.0.1:{port}"
                ),
                "normal serving readiness after Cancel",
                seconds=45,
            )
            serving = server_lifecycle.current_server_claim(app, "llamacpp")
            serving_child = server_lifecycle.server_process(app, "llamacpp")
            assert serving.purpose == "serving" and serving._runtime_ref == runtime_ref
            assert serving_child is not None and serving_child.poll() is None
        finally:
            stop.press()
            await _until(
                lambda: server_lifecycle.current_server_claim(app, "llamacpp") is None,
                "normal serving child stopped",
            )
        assert serving_child.poll() is not None
        summary = result.summary()
        for key in ("ttft_ms", "prompt_tps", "decode_tps"):
            print(
                f"{key} A={getattr(summary.a, key)} B={getattr(summary.b, key)} B−A={getattr(summary.delta, key):+.3f}"
            )

    reopened = _build_test_app(user_data_dir=root)
    async with reopened.run_test(size=(105, 34)):
        _window, _setup, panel = await _open(reopened)
        saved = panel.query_one("#llamacpp-comparison-history", Select)
        await _until(
            lambda: not saved.disabled and result.result_id in saved._legal_values,
            "exact private result loaded in a fresh Lab",
        )
        saved.value = result.result_id
        await _until(
            lambda: "Decode throughput" in _text(panel, "#llamacpp-comparison-result"),
            "persisted metrics render",
        )
        panel.query_one("#llamacpp-comparison-delete", Button).press()
        dialog = await _confirmation(reopened)
        dialog.query_one("#confirm-button", Button).press()
        await _until(
            lambda: (
                "Result deleted" in _text(panel, "#llamacpp-comparison-history-status")
            ),
            "result deletion confirmed",
        )
        panel.query_one("#llamacpp-comparison-reload", Button).press()
        await _until(
            lambda: (
                "No saved comparisons"
                in _text(panel, "#llamacpp-comparison-history-status")
            ),
            "private history empty after reload",
        )
        assert (await asyncio.to_thread(history.list)).results == ()
