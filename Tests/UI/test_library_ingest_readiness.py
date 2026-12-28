"""Submission snapshots are checked before queue creation and fenced on edits."""

from types import SimpleNamespace

import pytest

from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

pytestmark = pytest.mark.bootstrap_profile


def _screen(backend="local"):
    queued, checks, notices = [], [], []
    form = SimpleNamespace(
        title="",
        author="",
        keywords="",
        analyze=False,
        chunk=False,
        chunk_size=1000,
        path="clip.mp4",
    )
    snapshot = {"audio_video": {"transcription_provider": "faster-whisper"}}
    screen = SimpleNamespace(
        app_instance=SimpleNamespace(
            submit_library_ingest_job=lambda **kwargs: queued.append(kwargs),
            _resolve_ingest_backend=lambda: backend,
            notify=lambda message, **kwargs: notices.append(message),
        ),
        _ingest_state=SimpleNamespace(form=form),
        _build_ingest_options_snapshot=lambda: snapshot,
        _safe_text=lambda value, **kwargs: value,
        _enqueue_library_ingest_snapshot=lambda kwargs, **_options: queued.append(
            kwargs
        ),
        _notify_library_ingest_warning=lambda message: notices.append(message),
        _library_external_submit_scope_id=None,
        _library_external_submit_generation=0,
        _set_library_external_status=lambda *args, **kwargs: None,
        _check_library_transcription_submission=lambda *args: checks.append(args),
        _library_external_backend_is_current=lambda: backend == "local",
        _invalidate_library_external_submission=lambda: None,
    )
    screen._do_submit_ingest = lambda *args, **kwargs: LibraryScreen._do_submit_ingest(
        screen, *args, **kwargs
    )
    return screen, queued, checks, notices


def test_local_submission_waits_for_selected_backend_readiness():
    screen, queued, checks, _ = _screen()
    screen._do_submit_ingest("clip.mp4")
    assert not queued
    assert len(checks) == 1


def test_server_submission_does_not_probe_local_transcription():
    screen, queued, checks, _ = _screen("server")
    screen._do_submit_ingest("clip.mp4")
    assert len(queued) == 1
    assert not checks


@pytest.mark.parametrize(
    "failure", [None, "Install the missing transcription package."]
)
def test_readiness_result_enqueues_only_success_and_keeps_failure_actionable(failure):
    screen, queued, checks, notices = _screen()
    screen._do_submit_ingest("clip.mp4")
    assert not queued
    LibraryScreen._apply_library_transcription_readiness(screen, *checks[0], failure)
    assert len(queued) == (failure is None)
    if failure:
        assert failure in notices
        assert screen._ingest_state.form.path == "clip.mp4"


def test_old_readiness_result_cannot_queue_after_a_new_submission_generation():
    screen, queued, checks, notices = _screen()
    screen._do_submit_ingest("clip.mp4")
    screen._library_external_submit_generation += 1
    LibraryScreen._apply_library_transcription_readiness(screen, *checks[0], None)
    assert not queued
    assert not notices


def test_changed_snapshot_cannot_queue_after_readiness_finishes():
    screen, queued, checks, _ = _screen()
    screen._do_submit_ingest("clip.mp4")
    screen._build_ingest_options_snapshot = lambda: {
        "audio_video": {"transcription_provider": "parakeet-onnx"}
    }
    LibraryScreen._apply_library_transcription_readiness(screen, *checks[0], None)
    assert not queued


@pytest.mark.parametrize("field", ["title", "author", "keywords"])
def test_unchanged_metadata_mount_echo_does_not_cancel_readiness(field):
    from tldw_chatbook.UI.Library_Modules.library_ingest_controller import (
        LibraryIngestController,
    )

    cancelled = []
    screen = SimpleNamespace(
        _library_ingest_form=SimpleNamespace(**{field: "existing metadata"}),
        _invalidate_library_external_submission=lambda: cancelled.append(True),
        _library_ingest_start_consent=None,
    )
    event = SimpleNamespace(value="existing metadata", stop=lambda: None)
    handler = getattr(LibraryIngestController, f"handle_library_ingest_{field}_changed")
    handler(screen, event)
    assert not cancelled
    event.value = "edited metadata"
    handler(screen, event)
    assert cancelled == [True]


def test_readiness_worker_uses_admission_scan_limit_and_skips_non_audio(monkeypatch):
    from tldw_chatbook.UI.Screens import library_screen as module
    from tldw_chatbook.Library import transcription_readiness as readiness

    screen, _, checks, _ = _screen()
    screen._do_submit_ingest("folder")
    scans, applied = [], []
    screen.app = SimpleNamespace(
        call_from_thread=lambda callback, *args: applied.append(args)
    )
    screen._apply_library_transcription_readiness = lambda *args: None
    monkeypatch.setattr(
        module, "get_current_worker", lambda: SimpleNamespace(is_cancelled=False)
    )
    monkeypatch.setattr(module, "get_cli_setting", lambda key, *args: 1700)
    monkeypatch.setattr(
        module,
        "analyze_path",
        lambda source, **kwargs: (
            scans.append(kwargs) or SimpleNamespace(type_groups={"generic": [source]})
        ),
    )
    monkeypatch.setattr(
        readiness,
        "check_transcription_readiness",
        lambda *args, **kwargs: pytest.fail("text imports must not probe STT"),
    )
    LibraryScreen._check_library_transcription_submission.__wrapped__(
        screen, *checks[0]
    )
    assert scans == [{"scan_limit": 1700, "probe_url": False}]
    assert applied[0][-1] is None


@pytest.mark.parametrize(
    "reason,message",
    [
        (
            "package_missing",
            "Install the selected runtime in Chatbook's Python environment.",
        ),
        ("model_missing", "Download the selected model files before retrying."),
        ("vad_missing", "Install the managed Silero VAD dependency before retrying."),
    ],
)
def test_worker_failure_reaches_visible_status_without_queueing(
    monkeypatch, reason, message
):
    from tldw_chatbook.UI.Screens import library_screen as module
    from tldw_chatbook.Library import transcription_readiness as readiness

    screen, queued, checks, notices = _screen()
    statuses = []
    screen._set_library_external_status = lambda value, **kwargs: statuses.append(value)
    screen.app = SimpleNamespace(
        call_from_thread=lambda callback, *args: callback(*args)
    )
    screen._apply_library_transcription_readiness = (
        lambda *args: LibraryScreen._apply_library_transcription_readiness(
            screen, *args
        )
    )
    monkeypatch.setattr(
        module, "get_current_worker", lambda: SimpleNamespace(is_cancelled=False)
    )
    monkeypatch.setattr(module, "get_cli_setting", lambda key, default=None: default)
    monkeypatch.setattr(
        module,
        "analyze_path",
        lambda *args, **kwargs: SimpleNamespace(
            type_groups={"audio_video": ["clip.mp4"]}
        ),
    )

    def unavailable(*args, **kwargs):
        raise readiness.TranscriptionReadinessError(reason, message)

    monkeypatch.setattr(readiness, "check_transcription_readiness", unavailable)
    screen._do_submit_ingest("clip.mp4")
    LibraryScreen._check_library_transcription_submission.__wrapped__(
        screen, *checks[0]
    )
    assert queued == []
    assert notices == [message]
    assert statuses[-1] == message
    assert screen._ingest_state.form.path == "clip.mp4"


@pytest.mark.asyncio
async def test_metadata_recompose_keeps_pending_readiness_alive():
    from Tests.UI.test_library_ingest_canvas import _CanvasHost
    from tldw_chatbook.Library.library_ingest_state import (
        LibraryIngestFormState,
        build_library_ingest_state,
    )
    from tldw_chatbook.UI.Library_Modules.library_ingest_controller import (
        LibraryIngestController,
    )
    from textual.widgets import Input

    form = LibraryIngestFormState(title="A title", author="An author", keywords="a,b")
    cancelled = []
    controller = SimpleNamespace(
        _library_ingest_form=form,
        _library_ingest_start_consent=None,
        _invalidate_library_external_submission=lambda: cancelled.append(True),
    )

    class Host(_CanvasHost):
        def on_input_changed(self, event):
            field = (event.input.id or "").removeprefix("library-ingest-")
            if field in {"title", "author", "keywords"}:
                getattr(
                    LibraryIngestController, f"handle_library_ingest_{field}_changed"
                )(controller, event)

    host = Host(build_library_ingest_state((), form=form))
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        host.refresh(recompose=True)
        await pilot.pause()
        assert not cancelled
        host.query_one("#library-ingest-title", Input).value = "Changed title"
        await pilot.pause()
        assert cancelled == [True]


@pytest.mark.asyncio
async def test_a_rebuilds_echo_of_its_rendered_form_never_reaches_the_screen():
    """TASK-41723: an ingest field's mount echo is not an edit, whenever it lands.

    Each rebuild of the canvas announces the path, title, author and keywords
    it was rendered with. In CI's push-to-dev Library shell job, a pre-check
    result's rebuild delivered that echo after Start's submit had cleared the
    form, and the screen took the submitted path and title back as edits. The
    canvas now stops its own echo, so no ordering can let one through.
    """
    from textual.widgets import Input

    from Tests.UI.test_library_ingest_canvas import _CanvasHost
    from Tests.UI.test_library_shell import _wait_for_condition
    from tldw_chatbook.Library.library_ingest_state import (
        LibraryIngestFormState,
        build_library_ingest_state,
    )

    fields = ("path", "title", "author", "keywords")
    form = LibraryIngestFormState(
        path="/tmp/tides.txt", title="Tides 101", author="Jane Doe", keywords="moon"
    )
    seen = []

    class Host(_CanvasHost):
        def on_input_changed(self, event):
            field = (event.input.id or "").removeprefix("library-ingest-")
            if field in fields:
                seen.append((field, event.value))

    host = Host(build_library_ingest_state((), form=form))
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        host.refresh(recompose=True)
        await pilot.pause()
        # Clear empties the path without a message; typing the same path
        # again is an edit, not an echo.
        path = host.query_one("#library-ingest-path", Input)
        with path.prevent(Input.Changed):
            path.value = ""
        path.value = "/tmp/tides.txt"
        # One edit per other field. A field's echo, had it got out, was posted
        # by the same Input before its edit, so it has arrived once the edit has.
        for field in fields[1:]:
            host.query_one(f"#library-ingest-{field}", Input).value = "edited"
        edits = [("path", "/tmp/tides.txt")] + [(f, "edited") for f in fields[1:]]
        await _wait_for_condition(
            pilot,
            lambda: all(edit in seen for edit in edits),
            message=lambda: f"The edits never arrived: {seen!r}",
        )
        assert seen == edits


@pytest.mark.asyncio
async def test_an_earlier_canvas_builds_echo_stays_dropped_after_a_later_build():
    """TASK-41723 review: the same canvas rebuilt twice (``sync_state``, then
    a submit's cleared form) must still drop the first build's echo when it
    is delivered after the second build has composed.
    """
    from textual.widgets import Input

    from Tests.UI.test_library_ingest_canvas import _CanvasHost
    from Tests.UI.test_library_shell import _wait_for_condition
    from tldw_chatbook.Library.library_ingest_state import (
        LibraryIngestFormState,
        build_library_ingest_state,
    )
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import LibraryIngestCanvas

    staged = build_library_ingest_state(
        (), form=LibraryIngestFormState(path="/tmp/tides.txt", title="Tides 101")
    )
    cleared = build_library_ingest_state((), form=LibraryIngestFormState())
    seen = []

    class Host(_CanvasHost):
        def on_input_changed(self, event):
            if (event.input.id or "").startswith("library-ingest-"):
                seen.append((event.input.id, event.value))

    host = Host(cleared)
    async with host.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        canvas = host.query_one(LibraryIngestCanvas)
        held: list[Input.Changed] = []
        post = Input.post_message

        def hold_form_echoes(self, message):
            # The first build's echoes, still in flight when the next one lands.
            if isinstance(message, Input.Changed) and (self.id or "").startswith(
                "library-ingest-"
            ):
                held.append(message)
                return True
            return post(self, message)

        Input.post_message = hold_form_echoes
        try:
            canvas.sync_state(staged)
            await _wait_for_condition(
                pilot,
                lambda: len(held) == 2,
                message=lambda: f"The first build's echoes never posted: {held!r}",
            )
        finally:
            Input.post_message = post
        first_path = canvas.query_one("#library-ingest-path", Input)
        canvas.sync_state(cleared)  # the submit's cleared form
        await _wait_for_condition(
            pilot,
            lambda: canvas.query_one("#library-ingest-path", Input) is not first_path,
            message="The second build never mounted.",
        )
        for message in held:
            canvas.post_message(message)
        await pilot.pause()
        await pilot.pause()
        assert seen == []


def test_restaging_same_source_and_options_fences_pending_readiness():
    from tldw_chatbook.UI.Library_Modules.library_ingest_controller import (
        LibraryIngestController,
    )

    screen, queued, checks, _ = _screen()
    screen._do_submit_ingest("clip.mp4")
    screen._library_ingest_form = screen._ingest_state.form
    screen._library_ingest_last_submission = SimpleNamespace(
        source="clip.mp4",
        title="Previous title",
        author="",
        keywords="",
        analyze=False,
        chunk=False,
        chunk_size=1000,
        type_options=screen._build_ingest_options_snapshot(),
    )
    screen._library_ingest_restage_discards_work = lambda: False
    screen._disarm_library_ingest_retry_confirm = lambda: None
    screen._invalidate_library_external_submission = (
        lambda: LibraryScreen._invalidate_library_external_submission(screen)
    )
    screen._clear_library_external_vad_progress = lambda: None
    screen._invalidate_library_ingest_preflight = lambda: None
    screen._refresh_library_ingest_canvas_preserving_context = lambda: None
    screen._trigger_library_ingest_preflight = lambda source: None
    screen._focus_library_ingest_path = lambda: None
    screen.call_after_refresh = lambda callback: None

    LibraryIngestController._restage_library_ingest_last_submission(screen)
    assert screen._ingest_state.form.title == "Previous title"
    LibraryScreen._apply_library_transcription_readiness(screen, *checks[0], None)
    assert not queued


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 40), (80, 24)])
async def test_effective_model_stays_visible_and_updates_before_start(size):
    from textual import on
    from textual.app import ComposeResult
    from textual.screen import Screen
    from textual.widgets import Select, Static
    from Tests.Library.test_transcription_readiness import _transcription_preview
    from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
    from tldw_chatbook.Widgets.Library.library_ingest_canvas import LibraryIngestCanvas

    initial = _transcription_preview(
        {"transcription_provider": "default"}, "distil-large-v3"
    )
    initial.form.expanded_type_groups.add("audio_video")

    class PreviewScreen(Screen):
        def __init__(self):
            super().__init__()
            self._ingest_state = SimpleNamespace(form=initial.form)
            from tldw_chatbook.UI.Screens.library_screen import LIBRARY_ROW_INGEST_MEDIA

            self._library_selected_row_id = LIBRARY_ROW_INGEST_MEDIA

        def compose(self) -> ComposeResult:
            yield LibraryIngestCanvas(initial)

        def _invalidate_library_external_submission(self):
            pass

        def _disarm_library_ingest_start_confirm(self):
            pass

        def _disarm_library_ingest_retry_confirm(self):
            pass

        def _update_library_ingest_fold_hint(self):
            pass

        def _build_library_ingest_state(self):
            return _transcription_preview(
                self._ingest_state.form.type_options["audio_video"], "distil-large-v3"
            )

        def _update_library_ingest_gate(self, state):
            LibraryScreen._update_library_ingest_gate(self, state)

        def _update_library_ingest_option_group(self, group):
            LibraryScreen._update_library_ingest_option_group(self, group)

        @on(LibraryIngestCanvas.OptionValueChanged)
        def option_changed(self, event):
            LibraryScreen.handle_library_ingest_option_value_changed(self, event)

    class Host(ConsolidatedCSSApp):
        CSS_PATH = [str(path) for path in APP_STYLESHEETS]

        def on_mount(self):
            self.push_screen(PreviewScreen())

    host = Host()
    from unittest.mock import patch

    with patch(
        "tldw_chatbook.Widgets.Library.library_ingest_canvas._is_installed",
        return_value=True,
    ):
        async with host.run_test(size=size) as pilot:
            await pilot.pause()
            summary = host.screen.query_one("#library-ingest-commit-summary", Static)
            assert summary.display
            assert "Faster Whisper · distil-large-v3 (Auto)" in str(summary.render())
            assert 0 < summary.region.bottom <= size[1]
            host.screen.query_one(
                "#opt-audio_video-transcription_provider", Select
            ).value = "faster-whisper"
            await pilot.pause()
            assert host.screen.query_one("#library-ingest-commit-summary") is summary
            assert "Faster Whisper · base" in str(summary.render())
            assert "distil-large-v3" not in str(summary.render())
            host.screen.query_one(
                "#opt-audio_video-transcription_model", Select
            ).value = "small.en"
            await pilot.pause()
            assert "Faster Whisper · small.en" in str(summary.render())
            host.screen.query_one(
                "#opt-audio_video-transcription_provider", Select
            ).value = "default"
            await pilot.pause()
            assert "Faster Whisper · distil-large-v3 (Auto)" in str(summary.render())
            assert "small.en" not in str(summary.render())


@pytest.mark.parametrize("provider", [None, "default", "faster-whisper"])
@pytest.mark.parametrize(
    "displayed_model", ["base", "distil-large-v3", "org/custom-whisper"]
)
def test_submission_keeps_displayed_model_after_config_default_changes(
    monkeypatch, provider, displayed_model
):
    from copy import deepcopy
    from tldw_chatbook.Local_Ingestion.stt_batch_routing import (
        resolve_batch_stt_model,
        resolve_batch_stt_route,
    )
    from tldw_chatbook.UI.Screens import library_screen as module
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook.app_ingest_queue import LibraryIngestQueueMixin

    screen, queued, checks, _ = _screen()
    options = {"transcription_provider": provider, "transcription_model": "small.en"}
    # The alias must not override Auto's captured model either.
    if provider != "faster-whisper":
        options["model"] = "large-v3"
    snapshot = {"audio_video": options}
    original = deepcopy(snapshot)
    screen._build_ingest_options_snapshot = lambda: snapshot
    screen._transcription_default_model = displayed_model
    # Exercise the real enqueue/persistence boundary, not just its queue payload.
    persisted = []
    screen._ingest_state.form.type_options = snapshot
    screen._library_ingest_registry = lambda: None
    screen._save_library_ingest_options = lambda settings: persisted.append(settings)
    screen._invalidate_library_ingest_preflight = lambda: None
    screen.refresh = lambda **kwargs: None
    screen.call_after_refresh = lambda callback: None
    screen._scroll_library_ingest_queue_into_view = lambda: None
    screen._enqueue_library_ingest_snapshot = lambda *args, **kwargs: (
        LibraryScreen._enqueue_library_ingest_snapshot(screen, *args, **kwargs)
    )
    screen.app = SimpleNamespace(
        call_from_thread=lambda callback, *args: callback(*args)
    )
    screen._apply_library_transcription_readiness = (
        lambda *args: LibraryScreen._apply_library_transcription_readiness(
            screen, *args
        )
    )
    monkeypatch.setattr(
        module, "get_current_worker", lambda: SimpleNamespace(is_cancelled=False)
    )
    # Simulate a config edit after the open screen captured its preview model.
    monkeypatch.setattr(
        module,
        "get_cli_setting",
        lambda key, default=None: (
            "large-v3" if key == "transcription.default_model" else default
        ),
    )
    monkeypatch.setattr(
        module,
        "analyze_path",
        lambda *args, **kwargs: SimpleNamespace(
            type_groups={"audio_video": ["clip.mp4"]}
        ),
    )
    admitted = []
    monkeypatch.setattr(
        readiness,
        "check_transcription_readiness",
        lambda options, **kwargs: (
            admitted.append(
                resolve_batch_stt_model(
                    resolve_batch_stt_route(
                        provider=options.get("transcription_provider"), language="en"
                    ),
                    selected_model=options.get("model")
                    or options.get("transcription_model"),
                    default_model=kwargs["default_model"],
                )
            )
        ),
    )
    screen._do_submit_ingest("clip.mp4")
    LibraryScreen._check_library_transcription_submission.__wrapped__(
        screen, *checks[0]
    )
    assert len(queued) == 1
    job = LibraryIngestJobRegistry().submit(
        source_path="clip.mp4",
        detected_type="video",
        chunk_enabled=False,
        perform_analysis=False,
        ingest_options=queued[0]["ingest_options"],
    )
    actual = LibraryIngestQueueMixin._ingest_job_options(
        SimpleNamespace(media_db=None), job
    )
    expected = "small.en" if provider == "faster-whisper" else displayed_model
    assert admitted == [expected]
    assert actual["transcription_model"] == expected
    assert snapshot == original
    assert persisted == [
        {"library.ingest_options.audio_video": original["audio_video"]}
    ]


def test_server_auto_submission_keeps_server_owned_model_selection():
    screen, queued, checks, _ = _screen("server")
    snapshot = {"audio_video": {"transcription_provider": "default"}}
    screen._build_ingest_options_snapshot = lambda: snapshot
    screen._transcription_default_model = "base"
    screen._do_submit_ingest("clip.mp4")
    assert queued[0]["ingest_options"] == snapshot
    assert not checks


@pytest.mark.parametrize("provider", ["default", "parakeet-mlx"])
def test_import_queues_the_configured_parakeet_mlx_engine_and_model(
    monkeypatch, provider
):
    """A chosen Parakeet engine reaches the job; later config edits do not."""
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook import app_ingest_queue
    from tldw_chatbook.UI.Screens import library_screen as module

    shown = "mlx-community/parakeet-tdt-0.6b-v3"
    config = {
        "transcription.default_provider": "parakeet-mlx",
        "transcription.parakeet_model": shown,
    }
    monkeypatch.setattr(
        module, "get_cli_setting", lambda key, *rest: config.get(key, rest[-1])
    )
    monkeypatch.setattr(
        "tldw_chatbook.config.get_cli_setting",
        lambda key, default=None: config.get(key, default),
    )
    payload = module._read_library_ingest_options_from_config()
    screen, queued, _checks, _ = _screen()
    # The gated Whisper field keeps its value; it must never reach Parakeet.
    snapshot = {
        "audio_video": {
            "transcription_provider": provider,
            "transcription_model": "base",
        }
    }
    screen._build_ingest_options_snapshot = lambda: snapshot
    screen._transcription_default_model = "base"
    screen._transcription_auto = payload["transcription_auto"]
    config["transcription.default_provider"] = "faster-whisper"
    config["transcription.parakeet_model"] = "mlx-community/other"

    screen._do_submit_ingest("clip.mp4", _readiness_checked=True)

    job = LibraryIngestJobRegistry().submit(
        source_path="clip.mp4",
        detected_type="video",
        chunk_enabled=False,
        perform_analysis=False,
        ingest_options=queued[0]["ingest_options"],
    )
    actual = app_ingest_queue.LibraryIngestQueueMixin._ingest_job_options(
        SimpleNamespace(media_db=None), job
    )
    assert actual["transcription_provider"] == "parakeet-mlx"
    assert actual["transcription_model"] == shown
    assert snapshot["audio_video"]["transcription_provider"] == provider


@pytest.mark.parametrize("ready", [True, False])
def test_a_job_queued_as_auto_uses_the_configured_engine_if_ready(monkeypatch, ready):
    from tldw_chatbook.Library import transcription_readiness as readiness
    from tldw_chatbook.Library.library_ingest_jobs import LibraryIngestJobRegistry
    from tldw_chatbook import app_ingest_queue

    def check(model):
        if not ready:
            raise readiness.TranscriptionReadinessError("model_missing", "not there")

    monkeypatch.setattr(readiness, "check_parakeet_mlx", check)

    config = {"transcription.default_provider": "parakeet-mlx"}
    for target in ("tldw_chatbook.config", "tldw_chatbook.app_ingest_queue"):
        monkeypatch.setattr(
            f"{target}.get_cli_setting",
            lambda key, default=None: config.get(key, default),
        )
    job = LibraryIngestJobRegistry().submit(
        source_path="clip.mp4",
        detected_type="video",
        chunk_enabled=False,
        perform_analysis=False,
        ingest_options={"audio_video": {}},
    )
    actual = app_ingest_queue.LibraryIngestQueueMixin._ingest_job_options(
        SimpleNamespace(media_db=None), job
    )
    if not ready:
        assert actual["transcription_provider"] == "faster-whisper"
        return
    assert actual["transcription_provider"] == "parakeet-mlx"
    assert actual["transcription_model"] == "mlx-community/parakeet-tdt-0.6b-v2"


def test_unroutable_audio_options_do_not_break_a_text_import():
    from tldw_chatbook.Library.transcription_readiness import freeze_audio_options

    options = {"language": 7}
    assert freeze_audio_options(SimpleNamespace(), options) == options


@pytest.mark.parametrize("group", ["audio_video", "pdf"])
def test_an_audio_pre_check_learns_whether_the_configured_engine_is_ready(
    monkeypatch, group
):
    from tldw_chatbook.Library import transcription_readiness as readiness

    def missing(model):
        raise readiness.TranscriptionReadinessError("model_missing", "not there")

    monkeypatch.setattr(readiness, "check_parakeet_mlx", missing)
    report = SimpleNamespace(type_groups={group: ["a"]})
    screen = SimpleNamespace(
        _transcription_auto={
            "default_provider": "parakeet-mlx",
            "parakeet_mlx_model": "m",
        }
    )
    assert readiness.note_auto_readiness(screen, report) is report
    ready = screen._transcription_auto.get("parakeet_mlx_ready")
    assert ready is (False if group == "audio_video" else None)
