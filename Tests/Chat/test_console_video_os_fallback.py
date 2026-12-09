"""The OS video fallback must actually call the launcher, and log if it fails.

TASK-32811.2. When ffmpeg/ffplay are absent, `_play_console_video` falls
back to opening the file with the host OS player through the injected
`open_video_with_os` seam. The review flagged the launcher call and its
error handling; this pins the call itself (not a stub of the helper) and
that a raising launcher is logged and surfaced, never swallowed silently.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_chatbook.UI.Console_Modules.video import ConsoleVideoController
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership


class _App:
    def __init__(self) -> None:
        self.audio_output = AudioOutputOwnership()
        self.notifications: list[tuple[str, str]] = []

    def notify(self, message, severity="information"):
        self.notifications.append((message, severity))

    def push_screen(self, *_a, **_k):  # pragma: no cover - not hit in fallback
        raise AssertionError("fallback must not push the in-app player")


def _controller_with_video(app, opened, video_path):
    message = SimpleNamespace(
        id="m1",
        video_metadata=SimpleNamespace(name="clip", container="mp4"),
    )
    store = SimpleNamespace(get_message=lambda _mid: message)

    controller = ConsoleVideoController(
        app_instance=app,
        sync_native_console_chat_ui=lambda: None,
        ensure_console_chat_store=lambda: store,
        wait_for_console_screen_result=lambda _s: None,
        open_video_with_os=opened,
        append_native_console_system_message=lambda *a, **k: None,
        default_console_session_settings=lambda: None,
        console_composer_or_none=lambda: None,
        clear_console_composer_draft=lambda: None,
    )
    # Resolve to a concrete existing path, and force the ffmpeg-absent branch.
    controller._ensure_console_video_store = lambda: SimpleNamespace(
        resolve_state=lambda *_a, **_k: ("ready", video_path)
    )
    controller._video_storage_message_id = lambda _m: "m1"
    return controller


@pytest.mark.asyncio
async def test_the_fallback_calls_the_os_launcher(tmp_path, monkeypatch):
    import tldw_chatbook.Media_Playback.player_pipeline as pipeline
    monkeypatch.setattr(
        pipeline, "playback_tools_available", lambda: (False, "install ffmpeg")
    )
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"\x00")
    opened: list[Path] = []
    app = _App()
    controller = _controller_with_video(app, opened.append, video_path)

    await controller._play_console_video("m1")

    assert opened == [video_path], "the OS launcher was not called"
    assert app.audio_output.handoff_epoch is not None


def test_actual_bound_screen_opener_invokes_windows_shell(monkeypatch, tmp_path):
    import os
    import sys
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    path = tmp_path / "movie.mp4"
    path.touch()
    opened = []
    screen = ChatScreen.__new__(ChatScreen)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "startfile", opened.append, raising=False)
    screen._open_video_with_os(path)
    assert opened == [str(path)]


@pytest.mark.asyncio
async def test_a_failing_launcher_is_logged_and_surfaced_not_swallowed(
    tmp_path, monkeypatch
):
    import tldw_chatbook.Media_Playback.player_pipeline as pipeline
    monkeypatch.setattr(
        pipeline, "playback_tools_available", lambda: (False, "install ffmpeg")
    )
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"\x00")

    def boom(_path):
        raise OSError("no player")

    app = _App()
    controller = _controller_with_video(app, boom, video_path)

    # Must not raise out of the handler.
    await controller._play_console_video("m1")

    # The failure is surfaced to the user, not silently dropped.
    assert any(sev == "error" for _msg, sev in app.notifications), (
        f"a failed launch was swallowed: {app.notifications}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("platform,audio,external", [
    ("win32", True, True), ("win32", False, False), ("linux", True, False),
])
async def test_console_chooses_working_video_route(tmp_path, monkeypatch, platform, audio, external):
    from unittest.mock import AsyncMock, Mock
    from tldw_chatbook.Media_Playback import player_pipeline as pipeline
    from tldw_chatbook.UI.Console_Modules import video

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fixture")
    app = _App()
    app.push_screen = Mock()
    opened = []
    controller = _controller_with_video(app, opened.append, clip)
    monkeypatch.setattr(video, "sys", SimpleNamespace(platform=platform), raising=False)
    monkeypatch.setattr(pipeline, "playback_tools_available", lambda: (True, ""))
    probe = pipeline.PlayerProbe(64, 48, 1.0, audio)
    inspect_clip = Mock(return_value=probe)
    monkeypatch.setattr(pipeline, "probe_file", inspect_clip)
    player = AsyncMock()
    monkeypatch.setattr(pipeline, "open_external_ffplay", player, raising=False)

    await controller._play_console_video("m1")

    if external:
        player.assert_awaited_once_with(clip)
        app.push_screen.assert_not_called()
        assert any("ffplay" in message for message, _ in app.notifications)
    else:
        player.assert_not_awaited()
        app.push_screen.assert_called_once()
    assert inspect_clip.call_count == int(platform == "win32")
    assert opened == []


def test_chat_screen_os_launcher_is_callable_from_a_screen_instance(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen
    import os
    import shutil
    import subprocess
    import sys

    launch = Mock()
    if sys.platform == "win32":
        monkeypatch.setattr(os, "startfile", launch)
    else:
        monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}")
        monkeypatch.setattr(subprocess, "Popen", launch)
    screen = object.__new__(ChatScreen)
    screen._open_video_with_os(tmp_path / "clip.mp4")
    launch.assert_called_once()


@pytest.mark.asyncio
async def test_windows_external_ffplay_uses_controlled_audio_ownership(
    tmp_path, monkeypatch
):
    import asyncio
    from unittest.mock import Mock
    from tldw_chatbook.Media_Playback import player_pipeline as pipeline
    from tldw_chatbook.UI.Console_Modules import video

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fixture")
    app = _App()
    app.push_screen = Mock()
    opened = []
    controller = _controller_with_video(app, opened.append, clip)

    retired_prior = False

    async def retire_prior():
        nonlocal retired_prior
        retired_prior = True
        prior_lease.release()
        return True

    prior_lease = await app.audio_output.acquire("speaker", retire_prior)

    class _FakeFfplayProc:
        def __init__(self) -> None:
            self.returncode = None
            self.terminated = False
            self._done: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 0
            if not self._done.done():
                self._done.set_result(0)

        async def wait(self) -> int:
            return await self._done

    fake_proc = _FakeFfplayProc()

    async def fake_open(path):
        assert path == clip
        return fake_proc

    monkeypatch.setattr(video, "sys", SimpleNamespace(platform="win32"), raising=False)
    monkeypatch.setattr(pipeline, "playback_tools_available", lambda: (True, ""))
    monkeypatch.setattr(
        pipeline, "probe_file", lambda _p: pipeline.PlayerProbe(64, 48, 1.0, True)
    )
    monkeypatch.setattr(pipeline, "open_external_ffplay", fake_open, raising=False)

    await controller._play_console_video("m1")

    assert retired_prior is True
    assert app.audio_output._slot is not None
    assert not fake_proc.terminated
    assert any("ffplay" in message for message, _ in app.notifications)

    # A subsequent audio owner retires and terminates the standalone ffplay process.
    next_lease = await app.audio_output.acquire(
        "next", lambda: asyncio.sleep(0, result=True)
    )
    assert fake_proc.terminated is True
    next_lease.release()


@pytest.mark.asyncio
async def test_late_os_acceptance_after_revocation_requires_confirmation_before_in_app_output(
    tmp_path,
):
    import asyncio
    import threading
    from tldw_chatbook.UI.Console_Modules.video import _delegate_video
    from tldw_chatbook.TTS.audio_output_ownership import OutputHandoffRequired

    app = _App()
    host = app.audio_output
    path = tmp_path / "video.mp4"
    path.touch()
    entered, finish = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def open_os(_):
        loop.call_soon_threadsafe(entered.set)
        assert finish.wait(3)

    task = asyncio.create_task(
        _delegate_video(app, host.begin_intent(), path, open_os, lambda: True)
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        takeover = asyncio.create_task(
            host.acquire("speaker", lambda: asyncio.sleep(0, result=True))
        )
        await asyncio.sleep(0)
        assert not takeover.done()
        finish.set()
        assert await task
        with pytest.raises(OutputHandoffRequired) as refusal:
            await takeover
        assert host.handoff_epoch is refusal.value.epoch
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_missing_posix_opener_refuses_before_process_birth_and_keeps_local_audio_available(
    tmp_path, monkeypatch
):
    import asyncio
    import shutil
    import subprocess
    import sys
    from tldw_chatbook.Media_Playback import player_pipeline
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    file = tmp_path / "clip.mp4"
    file.touch()
    app = _App()
    screen = ChatScreen.__new__(ChatScreen)
    controller = _controller_with_video(app, screen._open_video_with_os, file)
    from tldw_chatbook.UI.Console_Modules.video import resolve_external_video_opener

    controller._preflight_external_video = resolve_external_video_opener
    monkeypatch.setattr(
        player_pipeline, "playback_tools_available", lambda: (False, "missing")
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    attempted = []

    def unexpected(*args, **kwargs):
        attempted.append(True)
        raise FileNotFoundError()

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    prior = await app.audio_output.acquire(
        "already playing", lambda: asyncio.sleep(0, result=True)
    )
    await controller._play_console_video("m1")
    assert prior.is_current()
    assert not attempted and app.audio_output.handoff_epoch is None
    assert (
        await app.audio_output.acquire("local", lambda: asyncio.sleep(0, result=True))
    ).is_current()


@pytest.mark.asyncio
@pytest.mark.parametrize("concrete_exec", [True, False])
async def test_exec_refusal_releases_only_at_concrete_posix_launcher(
    tmp_path, monkeypatch, concrete_exec
):
    import errno
    import shutil
    import subprocess
    import sys
    from tldw_chatbook.Media_Playback import player_pipeline
    from tldw_chatbook.TTS.audio_output_ownership import OutputBlocked
    from tldw_chatbook.UI.Console_Modules.video import resolve_external_video_opener
    from tldw_chatbook.UI.Screens.chat_screen import ChatScreen

    video = tmp_path / "video.mp4"
    video.touch()
    app = _App()
    calls = []

    def refused(command):
        calls.append(command)
        raise FileNotFoundError(errno.ENOENT, "missing interpreter")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/xdg-open")
    monkeypatch.setattr(subprocess, "Popen", refused)
    monkeypatch.setattr(
        player_pipeline, "playback_tools_available", lambda: (False, "missing")
    )
    opener = ChatScreen._open_video_with_os if concrete_exec else refused
    controller = _controller_with_video(app, opener, video)
    controller._preflight_external_video = resolve_external_video_opener
    await controller._play_console_video("m1")
    assert calls == ([["/usr/bin/xdg-open", str(video)]] if concrete_exec else [video])
    assert app.audio_output.handoff_epoch is None

    async def retired():
        return True

    if concrete_exec:
        assert (await app.audio_output.acquire("local", retired)).is_current()
    else:
        with pytest.raises(OutputBlocked):
            await app.audio_output.acquire("local", retired)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["session", "visit"])
async def test_stale_stream_resolution_cannot_open_another_chat(monkeypatch, change):
    import asyncio
    import threading
    from tldw_chatbook.Media_Playback import stream_resolve

    app = _App()
    pushed = []
    app.push_screen = pushed.append
    ctrl = _controller_with_video(app, lambda _: None, None)
    store = SimpleNamespace(active_session_id="a", active_session_epoch=lambda: 1)
    ctrl._ensure_console_chat_store = lambda: store
    visit = [1]
    ctrl._playback_visit = lambda: visit[0]
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def resolve(_):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        return SimpleNamespace(final_url="fixture", seekable=False)

    monkeypatch.setattr(stream_resolve, "resolve_stream_url", resolve)
    task = asyncio.create_task(
        ctrl._console_command_stream_video(SimpleNamespace(args="fixture"))
    )
    try:
        await asyncio.wait_for(started.wait(), 1)
        if change == "session":
            store.active_session_id = "b"
        else:
            visit[0] += 1
        release.set()
        await task
        assert not pushed and app.audio_output.owner is None
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
