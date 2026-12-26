"""
Test cases for TTS improvements
"""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Tests.TTS.owned_output_fakes import ConsoleFilePlayer, wait_for_condition
from tldw_chatbook.TTS import audio_output_runs
from tldw_chatbook.TTS.audio_output_ownership import AudioOutputOwnership
from tldw_chatbook.Event_Handlers.TTS_Events import tts_events as tts_events_module
from tldw_chatbook.TTS.adapter_registry import TTSAdapterRegistry
from tldw_chatbook.TTS.adapter_types import ProgressSink, TTSProgress
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.legacy_bridge import (
    LEGACY_ROUTES,
    LegacyBackendHost,
    LegacyTTSAdapter,
    legacy_provider_specs,
)
from tldw_chatbook.TTS.preferences import TTSPreferencesSnapshot
from tldw_chatbook.TTS.TTS_Generation import TTSService

try:
    from tldw_chatbook.Event_Handlers.TTS_Events.tts_events import (
        TTSEventHandler,
        TTSRequestEvent,
        TTSCompleteEvent,
        TTSPlaybackEvent,
        TTSProgressEvent,
        play_audio_file,
        CostTracker,
    )
except ImportError:
    # Fallback imports if classes don't exist
    TTSEventHandler = None
    TTSRequestEvent = None
    TTSCompleteEvent = None
    TTSPlaybackEvent = None
    TTSProgressEvent = None
    play_audio_file = None
    CostTracker = None
try:
    from tldw_chatbook.TTS.audio_player import SimpleAudioPlayer, PlaybackState
except ImportError:
    SimpleAudioPlayer = None
    PlaybackState = None

if CostTracker is None:

    class CostTracker:
        pass

# cost_tracker module doesn't exist, create mock classes


class TTSProvider:
    pass


class TestTTSEventHandler:
    """Test TTS event handler improvements"""

    @pytest.fixture
    def handler(self):
        """Create a test handler"""

        class TestHandler(TTSEventHandler):
            def __init__(self):
                super().__init__()
                self.messages = []
                self.app = SimpleNamespace(audio_output=AudioOutputOwnership())

            async def post_message(self, message):
                self.messages.append(message)

            def notify(self, message, severity="info"):
                pass

        return TestHandler()

    @pytest.mark.asyncio
    async def test_cooldown_cleanup(self, handler):
        """Test that cooldown dictionary is cleaned up"""
        # Add some old entries
        old_time = asyncio.get_event_loop().time() - 400  # More than 5 minutes ago
        handler._request_cooldown["old_message"] = old_time
        handler._request_cooldown["recent_message"] = asyncio.get_event_loop().time()

        # Trigger cleanup
        handler._cleanup_cooldown_dict(asyncio.get_event_loop().time())

        # Old entry should be removed
        assert "old_message" not in handler._request_cooldown
        assert "recent_message" in handler._request_cooldown

    @pytest.mark.asyncio
    async def test_cooldown_max_entries(self, handler):
        """Test that cooldown dictionary respects max entries"""
        # Fill up with max entries
        base_time = asyncio.get_event_loop().time()
        for i in range(handler.MAX_COOLDOWN_ENTRIES + 100):
            handler._request_cooldown[f"msg_{i}"] = base_time + i

        # Create a request that triggers cleanup
        event = TTSRequestEvent("Test text", "msg_new")
        with patch.object(handler, "_tts_service", None):
            await handler.handle_tts_request(event)

        # Should have removed oldest entries
        assert len(handler._request_cooldown) <= handler.MAX_COOLDOWN_ENTRIES
        # Oldest entries should be gone
        assert "msg_0" not in handler._request_cooldown

    @pytest.mark.asyncio
    async def test_initialize_tts_retrieves_only_the_bound_service(
        self,
        handler,
        monkeypatch,
    ):
        service = object()
        get_service = AsyncMock(return_value=service)
        get_setting = MagicMock(
            side_effect=AssertionError(
                "Console initialization must not read a second preference snapshot"
            )
        )
        monkeypatch.setattr(tts_events_module, "get_tts_service", get_service)
        monkeypatch.setattr(
            tts_events_module,
            "get_cli_setting",
            get_setting,
            raising=False,
        )

        await handler.initialize_tts()

        get_service.assert_awaited_once_with()
        get_setting.assert_not_called()
        assert handler._tts_service is service
        assert not hasattr(handler, "_tts_config")

    @pytest.mark.asyncio
    async def test_progress_events(self, handler):
        """Test that progress events are sent during generation"""
        chunks = [b"chunk1", b"chunk2", b"chunk3", b"chunk4", b"chunk5"]

        async def mock_stream() -> AsyncIterator[bytes]:
            for chunk in chunks:
                yield chunk

        class Response:
            provider_id = "openai"
            model_id = "tts-1"
            audio_format = "mp3"
            content_type = "audio/mpeg"
            metadata = {}

            def __init__(self):
                self.byte_stream = mock_stream()
                self.close_calls = 0

            async def aclose(self):
                self.close_calls += 1
                await self.byte_stream.aclose()

        response = Response()

        class Service:
            def __init__(self):
                self.calls = []

            def preferences_snapshot(self):
                return SimpleNamespace(provider_id="openai")

            async def synthesize_default(
                self,
                *,
                text,
                voice_override=None,
                response_format_override=None,
                progress_sink=None,
            ):
                self.calls.append((text, voice_override, progress_sink))
                if progress_sink is not None:
                    await progress_sink(
                        TTSProgress(status="Generating audio", fraction=0.5)
                    )
                return response

            async def generate_audio_stream(self, *_args, **_kwargs):
                raise AssertionError("Console must use synthesize_default")
                yield b""  # pragma: no cover

        service = Service()
        handler._tts_service = service

        generated_path = None
        try:
            # Generate TTS
            await handler._generate_tts("Test text", "test_msg", "alloy")
            generated_path = handler._audio_files["test_msg"]

            # Check for progress events
            progress_events = [
                m for m in handler.messages if isinstance(m, TTSProgressEvent)
            ]
            assert len(progress_events) >= 2  # At least initial and final
            assert progress_events[0].progress == 0.0
            assert progress_events[-1].progress == 1.0
            assert progress_events[-1].status == "Audio generation complete"
            assert service.calls == [("Test text", "alloy", service.calls[0][2])]
            assert response.close_calls == 1
        finally:
            await handler.cleanup_tts_resources()

        assert handler._audio_files == {}
        assert generated_path is not None
        assert not generated_path.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "provider_id",
            "configured_model",
            "configured_format",
            "expected_model",
            "expected_format",
            "expected_internal_id",
        ),
        (
            (
                "openai",
                "tts-1-hd",
                "opus",
                "tts-1-hd",
                "opus",
                "openai_official_tts-1-hd",
            ),
            (
                "elevenlabs",
                "eleven_multilingual_v2",
                "wav",
                "eleven_multilingual_v2",
                "wav",
                "elevenlabs_eleven_multilingual_v2",
            ),
            (
                "kokoro",
                "kokoro",
                "mp3",
                "kokoro",
                "mp3",
                "local_kokoro_default_onnx",
            ),
            (
                "chatterbox",
                "chatterbox",
                "mp3",
                "chatterbox",
                "mp3",
                "local_chatterbox_default",
            ),
            (
                "higgs",
                "higgs-audio-v2",
                "wav",
                "higgs-audio-v2",
                "wav",
                "local_higgs_v2",
            ),
            (
                "alltalk",
                "alltalk",
                "mp3",
                "alltalk",
                "mp3",
                "alltalk_default",
            ),
        ),
    )
    async def test_console_retained_provider_defaults_use_legacy_adapter(
        self,
        handler,
        monkeypatch,
        provider_id,
        configured_model,
        configured_format,
        expected_model,
        expected_format,
        expected_internal_id,
    ):
        captured: list[tuple[str, OpenAISpeechRequest]] = []

        def capture_generate(
            _host: LegacyBackendHost,
            internal_model_id: str,
            request: OpenAISpeechRequest,
            progress_sink: ProgressSink | None,
        ) -> AsyncIterator[bytes]:
            async def audio() -> AsyncIterator[bytes]:
                if progress_sink is not None:
                    await progress_sink(
                        TTSProgress(status="Generating audio", fraction=0.5)
                    )
                yield b"legacy-"
                yield provider_id.encode()

            captured.append((internal_model_id, request))
            return audio()

        monkeypatch.setattr(LegacyBackendHost, "generate", capture_generate)
        registry = TTSAdapterRegistry(
            specs=legacy_provider_specs(
                {},
                manager_factory=lambda _provider, _config: pytest.fail(
                    "Console request must stop at LegacyTTSAdapter"
                ),
            ),
            aliases={},
        )
        service = TTSService(
            registry,
            preferences_snapshot=TTSPreferencesSnapshot(
                provider_id=provider_id,
                model_mode="exact",
                model_id=configured_model,
                voice_mode="exact",
                voice_id="Voice/Case",
                response_format=configured_format,
                speed=1.25,
            ),
        )
        handler._tts_service = service
        artifact = None
        try:
            await handler._generate_tts(
                "Character response",
                f"legacy-{provider_id}",
                None,
            )
            completion = next(
                message
                for message in handler.messages
                if isinstance(message, TTSCompleteEvent)
            )
            artifact = completion.audio_file
            active = registry._slots[provider_id].active

            assert active is not None
            assert isinstance(active.adapter, LegacyTTSAdapter)
            assert LEGACY_ROUTES[expected_internal_id] == provider_id
            assert captured == [
                (
                    expected_internal_id,
                    OpenAISpeechRequest(
                        model=expected_model,
                        input="Character response",
                        voice="Voice/Case",
                        response_format=expected_format,
                        speed=1.25,
                    ),
                )
            ]
            assert artifact is not None
            assert artifact.suffix == f".{expected_format}"
            assert artifact.read_bytes() == b"legacy-" + provider_id.encode()
            progress_events = [
                message
                for message in handler.messages
                if isinstance(message, TTSProgressEvent)
            ]
            assert progress_events[0].progress == 0.0
            assert progress_events[-1].progress == 1.0
        finally:
            await handler.cleanup_tts_resources()
            await service.close()
            await service.wait_closed()

        assert artifact is not None
        assert not artifact.exists()

    def test_per_message_export_surface_stays_retired(self, handler):
        """The TTSExportEvent path was retired, not just left unwired.

        task-16837: `TTSExportEvent` was never constructed or posted in
        production, and `TTSEventHandler` is a plain class (no MessagePump
        name-dispatch), so `on_tts_export_event` was unreachable by
        construction. The export half -- event, both handlers, the
        `_exporting_audio_refcounts` claim machinery, and the shutdown
        sweep's claim snapshot/union -- was deleted. The user-reachable
        audio export lives on the Speech playground path
        (`UI/Speech/speech_playback_mixin.py::_export_audio` /
        `_handle_audio_export`, driven by `#audio-export-btn`); the
        `STTSEventHandler` export method this docstring once cited was
        itself orphaned and removed in task-19043. This pin keeps the dead
        surface from being reintroduced without a real dispatch path and
        the concurrency review (F6/F4 of the task-16199 review) it would
        then owe.
        """
        assert not hasattr(tts_events_module, "TTSExportEvent")
        assert not hasattr(handler, "handle_tts_export")
        assert not hasattr(handler, "on_tts_export_event")
        assert not hasattr(handler, "_exporting_audio_refcounts")

    @pytest.mark.asyncio
    async def test_audio_cleanup_keeps_ownership_until_secure_delete_succeeds(
        self,
        handler,
        tmp_path,
        monkeypatch,
    ):
        test_audio = tmp_path / "retry-cleanup.wav"
        test_audio.write_bytes(b"audio")
        handler._audio_files["msg-retry"] = test_audio
        delete_results = iter((False, True))

        def delete(path):
            assert Path(path) == test_audio
            result = next(delete_results)
            if result:
                test_audio.unlink()
            return result

        monkeypatch.setattr(tts_events_module, "secure_delete_file", delete)

        await handler._cleanup_audio_file("msg-retry")
        assert handler._audio_files == {"msg-retry": test_audio}
        assert test_audio.exists()

        await handler._cleanup_audio_file("msg-retry")
        assert handler._audio_files == {}
        assert not test_audio.exists()

    @pytest.fixture
    def private_players(self, monkeypatch):
        players = []

        def create():
            player = ConsoleFilePlayer(PlaybackState.PLAYING)
            players.append(player)
            return player

        monkeypatch.setattr(audio_output_runs, "SimpleAudioPlayer", create)
        return players

    async def play(self, handler, message_id, path):
        path.write_bytes(b"clip")
        handler._audio_files[message_id] = path
        accepted = asyncio.get_running_loop().create_future()
        await handler.handle_tts_playback(
            TTSPlaybackEvent("play", message_id, outcome_callback=accepted.set_result)
        )
        assert await asyncio.wait_for(accepted, 2)

    @pytest.mark.asyncio
    async def test_stop_action_stops_playback_when_message_is_current(
        self, handler, tmp_path, private_players
    ):
        path = tmp_path / "clip.mp3"
        await self.play(handler, "msg", path)
        await handler.handle_tts_playback(TTSPlaybackEvent("stop", "msg"))
        (player,) = private_players
        assert player.stops == [player.token]
        await wait_for_condition(lambda: "msg" not in handler._audio_files)
        await handler.cleanup_tts_resources()

    @pytest.mark.asyncio
    async def test_stop_after_cache_cleanup_targets_original_native_attempt(
        self, handler, tmp_path, private_players
    ):
        path = tmp_path / "clip.mp3"
        await self.play(handler, "msg", path)
        await handler._cleanup_audio_file("msg")
        assert path.exists()  # the exact player still owns its file
        handler._audio_files.pop("msg")  # simulate external cache eviction
        await handler.handle_tts_playback(TTSPlaybackEvent("stop", "msg"))
        (player,) = private_players
        assert player.stops == [player.token]
        await handler.cleanup_tts_resources()

    @pytest.mark.asyncio
    async def test_stop_action_does_not_stop_unrelated_playing_message(
        self, handler, tmp_path, private_players
    ):
        path = tmp_path / "a.mp3"
        path.write_bytes(b"cache")
        handler._audio_files["a"] = path
        await self.play(handler, "b", tmp_path / "b.mp3")
        await handler.handle_tts_playback(TTSPlaybackEvent("stop", "a"))
        (player,) = private_players
        assert not player.stops and "b" in handler._audio_files
        assert "a" not in handler._audio_files
        await handler.cleanup_tts_resources()

    @pytest.mark.asyncio
    async def test_stop_action_safe_when_nothing_cached(self, handler, private_players):
        await handler.handle_tts_playback(TTSPlaybackEvent("stop", "missing"))
        assert not private_players

    @pytest.mark.asyncio
    async def test_play_path_tracks_only_a_single_slot_no_growth(
        self, handler, tmp_path, private_players
    ):
        for index in range(5):
            await self.play(handler, str(index), tmp_path / f"{index}.mp3")
        await wait_for_condition(lambda: len(handler._speech_outputs) == 1)
        (current,) = handler._speech_outputs
        assert current.message_id == "4" and current.run.lease.is_current()
        assert all(p.stops == [p.token] for p in private_players[:-1])
        assert not private_players[-1].stops
        await handler.cleanup_tts_resources()

    @pytest.mark.asyncio
    async def test_shutdown_sweep_still_deletes_cached_and_retry_artifacts(
        self, handler, tmp_path
    ):
        """Retiring the export claims must not soften the sweep itself.

        task-16837 removed the claim snapshot/union/skip branches from
        `cleanup_tts_resources` (they guarded exports that could never be
        posted). This pins the surviving contract: the sweep still
        secure-deletes every cached artifact and every retry-set path.
        """
        cached_audio = tmp_path / "cached.mp3"
        cached_audio.write_bytes(b"cached audio")
        handler._audio_files["msg-cached"] = cached_audio

        retry_audio = tmp_path / "retry.mp3"
        retry_audio.write_bytes(b"retry audio")
        handler._artifact_cleanup_retry.add(retry_audio)

        await asyncio.wait_for(handler.cleanup_tts_resources(), timeout=10)

        assert not cached_audio.exists()
        assert not retry_audio.exists()
        assert handler._audio_files == {}
        assert handler._artifact_cleanup_retry == set()


class TestAudioPlayer:
    """Test audio player improvements"""

    @pytest.fixture
    def player(self, monkeypatch):
        """An observable file child on all hosts, without launching a media app."""
        import sys
        from threading import Event

        from tldw_chatbook.TTS import audio_player

        exited = Event()
        child = MagicMock()
        child.poll.side_effect = lambda: 0 if exited.is_set() else None
        child.terminate.side_effect = exited.set
        child.kill.side_effect = exited.set

        def wait(timeout=None):
            assert exited.wait(timeout if timeout is not None else 3)
            return 0

        child.wait.side_effect = wait
        monkeypatch.setattr(audio_player.platform, "system", lambda: "Linux")
        monkeypatch.setattr(
            audio_player.shutil,
            "which",
            lambda name: sys.executable if name == "aplay" else None,
        )
        monkeypatch.setattr(
            audio_player.subprocess, "Popen", lambda *args, **kwargs: child
        )
        yield SimpleAudioPlayer()
        exited.set()

    def test_play_stop(self, player, tmp_path):
        """Test play and stop functionality"""
        # Create test audio file
        test_file = tmp_path / "test.wav"
        test_file.write_bytes(b"RIFF" + b"\x00" * 40)  # Minimal WAV header

        # Test play
        if player._player_cmd:  # Only test if player is available
            assert player.play(test_file)
            assert player.get_state() == PlaybackState.PLAYING

            # Test stop
            assert player.stop()
            assert player.get_state() == PlaybackState.IDLE
        else:
            # No player available on this system
            assert not player.play(test_file)

    def test_state_tracking(self, player):
        """Test state tracking"""
        assert player.get_state() == PlaybackState.IDLE
        assert not player.is_playing()

    def test_get_current_file_tracks_loaded_clip(self, player, tmp_path):
        """task-559 unit 2: exposes which file is currently loaded so a
        caller can decide whether a stop request actually applies to it."""
        test_file = tmp_path / "test.wav"
        test_file.write_bytes(b"RIFF" + b"\x00" * 40)  # Minimal WAV header

        assert player.get_current_file() is None

        if player._player_cmd:  # Only test if a player is available
            assert player.play(test_file)
            assert player.get_current_file() == test_file

            assert player.stop()
            assert player.get_current_file() is None


class TestCostTracker:
    """Test cost tracking functionality"""

    @pytest.fixture
    def tracker(self, tmp_path):
        """Create test tracker with temporary database"""
        db_path = tmp_path / "test_usage.db"
        return CostTracker(db_path)

    def test_cost_estimation(self, tracker):
        """Test cost estimation for different providers"""
        # OpenAI standard model
        cost = tracker.estimate_cost("openai", "tts-1", 1000)
        assert cost == 0.015  # $0.015 per 1K chars

        # OpenAI HD model
        cost = tracker.estimate_cost("openai", "tts-1-hd", 1000)
        assert cost == 0.030  # $0.030 per 1K chars

        # Local model (free)
        cost = tracker.estimate_cost("local", "kokoro", 10000)
        assert cost == 0.0

    def test_usage_tracking(self, tracker):
        """Test usage tracking and statistics"""
        # Track some usage
        record1 = tracker.track_usage(
            provider="openai",
            model="tts-1",
            text="Hello world",
            voice="alloy",
            format="mp3",
        )

        record2 = tracker.track_usage(
            provider="local",
            model="kokoro",
            text="This is a longer text for testing purposes",
            voice="af",
            format="wav",
        )

        # Check records
        assert record1.characters == 11
        assert record1.estimated_cost > 0
        assert record2.characters == 42
        assert record2.estimated_cost == 0.0  # Local is free

        # Check monthly usage
        monthly_chars = tracker.get_monthly_usage()
        assert monthly_chars == 53  # 11 + 42

        # Check monthly cost
        monthly_cost = tracker.get_monthly_cost()
        assert monthly_cost == record1.estimated_cost

    def test_free_tier_calculation(self, tracker):
        """Test free tier calculation"""
        # Update Google costs with free tier
        tracker.update_cost_info(
            provider="google",
            cost_per_1k_chars=0.016,
            free_tier_chars=1000000,  # 1M free chars
        )

        # First request should be free (under free tier)
        cost = tracker.estimate_cost("google", "wavenet", 50000)
        assert cost == 0.0

        # Track the usage
        tracker.track_usage(
            provider="google",
            model="wavenet",
            text="x" * 50000,
            voice="en-US-Wavenet-A",
            format="mp3",
        )

        # Next request partially in free tier
        cost = tracker.estimate_cost("google", "wavenet", 1000000)
        expected = (50000 / 1000.0) * 0.016  # Only 50K billable
        assert abs(cost - expected) < 0.001


def test_play_audio_file_security(tmp_path):
    """Test that play_audio_file rejects missing files and non-audio extensions."""
    from tldw_chatbook.TTS import audio_player

    missing_path = tmp_path / "does_not_exist.mp3"
    bad_ext_path = tmp_path / "malicious.exe"
    bad_ext_path.write_bytes(b"MZnotaudio")

    with (
        patch.object(audio_player.SimpleAudioPlayer, "play_prepared") as mock_play_prepared,
        patch.object(tts_events_module.logger, "error") as mock_log_error,
    ):
        assert audio_player.play_audio_file(missing_path) is False
        assert audio_player.play_audio_file(bad_ext_path) is False

        play_audio_file(missing_path)
        play_audio_file(bad_ext_path)

        mock_play_prepared.assert_not_called()
        assert mock_log_error.call_count == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
