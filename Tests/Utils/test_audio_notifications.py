"""Tests for Console audio notifications (ADR-383, Utils/audio_notifications.py).

Covers configuration normalization & env precedence, stdlib PCM WAV synthesis
and atomic cache, custom path validation, per-player format allowlists, fixed
argv construction, scrubbed subprocess environments, environment guards
(headless, served web, SSH, zero volume), preview vs live fallback semantics,
priority-tiered cooldown & 1-slot pending queue, real POSIX slow-child timeout
and shutdown process-group reaping, Windows winsound lifecycle, and
content-free debug logs.
"""

from __future__ import annotations

import math
import os
import stat
import struct
import sys
import threading
import time
import types
import wave
from pathlib import Path

import pytest

from tldw_chatbook.Utils.audio_notifications import (
    AUDIO_CHIME_TIMEOUT_S,
    AUDIO_CUSTOM_EXTENSIONS,
    AUDIO_CUSTOM_FILE_MAX_BYTES,
    AUDIO_CUSTOM_TIMEOUT_S,
    AUDIO_FOCUS_POLICIES,
    AUDIO_MODES,
    AUDIO_NOTIFICATION_ENV_VAR,
    AUDIO_NOTIFICATION_KINDS,
    AudioNotificationResult,
    ConsoleAudioNotificationDispatcher,
    ConsoleAudioNotificationSettings,
    audio_subprocess_env,
    build_audio_argv,
    ensure_chime_wav,
    get_audio_notifications_env_override,
    normalize_console_audio_notifications,
    select_audio_player,
    validate_custom_sound_path,
)

SECRET_CANARY = "sk-canary-DO-NOT-LEAK"


def _write_minimal_wav(path: Path, *, duration_s: float = 0.05) -> Path:
    """Create a tiny valid 44.1 kHz 16-bit mono PCM WAV file for testing."""
    rate = 44100
    n_frames = max(1, int(rate * duration_s))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


class TestConfigNormalizationAndEnvOverride:
    def test_defaults_match_schema(self) -> None:
        settings = normalize_console_audio_notifications(None, env={})
        assert settings == ConsoleAudioNotificationSettings(
            enabled=False,
            mode="chime",
            focus_policy="unfocused",
            volume=0.6,
            cooldown_seconds=1.5,
            suppress_during_speech=True,
            run_finished=True,
            run_failed=True,
            ask_user=True,
            needs_approval=True,
            custom_sound_path="",
            custom_sound_run_finished="",
            custom_sound_run_failed="",
            custom_sound_ask_user="",
            custom_sound_needs_approval="",
        )
        assert len(settings.to_config()) == 15
        assert AUDIO_NOTIFICATION_ENV_VAR == "TLDW_CONSOLE_AUDIO_NOTIFICATIONS"
        assert AUDIO_NOTIFICATION_KINDS == (
            "run_finished",
            "run_failed",
            "ask_user",
            "needs_approval",
        )
        assert AUDIO_MODES == ("chime", "bell", "custom")
        assert AUDIO_FOCUS_POLICIES == ("unfocused", "always")
        assert AUDIO_CHIME_TIMEOUT_S == 3.0
        assert AUDIO_CUSTOM_TIMEOUT_S == 5.0
        assert AUDIO_CUSTOM_FILE_MAX_BYTES == 10 * 1024 * 1024
        assert AUDIO_CUSTOM_EXTENSIONS == frozenset(
            {".wav", ".aiff", ".aif", ".flac", ".ogg", ".mp3", ".m4a"}
        )

    def test_corrupt_inputs_coerce_safely_to_defaults(self) -> None:
        assert normalize_console_audio_notifications("not-a-dict", env={}).enabled is False
        settings = normalize_console_audio_notifications(
            {
                "enabled": "definitely",
                "mode": "loudspeaker",
                "focus_policy": "sometimes",
                "volume": "loud",
                "cooldown_seconds": float("nan"),
                "suppress_during_speech": [],
                "run_finished": None,
                "run_failed": {},
                "ask_user": "maybe",
                "needs_approval": 3.14,
                "custom_sound_path": 123,
                "custom_sound_run_finished": ["bad"],
            },
            env={},
        )
        assert settings.enabled is False
        assert settings.mode == "chime"
        assert settings.focus_policy == "unfocused"
        assert settings.volume == 0.6
        assert settings.cooldown_seconds == 1.5
        assert settings.suppress_during_speech is True
        assert settings.run_finished is True
        assert settings.run_failed is True
        assert settings.ask_user is True
        assert settings.needs_approval is True
        assert settings.custom_sound_path == ""
        assert settings.custom_sound_run_finished == ""

    def test_bool_and_inf_rejected_for_numeric_fields(self) -> None:
        settings = normalize_console_audio_notifications(
            {"volume": True, "cooldown_seconds": float("inf")},
            env={},
        )
        assert settings.volume == 0.6
        assert settings.cooldown_seconds == 1.5

    def test_clamping_volume_and_cooldown(self) -> None:
        low = normalize_console_audio_notifications(
            {"volume": -0.5, "cooldown_seconds": -3.0}, env={}
        )
        assert low.volume == 0.0
        assert low.cooldown_seconds == 0.0

        high = normalize_console_audio_notifications(
            {"volume": 2.5, "cooldown_seconds": 99.0}, env={}
        )
        assert high.volume == 1.0
        assert high.cooldown_seconds == 30.0

    def test_round_trip_to_config(self) -> None:
        raw = {
            "enabled": True,
            "mode": "custom",
            "focus_policy": "always",
            "volume": 0.45,
            "cooldown_seconds": 2.25,
            "suppress_during_speech": False,
            "run_finished": True,
            "run_failed": False,
            "ask_user": True,
            "needs_approval": False,
            "custom_sound_path": "  /tmp/base.wav  ",
            "custom_sound_run_finished": "/tmp/done.wav",
            "custom_sound_run_failed": "",
            "custom_sound_ask_user": "/tmp/ask.wav",
            "custom_sound_needs_approval": "",
        }
        settings = normalize_console_audio_notifications(raw, env={})
        assert settings.custom_sound_path == "/tmp/base.wav"
        assert normalize_console_audio_notifications(settings.to_config(), env={}) == settings

    def test_env_override_precedence(self) -> None:
        assert get_audio_notifications_env_override({}) == (None, None)
        assert get_audio_notifications_env_override(
            {AUDIO_NOTIFICATION_ENV_VAR: "   "}
        ) == (None, None)
        assert get_audio_notifications_env_override(
            {AUDIO_NOTIFICATION_ENV_VAR: "1"}
        ) == (True, "1")
        assert get_audio_notifications_env_override(
            {AUDIO_NOTIFICATION_ENV_VAR: "false"}
        ) == (False, "false")
        assert get_audio_notifications_env_override(
            {AUDIO_NOTIFICATION_ENV_VAR: "garbage"}
        ) == (False, "garbage")

        enabled_by_env = normalize_console_audio_notifications(
            {"enabled": False}, env={AUDIO_NOTIFICATION_ENV_VAR: "true"}
        )
        assert enabled_by_env.enabled is True

        disabled_by_env = normalize_console_audio_notifications(
            {"enabled": True}, env={AUDIO_NOTIFICATION_ENV_VAR: "0"}
        )
        assert disabled_by_env.enabled is False

    def test_allows_and_custom_path_for(self) -> None:
        settings = ConsoleAudioNotificationSettings(
            enabled=True,
            run_finished=True,
            run_failed=False,
            ask_user=True,
            needs_approval=True,
            custom_sound_path="/sounds/default.wav",
            custom_sound_ask_user="/sounds/ask.wav",
        )
        assert settings.allows("run_finished") is True
        assert settings.allows("run_failed") is False
        assert settings.allows("ask_user") is True
        assert settings.allows("needs_approval") is True
        assert settings.allows("unknown_event") is False
        assert settings.allows("suppress_during_speech") is False

        off = ConsoleAudioNotificationSettings(enabled=False)
        assert off.allows("run_finished") is False

        assert settings.custom_path_for("ask_user") == "/sounds/ask.wav"
        assert settings.custom_path_for("run_finished") == "/sounds/default.wav"
        assert settings.custom_path_for("run_failed") == "/sounds/default.wav"
        assert settings.custom_path_for("needs_approval") == "/sounds/default.wav"


class TestEnsureChimeWav:
    def test_synthesizes_four_distinct_valid_wavs_with_bounded_peak(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "chime_cache"
        payloads: dict[str, bytes] = {}
        for kind in AUDIO_NOTIFICATION_KINDS:
            wav_path = ensure_chime_wav(kind, 1.0, cache_dir=cache_dir)
            assert wav_path.name == f"{kind}_v1_vol100.wav"
            assert wav_path.is_file()
            with wave.open(str(wav_path), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 44100
                nframes = wf.getnframes()
                duration_ms = (nframes / 44100.0) * 1000.0
                assert 200.0 <= duration_ms <= 350.0
                raw_frames = wf.readframes(nframes)
            samples = struct.unpack(f"<{nframes}h", raw_frames)
            peak = max(abs(s) for s in samples)
            assert peak > 1000
            assert peak <= int(math.ceil(0.85 * 32767))
            payloads[kind] = wav_path.read_bytes()

        assert len(set(payloads.values())) == 4

        if os.name == "posix":
            dir_mode = stat.S_IMODE(cache_dir.stat().st_mode)
            assert dir_mode == 0o700
            file_mode = stat.S_IMODE(
                (cache_dir / "run_finished_v1_vol100.wav").stat().st_mode
            )
            assert file_mode == 0o600

    def test_cache_reuse_preserves_mtime(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        first = ensure_chime_wav("run_finished", 0.6, cache_dir=cache_dir)
        mtime_1 = first.stat().st_mtime_ns
        time.sleep(0.02)
        second = ensure_chime_wav("run_finished", 0.6, cache_dir=cache_dir)
        assert second == first
        assert second.stat().st_mtime_ns == mtime_1

    def test_volume_quantization_in_5_percent_steps(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        p_a = ensure_chime_wav("ask_user", 0.61, cache_dir=cache_dir)
        p_b = ensure_chime_wav("ask_user", 0.62, cache_dir=cache_dir)
        p_louder = ensure_chime_wav("ask_user", 0.90, cache_dir=cache_dir)
        assert p_a == p_b
        assert p_a.name == "ask_user_v1_vol60.wav"
        assert p_louder.name == "ask_user_v1_vol90.wav"

        def _peak(path: Path) -> int:
            with wave.open(str(path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
            samples = struct.unpack(f"<{len(frames) // 2}h", frames)
            return max(abs(s) for s in samples)

        assert _peak(p_louder) > _peak(p_a)

    def test_positive_sub_5_percent_volume_quantizes_to_audible_vol5(
        self, tmp_path: Path
    ) -> None:
        cache_dir = tmp_path / "cache"
        for volume in (0.01, 0.02):
            wav_path = ensure_chime_wav("run_finished", volume, cache_dir=cache_dir)
            assert wav_path.name == "run_finished_v1_vol5.wav"
            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
            samples = struct.unpack(f"<{len(frames) // 2}h", frames)
            assert max(abs(s) for s in samples) > 0

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="linux",
            cache_dir=cache_dir,
            environ={"PATH": "/usr/bin"},
            which=lambda name: f"/usr/bin/{name}" if name == "paplay" else None,
        )
        zero_res = dispatcher.preview(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(enabled=True, volume=0.0),
        )
        assert zero_res.played is False
        assert zero_res.reason == "volume_zero"

    @pytest.mark.skipif(os.name != "posix", reason="POSIX chmod permissions test")
    def test_readonly_cache_falls_back_to_bell(self, tmp_path: Path) -> None:
        ro_dir = tmp_path / "ro_cache"
        ro_dir.mkdir(mode=0o700)
        ro_dir.chmod(0o500)
        try:
            bells: list[str] = []
            dispatcher = ConsoleAudioNotificationDispatcher(
                platform="linux",
                cache_dir=ro_dir,
                environ={"PATH": "/usr/bin"},
                which=lambda name: f"/usr/bin/{name}" if name == "paplay" else None,
            )
            settings = ConsoleAudioNotificationSettings(enabled=True, mode="chime")

            preview_res = dispatcher.preview(
                "run_finished",
                settings=settings,
                bell_callback=lambda: bells.append("preview_bell"),
            )
            assert preview_res.played is True
            assert preview_res.backend == "bell_fallback"
            assert bells == ["preview_bell"]

            dispatcher.notify(
                "ask_user",
                settings=settings,
                bell_callback=lambda: bells.append("live_bell"),
            )
            assert dispatcher.wait_idle(timeout=2.0) is True
            assert bells == ["preview_bell", "live_bell"]
        finally:
            ro_dir.chmod(0o700)


class TestValidateCustomSoundPath:
    def test_rejects_empty_and_whitespace(self) -> None:
        for raw in ("", "   "):
            path, err = validate_custom_sound_path(raw)
            assert path is None
            assert err is not None

    def test_rejects_null_byte_and_control_chars(self) -> None:
        for raw in (
            f"/tmp/{SECRET_CANARY}\x00.wav",
            f"/tmp/{SECRET_CANARY}\n.wav",
            f"/tmp/{SECRET_CANARY}\t.wav",
        ):
            path, err = validate_custom_sound_path(raw)
            assert path is None
            assert err is not None
            assert SECRET_CANARY not in err

    def test_rejects_relative_path(self) -> None:
        path, err = validate_custom_sound_path("relative/sound.wav")
        assert path is None
        assert err is not None

    def test_rejects_missing_file_without_echoing_path(self, tmp_path: Path) -> None:
        missing = tmp_path / f"{SECRET_CANARY}.wav"
        path, err = validate_custom_sound_path(str(missing))
        assert path is None
        assert err is not None
        assert SECRET_CANARY not in err

    def test_rejects_directory(self, tmp_path: Path) -> None:
        subdir = tmp_path / "dir.wav"
        subdir.mkdir()
        path, err = validate_custom_sound_path(str(subdir))
        assert path is None
        assert err is not None

    @pytest.mark.skipif(os.name != "posix", reason="POSIX FIFO test")
    def test_rejects_fifo(self, tmp_path: Path) -> None:
        fifo = tmp_path / "pipe.wav"
        os.mkfifo(fifo)
        path, err = validate_custom_sound_path(str(fifo))
        assert path is None
        assert err is not None

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / f"{SECRET_CANARY}.txt"
        bad.write_bytes(b"hello")
        path, err = validate_custom_sound_path(str(bad))
        assert path is None
        assert err is not None
        assert SECRET_CANARY not in err

    def test_accepts_valid_file_and_all_supported_extensions(
        self, tmp_path: Path
    ) -> None:
        for ext in AUDIO_CUSTOM_EXTENSIONS:
            f = tmp_path / f"cue{ext.upper()}"
            f.write_bytes(b"audio-bytes")
            resolved, err = validate_custom_sound_path(str(f))
            assert err is None
            assert resolved == f.resolve()

    def test_rejects_file_larger_than_10_mib(self, tmp_path: Path) -> None:
        oversize = tmp_path / f"{SECRET_CANARY}_big.wav"
        with open(oversize, "wb") as fp:
            fp.truncate(AUDIO_CUSTOM_FILE_MAX_BYTES + 1)
        path, err = validate_custom_sound_path(str(oversize))
        assert path is None
        assert err is not None
        assert SECRET_CANARY not in err

        exact = tmp_path / "exact_10mib.wav"
        with open(exact, "wb") as fp:
            fp.truncate(AUDIO_CUSTOM_FILE_MAX_BYTES)
        resolved, err = validate_custom_sound_path(str(exact))
        assert err is None
        assert resolved == exact.resolve()


class TestSelectAudioPlayer:
    def test_linux_aplay_rejects_mp3_and_falls_through_to_ffplay(self) -> None:
        available = {"aplay": "/usr/bin/aplay", "ffplay": "/usr/bin/ffplay"}
        which = lambda name: available.get(name)
        assert select_audio_player("linux", ".wav", which=which) == (
            "aplay",
            "/usr/bin/aplay",
        )
        assert select_audio_player("linux", ".mp3", which=which) == (
            "ffplay",
            "/usr/bin/ffplay",
        )
        assert select_audio_player("linux", ".flac", which=which) == (
            "ffplay",
            "/usr/bin/ffplay",
        )

        aplay_only = lambda name: "/usr/bin/aplay" if name == "aplay" else None
        assert select_audio_player("linux", ".mp3", which=aplay_only) is None

    def test_linux_priority_order_pw_play_paplay_aplay_ffplay(self) -> None:
        all_bins = {
            "pw-play": "/usr/bin/pw-play",
            "paplay": "/usr/bin/paplay",
            "aplay": "/usr/bin/aplay",
            "ffplay": "/usr/bin/ffplay",
        }
        which = lambda name: all_bins.get(name)
        assert select_audio_player("linux", ".ogg", which=which) == (
            "pw-play",
            "/usr/bin/pw-play",
        )
        assert select_audio_player("linux", ".mp3", which=which) == (
            "ffplay",
            "/usr/bin/ffplay",
        )

        no_pw = {k: v for k, v in all_bins.items() if k != "pw-play"}
        assert select_audio_player("linux", ".flac", which=no_pw.get) == (
            "paplay",
            "/usr/bin/paplay",
        )

    def test_darwin_afplay_rejects_ogg_and_falls_through_to_ffplay(self) -> None:
        bins = {"afplay": "/usr/bin/afplay", "ffplay": "/opt/homebrew/bin/ffplay"}
        assert select_audio_player("darwin", ".wav", which=bins.get) == (
            "afplay",
            "/usr/bin/afplay",
        )
        assert select_audio_player("darwin", ".m4a", which=bins.get) == (
            "afplay",
            "/usr/bin/afplay",
        )
        assert select_audio_player("darwin", ".ogg", which=bins.get) == (
            "ffplay",
            "/opt/homebrew/bin/ffplay",
        )

        afplay_only = lambda name: "/usr/bin/afplay" if name == "afplay" else None
        assert select_audio_player("darwin", ".ogg", which=afplay_only) is None

    def test_win32_winsound_wav_only_and_ffplay_fallback(self) -> None:
        no_bins = lambda _name: None
        assert select_audio_player("win32", ".wav", which=no_bins) == (
            "winsound",
            "winsound",
        )
        assert select_audio_player("win32", ".mp3", which=no_bins) is None

        with_ffplay = lambda name: "C:\\ffmpeg\\ffplay.exe" if name == "ffplay" else None
        assert select_audio_player("win32", ".mp3", which=with_ffplay) == (
            "ffplay",
            "C:\\ffmpeg\\ffplay.exe",
        )

    def test_default_which_uses_find_path_program_and_ignores_cwd_and_relative_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tldw_chatbook.Utils.path_programs import find_path_program

        planted = tmp_path / "ffplay"
        planted.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        planted.chmod(0o755)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PATH", f".{os.pathsep}{tmp_path}{os.pathsep}")

        assert select_audio_player("linux", ".mp3") is None
        dispatcher = ConsoleAudioNotificationDispatcher(platform="linux")
        assert dispatcher._which is find_path_program



class TestBuildAudioArgv:
    def test_chime_mode_omits_volume_flags_across_all_players(self) -> None:
        path = Path("/tmp/run_finished_v1_vol60.wav")
        assert build_audio_argv(
            "afplay", "/usr/bin/afplay", path, mode="chime", volume=0.6
        ) == ["/usr/bin/afplay", str(path)]
        assert build_audio_argv(
            "pw-play", "/usr/bin/pw-play", path, mode="chime", volume=0.6
        ) == ["/usr/bin/pw-play", "--", str(path)]
        assert build_audio_argv(
            "paplay", "/usr/bin/paplay", path, mode="chime", volume=0.6
        ) == ["/usr/bin/paplay", "--", str(path)]
        assert build_audio_argv(
            "aplay", "/usr/bin/aplay", path, mode="chime", volume=0.6
        ) == ["/usr/bin/aplay", "-q", "--", str(path)]
        assert build_audio_argv(
            "ffplay", "/usr/bin/ffplay", path, mode="chime", volume=0.6
        ) == [
            "/usr/bin/ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-i",
            str(path),
        ]

    def test_custom_mode_includes_exact_volume_scales_across_all_players(self) -> None:
        path = Path("/tmp/custom.ogg")
        assert build_audio_argv(
            "afplay", "/usr/bin/afplay", path, mode="custom", volume=0.6
        ) == ["/usr/bin/afplay", "-v", "0.60", str(path)]
        assert build_audio_argv(
            "pw-play", "/usr/bin/pw-play", path, mode="custom", volume=0.6
        ) == ["/usr/bin/pw-play", "--volume", "0.60", "--", str(path)]
        assert build_audio_argv(
            "paplay", "/usr/bin/paplay", path, mode="custom", volume=0.6
        ) == ["/usr/bin/paplay", "--volume", str(int(round(0.6 * 65536))), "--", str(path)]
        assert build_audio_argv(
            "aplay", "/usr/bin/aplay", path, mode="custom", volume=0.6
        ) == ["/usr/bin/aplay", "-q", "--", str(path)]
        assert build_audio_argv(
            "ffplay", "/usr/bin/ffplay", path, mode="custom", volume=0.6
        ) == [
            "/usr/bin/ffplay",
            "-nodisp",
            "-autoexit",
            "-loglevel",
            "quiet",
            "-volume",
            "60",
            "-i",
            str(path),
        ]


class TestAudioSubprocessEnv:
    def test_strips_secrets_and_preserves_platform_audio_vars(self) -> None:
        raw_env = {
            "PATH": "/usr/local/bin:/usr/bin",
            "OPENAI_API_KEY": SECRET_CANARY,
            "ANTHROPIC_API_KEY": SECRET_CANARY,
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "PULSE_SERVER": "unix:/run/user/1000/pulse/native",
            "PULSE_COOKIE": "/home/u/.config/pulse/cookie",
            "PIPEWIRE_REMOTE": "pipewire-0",
            "ALSA_CONFIG_PATH": "/etc/alsa/alsa.conf",
            "HOME": "/home/u",
            "SYSTEMROOT": "C:\\Windows",
            "TEMP": "C:\\Temp",
            "TMP": "C:\\Tmp",
        }

        darwin_env = audio_subprocess_env("darwin", raw_env)
        assert darwin_env == {"PATH": "/usr/local/bin:/usr/bin"}

        linux_env = audio_subprocess_env("linux", raw_env)
        assert linux_env == {
            "PATH": "/usr/local/bin:/usr/bin",
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "PULSE_SERVER": "unix:/run/user/1000/pulse/native",
            "PULSE_COOKIE": "/home/u/.config/pulse/cookie",
            "PIPEWIRE_REMOTE": "pipewire-0",
            "ALSA_CONFIG_PATH": "/etc/alsa/alsa.conf",
            "HOME": "/home/u",
        }

        win_env = audio_subprocess_env("win32", raw_env)
        assert win_env == {
            "PATH": "/usr/local/bin:/usr/bin",
            "SYSTEMROOT": "C:\\Windows",
            "TEMP": "C:\\Temp",
            "TMP": "C:\\Tmp",
        }

        for env_map in (darwin_env, linux_env, win_env):
            assert "OPENAI_API_KEY" not in env_map
            assert "ANTHROPIC_API_KEY" not in env_map
            assert SECRET_CANARY not in "".join(env_map.values())


class TestEnvironmentGuardsAndFallbacks:
    def test_served_web_mode_skips_host_players_but_allows_bell(
        self, tmp_path: Path
    ) -> None:
        calls: list[list[str]] = []
        bells: list[str] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin", "CHATBOOK_SERVED_CHILD": "1"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
        )

        chime_res = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(enabled=True, mode="chime"),
            bell_callback=lambda: bells.append("bell"),
        )
        assert chime_res.played is False
        assert chime_res.reason == "served_web_mode"
        assert calls == []
        assert bells == []

        bell_res = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(enabled=True, mode="bell"),
            bell_callback=lambda: bells.append("bell"),
        )
        assert bell_res.played is True
        assert bell_res.backend == "bell"
        assert bells == ["bell"]

    def test_ssh_session_falls_back_to_bell(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        bells: list[str] = []
        for ssh_key in ("SSH_CONNECTION", "SSH_TTY"):
            dispatcher = ConsoleAudioNotificationDispatcher(
                platform="linux",
                cache_dir=tmp_path / "cache",
                environ={"PATH": "/usr/bin", ssh_key: "/dev/pts/0"},
                which=lambda name: "/usr/bin/paplay" if name == "paplay" else None,
                subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
            )
            res = dispatcher.notify(
                "ask_user",
                settings=ConsoleAudioNotificationSettings(enabled=True, mode="chime"),
                bell_callback=lambda key=ssh_key: bells.append(key),
            )
            assert res.played is True
            assert res.backend == "bell_fallback"
        assert calls == []
        assert bells == ["SSH_CONNECTION", "SSH_TTY"]

    def test_missing_local_player_falls_back_to_bell(self, tmp_path: Path) -> None:
        bells: list[str] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="linux",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda _name: None,
        )
        res = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(enabled=True, mode="chime"),
            bell_callback=lambda: bells.append("no_player_bell"),
        )
        assert res.played is True
        assert res.backend == "bell_fallback"
        assert bells == ["no_player_bell"]

    def test_headless_skips_both_audio_and_bell(self, tmp_path: Path) -> None:
        calls: list[list[str]] = []
        bells: list[str] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
        )
        for mode in ("chime", "bell"):
            res = dispatcher.notify(
                "run_finished",
                settings=ConsoleAudioNotificationSettings(enabled=True, mode=mode),
                bell_callback=lambda: bells.append("bell"),
                is_headless=True,
            )
            assert res.played is False
            assert res.reason == "headless"
        assert calls == []
        assert bells == []

    def test_volume_zero_skips_chime_and_custom_but_allows_bell(
        self, tmp_path: Path
    ) -> None:
        calls: list[list[str]] = []
        bells: list[str] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
        )
        res_chime = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=True, mode="chime", volume=0.0
            ),
            bell_callback=lambda: bells.append("bell"),
        )
        assert res_chime.played is False
        assert res_chime.reason == "volume_zero"

        res_bell = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=True, mode="bell", volume=0.0
            ),
            bell_callback=lambda: bells.append("bell"),
        )
        assert res_bell.played is True
        assert res_bell.backend == "bell"
        assert calls == []
        assert bells == ["bell"]


class TestPreviewVsLiveCustomFallback:
    def test_preview_reports_exact_error_without_silent_chime_substitution(
        self, tmp_path: Path
    ) -> None:
        calls: list[list[str]] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
        )

        # Missing custom file
        missing_path = tmp_path / f"{SECRET_CANARY}_missing.wav"
        res_missing = dispatcher.preview(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=False,  # preview ignores enabled=False
                mode="custom",
                custom_sound_path=str(missing_path),
            ),
        )
        assert res_missing.played is False
        assert res_missing.backend == "none"
        assert res_missing.reason == "invalid_custom_sound"
        assert SECRET_CANARY not in res_missing.message
        assert calls == []

        # Valid file on disk (.ogg) unsupported by afplay (no ffplay installed)
        ogg_file = tmp_path / f"{SECRET_CANARY}.ogg"
        ogg_file.write_bytes(b"OggS-fake")
        res_unsupported = dispatcher.preview(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=False,
                mode="custom",
                custom_sound_path=str(ogg_file),
            ),
        )
        assert res_unsupported.played is False
        assert res_unsupported.backend == "none"
        assert res_unsupported.reason == "unsupported_custom_format"
        assert SECRET_CANARY not in res_unsupported.message
        assert calls == []

        # Valid custom file in preview uses AUDIO_CUSTOM_TIMEOUT_S and custom volume flag
        timeouts: list[float] = []
        valid_wav = _write_minimal_wav(tmp_path / "good.wav")
        dispatcher_ok = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, *, timeout, shutdown_event: (
                calls.append(argv) or timeouts.append(timeout) or True,
                0,
            ),
        )
        res_ok = dispatcher_ok.preview(
            "ask_user",
            settings=ConsoleAudioNotificationSettings(
                enabled=False,
                mode="custom",
                volume=0.75,
                custom_sound_ask_user=str(valid_wav),
            ),
        )
        assert res_ok.played is True
        assert res_ok.backend == "afplay"
        assert calls == [["/usr/bin/afplay", "-v", "0.75", str(valid_wav.resolve())]]
        assert timeouts == [AUDIO_CUSTOM_TIMEOUT_S]

        # Over SSH, preview with invalid custom file still reports validation error (not bell_fallback)
        bells: list[str] = []
        dispatcher_ssh = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin", "SSH_CONNECTION": "1.2.3.4 1 2.3.4.5 22"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
        )
        res_ssh_bad = dispatcher_ssh.preview(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=False,
                mode="custom",
                custom_sound_path=str(missing_path),
            ),
            bell_callback=lambda: bells.append("bell"),
        )
        assert res_ssh_bad.played is False
        assert res_ssh_bad.reason == "invalid_custom_sound"
        assert bells == []

    def test_live_notify_falls_back_to_chime_on_invalid_or_unsupported_custom(
        self, tmp_path: Path
    ) -> None:
        calls: list[list[str]] = []
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (calls.append(argv) or True, 0),
        )
        missing_path = tmp_path / f"{SECRET_CANARY}_missing.wav"
        res = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(
                enabled=True,
                mode="custom",
                custom_sound_path=str(missing_path),
            ),
        )
        assert res.played is True
        assert dispatcher.wait_idle(timeout=2.0) is True
        assert len(calls) == 1
        assert calls[0][0] == "/usr/bin/afplay"
        assert calls[0][1].endswith("run_finished_v1_vol60.wav")


class TestPriorityCooldownAndSingleFlightQueue:
    def test_tier2_mid_flight_queues_behind_tier1_and_plays_after(
        self, tmp_path: Path
    ) -> None:
        started_first = threading.Event()
        release_first = threading.Event()
        played_files: list[str] = []
        now = [100.0]

        def runner(argv, env, *, timeout, shutdown_event):
            played_files.append(Path(argv[-1]).name)
            if len(played_files) == 1:
                started_first.set()
                release_first.wait(timeout=2.0)
            return (True, 0)

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            clock=lambda: now[0],
            subprocess_runner=runner,
        )
        settings = ConsoleAudioNotificationSettings(
            enabled=True, mode="chime", cooldown_seconds=2.0
        )

        r1 = dispatcher.notify("run_finished", settings=settings)
        assert r1.played is True
        assert started_first.wait(timeout=2.0)

        # Same-tier burst while mid-flight is absorbed
        r_dup = dispatcher.notify("run_finished", settings=settings)
        assert r_dup.played is False
        assert r_dup.reason == "busy"

        # Higher-tier ask_user arriving mid-flight is queued (NOT dropped)
        now[0] = 100.1
        r_ask = dispatcher.notify("ask_user", settings=settings)
        assert r_ask.played is True
        assert r_ask.reason == "queued"

        # Let first clip complete; ask_user must play immediately after
        release_first.set()
        assert dispatcher.wait_idle(timeout=2.0) is True
        assert len(played_files) == 2
        assert played_files[0].startswith("run_finished_")
        assert played_files[1].startswith("ask_user_")

        # Subsequent run_finished within cooldown after ask_user is suppressed
        now[0] = 100.5
        r_cool = dispatcher.notify("run_finished", settings=settings)
        assert r_cool.played is False
        assert r_cool.reason == "cooldown"

        # After cooldown elapses, run_finished plays again
        now[0] = 105.0
        r_after = dispatcher.notify("run_finished", settings=settings)
        assert r_after.played is True
        assert dispatcher.wait_idle(timeout=2.0) is True
        assert len(played_files) == 3

    def test_tier2_not_suppressed_by_recent_tier1_cooldown(
        self, tmp_path: Path
    ) -> None:
        played_files: list[str] = []
        now = [50.0]
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            clock=lambda: now[0],
            subprocess_runner=lambda argv, env, **kw: (
                played_files.append(Path(argv[-1]).name) or True,
                0,
            ),
        )
        settings = ConsoleAudioNotificationSettings(
            enabled=True, mode="chime", cooldown_seconds=5.0
        )
        assert dispatcher.notify("run_finished", settings=settings).played is True
        assert dispatcher.wait_idle(timeout=2.0) is True

        # Within 5s cooldown, another Tier 1 is suppressed
        now[0] = 50.2
        r_t1 = dispatcher.notify("run_finished", settings=settings)
        assert r_t1.played is False
        assert r_t1.reason == "cooldown"

        # Within 5s cooldown, Tier 2 ask_user is NOT suppressed
        now[0] = 50.3
        r_t2 = dispatcher.notify("ask_user", settings=settings)
        assert r_t2.played is True
        assert dispatcher.wait_idle(timeout=2.0) is True
        assert len(played_files) == 2
        assert played_files[1].startswith("ask_user_")


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group reaping test")
class TestRealPosixSlowChildReaping:
    def test_shutdown_kills_and_reaps_slow_child_immediately(
        self, tmp_path: Path
    ) -> None:
        pid_file = tmp_path / "child.pid"
        slow_code = (
            "import os, pathlib, sys, time; "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
            "time.sleep(30)"
        )
        dispatcher = ConsoleAudioNotificationDispatcher(
            platform=sys.platform,
            cache_dir=tmp_path / "cache",
            environ={"PATH": os.environ.get("PATH", "/usr/bin")},
            which=lambda name: "/usr/bin/afplay" if name in ("afplay", "paplay") else None,
        )

        # Invoke real _run_posix_subprocess inside dispatcher worker via notify
        def slow_runner(_argv, env, *, timeout, shutdown_event):
            return dispatcher._run_posix_subprocess(
                [sys.executable, "-c", slow_code],
                env,
                timeout=30.0,
                shutdown_event=shutdown_event,
            )

        dispatcher._subprocess_runner = slow_runner
        settings = ConsoleAudioNotificationSettings(enabled=True, mode="chime")
        assert dispatcher.notify("run_finished", settings=settings).played is True

        deadline = time.monotonic() + 5.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert pid_file.exists(), "slow child never started"
        child_pid = int(pid_file.read_text().strip())

        t0 = time.monotonic()
        dispatcher.shutdown(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0

        # Child must be dead and reaped (ProcessLookupError)
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    def test_short_timeout_kills_and_reaps_slow_child(self, tmp_path: Path) -> None:
        pid_file = tmp_path / "timeout_child.pid"
        slow_code = (
            "import os, pathlib, sys, time; "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
            "time.sleep(30)"
        )
        dispatcher = ConsoleAudioNotificationDispatcher(platform=sys.platform)
        shutdown_event = threading.Event()

        t0 = time.monotonic()
        ok, rc = dispatcher._run_posix_subprocess(
            [sys.executable, "-c", slow_code],
            {"PATH": os.environ.get("PATH", "/usr/bin")},
            timeout=0.25,
            shutdown_event=shutdown_event,
        )
        elapsed = time.monotonic() - t0
        assert ok is False
        assert rc != 0
        assert elapsed < 2.0
        if pid_file.exists():
            child_pid = int(pid_file.read_text().strip())
            with pytest.raises(ProcessLookupError):
                os.kill(child_pid, 0)


class TestWindowsWinsoundLifecycle:
    def test_winsound_purges_on_early_shutdown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wav = _write_minimal_wav(tmp_path / "long.wav", duration_s=2.0)
        calls: list[tuple[object, int]] = []
        fake_winsound = types.SimpleNamespace(
            SND_FILENAME=0x20000,
            SND_ASYNC=0x1,
            SND_PURGE=0x40,
            PlaySound=lambda sound, flags: calls.append((sound, flags)),
        )
        monkeypatch.setitem(sys.modules, "winsound", fake_winsound)

        dispatcher = ConsoleAudioNotificationDispatcher(platform="win32")
        shutdown_event = threading.Event()
        timer = threading.Timer(0.05, shutdown_event.set)
        timer.start()
        try:
            ok = dispatcher._run_winsound(
                wav, timeout=3.0, shutdown_event=shutdown_event
            )
        finally:
            timer.cancel()

        assert ok is False
        assert calls == [
            (str(wav), fake_winsound.SND_FILENAME | fake_winsound.SND_ASYNC),
            (None, fake_winsound.SND_PURGE),
        ]

    def test_winsound_passes_snd_nodefault_and_honors_cancel_event(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        wav = _write_minimal_wav(tmp_path / "long_cancel.wav", duration_s=2.0)
        calls: list[tuple[object, int]] = []
        fake_winsound = types.SimpleNamespace(
            SND_FILENAME=0x20000,
            SND_ASYNC=0x1,
            SND_NODEFAULT=0x2,
            SND_PURGE=0x40,
            PlaySound=lambda sound, flags: calls.append((sound, flags)),
        )
        monkeypatch.setitem(sys.modules, "winsound", fake_winsound)

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="win32", cache_dir=tmp_path / "cache"
        )
        cancel_event = threading.Event()
        timer = threading.Timer(0.05, cancel_event.set)
        timer.start()
        try:
            result = dispatcher.preview(
                "run_finished",
                settings=ConsoleAudioNotificationSettings(
                    enabled=True, mode="custom", custom_sound_path=str(wav)
                ),
                cancel_event=cancel_event,
            )
        finally:
            timer.cancel()

        assert result.played is False
        assert result.reason == "cancelled"
        assert calls == [
            (
                str(wav),
                fake_winsound.SND_FILENAME
                | fake_winsound.SND_ASYNC
                | fake_winsound.SND_NODEFAULT,
            ),
            (None, fake_winsound.SND_PURGE),
        ]


class TestContentFreeDebugLogs:
    def test_secret_path_and_exception_text_never_logged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tldw_chatbook.Utils import audio_notifications

        logs: list[str] = []
        monkeypatch.setattr(audio_notifications.logger, "debug", logs.append)

        def failing_runner(argv, env, *, timeout, shutdown_event):
            raise FileNotFoundError(f"missing binary for {SECRET_CANARY}")

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=failing_runner,
        )

        # 1. Invalid custom file in live notify (triggers fallback + debug log)
        secret_file = tmp_path / f"{SECRET_CANARY}_custom.wav"
        dispatcher.notify(
            "run_failed",
            settings=ConsoleAudioNotificationSettings(
                enabled=True,
                mode="custom",
                custom_sound_path=str(secret_file),
            ),
        )
        assert dispatcher.wait_idle(timeout=2.0) is True

        # 2. Nonzero exit code from player
        dispatcher._subprocess_runner = lambda argv, env, **kw: (False, 42)
        valid_secret = _write_minimal_wav(tmp_path / f"{SECRET_CANARY}_valid.wav")
        dispatcher.preview(
            "ask_user",
            settings=ConsoleAudioNotificationSettings(
                enabled=True,
                mode="custom",
                custom_sound_path=str(valid_secret),
            ),
        )

        assert len(logs) >= 2
        for entry in logs:
            assert SECRET_CANARY not in entry
            assert str(tmp_path) not in entry


class TestNotifyShutdownSerialization:
    def test_shutdown_racing_before_lock_never_starts_worker_post_shutdown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If shutdown() completes between notify()'s initial check and lock
        acquisition, notify() must observe shutdown under the lock and must
        not spawn a worker thread after shutdown() returns."""
        from tldw_chatbook.Utils import audio_notifications

        spawned_threads: list[threading.Thread] = []
        runner_calls: list[list[str]] = []
        orig_thread = audio_notifications.threading.Thread

        class _TrackingThread(orig_thread):
            def start(self) -> None:
                spawned_threads.append(self)
                super().start()

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (
                runner_calls.append(argv) or True,
                0,
            ),
        )

        # Hook select_audio_player (runs after pre-lock is_set() check, before lock)
        orig_select = audio_notifications.select_audio_player

        def _interleave_shutdown(platform, ext, *, which=audio_notifications.find_path_program):
            result = orig_select(platform, ext, which=which)
            dispatcher.shutdown(timeout=1.0)
            return result

        monkeypatch.setattr(
            audio_notifications, "select_audio_player", _interleave_shutdown
        )
        monkeypatch.setattr(audio_notifications.threading, "Thread", _TrackingThread)

        res = dispatcher.notify(
            "run_finished",
            settings=ConsoleAudioNotificationSettings(enabled=True, mode="chime"),
        )
        assert res.played is False
        assert res.reason == "shutdown"
        assert spawned_threads == []
        assert runner_calls == []
        assert dispatcher.wait_idle(timeout=1.0) is True

    def test_shutdown_during_worker_start_never_joins_unstarted_thread(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Because worker.start() executes inside self._lock, a concurrent
        shutdown() cannot observe an unstarted _worker_thread or raise
        RuntimeError('cannot join thread before it is started')."""
        from tldw_chatbook.Utils import audio_notifications

        entered_start = threading.Event()
        release_start = threading.Event()
        shutdown_errors: list[BaseException] = []
        orig_thread = audio_notifications.threading.Thread

        class _SlowStartThread(orig_thread):
            def start(self) -> None:
                if self.name == "console-audio-notify":
                    entered_start.set()
                    release_start.wait(timeout=2.0)
                super().start()

        monkeypatch.setattr(audio_notifications.threading, "Thread", _SlowStartThread)

        dispatcher = ConsoleAudioNotificationDispatcher(
            platform="darwin",
            cache_dir=tmp_path / "cache",
            environ={"PATH": "/usr/bin"},
            which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
            subprocess_runner=lambda argv, env, **kw: (True, 0),
        )

        notify_result: list[AudioNotificationResult] = []
        t_notify = orig_thread(
            target=lambda: notify_result.append(
                dispatcher.notify(
                    "run_finished",
                    settings=ConsoleAudioNotificationSettings(
                        enabled=True, mode="chime"
                    ),
                )
            )
        )
        t_notify.start()
        assert entered_start.wait(timeout=2.0)

        def _run_shutdown() -> None:
            try:
                dispatcher.shutdown(timeout=2.0)
            except BaseException as exc:  # pragma: no cover - regression check
                shutdown_errors.append(exc)

        t_shutdown = orig_thread(target=_run_shutdown)
        t_shutdown.start()
        # Give shutdown a moment to block on self._lock while start() is paused
        time.sleep(0.05)
        release_start.set()

        t_notify.join(timeout=2.0)
        t_shutdown.join(timeout=2.0)

        assert shutdown_errors == []
        assert len(notify_result) == 1
        assert dispatcher.wait_idle(timeout=2.0) is True

    def test_concurrent_notify_and_shutdown_stress(self, tmp_path: Path) -> None:
        """Repeatedly race notify() and shutdown() across threads; assert zero
        RuntimeErrors and zero lingering workers after shutdown returns."""
        cache_dir = tmp_path / "cache"
        settings = ConsoleAudioNotificationSettings(
            enabled=True, mode="chime", cooldown_seconds=0.0
        )
        for _ in range(30):
            dispatcher = ConsoleAudioNotificationDispatcher(
                platform="darwin",
                cache_dir=cache_dir,
                environ={"PATH": "/usr/bin"},
                which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
                subprocess_runner=lambda argv, env, *, timeout, shutdown_event: (
                    not shutdown_event.wait(timeout=0.01),
                    0,
                ),
            )
            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def _do_notify(
                b: threading.Barrier = barrier,
                disp: ConsoleAudioNotificationDispatcher = dispatcher,
                errs: list[BaseException] = errors,
            ) -> None:
                try:
                    b.wait(timeout=2.0)
                    disp.notify("run_finished", settings=settings)
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            def _do_shutdown(
                b: threading.Barrier = barrier,
                disp: ConsoleAudioNotificationDispatcher = dispatcher,
                errs: list[BaseException] = errors,
            ) -> None:
                try:
                    b.wait(timeout=2.0)
                    disp.shutdown(timeout=2.0)
                except BaseException as exc:  # pragma: no cover
                    errs.append(exc)

            t1 = threading.Thread(target=_do_notify)
            t2 = threading.Thread(target=_do_shutdown)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

            assert errors == []
            assert dispatcher.wait_idle(timeout=2.0) is True
            assert dispatcher._worker_thread is None

