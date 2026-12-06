# Console Audio Notifications Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in Console audio notification channel (synthesized built-in chimes, terminal bell, or validated custom audio files) for background/unfocused turn completion, failure, `ask_user` questions, and approvals, with Settings UI and clean coexistence alongside `interrupt_bell`, OS desktop notifications, and live TTS/voice.

**Architecture:** A standalone kernel module (`Utils/audio_notifications.py`) owns config normalization, pure-stdlib PCM WAV chime synthesis + atomic disk caching, custom file validation, per-player format allowlists/argv building, scrubbed-env bounded subprocess / `winsound` playback, and priority-tiered cooldown + 1-slot pending scheduling. `ConsoleRuntime` lazily owns one dispatcher (surviving `ChatScreen` detach/suspend and shutting down in `dispose()`), hooked at the existing once-guarded `COMPLETED`/`FAILED` transitions and `console_interrupt_rounds` arming path, while `Settings → Console Behavior` provides flat draft/save/validation controls and a non-blocking worker-backed **Test sound** preview.

**Tech Stack:** Python ≥3.12 stdlib (`math`, `struct`, `wave`, `subprocess`, `threading`, `shutil`, `winsound` on Windows), Textual 8.x, `loguru`, `pytest`.

**Spec:** [Docs/superpowers/specs/2026-12-05-console-audio-notifications-design.md](../specs/2026-12-05-console-audio-notifications-design.md)

```text
ADR required: yes
ADR path: backlog/decisions/361-console-audio-notifications.md
Reason: Introduces a cross-platform audio notification runtime boundary (synthesized WAV cache, native fixed-argv audio players, Windows winsound async lifecycle, and shutdown reaping), new [console.audio_notifications] config/Settings surface, and explicit suppression semantics for legacy [console] interrupt_bell.
```

## Global Constraints

- **Opt-in default**: `[console.audio_notifications] enabled = false` by default; `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` env var overrides `enabled` (env -> config -> default).
- **Zero new dependencies & zero binary audio blobs**: built-in chimes are synthesized with stdlib `math`/`struct`/`wave` and cached atomically (`0o700` dir, `0o600` files) under `get_user_data_dir() / "cache" / "audio_notifications"`.
- **Boot-budget invariant (ADR-097)**: `tldw_chatbook.Utils.audio_notifications` MUST be imported lazily from `ConsoleRuntime` (never at top-level of `console_runtime.py`, `console_chat_controller.py`, `console_interrupt_rounds.py`, or `chat_screen.py`) so cold boot imports zero new modules when disabled.
- **Layer-direction invariant (`Tests/Architecture/test_layer_direction.py`)**: `Utils/audio_notifications.py` (Rank 0 kernel) imports only stdlib, `loguru`, and Rank 0 `Utils/` helpers (`Utils/Utils.py`, `Utils/paths.py`, `Utils/path_validation.py`). `Chat/console_runtime.py` (Rank 2 domain) must inspect TTS/streaming-sink state via `sys.modules.get(...)` with zero upward imports and zero accidental `sounddevice` imports.
- **TTS isolation**: Never call `SimpleAudioPlayer` (which aborts active TTS via `.stop()`).
- **Subprocess security (ADR-282 parity)**: Fixed-argv only (no shell), scrubbed env (no provider API keys/secrets), strict per-player format allowlists (`aplay` `.wav`-only, `afplay` no `.ogg`, `winsound` `.wav`-only), no `--` for `afplay`/`ffplay`, `-i <path>` for `ffplay`, 3.0 s cap for chimes / 5.0 s cap for custom files, instant kill/reap on shutdown, content-free debug logs (no paths, conversation titles, argv, or stdout/stderr).
- **Environment guards**: Headless (`app.is_headless`) skips audio & bell; served web mode (`CHATBOOK_SERVED_CHILD=1`) never spawns host players (`bell` mode still calls `app.bell()`); SSH (`SSH_CONNECTION`/`SSH_TTY`) or missing player falls back to UI-thread-safe `bell_callback`.
- **Legacy `interrupt_bell` contract**: When `audio_notifications.enabled` is `True`, suppress legacy `interrupt_bell` on all interrupt rounds; when `False`, preserve legacy `interrupt_bell` unchanged.
- **Design tokens (ADR-150)**: Settings UI reuses existing `$ds-*` token-backed widgets/classes only — zero new hex literals or ad-hoc CSS.

---

## File Map

- **Create**: `backlog/decisions/361-console-audio-notifications.md` — ADR for audio notification runtime boundary and `interrupt_bell` interaction.
- **Create**: `tldw_chatbook/Utils/audio_notifications.py` — Settings model, WAV chime synthesizer/cache, custom path validator, player selection & argv builder, bounded `Popen`/`winsound` runner, `ConsoleAudioNotificationDispatcher`.
- **Modify**: `tldw_chatbook/Config_Files/default_config.toml` — `[console.audio_notifications]` defaults.
- **Modify**: `tldw_chatbook/Chat/console_runtime.py` — Lazy dispatcher ownership, `is_console_audio_busy()`, `_handle_console_audio_event()`, controller wiring in `ensure_chat_controller()`, `dispatcher.shutdown()` in `dispose()`.
- **Modify**: `tldw_chatbook/Chat/console_chat_controller.py` — Optional `notify_audio_event` attribute; invoke at once-guarded `COMPLETED`/`FAILED` transitions in `_set_run_state` and `_publish_queue_chain_terminal`.
- **Modify**: `tldw_chatbook/Chat/console_interrupt_rounds.py` — Forward optional `session_id`/`round_id` through `_note_pending` -> `on_pending_rounds_changed`; evaluate audio notifications and legacy `interrupt_bell` suppression on UI thread in `_apply()`.
- **Modify**: `tldw_chatbook/UI/Screens/settings_screen.py` — **Audio notifications** controls under `Console Behavior`, flat draft/save validation, env-override status note, and exclusive worker **Test sound** action.
- **Modify**: `Docs/Architecture/notifications.md` — Document Console audio notification channel alongside ADR-282.
- **Test**: `Tests/test_config_console_defaults.py`, `Tests/Utils/test_audio_notifications.py`, `Tests/Chat/test_console_audio_notifications.py`, `Tests/UI/test_settings_console_audio_notifications.py`.

---

### Task 1: ADR-361 and Default Configuration Schema

**Files:**
- Create: `backlog/decisions/361-console-audio-notifications.md`
- Modify: `tldw_chatbook/Config_Files/default_config.toml:120-132`
- Test: `Tests/test_config_console_defaults.py`

**Interfaces:**
- Consumes: `tldw_chatbook.config.DEFAULT_CONFIG_FROM_TOML`, `tldw_chatbook.config.load_settings`
- Produces: `[console.audio_notifications]` default dict in `default_config.toml` with exact 15 keys: `enabled`, `mode`, `focus_policy`, `volume`, `cooldown_seconds`, `suppress_during_speech`, `run_finished`, `run_failed`, `ask_user`, `needs_approval`, `custom_sound_path`, `custom_sound_run_finished`, `custom_sound_run_failed`, `custom_sound_ask_user`, `custom_sound_needs_approval`.

- [ ] **Step 1: Write ADR-361 before implementation begins**

Create `backlog/decisions/361-console-audio-notifications.md` matching `backlog/decisions/282-console-os-notification-dispatch.md` structure:

```markdown
# ADR-361: Opt-in Console audio notification channel

Status: Accepted
Date: 2026-12-05
Related: [ADR-282](282-console-os-notification-dispatch.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-314](314-human-input-wait-timeout-budget.md), [design spec](../../Docs/superpowers/specs/2026-12-05-console-audio-notifications-design.md)

## Context

Console users frequently run multiple conversations in parallel or switch to another screen or desktop window while an agent works. Previously, `[console] interrupt_bell` only rang the terminal bell when an approval/question armed off-screen (never for background tabs or completed turns), and `[console.os_notifications]` (ADR-282) dispatched silent macOS/Linux desktop banners. Users need an opt-in audio notification channel that covers turn completion, failure, `ask_user` questions, and approvals across macOS, Linux, and Windows without adding audio dependencies or disrupting active TTS/voice.

## Decision

- The channel is opt-in through `[console.audio_notifications]` (`enabled = false` by default; `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` env override), with selectable `mode` (`chime` | `bell` | `custom`), `focus_policy` (`unfocused` | `always`), `volume` (`0.0–1.0`), `cooldown_seconds` (`0.0–30.0`), `suppress_during_speech` (`true`), four independent event flags (`run_finished`, `run_failed`, `ask_user`, `needs_approval`), and flat custom-file keys (`custom_sound_path` plus optional `custom_sound_<kind>`).
- Built-in chimes are synthesized with Python stdlib (`math`, `struct`, `wave`) into 44.1 kHz 16-bit mono PCM WAVs with pre-scaled amplitude and cached atomically (`0o700`/`0o600`) under `get_user_data_dir() / "cache" / "audio_notifications"`. No binary audio assets or third-party audio packages are added.
- Playback is isolated from `TTS/audio_player.py::SimpleAudioPlayer` so chimes never abort live TTS. Native fixed-argv players (`afplay`, `pw-play`, `paplay`, `aplay`, `ffplay`) use strict per-player format allowlists, scrubbed environments (no provider keys), no shell, 3 s chime / 5 s custom caps, and `Popen` + shutdown-event kill/reap; Windows uses `winsound.PlaySound(..., SND_FILENAME | SND_ASYNC)` with bounded wait and `SND_PURGE` on timeout/shutdown.
- Served web mode (`CHATBOOK_SERVED_CHILD=1`) skips host audio players; SSH (`SSH_CONNECTION`/`SSH_TTY`) and missing local players fall back to UI-thread-safe `app.bell()`; headless runs emit neither audio nor `\a`.
- `ConsoleRuntime` lazily owns one `ConsoleAudioNotificationDispatcher` (so cold boot imports zero new modules when disabled, audio survives `ChatScreen` detach, and `dispose()` terminates/reaps active chimes immediately).
- When `audio_notifications.enabled` is `True`, legacy `[console] interrupt_bell` is suppressed for all interrupt rounds to prevent double beeps or surprise bells on unchecked events; when `False`, `interrupt_bell` retains its exact existing behavior.

## Alternatives

- Bundling OS system-sound paths (`/System/Library/Sounds`, `/usr/share/sounds/freedesktop`) was rejected because Linux installs vary widely and `.oga` lacks universal decoder support.
- Reusing `SimpleAudioPlayer` was rejected because its single-slot global calls `.stop()` on every play and would interrupt live TTS.
- Folding audio into `[console.os_notifications]` was rejected because desktop banners and TUI audio chimes are independent preferences and OS banners exclude Windows.
```

- [ ] **Step 2: Write failing default-config tests in `Tests/test_config_console_defaults.py`**

Append to `Tests/test_config_console_defaults.py` right after `test_load_settings_exposes_console_os_notifications_defaults`:

```python
def test_console_audio_notifications_default_off():
    audio_notifications = config_module.DEFAULT_CONFIG_FROM_TOML["console"][
        "audio_notifications"
    ]
    assert audio_notifications == {
        "enabled": False,
        "mode": "chime",
        "focus_policy": "unfocused",
        "volume": 0.6,
        "cooldown_seconds": 1.5,
        "suppress_during_speech": True,
        "run_finished": True,
        "run_failed": True,
        "ask_user": True,
        "needs_approval": True,
        "custom_sound_path": "",
        "custom_sound_run_finished": "",
        "custom_sound_run_failed": "",
        "custom_sound_ask_user": "",
        "custom_sound_needs_approval": "",
    }


def test_load_settings_exposes_console_audio_notifications_defaults(
    tmp_path, monkeypatch
):
    cfg = tmp_path / "config.toml"
    cfg.write_text("", encoding="utf-8")
    monkeypatch.setattr(config_module, "CONFIG_FILE_PATH", cfg)
    settings = config_module.load_settings()
    assert settings["console"]["audio_notifications"] == {
        "enabled": False,
        "mode": "chime",
        "focus_policy": "unfocused",
        "volume": 0.6,
        "cooldown_seconds": 1.5,
        "suppress_during_speech": True,
        "run_finished": True,
        "run_failed": True,
        "ask_user": True,
        "needs_approval": True,
        "custom_sound_path": "",
        "custom_sound_run_finished": "",
        "custom_sound_run_failed": "",
        "custom_sound_ask_user": "",
        "custom_sound_needs_approval": "",
    }
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest Tests/test_config_console_defaults.py -k audio_notifications -v`
Expected: FAIL with `KeyError: 'audio_notifications'`.

- [ ] **Step 4: Add `[console.audio_notifications]` to `tldw_chatbook/Config_Files/default_config.toml`**

Insert directly below `[console.os_notifications]` (after line 129):

```toml
# Opt-in audio notifications for Console turn completion, failure, ask_user
# questions, and approval/confirmation rounds (ADR-361). Off by default;
# when enabled, replaces legacy off-screen [console] interrupt_bell.
# Environment override for enabled: TLDW_CONSOLE_AUDIO_NOTIFICATIONS
[console.audio_notifications]
enabled = false
mode = "chime"                   # "chime" | "bell" | "custom"
focus_policy = "unfocused"       # "unfocused" | "always"
volume = 0.6                     # 0.0-1.0 (baked into chimes; best-effort for custom files)
cooldown_seconds = 1.5           # 0.0-30.0 minimum gap within same/lower priority tier
suppress_during_speech = true    # skip audio while TTS, dictation, or realtime voice is active
run_finished = true
run_failed = true
ask_user = true
needs_approval = true
custom_sound_path = ""
custom_sound_run_finished = ""
custom_sound_run_failed = ""
custom_sound_ask_user = ""
custom_sound_needs_approval = ""
```

- [ ] **Step 5: Run default-config tests to verify they pass**

Run: `pytest Tests/test_config_console_defaults.py -k "os_notifications or audio_notifications" -v`
Expected: PASS.

- [ ] **Step 6: Commit Task 1**

```bash
git add backlog/decisions/361-console-audio-notifications.md tldw_chatbook/Config_Files/default_config.toml Tests/test_config_console_defaults.py
git commit -m "docs(adr): add ADR-361 and default config for Console audio notifications" -- backlog/decisions/361-console-audio-notifications.md tldw_chatbook/Config_Files/default_config.toml Tests/test_config_console_defaults.py
```

---

### Task 2: Core Audio Notification Module (`Utils/audio_notifications.py`)

**Files:**
- Create: `tldw_chatbook/Utils/audio_notifications.py`
- Test: `Tests/Utils/test_audio_notifications.py`

**Interfaces:**
- Consumes: `tldw_chatbook.Utils.Utils.coerce_bool_flag`, `tldw_chatbook.Utils.paths.get_user_data_dir`, `tldw_chatbook.Utils.path_validation.validate_browsing_path`
- Produces:
  - Constants: `AUDIO_NOTIFICATION_ENV_VAR = "TLDW_CONSOLE_AUDIO_NOTIFICATIONS"`, `AUDIO_NOTIFICATION_KINDS`, `AUDIO_MODES`, `AUDIO_FOCUS_POLICIES`, `AUDIO_CUSTOM_EXTENSIONS`, `AUDIO_CUSTOM_FILE_MAX_BYTES`, `AUDIO_CHIME_TIMEOUT_S = 3.0`, `AUDIO_CUSTOM_TIMEOUT_S = 5.0`
  - Dataclasses: `ConsoleAudioNotificationSettings`, `AudioNotificationResult(played: bool, backend: str, reason: str, message: str)`
  - Functions:
    - `normalize_console_audio_notifications(values, *, env=None) -> ConsoleAudioNotificationSettings`
    - `get_audio_notifications_env_override(env=None) -> tuple[bool | None, str | None]`
    - `validate_custom_sound_path(raw_path: str) -> tuple[Path | None, str | None]`
    - `ensure_chime_wav(kind: str, volume: float, *, cache_dir: Path | None = None) -> Path`
    - `select_audio_player(platform: str, ext: str, *, which=shutil.which) -> tuple[str, str] | None`
    - `build_audio_argv(player_name: str, binary: str, path: Path, *, mode: str, volume: float) -> list[str]`
    - `audio_subprocess_env(platform: str, environ=None) -> dict[str, str]`
  - Class: `ConsoleAudioNotificationDispatcher` with:
    - `notify(kind: str, *, settings: ConsoleAudioNotificationSettings, bell_callback: Callable[[], None] | None = None, is_headless: bool = False) -> AudioNotificationResult`
    - `preview(kind: str, *, settings: ConsoleAudioNotificationSettings, bell_callback: Callable[[], None] | None = None, is_headless: bool = False) -> AudioNotificationResult`
    - `shutdown(timeout: float = 1.0) -> None`

- [ ] **Step 1: Write failing unit tests in `Tests/Utils/test_audio_notifications.py`**

Create `Tests/Utils/test_audio_notifications.py` covering every contract:

```python
from __future__ import annotations

import os
import stat
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import pytest

from tldw_chatbook.Utils.audio_notifications import (
    AUDIO_CUSTOM_FILE_MAX_BYTES,
    AUDIO_NOTIFICATION_ENV_VAR,
    AudioNotificationResult,
    ConsoleAudioNotificationDispatcher,
    ConsoleAudioNotificationSettings,
    audio_subprocess_env,
    build_audio_argv,
    ensure_chime_wav,
    normalize_console_audio_notifications,
    select_audio_player,
    validate_custom_sound_path,
)


def test_normalize_defaults_and_corrupt_inputs():
    assert normalize_console_audio_notifications(None, env={}) == ConsoleAudioNotificationSettings()
    assert normalize_console_audio_notifications("garbage", env={}).enabled is False
    cfg = normalize_console_audio_notifications(
        {
            "enabled": True,
            "mode": "bogus",
            "focus_policy": "invalid",
            "volume": 9.5,
            "cooldown_seconds": -3,
            "run_finished": False,
            "custom_sound_path": "  /tmp/a.wav  ",
        },
        env={},
    )
    assert cfg.enabled is True
    assert cfg.mode == "chime"
    assert cfg.focus_policy == "unfocused"
    assert cfg.volume == 1.0
    assert cfg.cooldown_seconds == 0.0
    assert cfg.run_finished is False
    assert cfg.custom_sound_path == "/tmp/a.wav"
    assert normalize_console_audio_notifications(cfg.to_config(), env={}) == cfg


def test_normalize_env_override_takes_precedence():
    off = normalize_console_audio_notifications(
        {"enabled": True}, env={AUDIO_NOTIFICATION_ENV_VAR: "0"}
    )
    assert off.enabled is False
    on = normalize_console_audio_notifications(
        {"enabled": False}, env={AUDIO_NOTIFICATION_ENV_VAR: "true"}
    )
    assert on.enabled is True


def test_custom_path_for_falls_back_to_shared():
    cfg = normalize_console_audio_notifications(
        {
            "custom_sound_path": "/tmp/shared.wav",
            "custom_sound_ask_user": "/tmp/ask.wav",
        },
        env={},
    )
    assert cfg.custom_path_for("ask_user") == "/tmp/ask.wav"
    assert cfg.custom_path_for("run_finished") == "/tmp/shared.wav"


def test_ensure_chime_wav_creates_valid_distinct_cached_files(tmp_path):
    paths = {}
    for kind in ("run_finished", "run_failed", "ask_user", "needs_approval"):
        wav_path = ensure_chime_wav(kind, 0.6, cache_dir=tmp_path)
        assert wav_path.is_file()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 44100
            assert wf.getnframes() > 4000
        paths[kind] = wav_path.read_bytes()
    assert len(set(paths.values())) == 4
    # Second call reuses existing cached file without rewriting.
    first = ensure_chime_wav("run_finished", 0.6, cache_dir=tmp_path)
    mtime = first.stat().st_mtime_ns
    second = ensure_chime_wav("run_finished", 0.6, cache_dir=tmp_path)
    assert second == first and second.stat().st_mtime_ns == mtime


def test_validate_custom_sound_path_rejects_bad_inputs(tmp_path):
    assert validate_custom_sound_path("")[0] is None
    assert validate_custom_sound_path("/tmp/bad\x00.wav")[0] is None
    assert validate_custom_sound_path(str(tmp_path))[0] is None  # directory
    bad_ext = tmp_path / "note.txt"
    bad_ext.write_text("hi")
    assert validate_custom_sound_path(str(bad_ext))[0] is None
    good = tmp_path / "ok.wav"
    good.write_bytes(b"RIFF" + b"\x00" * 40)
    resolved, err = validate_custom_sound_path(str(good))
    assert err is None and resolved == good.resolve()
    huge = tmp_path / "huge.wav"
    huge.write_bytes(b"\x00" * (AUDIO_CUSTOM_FILE_MAX_BYTES + 1))
    assert validate_custom_sound_path(str(huge))[0] is None


def test_select_audio_player_enforces_format_allowlists():
    # Linux: aplay must NEVER be selected for .mp3; falls through to ffplay.
    linux_which = lambda name: f"/usr/bin/{name}" if name in {"aplay", "ffplay"} else None
    assert select_audio_player("linux", ".wav", which=linux_which) == ("aplay", "/usr/bin/aplay")
    assert select_audio_player("linux", ".mp3", which=linux_which) == ("ffplay", "/usr/bin/ffplay")
    only_aplay = lambda name: "/usr/bin/aplay" if name == "aplay" else None
    assert select_audio_player("linux", ".mp3", which=only_aplay) is None
    # macOS: afplay skips .ogg and falls through to ffplay.
    mac_which = lambda name: f"/usr/bin/{name}" if name in {"afplay", "ffplay"} else None
    assert select_audio_player("darwin", ".wav", which=mac_which)[0] == "afplay"
    assert select_audio_player("darwin", ".ogg", which=mac_which)[0] == "ffplay"
    # Windows: winsound handles .wav only; .mp3 needs ffplay.
    assert select_audio_player("win32", ".wav", which=lambda _: None) == ("winsound", "winsound")
    assert select_audio_player("win32", ".mp3", which=lambda _: None) is None


def test_build_audio_argv_exact_shapes():
    p = Path("/tmp/chime.wav")
    # Chime mode omits volume flags (pre-scaled in WAV).
    assert build_audio_argv("afplay", "/usr/bin/afplay", p, mode="chime", volume=0.5) == [
        "/usr/bin/afplay",
        "/tmp/chime.wav",
    ]
    assert build_audio_argv("afplay", "/usr/bin/afplay", p, mode="custom", volume=0.5) == [
        "/usr/bin/afplay",
        "-v",
        "0.50",
        "/tmp/chime.wav",
    ]
    assert build_audio_argv("ffplay", "/usr/bin/ffplay", p, mode="custom", volume=0.5) == [
        "/usr/bin/ffplay",
        "-nodisp",
        "-autoexit",
        "-loglevel",
        "quiet",
        "-volume",
        "50",
        "-i",
        "/tmp/chime.wav",
    ]
    assert build_audio_argv("pw-play", "/usr/bin/pw-play", p, mode="custom", volume=0.5) == [
        "/usr/bin/pw-play",
        "--volume",
        "0.50",
        "--",
        "/tmp/chime.wav",
    ]
    assert build_audio_argv("paplay", "/usr/bin/paplay", p, mode="custom", volume=0.5) == [
        "/usr/bin/paplay",
        "--volume",
        "32768",
        "--",
        "/tmp/chime.wav",
    ]
    assert build_audio_argv("aplay", "/usr/bin/aplay", p, mode="custom", volume=0.5) == [
        "/usr/bin/aplay",
        "-q",
        "--",
        "/tmp/chime.wav",
    ]


def test_audio_subprocess_env_scrubs_secrets():
    env = audio_subprocess_env(
        "linux",
        environ={
            "PATH": "/usr/bin",
            "XDG_RUNTIME_DIR": "/run/user/1000",
            "OPENAI_API_KEY": "sk-secret",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
        },
    )
    assert env["PATH"] == "/usr/bin"
    assert env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    assert "OPENAI_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env


def test_served_mode_skips_host_players_and_ssh_falls_back_to_bell(tmp_path):
    bells: list[int] = []
    served = ConsoleAudioNotificationDispatcher(
        platform="darwin",
        cache_dir=tmp_path,
        environ={"CHATBOOK_SERVED_CHILD": "1", "PATH": "/usr/bin"},
    )
    cfg = ConsoleAudioNotificationSettings(enabled=True, mode="chime")
    res = served.preview("run_finished", settings=cfg, bell_callback=lambda: bells.append(1))
    assert res.played is False and res.reason == "served_web_mode" and bells == []

    ssh = ConsoleAudioNotificationDispatcher(
        platform="darwin",
        cache_dir=tmp_path,
        environ={"SSH_CONNECTION": "1 2 3 4", "PATH": "/usr/bin"},
    )
    res_ssh = ssh.preview("run_finished", settings=cfg, bell_callback=lambda: bells.append(1))
    assert res_ssh.played is True and res_ssh.backend == "bell_fallback" and len(bells) == 1


def test_priority_tiered_cooldown_and_single_slot_pending(tmp_path):
    played: list[str] = []
    gate = threading.Event()
    started = threading.Event()

    def fake_run(argv, env, timeout, shutdown_event):
        played.append(Path(argv[-1]).name)
        started.set()
        gate.wait(timeout=2.0)
        return True, 0

    now = [100.0]
    disp = ConsoleAudioNotificationDispatcher(
        platform="darwin",
        cache_dir=tmp_path,
        environ={"PATH": "/usr/bin"},
        which=lambda name: "/usr/bin/afplay" if name == "afplay" else None,
        clock=lambda: now[0],
        subprocess_runner=fake_run,
    )
    cfg = ConsoleAudioNotificationSettings(enabled=True, mode="chime", cooldown_seconds=2.0)
    # Tier 1 starts playing.
    disp.notify("run_finished", settings=cfg)
    assert started.wait(timeout=2.0)
    # Tier 2 arrives mid-flight -> queued in pending slot (NOT dropped by Tier 1 cooldown).
    now[0] = 100.3
    disp.notify("ask_user", settings=cfg)
    gate.set()
    disp.wait_idle(timeout=2.0)
    assert len(played) == 2
    assert played[0].startswith("run_finished_")
    assert played[1].startswith("ask_user_")
    # Another Tier 1 within 2.0 s of Tier 2 is suppressed.
    now[0] = 100.8
    r = disp.notify("run_finished", settings=cfg)
    assert r.played is False and r.reason == "cooldown"


def test_real_slow_child_killed_immediately_on_shutdown(tmp_path):
    if sys.platform == "win32":
        pytest.skip("POSIX process-group kill test")
    disp = ConsoleAudioNotificationDispatcher(
        platform="linux",
        cache_dir=tmp_path,
        environ={"PATH": os.environ.get("PATH", "/usr/bin")},
        which=lambda name: sys.executable if name == "aplay" else None,
    )
    # Override argv builder via monkeypatch-like subclass or hook to run python sleep.
    started = threading.Event()

    def run_slow(argv, env, timeout, shutdown_event):
        started.set()
        return disp._run_posix_subprocess(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env,
            timeout=5.0,
            shutdown_event=shutdown_event,
        )

    disp._subprocess_runner = run_slow
    cfg = ConsoleAudioNotificationSettings(enabled=True, mode="chime")
    t0 = time.monotonic()
    disp.notify("run_finished", settings=cfg)
    assert started.wait(timeout=2.0)
    time.sleep(0.05)
    disp.shutdown(timeout=2.0)
    assert time.monotonic() - t0 < 2.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest Tests/Utils/test_audio_notifications.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_chatbook.Utils.audio_notifications'`.

- [ ] **Step 3: Implement `tldw_chatbook/Utils/audio_notifications.py`**

Implement the complete module following every spec requirement:
- `ConsoleAudioNotificationSettings` + `normalize_console_audio_notifications` + `get_audio_notifications_env_override`
- `AudioNotificationResult`
- Pure-stdlib 44.1 kHz 16-bit mono PCM WAV chime synthesizer (`_TONE_SPECS` for `run_finished`, `ask_user`, `needs_approval`, `run_failed`) with attack/decay envelopes, harmonic warmth, 5%-step volume baking, and atomic `0o700`/`0o600` cache under `get_user_data_dir() / "cache" / "audio_notifications"`.
- `validate_custom_sound_path` using `Utils/path_validation.py::validate_browsing_path`, checking `stat.S_ISREG`, `AUDIO_CUSTOM_EXTENSIONS`, and `AUDIO_CUSTOM_FILE_MAX_BYTES` (10 MiB).
- `select_audio_player` with strict per-player extension allowlists (`afplay`, `pw-play`, `paplay`, `aplay`, `ffplay`, `winsound`).
- `build_audio_argv` with exact per-player flags (no `--` on `afplay`/`ffplay`, `-i <path>` for `ffplay`, volume flags omitted in `chime` mode and scaled properly in `custom` mode).
- `audio_subprocess_env` scrubbing secrets per platform.
- `_run_posix_subprocess` (`Popen(..., start_new_session=True, stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL)` polling against both timeout and `shutdown_event`, killing process group with `os.killpg` + `proc.wait()`) and `_run_winsound` (`SND_FILENAME | SND_ASYNC` + `wave.open()` duration cap + `shutdown_event.wait` + `SND_PURGE`).
- `ConsoleAudioNotificationDispatcher` with priority tiers (`run_finished`=1; `ask_user`/`needs_approval`/`run_failed`=2), priority-tiered cooldown, single-flight non-daemon worker + 1-slot higher-priority pending slot, `preview()` (synchronous, bypassing cooldown/focus, returning exact validation/format messages without silently swapping to chime), `wait_idle()` (for deterministic tests), `shutdown()`, and content-free debug logs.

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `pytest Tests/Utils/test_audio_notifications.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add tldw_chatbook/Utils/audio_notifications.py Tests/Utils/test_audio_notifications.py
git commit -m "feat(console): add Utils/audio_notifications playback, chime synth, and dispatcher" -- tldw_chatbook/Utils/audio_notifications.py Tests/Utils/test_audio_notifications.py
```

---

### Task 3: Console Runtime, Controller & Interrupt-Round Integration

**Files:**
- Modify: `tldw_chatbook/Chat/console_runtime.py` (`__init__`, `ensure_chat_controller` ~L4981, `dispose` ~L6250, add `is_console_audio_busy`, `_ensure_audio_notification_dispatcher`, `_handle_console_audio_event`)
- Modify: `tldw_chatbook/Chat/console_chat_controller.py` (add `self.notify_audio_event`, invoke in `_set_run_state` ~L28261-28314 and `_publish_queue_chain_terminal` ~L28370-28395)
- Modify: `tldw_chatbook/Chat/console_interrupt_rounds.py` (`_note_pending` ~L994, `run_round` ~L1335, `on_pending_rounds_changed` ~L3214-3270)
- Test: `Tests/Chat/test_console_audio_notifications.py`

**Interfaces:**
- Consumes: `tldw_chatbook.Utils.audio_notifications` (imported lazily inside `ConsoleRuntime` and `on_pending_rounds_changed` only when needed), `tldw_chatbook.config.get_cli_setting`
- Produces:
  - `ConsoleRuntime.ensure_audio_notification_dispatcher() -> ConsoleAudioNotificationDispatcher`
  - `ConsoleRuntime.handle_console_audio_event(kind: str, session_id: str | None = None) -> bool`
  - `is_console_audio_busy(runtime: Any) -> bool`
  - `ConsoleChatController.notify_audio_event: Callable[[str, str | None], None] | None`

- [ ] **Step 1: Write failing integration tests in `Tests/Chat/test_console_audio_notifications.py`**

Create `Tests/Chat/test_console_audio_notifications.py` covering:
1. Background tab `COMPLETED` / `FAILED` fires `run_finished` / `run_failed` under `focus_policy="unfocused"`.
2. Active tab `COMPLETED` stays silent when Console is visible & terminal focused (`app_focus=True`), fires when `view_visible=False` (other screen/modal), fires when `app_focus=False` (blurred terminal), and fires when `focus_policy="always"`.
3. `STOPPED` and `BLOCKED` transitions never fire audio.
4. Queued prompt chain coalesces to a single `run_finished` at `_publish_queue_chain_terminal` (intermediate `terminal_notification_eligible=False` turns stay silent).
5. Interrupt rounds map `"question"` -> `"ask_user"` and `"approval"`/`"skill_install"`/`"skill_script"`/`"worktree_merge"`/`"chat_create"` -> `"needs_approval"`, check live `round_id` on UI thread (revoked round before `_apply` stays silent), and preserve 3-arg `on_pending_rounds_changed` test doubles.
6. Legacy `interrupt_bell`: suppressed for ALL interrupt rounds when `audio_notifications.enabled=True` (even when `ask_user=False` or suppressed by speech); preserved identically when `audio_notifications.enabled=False`.
7. `is_console_audio_busy()` returns `True` for active `SimpleAudioPlayer`, active `_LIVE_SINK`, active `_console_dictation_state != "idle"`, or active `_console_realtime`, and imports neither `sounddevice` nor `SimpleAudioPlayer` when untouched.
8. `ConsoleRuntime.dispose()` calls `dispatcher.shutdown()` and `notify_audio_event` is NOT wiped by view detach (`_CONSOLE_CONTROLLER_VIEW_CALLBACKS`).

- [ ] **Step 2: Run integration tests to verify they fail**

Run: `pytest Tests/Chat/test_console_audio_notifications.py -v`
Expected: FAIL (missing `notify_audio_event`, `is_console_audio_busy`, etc.).

- [ ] **Step 3: Wire `ConsoleRuntime`, `ConsoleChatController`, and `console_interrupt_rounds.py`**

1. In `tldw_chatbook/Chat/console_runtime.py`:
   - Initialize `self._audio_notification_dispatcher: Any | None = None` in `__init__`.
   - Add module-level `is_console_audio_busy(runtime: Any) -> bool` inspecting only `sys.modules.get("tldw_chatbook.TTS.audio_player")` (`_audio_player_instance.is_playing()`), `sys.modules.get("tldw_chatbook.Audio.streaming_sink")` (`_LIVE_SINK` under `_LIVE_SINK_LOCK`), and `runtime.view` (`_console_dictation_state`, `_console_realtime`).
   - Add `ensure_audio_notification_dispatcher(self)` that lazily imports `ConsoleAudioNotificationDispatcher` on first use.
   - Add `handle_console_audio_event(self, kind: str, session_id: str | None = None) -> bool` that checks `_disposed`, loads `[console] audio_notifications` (returning `False` immediately without importing `audio_notifications` when neither config nor `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` enables it!), evaluates `app.is_headless`, `focus_policy` (`session_id != active_session_id` / `view_visible is False` / `self.view is None` / `getattr(app, "app_focus", True) is False`), and `suppress_during_speech` (`is_console_audio_busy(self)`), then dispatches with a UI-thread-safe `bell_callback`.
   - In `ensure_chat_controller()`: set `self._chat_controller.notify_audio_event = self.handle_console_audio_event` (explicitly NOT in `_CONSOLE_CONTROLLER_VIEW_CALLBACKS`).
   - In `dispose()` `finally` block: if `self._audio_notification_dispatcher is not None`, call `self._audio_notification_dispatcher.shutdown()`.

2. In `tldw_chatbook/Chat/console_chat_controller.py`:
   - Declare `self.notify_audio_event: Callable[[str, str | None], None] | None = None` alongside `notify_run_outcome`.
   - In `_set_run_state` (once-guarded fresh transition into `COMPLETED` or `FAILED` with `terminal_notification_eligible == True`, regardless of whether `target == active_session_id`):
     ```python
     if (
         terminal_notification_eligible
         and run_state.status in (ConsoleRunStatus.COMPLETED, ConsoleRunStatus.FAILED)
         and previous_status
         not in {
             ConsoleRunStatus.BLOCKED,
             ConsoleRunStatus.COMPLETED,
             ConsoleRunStatus.FAILED,
             ConsoleRunStatus.STOPPED,
         }
         and self.notify_audio_event is not None
     ):
         audio_kind = (
             "run_finished"
             if run_state.status is ConsoleRunStatus.COMPLETED
             else "run_failed"
         )
         self.notify_audio_event(audio_kind, target)
     ```
   - In `_publish_queue_chain_terminal` (after `terminal_notification_eligible` check, for both background and active sessions):
     ```python
     if self.notify_audio_event is not None:
         audio_kind = (
             "run_finished"
             if status is ConsoleRunStatus.COMPLETED
             else "run_failed"
         )
         self.notify_audio_event(audio_kind, session_id)
     ```

3. In `tldw_chatbook/Chat/console_interrupt_rounds.py`:
   - Update `_note_pending(self, kind: str, *, raised: bool, session_id: str | None = None, round_id: str | None = None)` and pass `session_id=owning_session_id, round_id=round_id` from `run_round` (`raised=True` line 1335). Call `hook(total, kind, raised, session_id=session_id, round_id=round_id)` with `TypeError` fallback to `hook(total, kind, raised)` so 3-arg test doubles keep working.
   - Update `on_pending_rounds_changed(self, total: int, kind: str, raised: bool, *, session_id: str | None = None, round_id: str | None = None)`:
     - Inside `_apply()` on the UI thread:
       - Check whether `[console] audio_notifications` (with `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` override) is enabled.
       - If `enabled`: suppress legacy `interrupt_bell` unconditionally. If `raised` and the round is still live (`round_id is None and current > 0`, or `round_id` is still in `host.registries.get(kind, {})` and not revoked), map `"question"` -> `"ask_user"` and all other interrupt kinds -> `"needs_approval"` and call `notify_audio_event(mapped_kind, session_id)`.
       - If not `enabled`: run the exact existing `ring` -> `app.bell()` path unchanged.

- [ ] **Step 4: Run integration & existing regression tests**

Run: `pytest Tests/Chat/test_console_audio_notifications.py Tests/Chat/test_console_interrupt_attention.py Tests/Chat/test_console_interrupt_host_wiring.py Tests/UI/test_console_os_notifications.py -v`
Expected: PASS. Also check `pytest Tests/Architecture/test_layer_direction.py -v` -> PASS.

- [ ] **Step 5: Commit Task 3**

```bash
git add tldw_chatbook/Chat/console_runtime.py tldw_chatbook/Chat/console_chat_controller.py tldw_chatbook/Chat/console_interrupt_rounds.py Tests/Chat/test_console_audio_notifications.py
git commit -m "feat(console): wire runtime-owned audio notifications and interrupt_bell suppression" -- tldw_chatbook/Chat/console_runtime.py tldw_chatbook/Chat/console_chat_controller.py tldw_chatbook/Chat/console_interrupt_rounds.py Tests/Chat/test_console_audio_notifications.py
```

---

### Task 4: Settings UI (`Settings → Console Behavior`) & Non-Blocking Preview

**Files:**
- Modify: `tldw_chatbook/UI/Screens/settings_screen.py` (draft keys ~L1595, sync flag ~L4033, loaded/value/draft helpers ~L8106, compose section ~L20270, change handlers ~L29005, save/validation ~L33300, widget sync ~L34684, exclusive Test worker)
- Test: `Tests/UI/test_settings_console_audio_notifications.py`

**Interfaces:**
- Consumes: `normalize_console_audio_notifications`, `get_audio_notifications_env_override`, `validate_custom_sound_path`, `ConsoleAudioNotificationDispatcher` (from `Utils/audio_notifications.py`), `ConsoleRuntime.ensure_audio_notification_dispatcher()` (or fallback local preview dispatcher).
- Produces: Canonical Settings widgets under `#settings-console-audio-notifications-*`, flat `audio_notifications.<key>` draft keys persisted into `[console.audio_notifications]`, injectable preview seam `_audio_notification_preview_runner` for headless tests.

- [ ] **Step 1: Write failing mounted Settings UI tests in `Tests/UI/test_settings_console_audio_notifications.py`**

Create `Tests/UI/test_settings_console_audio_notifications.py` covering:
1. Mount `SettingsScreen` on Console Behavior: verify all Audio notifications widgets render with default values, custom path inputs are dimmed (`disabled is True`) when `mode == "chime"`, and per-event `Collapsible` starts collapsed when no overrides are set.
2. Toggle master ON, switch mode to `custom` (verify custom path inputs become enabled), set `volume = "75"`, `cooldown = "2.5"`, toggle `ask_user` OFF, enter a valid tmp `.wav` file, save, reload config file, and verify `[console.audio_notifications]` persisted all exact fields (`volume == 0.75`, `cooldown_seconds == 2.5`, `ask_user is False`, etc.).
3. Validation failure: entering `volume = "150"`, `cooldown = "99"`, or a nonexistent custom path blocks Save and displays an inline error on `#settings-console-behavior-result`.
4. Env-override banner: when `TLDW_CONSOLE_AUDIO_NOTIFICATIONS=0` is set, the status note is visible naming the env var.
5. **Test sound** button: triggers the exclusive preview worker with the current **unsaved draft** settings (even when `enabled=False`) via the injectable preview seam and writes `AudioNotificationResult.message` safely into `#settings-console-audio-notifications-test-result` without blocking or emitting real audio.

- [ ] **Step 2: Run UI tests to verify they fail**

Run: `pytest Tests/UI/test_settings_console_audio_notifications.py -v`
Expected: FAIL (widgets not found).

- [ ] **Step 3: Implement Audio Notifications section in `tldw_chatbook/UI/Screens/settings_screen.py`**

1. Register all 15 flat keys (`audio_notifications.enabled`, `audio_notifications.mode`, `audio_notifications.focus_policy`, `audio_notifications.volume`, `audio_notifications.cooldown_seconds`, `audio_notifications.suppress_during_speech`, `audio_notifications.run_finished`, `audio_notifications.run_failed`, `audio_notifications.ask_user`, `audio_notifications.needs_approval`, `audio_notifications.custom_sound_path`, `audio_notifications.custom_sound_run_finished`, `audio_notifications.custom_sound_run_failed`, `audio_notifications.custom_sound_ask_user`, `audio_notifications.custom_sound_needs_approval`) in the `CONSOLE_BEHAVIOR` key sets alongside `os_notifications.*`.
2. Add `_loaded_console_audio_notifications()`, `_console_audio_notification_value(key)`, `_stage_console_audio_notification(key, value)`, and `_sync_console_audio_notification_custom_state()` (dims custom inputs when `mode != "custom"`). Keep `audio_notifications.volume` draft comparisons consistent by converting loaded float (`0.6`) to display percent (`"60"`) on mount/sync and staging raw string (or parsed float) against the formatted loaded representation so mount never triggers false dirty state.
3. Compose the section directly under `#settings-console-os-notifications-needs-approval` using existing token-backed classes (`destination-section`, `StateCheckbox`, `Select`, `Input`, `Collapsible`, `Button`, `SettingsResultLine`):
   - Env-override notice (`#settings-console-audio-notifications-env-note`, shown when `get_audio_notifications_env_override()[0] is not None`)
   - Master checkbox, Mode select (`chime`/`bell`/`custom`), Focus policy select (`unfocused`/`always`)
   - Volume (`0–100` integer input) + Cooldown (`0–30` decimal input) + `Suppress while speaking or dictating` checkbox
   - 4 event checkboxes (`run_finished`, `run_failed`, `ask_user`, `needs_approval`)
   - Shared `Custom sound file` input + `Collapsible(title="Per-event custom sound overrides", collapsed=not any_override_set)` with 4 override inputs
   - Preview row: event `Select` + `Button("Test sound", id="settings-console-audio-notifications-test")` + `SettingsResultLine(id="settings-console-audio-notifications-test-result")`
4. Add Save validation in the `CONSOLE_BEHAVIOR` save branch:
   - Parse integer `volume` in `0..100` -> `round(int_val / 100.0, 2)`
   - Parse finite float `cooldown_seconds` in `0.0..30.0`
   - When `mode == "custom"`, validate every non-empty `custom_sound_*` path with `validate_custom_sound_path`; refuse Save with inline error if invalid.
   - Persist normalized `console_values["audio_notifications"]` dict.
5. Add `@on(Button.Pressed, "#settings-console-audio-notifications-test")` launching `self.run_worker(..., exclusive=True, group="settings_audio_preview")`:
   - Builds `ConsoleAudioNotificationSettings` from current draft (forcing `enabled=True` for preview).
   - Calls `asyncio.to_thread(...)` with UI-thread-safe `bell_callback` (`self.app.call_from_thread(self.app.bell)`).
   - Sets `#settings-console-audio-notifications-test-result` to `escape_markup(result.message)`.
   - Cancel preview worker in `on_unmount` / `on_screen_suspend`.

- [ ] **Step 4: Run Settings UI & design-token governance tests**

Run: `pytest Tests/UI/test_settings_console_audio_notifications.py Tests/UI/test_settings_console_os_notifications_journeys.py Tests/UI/test_design_token_governance.py -v`
Expected: PASS.

- [ ] **Step 5: Commit Task 4**

```bash
git add tldw_chatbook/UI/Screens/settings_screen.py Tests/UI/test_settings_console_audio_notifications.py
git commit -m "feat(settings): add Console audio notifications controls and preview worker" -- tldw_chatbook/UI/Screens/settings_screen.py Tests/UI/test_settings_console_audio_notifications.py
```

---

### Task 5: Living Architecture Doc Update & Final Targeted Verification

**Files:**
- Modify: `Docs/Architecture/notifications.md`

**Interfaces:**
- Consumes: Implemented code from Tasks 1–4.
- Produces: Updated `Docs/Architecture/notifications.md` section documenting the Console audio notification channel (ADR-361).

- [ ] **Step 1: Update `Docs/Architecture/notifications.md`**

Append a `## Console audio notification channel (ADR-361)` section directly after `## Console OS notification channel (ADR-282)` documenting:
- Authoritative module (`Utils/audio_notifications.py`), config table (`[console.audio_notifications]`), env override (`TLDW_CONSOLE_AUDIO_NOTIFICATIONS`), Settings surface (`Settings → Console Behavior`).
- Runtime ownership (`ConsoleRuntime` lazy dispatcher + `dispose()` shutdown reaping), exact hook sites (`_set_run_state`, `_publish_queue_chain_terminal`, `console_interrupt_rounds.py::on_pending_rounds_changed`), focus policy, speech-busy probe, and `interrupt_bell` suppression.
- Platform playback matrix, format allowlists, served-mode skip, SSH bell fallback, and security invariants.

- [ ] **Step 2: Run full targeted verification suite**

Run:
```bash
pytest Tests/test_config_console_defaults.py -k "os_notifications or audio_notifications" \
  Tests/Utils/test_audio_notifications.py \
  Tests/Chat/test_console_audio_notifications.py \
  Tests/Chat/test_console_interrupt_attention.py \
  Tests/Chat/test_console_interrupt_host_wiring.py \
  Tests/UI/test_settings_console_audio_notifications.py \
  Tests/UI/test_console_os_notifications.py \
  Tests/UI/test_settings_console_os_notifications_journeys.py \
  Tests/UI/test_design_token_governance.py \
  Tests/Architecture/test_layer_direction.py -v
```
Expected: All tests PASS.

- [ ] **Step 3: Check boot-budget / cold-import safety**

Run targeted boot-budget test if present:
```bash
pytest Tests/Performance/ -k "boot_budget or ui_ready" -v
```
Expected: PASS (zero new modules added to cold-boot import set because `audio_notifications` is imported lazily).

- [ ] **Step 4: Commit Task 5**

```bash
git add Docs/Architecture/notifications.md
git commit -m "docs(architecture): document Console audio notification channel (ADR-361)" -- Docs/Architecture/notifications.md
```
