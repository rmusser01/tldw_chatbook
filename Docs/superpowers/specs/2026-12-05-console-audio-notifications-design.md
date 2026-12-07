# Console Audio Notifications — Design Spec

Date: 2026-12-05
Status: Draft (awaiting user review)
Governance:
- `ADR required: yes`
- `ADR path: backlog/decisions/375-console-audio-notifications.md`
- `Reason: Introduces a cross-platform audio notification runtime boundary (synthesized WAV cache, native fixed-argv audio players, Windows winsound async lifecycle, and shutdown reaping), new [console.audio_notifications] config/Settings surface, and explicit suppression semantics for legacy [console] interrupt_bell.`

Related ADRs & docs:
- [ADR-150](../../../backlog/decisions/150-design-token-system-and-design-language.md) & [ADR-161](../../../backlog/decisions/161-component-pattern-library.md) (design tokens & Settings component patterns)
- [ADR-282](../../../backlog/decisions/282-console-os-notification-dispatch.md) (opt-in Console OS desktop notifications — sibling presentation channel & subprocess safety model)
- [ADR-299](../../../backlog/decisions/299-tui-keybinding-and-footer-hint-conventions.md) (TUI keybinding and UI conventions)
- [ADR-314](../../../backlog/decisions/314-human-input-wait-timeout-budget.md) (human-input waits for `ask_user` and approval rounds)
- [Docs/Architecture/notifications.md](../../Architecture/notifications.md), [console.md](../../Architecture/console.md), [speech.md](../../Architecture/speech.md), [web-server.md](../../Architecture/web-server.md)

---

## 1. Goal & Scope

Give Console users an opt-in audio notification channel so they know when an agent finishes its turn, fails, asks a question (`ask_user`), or requires approval/confirmation — especially when juggling multiple Console conversations, visiting another screen, or working in another desktop window.

### Capabilities
- **User-selectable audio mode**:
  - `chime` (default): four distinct, gentle synthesized PCM WAV chimes cached locally and played via native OS audio tools (zero new dependencies, zero binary assets checked into git).
  - `bell`: Textual's terminal bell (`app.bell()`), ideal for SSH/tmux or minimal setups.
  - `custom`: validated local audio file(s) with a shared fallback path and optional flat per-event overrides.
- **Configurable focus policy**:
  - `unfocused` (default): fires when the event's conversation is not actively viewed — another Console conversation tab is active, Console is hidden/detached behind another screen or modal, or the terminal window lost OS focus (`app.app_focus is False`).
  - `always`: fires even when actively viewing that conversation.
- **Four independent event toggles** with distinct default tones:
  - `run_finished` (primary turn completed, coalesced to end of queued prompt chains)
  - `run_failed` (primary turn failed)
  - `ask_user` (agent or sub-agent asked a question)
  - `needs_approval` (tool approval, skill install/script confirm, worktree merge confirm, or agent chat-create confirm)
- **Clean coexistence**:
  - Opt-in (`enabled = false` by default).
  - When enabled, suppresses legacy `[console] interrupt_bell` on all interrupt rounds so users never get double beeps or unexpected terminal bells for unchecked events.
  - Isolated from `SimpleAudioPlayer` so chimes never abort live TTS; optionally suppresses chimes while TTS, dictation, or realtime voice is active.
  - Safe in headless tests, served web mode (`CHATBOOK_SERVED_CHILD=1`), and SSH sessions (`SSH_CONNECTION` / `SSH_TTY`).

### Out of Scope (Non-Goals)
- Persisting audio events into the Watchlists notifications inbox (`ClientNotificationsDB`) or coupling audio preferences to `[console.os_notifications]`.
- Audio playback inside the browser for served web mode (`tldw-serve` / `textual-serve`); served mode skips host audio playback honestly.
- Bundling third-party audio packs or adding new Python audio dependencies (`sounddevice`, `playsound`, etc.).
- Per-conversation mute rules or custom sound-pack marketplaces (can be layered later if needed).
- Firing audio on internal fleet sub-agent completion (sub-agents only notify when they explicitly raise an `ask_user` or approval interrupt round) or on user-initiated `STOPPED` / hook-`BLOCKED` transitions.

---

## 2. Configuration Schema & Normalization

Configured as a flat sibling table to `[console.os_notifications]` in `config.toml` and `tldw_chatbook/Config_Files/default_config.toml`:

```toml
[console.audio_notifications]
enabled = false                  # Opt-in master toggle. Env override: TLDW_CONSOLE_AUDIO_NOTIFICATIONS
mode = "chime"                   # "chime" | "bell" | "custom"
focus_policy = "unfocused"       # "unfocused" | "always"
volume = 0.6                     # 0.0–1.0 (baked into synthesized chimes; best-effort player flag for custom)
cooldown_seconds = 1.5           # 0.0–30.0 minimum gap within same/lower priority tier
suppress_during_speech = true    # Skip audio while TTS playback, dictation, or realtime voice is active

run_finished = true              # Primary turn completed (coalesced across queued prompt chains)
run_failed = true                # Primary turn failed
ask_user = true                  # Agent or sub-agent asked a question (ask_user)
needs_approval = true            # Tool approval, skill install/script, worktree merge, or chat-create confirm

custom_sound_path = ""           # Shared fallback audio file when mode = "custom"
custom_sound_run_finished = ""   # Optional per-event override (blank -> custom_sound_path)
custom_sound_run_failed = ""     # Optional per-event override (blank -> custom_sound_path)
custom_sound_ask_user = ""       # Optional per-event override (blank -> custom_sound_path)
custom_sound_needs_approval = "" # Optional per-event override (blank -> custom_sound_path)
```

### Normalization Rules (`ConsoleAudioNotificationSettings`)
- Frozen dataclass in `tldw_chatbook/Utils/audio_notifications.py`.
- `normalize_console_audio_notifications(values, *, env_override=...)` coerces every field defensively so corrupt or hand-edited TOML can never crash the app or widen `enabled` to `True`:
  - `enabled`: `coerce_bool_flag(..., False)`, overridden by `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` when that env var is set and non-empty (matching `TLDW_CONSOLE_INTERRUPT_BELL` precedence: env -> config -> default).
  - `mode`: `"chime"` if not in `{"chime", "bell", "custom"}`.
  - `focus_policy`: `"unfocused"` if not in `{"unfocused", "always"}`.
  - `volume`: float clamped to `[0.0, 1.0]`, default `0.6`.
  - `cooldown_seconds`: float clamped to `[0.0, 30.0]`, default `1.5`.
  - `suppress_during_speech`, `run_finished`, `run_failed`, `ask_user`, `needs_approval`: `coerce_bool_flag(..., True)`.
  - `custom_sound_*`: stripped `str` (`""` if non-string or blank).
- Helper methods:
  - `allows(kind: AudioNotificationKind) -> bool`: `self.enabled and getattr(self, kind, False)`
  - `custom_path_for(kind: AudioNotificationKind) -> str`: returns per-event `custom_sound_<kind>` if non-empty, else `custom_sound_path`.
  - `to_config() -> dict[str, object]`: serializes the flat dict shape for config persistence.

---

## 3. Audio Module Architecture (`Utils/audio_notifications.py`)

`tldw_chatbook/Utils/audio_notifications.py` owns all audio synthesis, validation, player selection, subprocess execution, cooldown, and single-flight/priority scheduling. It has **zero Textual or UI imports**; bell delivery is passed in as a callback (`bell_callback: Callable[[], None] | None`).

### 3.1 Built-in Chime Synthesis & Cache
- Synthesizes four distinct, soft, non-jarring 44.1 kHz 16-bit mono PCM WAV chimes using Python stdlib (`math`, `struct`, `wave`) with smooth attack/decay envelopes and gentle 2nd/3rd harmonic warmth (no square waves or hard-cut clicks):
  - `run_finished`: gentle ascending two-note perfect fifth (e.g., C5 -> G5, ~280 ms) — calm "ready for your turn" cue.
  - `ask_user`: soft rising major-sixth/inquisitive interval (e.g., D5 -> B5, ~260 ms) — clearly distinct from `run_finished`.
  - `needs_approval`: crisp double-tap mid-tone ping (two short ~90 ms pulses at A5 separated by 60 ms, ~240 ms total) — attention cue.
  - `run_failed`: muted descending minor third (e.g., E4 -> C#4, ~300 ms) — understated error cue.
- `volume` is quantized to 5% steps (`round(volume * 20) * 5`) and baked directly into PCM sample amplitude (scaled with safe headroom, peak <= 0.85 of int16 full scale), giving identical loudness control on every OS and audio backend (including `aplay` and `winsound`).
- Cache location: `get_user_data_dir() / "cache" / "audio_notifications"` (injectable `cache_dir` parameter for tests), directory mode `0o700` on POSIX, files written via temp file + `os.replace()` with mode `0o600`, named `<kind>_v1_vol<pct>.wav`.
- If the cache directory cannot be created or written (read-only filesystem / permission error), synthesis logs a content-free debug message and falls back gracefully to `bell` without raising.

### 3.2 Platform Playback Backends, Format Allowlists & Exact Argv
Audio playback never touches `TTS/audio_player.py::SimpleAudioPlayer` (which is a single-slot global that calls `.stop()` and would abort live TTS).

Each backend declares a strict **format allowlist** so unsupported containers are never handed to raw decoders (notably preventing `aplay` from playing MP3/FLAC as white noise, and macOS `afplay` from silently failing on `.ogg`):

| Platform | Player (priority order) | Allowed Extensions | Exact Fixed Argv (`path` is resolved absolute path) | Volume Flag (`custom` mode only) |
| --- | --- | --- | --- | --- |
| `darwin` | `/usr/bin/afplay` (or `afplay` on `PATH`) | `.wav`, `.aiff`, `.aif`, `.mp3`, `.m4a`, `.flac` | `[bin, "-v", f"{vol:.2f}", path]` (no `--`) | `-v 0.00..1.00` |
| `darwin` (fallback for `.ogg`) | `ffplay` | `.wav`, `.aiff`, `.aif`, `.flac`, `.ogg`, `.mp3`, `.m4a` | `[bin, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", str(int(round(vol * 100))), "-i", path]` | `-volume 0..100` |
| `linux` | `pw-play` | `.wav`, `.flac`, `.ogg`, `.aiff`, `.aif` | `[bin, "--volume", f"{vol:.2f}", "--", path]` | `--volume 0.00..1.00` |
| `linux` | `paplay` | `.wav`, `.flac`, `.ogg`, `.aiff`, `.aif` | `[bin, "--volume", str(int(round(vol * 65536))), "--", path]` | `--volume 0..65536` |
| `linux` | `aplay` | `.wav` **only** | `[bin, "-q", "--", path]` | *(system volume; chimes pre-scaled)* |
| `linux` | `ffplay` | `.wav`, `.aiff`, `.aif`, `.flac`, `.ogg`, `.mp3`, `.m4a` | `[bin, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", str(int(round(vol * 100))), "-i", path]` | `-volume 0..100` |
| `win32` | stdlib `winsound` | `.wav` **only** | `winsound.PlaySound(path, SND_FILENAME \| SND_ASYNC)` + cancelable wait + `SND_PURGE` on timeout/shutdown | *(system volume; chimes pre-scaled)* |
| `win32` (fallback for non-WAV) | `ffplay` | `.wav`, `.aiff`, `.aif`, `.flac`, `.ogg`, `.mp3`, `.m4a` | `[bin, "-nodisp", "-autoexit", "-loglevel", "quiet", "-volume", str(int(round(vol * 100))), "-i", path]` | `-volume 0..100` |

Note: For built-in chimes (`mode = "chime"`), volume is baked directly into the WAV PCM samples, so player volume flags are **omitted** (e.g., `[bin, path]` for `afplay`, `[bin, "--", path]` for `pw-play`/`paplay`, `[bin, "-nodisp", "-autoexit", "-loglevel", "quiet", "-i", path]` for `ffplay`). Player volume flags in the table above are passed **only** for `mode = "custom"`.

### 3.3 Custom Sound File Validation
`validate_custom_sound_path(raw_path: str) -> tuple[Path | None, str | None]` validates user-configured audio paths through `Utils/path_validation.py`:
1. Reject blank/whitespace-only, null bytes, or control characters.
2. Expand `~` and resolve symlinks (`Path.resolve(strict=True)` via `validate_browsing_path` / path validation).
3. Verify `stat.S_ISREG(st.st_mode)` — rejects directories, FIFOs, sockets, and device nodes.
4. Verify extension (lowercased) is in `{".wav", ".aiff", ".aif", ".flac", ".ogg", ".mp3", ".m4a"}`.
5. Enforce a **10 MiB** file-size cap (`AUDIO_CUSTOM_FILE_MAX_BYTES = 10 * 1024 * 1024`).
6. During live notification dispatch: invalid/missing/unsupported custom file logs a fixed debug reason and falls back to the built-in chime (or `bell` if local playback is unavailable). During Settings **Test**: returns the exact fixed-copy validation reason without silently substituting a chime, so the user knows why their custom file didn't play.

### 3.4 Environment Guards & Fallbacks
Evaluated before spawning any player:
- **Headless (`is_headless=True`)**: Skip immediately (never play audio or emit `\a` control bytes).
- **Served web mode (`os.environ.get("CHATBOOK_SERVED_CHILD") == "1"`)**:
  - `mode == "bell"`: call `bell_callback()` (terminal BEL travels over WebSocket to xterm.js).
  - `mode in {"chime", "custom"}`: skip with debug log (`reason="served_web_mode"`). Never play sound on the server host.
- **SSH session (`SSH_CONNECTION` or `SSH_TTY` set)** or **no compatible local audio player installed**:
  - Automatically fall back to `bell_callback()` (when `not is_headless`), returning `backend="bell_fallback"`.
  - Thread safety: callers supply a UI-thread-safe `bell_callback` (e.g., invoking `app.bell()` directly when on the event-loop thread, or marshaling via `app.call_from_thread(app.bell)` whenever `bell_callback` can be reached from a worker thread such as `asyncio.to_thread` preview or fallback after cache-write failure).
- **Zero volume (`volume == 0.0`)**:
  - In `chime`/`custom` mode, skip playback cleanly (`reason="volume_zero"`); `bell` mode still rings.

### 3.5 Security, Process Lifetime & Concurrency
- **Scrubbed subprocess environment** (ADR-282 discipline):
  - `darwin`: `{"PATH": os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"}`.
  - `linux`: `PATH` plus present entries from `("XDG_RUNTIME_DIR", "PULSE_SERVER", "PULSE_COOKIE", "PIPEWIRE_REMOTE", "ALSA_CONFIG_PATH", "HOME")`.
  - `win32` (`ffplay` fallback): `PATH`, `SYSTEMROOT`, `TEMP`, `TMP`.
  - LLM provider keys, tokens, and app secrets are never inherited.
- **Bounded playback & instant shutdown reaping**:
  - Playback cap: **3.0 s** for built-in chimes, **5.0 s** for `custom` files.
  - POSIX subprocesses launch via `subprocess.Popen(..., start_new_session=True, stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL, env=scrubbed_env)`. The worker thread polls/waits against both the playback timeout and a `shutdown_event: threading.Event`.
  - On timeout or `shutdown_event.is_set()`, the worker kills the child process group (`os.killpg(proc.pid, signal.SIGKILL)` with `proc.kill()` fallback) and calls `proc.wait()` to guarantee zero orphaned/zombie processes and zero quit delay.
  - Windows `winsound` uses `SND_FILENAME | SND_ASYNC`, reads `.wav` duration via `wave.open()` capped to `min(duration + 0.25, cap_s)`, waits on `shutdown_event.wait(timeout=wait_s)`, and calls `winsound.PlaySound(None, SND_PURGE)` if woken early by shutdown or timeout.
- **Non-daemon worker thread**: Matches ADR-282's orderly-shutdown guarantee while remaining non-blocking on the UI thread; because `ConsoleRuntime.dispose()` sets `shutdown_event`, exit wakes and reaps within milliseconds.
- **Priority-tiered cooldown & 1-slot pending queue** (`ConsoleAudioNotificationDispatcher`):
  - Two priority tiers:
    - **Tier 2 (urgent)**: `ask_user`, `needs_approval`, `run_failed`
    - **Tier 1 (normal)**: `run_finished`
  - **Cooldown**: Track `(last_played_monotonic, last_played_tier)`. An incoming event within `cooldown_seconds` is suppressed only if `event_tier <= last_played_tier`. A Tier 2 event (`ask_user` / `needs_approval` / `run_failed`) is **never** suppressed by a recent Tier 1 `run_finished` chime.
  - **Single-flight + 1-slot pending**: At most 1 audio playback thread runs at a time. If an event arrives while a clip is already playing:
    - If `event_tier > active_tier` (or replaces a lower-tier pending event), store it in a single pending slot (`_pending_event`) to play immediately when the current ~300 ms clip finishes.
    - Same/lower-tier overlapping bursts are absorbed cleanly without spawning concurrent `afplay`/`paplay` processes.
- **Content-free failure logs**: Never log file paths, conversation titles, argv, stdout/stderr, or raw exception messages — only `kind`, `mode`, `backend`, and `returncode` or `type(exc).__name__`.
- **Structured result for preview**:
  ```python
  @dataclass(frozen=True)
  class AudioNotificationResult:
      played: bool
      backend: str          # "afplay" | "pw-play" | "paplay" | "aplay" | "ffplay" | "winsound" | "bell" | "bell_fallback" | "none"
      reason: str           # fixed enum-like code / safe display message key
      message: str          # fixed user-facing status copy (no unescaped paths/exceptions)
  ```

---

## 4. Console Integration & Behavioral Contracts

### 4.1 Ownership (`ConsoleRuntime`)
- `ConsoleRuntime` (`tldw_chatbook/Chat/console_runtime.py`) constructs and owns one `ConsoleAudioNotificationDispatcher`.
- When `ConsoleRuntime` builds `ConsoleChatController`, it binds `controller.notify_audio_event = runtime._handle_console_audio_event`.
- `notify_audio_event` is **runtime-owned** and MUST NOT be listed in `_CONSOLE_CONTROLLER_VIEW_CALLBACKS`, so it remains active when `ChatScreen` is suspended or detached (Home, Library, Watchlists, Settings).
- `ConsoleRuntime.dispose()` calls `dispatcher.shutdown()` so any active sound terminates and reaps immediately.

### 4.2 Exact Once-Guarded Hook Sites
Existing toast and OS desktop notification callbacks (`notify_run_outcome`, `notify_run_failure`, `park_pending_approval`) remain unchanged.

| Event | Exact Hook Site | Guard / Dedupe Contract | Mapped Kind |
| --- | --- | --- | --- |
| Primary run finished | `ConsoleChatController._set_run_state` & `_publish_queue_chain_terminal` | `status is COMPLETED`, `terminal_notification_eligible`, fresh transition (`previous_status not in {BLOCKED, COMPLETED, FAILED, STOPPED}`); mutually exclusive across single turns and queued chains | `run_finished` |
| Primary run failed | `ConsoleChatController._set_run_state` & `_publish_queue_chain_terminal` | `status is FAILED`, `terminal_notification_eligible`, same fresh-transition guard | `run_failed` |
| Agent asks question | `console_interrupt_rounds.py::run_round` -> `_note_pending(kind="question", raised=True, session_id=owning_session_id, round_id=round_id)` | Fires once per newly armed live round (never on tab-switch remount); covers primary agent and sub-agent `ask_user` | `ask_user` |
| Approval / confirm needed | `console_interrupt_rounds.py::run_round` -> `_note_pending(kind in {"approval", "skill_install", "skill_script", "worktree_merge", "chat_create"}, raised=True, session_id=owning_session_id, round_id=round_id)` | Same once-per-live-round guarantee | `needs_approval` |

- `STOPPED`, `BLOCKED`, and `IDLE` transitions never trigger audio.
- Internal fleet sub-agent completions do not hit primary `_set_run_state` and remain silent; sub-agent `ask_user` / approval rounds enter `run_round` and trigger normally.
- `_note_pending` / `on_pending_rounds_changed` pass `session_id` and `round_id` as optional keyword arguments with a `TypeError` fallback to preserve compatibility with existing 3-argument test doubles.

### 4.3 UI-Thread Eligibility Evaluation (Focus, Live-Round, Speech Coexistence)
All eligibility checks run on the UI event-loop thread (for worker-thread interrupt rounds, inside the `_apply()` closure already marshaled via `app.call_from_thread` in `on_pending_rounds_changed`):

1. **Stale-round guard** (interrupt rounds only): Verify `round_id` is still registered and unrevoked in `host.registries[kind]` (or `host.pending_total() > 0` when `round_id` is omitted). A round cancelled before `_apply()` runs never plays a ghost chime.
2. **Settings gate**: Read `[console] audio_notifications` normalized with `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` env override; require `settings.allows(kind)`.
3. **Headless gate**: Skip if `bool(getattr(app, "is_headless", False))`.
4. **Focus gate**:
   - `focus_policy == "always"` -> eligible.
   - `focus_policy == "unfocused"` -> eligible iff **any** hold:
     - `session_id is not None and session_id != (controller.store.active_session_id or "")` (background conversation tab)
     - `controller._interrupt_host.view_visible is False` (another screen or modal is on top of Console)
     - `runtime.view is None` (Console view detached/not yet opened)
     - `getattr(app, "app_focus", True) is False` (terminal window blurred via Textual `AppBlur`/`AppFocus`)
5. **Speech-busy gate** (when `settings.suppress_during_speech` is `True`):
   - `is_console_audio_busy(app, runtime)` performs an O(1), zero-import-side-effect check against **already-instantiated** audio/voice state only:
     - Legacy file TTS player (`TTS.audio_player._audio_player` if already constructed and state is playing)
     - Active streaming TTS sink on the app/TTS event handler if already initialized and playing
     - Attached Console view (`runtime.view`) active dictation (`_dictation` recording/active) or live realtime voice (`_realtime` active session)
   - Never lazily imports `sounddevice` or constructs a `SimpleAudioPlayer` singleton.
6. **Dispatch**: Call `dispatcher.notify(kind, settings=settings, bell_callback=app.bell)` — `bell` runs directly on the UI thread; `chime`/`custom` runs off-thread inside the dispatcher.

### 4.4 Interaction with Legacy `[console] interrupt_bell`
Inside `on_pending_rounds_changed` (`_apply()` on the UI thread):
- Load normalized `ConsoleAudioNotificationSettings`.
- When `audio_settings.enabled` is `True`: **suppress legacy `interrupt_bell` for all interrupt rounds**, even if the specific event toggle is unchecked or skipped by cooldown/speech suppression. This prevents double beeps and prevents hidden `interrupt_bell = true` from firing unexpectedly when the user unchecked an event in Audio Notifications Settings.
- When `audio_settings.enabled` is `False` (default): legacy `[console] interrupt_bell` retains its exact existing behavior with zero regression.

---

## 5. Settings UI (`Settings → Console Behavior`)

Added directly beneath **OS notifications** in `tldw_chatbook/UI/Screens/settings_screen.py`, reusing existing `$ds-*` design-token-backed widgets and CSS classes (`destination-section`, `StateCheckbox`, `Select`, `Input`, `Collapsible`, `Button`, `SettingsResultLine`) — zero new hex literals or ad-hoc stylesheets (ADR-150).

### Layout & Controls
1. `Static("Audio notifications", classes="destination-section")`
2. Conditional env-override notice (`Static`, hidden unless `TLDW_CONSOLE_AUDIO_NOTIFICATIONS` is set): `"Effective enabled state is overridden by TLDW_CONSOLE_AUDIO_NOTIFICATIONS=<val>."`
3. Master toggle: `StateCheckbox("Enable audio notifications")` — tooltip notes it replaces the legacy off-screen terminal bell while enabled.
4. Mode (`Select`): `Built-in chime` (`chime`) / `Terminal bell` (`bell`) / `Custom audio file` (`custom`).
5. Focus policy (`Select`): `When unfocused (other tab, screen, or window)` (`unfocused`) / `Always` (`always`).
6. Compact numeric row:
   - Volume (`Input`, `0–100`%, `restrict=r"^[0-9]*$"`, mapped to `0.0–1.0`; tooltip notes uniform scaling for built-in chimes and best-effort scaling for custom files)
   - Cooldown (`Input`, `0–30` s, `restrict=r"^[0-9]*\.?[0-9]*$"`)
7. `StateCheckbox("Suppress while speaking or dictating")`
8. Four per-event `StateCheckbox` rows:
   - `Sound: turn finished`
   - `Sound: turn failed`
   - `Sound: agent question`
   - `Sound: approval needed`
9. Custom audio file controls (dimmed via `disabled = (mode != "custom")`, never hidden, matching the RAG settings convention):
   - Shared `Custom sound file` `Input` (`placeholder="/path/to/chime.wav"`)
   - `Collapsible(title="Per-event custom sound overrides", collapsed=True)` (auto-expanded on initial load only if any per-event override is non-empty) containing four `Input` rows: `Turn finished`, `Turn failed`, `Agent question`, `Approval needed`.
10. Preview row:
    - Event `Select` (`Turn finished` / `Turn failed` / `Agent question` / `Approval needed`) + `Button("Test sound")`
    - Dedicated `SettingsResultLine` (`id="settings-console-audio-notifications-test-result"`) displaying fixed, markup-safe status copy from `AudioNotificationResult.message`.

### Draft, Save Validation & Non-Blocking Preview
- **Draft keys**: Flat `audio_notifications.<key>` entries in `CONSOLE_BEHAVIOR` draft/dirty/reset/save machinery, identical in pattern to `os_notifications.<key>`.
- **Save validation**:
  - `volume`: must parse as integer `0..100`.
  - `cooldown_seconds`: must parse as finite float `0.0..30.0`.
  - When `mode == "custom"`: every non-empty custom path must pass `validate_custom_sound_path`; any invalid non-empty path blocks Save with an inline error on `#settings-console-behavior-result`. Leaving all custom paths blank is permitted and shows a status note that built-in chimes will be used as fallback until a file is configured.
  - Invalid entries display an inline error on `#settings-console-behavior-result` and block Save until corrected.
- **Test button worker**:
  - Runs via `self.run_worker(..., exclusive=True, group="settings_audio_preview")`:
    - Builds a `ConsoleAudioNotificationSettings` snapshot from the **current draft** (ignoring `enabled=False` and env override so users can audition sounds before enabling/saving).
    - Runs `asyncio.to_thread(dispatcher.preview, event_kind, settings=draft_settings, bell_callback=ui_safe_bell, is_headless=bool(app.is_headless))` off the UI thread so playback never freezes the TUI, while `ui_safe_bell` marshals `app.bell()` safely back to the UI thread via `app.call_from_thread(app.bell)` (skipped with `"Skipped: headless mode"` when `app.is_headless`).
    - Unmounting Settings cancels any active preview worker cleanly.
  - Uses an injectable preview seam on `SettingsScreen` / `ConsoleAudioNotificationDispatcher` so headless UI tests never emit real audio or terminal bell bytes.

---

## 6. Files Touched

| File | Responsibility |
| --- | --- |
| `backlog/decisions/375-console-audio-notifications.md` | ADR recording playback/runtime boundary, synthesized cache, security/shutdown reaping, and `interrupt_bell` replacement |
| `tldw_chatbook/Utils/audio_notifications.py` | New module: `ConsoleAudioNotificationSettings`, WAV chime synthesizer + atomic cache, custom path validator, per-player format allowlists & argv builders, scrubbed-env `Popen`/`winsound` runner, `ConsoleAudioNotificationDispatcher` (priority cooldown, 1-slot pending, shutdown) |
| `tldw_chatbook/Config_Files/default_config.toml` | Add documented `[console.audio_notifications]` default block |
| `tldw_chatbook/Chat/console_runtime.py` | Own `ConsoleAudioNotificationDispatcher`, bind `controller.notify_audio_event`, expose `is_console_audio_busy()` helper, call `dispatcher.shutdown()` in `dispose()` |
| `tldw_chatbook/Chat/console_chat_controller.py` | Add `notify_audio_event` optional seam; invoke at once-guarded `COMPLETED`/`FAILED` transitions in `_set_run_state` and `_publish_queue_chain_terminal` |
| `tldw_chatbook/Chat/console_interrupt_rounds.py` | Forward optional `session_id`/`round_id` through `_note_pending` -> `on_pending_rounds_changed`; evaluate audio notifications + `interrupt_bell` suppression inside UI-thread `_apply()` |
| `tldw_chatbook/UI/Screens/settings_screen.py` | Add **Audio notifications** controls, draft/save validation, env-override status note, and worker-backed **Test sound** action under `Console Behavior` |
| `Docs/Architecture/notifications.md` | Document the Console audio notification channel alongside ADR-282 |
| `Tests/Utils/test_audio_notifications.py` | Unit tests for config, WAV synthesis/cache, format allowlists, argv/env scrubbing, validation, priority cooldown, 1-slot queue, SSH/served guards, real slow-child timeout & shutdown kill/reap |
| `Tests/Chat/test_console_audio_notifications.py` | Integration tests for focus modes (tab/screen/window/always), queue coalescing, fleet sub-agents, stale rounds, `STOPPED`/`BLOCKED`, speech suppression, and `interrupt_bell` suppression/preservation |
| `Tests/UI/test_settings_console_audio_notifications.py` | Mounted Settings UI tests for draft/save/reload, custom-field dimming, validation errors, env-override banner, and non-blocking **Test** button |

---

## 7. Verification Criteria

Before completion, targeted test runs must pass for all three new test modules plus existing regression suites covering OS notifications, interrupt bell, and design-token governance:
- `pytest Tests/Utils/test_audio_notifications.py`
- `pytest Tests/Chat/test_console_audio_notifications.py`
- `pytest Tests/UI/test_settings_console_audio_notifications.py`
- `pytest Tests/UI/test_design_token_governance.py`
- Existing `os_notifications` and `interrupt_bell` test modules (confirming zero regression when `audio_notifications.enabled = false`).

Manual live verification (macOS/Linux host with audio output) confirms each of the four synthesized chimes sounds distinct and pleasant at default 60% volume, `Test sound` responds without freezing the TUI, and switching tabs / blurring the terminal triggers the expected chime on background completion and `ask_user`.
