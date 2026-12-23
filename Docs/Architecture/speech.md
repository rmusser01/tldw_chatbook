# Speech: TTS, voice profiles, dictation, and hands-free

This document describes the speech stack: the TTS service and its lease-based adapter registry, the layered voice selection model, the private SQLite profile store, local and remote backends, PCM streaming vs file playback, STT/dictation into the Console composer, and the hands-free loop.

## Authoritative files

Console legacy preparation follows [ADR-284](../../backlog/decisions/284-console-model-preparation-physical-ownership.md).
`ConsoleVoiceInputController` retains each daemon's exact service/transcriber
and completion; one process-local admission lock fences replacement sessions
and screens. Cancel is logical and nonjoining. Abandoned work calls the existing
transcriber cleanup after native completion; failure keeps admission closed
until restart. `ConsoleStreamingDictationSession.maintenance_ready` observes the
same work record alongside its existing processor retention. Current legacy
providers expose no exact download artifact, so `download_progress_probe()` is
unobservable: Loading remains cancellable without a guessed inactivity timeout.
The same daemon owns default preparation through capture initialization and
controller publication. The lazy service rechecks Console retirement after
blocking initializers; its last predicate read before `start_recording` is the
microphone admission point. Already-admitted calls cannot be preempted. Their
retired owner requests capture release, waits for existing processor maintenance
readiness on the daemon, then cleans the transcriber. UI/exit never joins it.
Opt-out/deferred starts refuse an already-retained owner, but a no-owner opt-out
start is not newly serialized or automatically bounded (TASK-33621.111).

| Concern | File | Key symbols |
| --- | --- | --- |
| TTS service | `TTS/TTS_Generation.py` | `TTSService` — async generation coordinator; admission, settings publication, audio.cpp lifecycle; max 4 concurrent operations |
| Adapter registry | `TTS/adapter_registry.py` | `TTSAdapterRegistry`, `TTSAdapterLease`, `TTSReconfigurationTicket`, `ReconfigureResult` (UNCHANGED/CHANGED/SUPERSEDED), `stage_provider_configuration`, `acquire(expected_revision=…)` |
| Composition | `TTS/adapter_bootstrap.py` | `build_default_tts_service(app_config)` — app-scoped `AudioCppSupervisor`, registry, profile store wiring |
| Native adapter | `TTS/adapters/audio_cpp.py`, `audio_cpp_supervisor.py`, `audio_cpp_config.py` | `AudioCppAdapter` (external or managed audio.cpp server), `AudioCppSupervisor` (at most one lazily launched child process), `AudioCppConfig` |
| Layered selection | `TTS/effective_settings.py` | `TTSEffectiveSelectionSnapshot`; non-studio layer order **explicit > character_profile > default_profile > global** (+ provider fallback); studio requests reject non-studio layers |
| Global prefs | `TTS/preferences.py` | `TTSPreferencesSnapshot.from_settings` reads `[app_tts]`; audio.cpp constrains format to wav, speed 1.0 |
| Profiles | `TTS/profile_repository.py`, `profile_schema.py`, `profile_service.py`, `profile_types.py` | `TTSProfileRepository` (one serialized connection), `TTSGenerationProfile` (revision-CAS), `TTSProfileVerificationEvidence` |
| Backends | `TTS/backends/` | openai, elevenlabs, alltalk, kokoro (ONNX/PyTorch), chatterbox (+ isolated subprocess variant), higgs |
| Playback | `Audio/streaming_sink.py`, `TTS/pcm_stream.py`, `TTS/audio_player.py`, `TTS/playback_capability.py` | `StreamingPcmSink`, `sink_plan()`, `SimpleAudioPlayer`/`AsyncAudioPlayer`, `locally_playable_formats()` |
| App output admission | `TTS/audio_output_ownership.py`, `TTS/audio_output_runs.py`, `UI/audio_output_admission.py`, `app_service_wiring.py` | `AudioOutputOwnership`, exact intent/lease, prepared file/PCM/media runs, `acquire_audio_output()` |
| Controlled Windows WAV | `TTS/controlled_wav_profile.py`, `controlled_wav_progress.py`, `controlled_wav_playback.py`, `_controlled_wav_windows.py` | retained artifact/bookmark, bounded telemetry, `ControlledWavPlayback`, checked native process birth and retirement |
| STT catalogue | `Utils/local_stt_providers.py` | `LOCAL_PROVIDER_MODULES` — the single source of truth for local STT providers |
| Dictation | `Audio/dictation_service.py`, `Chat/console_voice_input.py`, `UI/Console_Modules/dictation.py` | `DictationService` FSM, headless `ConsoleVoiceInputController` (probe/resolve/classify), `ConsoleDictationController` |
| TTS event handler | `Event_Handlers/TTS_Events/tts_events.py` | `TTSEventHandler`, `TTSMessageSpeechRequestEvent`, `TTSPlaybackEvent`, `TTSGlobalOverrideDecisionEvent`, `ConsoleTTSDestination` |
| Speech snapshots | `Chat/console_speech.py`, `Chat/console_chat_store.py` | `TTSMessageSpeechSnapshot`, `issue_tts_message_speech_snapshot` / `validate_tts_message_speech_snapshot` |
| Hands-free | `Chat/console_hands_free.py`, `UI/Console_Modules/hands_free.py`, `Chat/reply_sentence_sequencer.py`, `Chat/console_auto_speak.py` | headless FSM (`idle|listening|countdown|awaiting_reply|speaking`), `ConsoleHandsFreeController`, `SentenceSequencer`, `decide_auto_speak()` |
| Settings | `UI/Speech/settings_speech_tts.py`, `UI/Speech/` | the speech-tts settings category + Speech Lab |

## Voice selection and provider reconfiguration

Selection precedence (non-studio): explicit > character assignment > default profile > global `[app_tts]` > provider fallback. Character speech resolves through `CharacterTTSRequestResolver`; only when resolution lands on `"global"` is the app default profile consulted.

The adapter registry is **lease-based with a revision + generation model**: every synthesis admits with `expected_revision`; a provider reconfiguration stages a config under a registry-wide generation (SUPERSEDED if a newer generation already exists), drains leases, runs the lifecycle action, and promotes the staged config. Failed exclusive transitions seal the provider unavailable (`TTSProviderUnavailableError` at acquire). Verification evidence additionally pins `provider_configuration_revision`, so a provider reconfiguration invalidates previous profile verification.

Profiles live in a dedicated SQLite store (`config.get_tts_profiles_db_path()`, default `<user_data>/tldw_chatbook_tts_profiles.db`): UUID ids, NFKC-casefold name uniqueness, monotonic revisions with CAS updates, v2/v3 migrations with backups, portable bundles with hostile-archive admission (exact member order, size caps, expansion-ratio limit), and private clone-reference assets (ADR-051). The store requires the `SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE` capability and fails closed without it.

## Saved Watchlists article speech

`Subscriptions/article_speech.py::prepare_article_speech` converts a saved body or excerpt to visible speech text, bounded at 256 KiB before and after conversion. `Subscriptions/article_listening_audio.py::freeze_listening_voice` captures the selected voice and durable profile/reference identity. Fresh synthesis resolves the saved profile UUID and current reference authority through `TTSService.synthesize_effective`.

`ArticleListeningAudio.prepare` takes a stored entry ID and expected session revision. It verifies an existing artifact before consulting any speech services. For a new generation it checks controlled-WAV readiness, refuses text estimated over 30 minutes, processes up to 128 chunks under a 384 MiB assembly budget, and publishes PCM16 stereo at 48 kHz with one 12,000-frame tail through the store-issued reservation. `revoke` fences subsequent submissions and final attachment. `settle` waits for the response, conversion work, and storage operation to retire. The final attachment decision orders revocation against both reusable and newly produced audio. A later cancellation observes the actual database result. New synthesis admits streaming OpenAI-compatible speech and unit-speed ElevenLabs. The native Pocket-TTS form, audio.cpp whole-response buffering and Kokoro engine fallback lack the required settings or allocation guarantee. Their saved audio can still be reused. The legacy host rechecks the reservation after its operation lock. After initialization, the article worker holds the source-deletion lease from final verification through the first provider stream read. A concurrent deletion observes `ListeningBusy` while that lease is held. If a reuse scan marks a damaged generation missing, it carries the revision from that transaction into attachment or reservation. The result is a verified artifact for a separate playback owner. [ADR-367](../../backlog/decisions/367-watchlist-article-listening-and-controlled-playback.md)

## Audiobook chapter source authority

`UI/STTS_Window.py::AudioBookGenerationWidget` keeps the complete file, Notes, or Conversation import in its editable TextArea and working source. Programmatic import echoes therefore retain the full source for chapter detection and Generate, including text beyond character 1000; deliberate edits replace that working source and clearing it blocks Generate (TASK-36130). Chapter publication generation advances when the current TextArea source changes, including clear and the debounce interval. Dispatch also advances it, so a slow superseded worker cannot replace current chapters or announce stale success. A same-source programmatic import echo keeps its dispatch valid (TASK-36100).

Generate snapshots the current source and the reviewed chapter order and text.
Disabling chapter markers reads the full source as one unit. Cost estimates are
optional, and the generation form offers narration without a background track.
The form asks for a narrator if submission occurs while the voice list is loading.

Pending file reads additionally retain the current editor identity, live text and
working-source snapshot across the off-loop read. Completion publishes only if
the owning widget remains attached and all three still match. This preserves
accepted edits or clear even while the parent's Changed message is queued, and
a discarded import emits no success notification (TASK-36363).


The audiobook generator requests WAV from the selected narrator or character
voice. Long segments split at the configured character limit, with pauses only
between voices and chapters. It assembles PCM in a private temporary directory
and uses ffmpeg for compressed exports. M4B embeds the reviewed titles and
chapter offsets in the same encode. Failure or cancellation discards staging
files, and each completed export has its own path.

## Backends

Meetings and local ingestion resolve the SpeechBrain diarization loader
directory under the active user's `models/diarization/speechbrain` directory.
Both use the exact model source to identify its workspace. SpeechBrain retains
its native shared download-cache configuration and links fetched assets into
that workspace. Starting the app in a different directory reuses the same
workspace.

| Backend | Transport | Notes |
| --- | --- | --- |
| audio.cpp (native adapter) | HTTP; external URL or managed child process | managed mode launches/supervises one process; transient HTTP statuses retried once; PCM16 WAV bodies validated |
| openai | OpenAI-compatible `POST …/audio/speech` | custom endpoints treated as keyless; key fallback chain env → config → `[api_settings.openai]` → legacy sections |
| elevenlabs | streaming endpoint | default voice/model/format with stability/similarity knobs |
| alltalk | local server, OpenAI-compatible | legacy default voice remapped; httpx logging hard-filtered |
| kokoro | in-process ONNX or PyTorch | atomic model downloads; Windows onnxruntime pre-check |
| chatterbox | local; via isolated subprocess | subprocess speaks JSON+base64 over pipes; stdout of the child is silenced before imports |
| higgs | in-process (`[HiggsSettings]`) | zero-shot cloning, multi-speaker, background music |

## Playback model

The app lazily owns one `app.audio_output` admission service under
[TASK-41177 / ADR-367](../../backlog/decisions/367-watchlist-article-listening-and-controlled-playback.md).
`TTS/audio_output_ownership.py` separates a pending action's `AudioOutputIntent`
from an active `AudioOutputLease`. Reserve the action before asynchronous
preparation; a tentative action promotes only when eligible. Preparing a new
request does not stop healthy output. Once prepared, acquire registers that exact
run's retirement callback, revokes the previous lease and waits for positive
physical retirement. `lease.authorizes(run.retire)` prevents another attempt
from reusing its authority. Native workers only read the one-way revoked flag;
the app loop makes admission, Stop, handoff and shutdown decisions.

`TTS/audio_output_runs.py` retains private file, PCM and media starts across
cancelled observers, including native work that returns late. File runs use a
private `SimpleAudioPlayer`, a prepared launch plan and exact attempt token. PCM
runs open a managed `StreamingPcmSink` off-loop after grant; callback drain and
checked abort/close are separate from logical playback events. Bare PCM is copied
to WAV through an owned descriptor with native private permissions before bytes
are written. Ordinary format selection remains platform-specific: macOS afplay
excludes Opus/Ogg, and available format support is re-probed. A finite legacy
playback poll can acknowledge a started clip while its exact run, lease and file
stay retained until native retirement.

Failed or timed-out retirement preserves a blocked owner. An explicit Stop may
retry that exact attempt; an unrelated Play cannot silently retry it. Late positive
proof releases only the issuing lease. `on_retired` observers release artifact
holds after that proof, including after their UI has gone. Speech Lab progress,
Watchlists Stop messages, wizard samples and report replay address their own
attempt, rather than a path or global player. The speculative voice process holds
one lease throughout its listening session and retires through its complete
native/child/tree/pipes/resource close evidence. Audible media owns its process
pair through seeks and natural drain; silent video consumes no audio lease.

Windows default-player launches and other OS delegation create an unresolved
handoff epoch. Launcher exit, idle state, file-retention expiry and leaving a view
cannot establish external silence. `UI/audio_output_admission.py` uses the
canonical Cancel-focused confirmation before later in-app output, accepting only
the exact current action and epoch. Consecutive explicit external opens remain
supported. Accepted external files have a separate TTL and app-exit cleanup
owner. Standalone legacy player helpers remain compatibility APIs; live app
producers use the app service. Shutdown fences admission before producer/view
cleanup and keeps native work retained beyond a short observer timeout.

`TTS/controlled_wav_profile.py` and `controlled_wav_playback.py` supply Windows
controlled listening for a retained PCM16 stereo 48 kHz WAV with 12,000 trailing
zero frames. The descriptor and bookmark bind the full digest and logical frame
position. Preparation pins the qualified executable, file and physical volume
ancestry before takeover. The private Windows launcher retains native process
birth and cleanup evidence. Exact logical EOF starts no player. Fresh advancing
source clocks, validated padding and checked spontaneous exit corroborate Natural;
Stop during padding remains Stopped, and weak evidence remains Uncertain. A
qualified 250 ms post-reap guard is distinct from process exit itself. See the
[controlled-adapter evidence](../Testing/watchlist-controlled-audio-qualification.md)
for measured Windows scope and limitations. Linux/macOS controlled listening and
Windows audible media's inherited-fd route remain unavailable; ordinary platform
file playback and explicit OS handoff retain their own support.

## Pure speech presentation contracts

`Audio/speech_presentation.py` supplies stdlib-only PCM16 energy windows, a raw
silence gate with finite dBFS smoothing, immutable owner/snapshot values and a
thread-safe latest-value channel. PCM windows follow accepted source frames,
including split channel samples and fractional frames per 20 ms window; this
module does not open a device, run a thread or assign an output clock.

`SpeechPresentation` belongs to one exact host-issued owner instance and cannot
be retargeted. It rejects old generations/observations, preserves confirmed pause
and terminal transport, and closes stale (>100 ms), future or invalid progress.
Qualified silence has a closed mouth and no finite level while retaining valid
timing; unknown timing is separate. Clock failure degrades observation without
raising into audio callers. No waveform/history is stored in the channel.

`StreamingPcmSink(..., presentation=...)` prepares accepted PCM on its existing
notification thread and publishes every nominal 20 ms. Source consumption and
inserted device silence remain separate, including half-sample chunk boundaries
and partial zero-padded blocks. Validated backend current/DAC timestamps map to
one monotonic output timeline; poses are selected only inside their actual output
interval. The device-tail horizon is at most one second. Missing, nonfinite,
backward, excessive or hardware-underflow timing selects closed/status-only
observation, with audio unchanged. Queued preparation is bounded by the existing
queued-audio capacity plus that tail; readers hold only one snapshot. Underrun
notifications coalesce behind a blocked listener. A stalled publisher relies on
snapshot freshness rather than accumulating UI events.

Natural drain requests sounddevice `CallbackStop` only through the thin backend
wrapper. The sink stays draining, registered and abortable until `finished_callback`
confirms pending audio played; then it closes without aborting, publishes drain
and releases ownership. Immediate Stop/failure still aborts; late acknowledgements
cannot change the terminal result. The existing buffered-duration plus five-second
pump watchdog bounds missing acknowledgement. `settle()` settles queued events,
not a pending device tail. A backend finishing during open cannot evict a healthy
previous sink. Complete eligible WAV routing is reused, including existing scoped
cleanup and fallback; no second player is introduced.

Sink output epochs are distinct from request/session generations. Local sink
termination retires its output epoch before clearing its level, so an in-flight
pose with an equal timestamp cannot reopen the mouth. Duplicate old cleanup
cannot invalidate a newer output epoch. Termination invalidates its level immediately; the request adapter projects the
logical terminal state after it knows whether a WAV failure falls back to legacy
playback. This preserves one owner through fallback without reopening a terminal
channel. Optional observation is forwarded by Console message requests, manual/auto
playback events, hands-free utterances and guarded app-owned previews. The existing
TTSPlaybackLifecycle projects confirmed playing/terminal status before invoking
listeners; terminal acknowledgements settle their own channel even after a visible
context becomes stale. Pause/resume comes only from real legacy-player state and
never enters the admission lifecycle. Legacy output remains status-only.

ConsoleMessageController retains one current presentation with a host-issued
profile/session/message owner and a read-time validator. A replacement visible
channel invalidates older admission; profile/session changes hide it. Hands-free
captures reply/sequencer/session/character identity synchronously before scheduling
its worker, revalidates around awaits and provider admission, and preserves current
voice=None/resolution=None selection plus cooldown bypass. Completion remains
exactly once and waits for native drain; stale/duplicate sentence callbacks cannot
change a replacement's counters. Guarded previews use existing destination and
selected-character resolution, with exact lifecycle Stop on cancellation. No new
speech coordinator, conversation message or player is introduced. The living portrait and fixed radio telemetry read that exact owned channel;
the existing avatar/Console clocks drive them without a second audio coordinator.
Stale or unavailable output timing closes the mouth and hides the level bar while
retaining truthful transport status.

## Speak action (dataflow)

1. Speak on an assistant message → the store **issues a snapshot** (`issue_tts_message_speech_snapshot`) — rejects non-assistant/incomplete/blank/off-active-path messages with bounded rejection codes ("Message changed before speech started; select Speak again.").
2. Prior speech is stopped via `TTSPlaybackEvent(action="stop")` with a settle outcome; a failed stop aborts the new request.
3. A `TTSPlaybackLifecycle` validator (generation, session id/epoch, snapshot revalidation) rides the `TTSMessageSpeechRequestEvent`.
4. The handler revalidates, prepares text, resolves voice authority, checks the auto-speak destination fingerprint (a changed destination fails with a confirm-again copy), admits (per-message cooldown; supersedes the current generation owner), and synthesizes through the registry lease.
5. Eligible responses stream via the sink; otherwise the artifact file plays externally. Completion events are discarded if their lifecycle is no longer current.

Auto-speak is fail-closed: unknown session, hands-free active, or a missing/differing destination fingerprint all suppress speech; per-conversation consent is stored as session metadata (destination SHA-256 fingerprint, consent version).

## Speech Lab action scope

`UI/Screens/stts_screen.py::STTSScreen` owns the Playground rail mirrors
(`g/r/x/p/s`) and their custom `AppFooterStatus` hints. Both require the
current view to be Playground and a target in the screen's attached
`STTSWindow`. Availability checks only inspect UI ownership and never start
synthesis, recording, playback or provider work. Focused text editors retain
printable input; Lab mode and global hints remain available in other views.

`STTSWindow.ContentChanged` identifies the exact window after native content
removal and after replacement readiness. The screen rejects retired window
notifications and re-derives the footer registration and native binding
availability from its current live target. The existing current-view watcher
also removes hints as navigation begins, so the absent-target interval on a
return to Playground cannot advertise actions early. Screen recomposition
revokes the old window owner and clears persisted hints before native removal;
a refused native swap restores only its still-attached owner. The Lab mount-hook
contract is unchanged: Speech does not define `on_mount` (TASK-37034;
ADR-011/031/150/161).

## Foreground Speech Recognition capture

The Speech Lab's `ImprovedDictationWindow` owns its lazy dictation service.
Its idempotent `cleanup()` revokes transcript, state, error and command callbacks
before invoking the existing nonjoining `abandon()` for active or failed-start
processing. STTS view replacement invokes this cleanup seam; direct removal and
shutdown also run it before `on_unmount()` awaits pending settings writes.
Processor callbacks use the widget message pump to publish on the UI thread and
recheck retirement there, so an already-entered callback also loses publication
authority. Saved callbacks cannot update retired controls or a replacement view.
Start and completed Stop advance capture authority so queued updates cannot cross
into a restarted capture. Stop renders its complete returned transcript after the
service clears private buffers. A paused capture resumes into the same normal
Stop path so it returns its transcript and releases the recorder. Later cleanup
does not stop the recorder again. An unopened view never constructs a service
(TASK-36693; ADR-025/033).

The Dictation action buttons support focused Space and inherited Enter. The
child consumes each recognized `Button.Pressed` after handling it so STTS cannot
manually forward the same bubbled event back to the child. Unrecognized and
container-owned controls retain their normal route (TASK-36694; ADR-025/031).

## Dictation (dataflow)

`Audio/dictation_service_lazy.py::LazyLiveDictationService._audio_callback`
calculates the PCM16 meter with its stdlib `struct`/sum RMS implementation,
normalized by 32768 and capped at 1. Empty or malformed PCM resets the meter to
zero; chunk buffering, queue delivery and captured-byte accounting retain their
existing behavior. The meter does not import NumPy, so loading the real Speech
screen route does not initialize NumPy solely for this display calculation.
Recording and transcription retain their existing optional dependencies and
physical ownership contracts. `Tests/Audio/test_dictation_meter_import_contract.py`
pins the fresh route's import attempts and actual callback levels/flow.

1. The Console mic button starts a streaming dictation session (16 kHz mono PCM, bounded 60 s / 1.92 MiB).
2. Provider resolution (`Chat/console_voice_input.py::resolve()`) returns unavailable only when no local provider is installed. It uses the configured provider (`[transcription] default_provider`, legacy `[STT_settings]` fallback) when installed; otherwise it selects the first installed provider in `LOCAL_PROVIDER_MODULES` declaration order. Replacing a configured provider emits `VoiceProviderOverridden`, which the Console reports once per app run with a warning toast naming both providers. At startup, `app.py` also records a WARNING `speech_stack_available` diagnostic naming both providers: status `fallback` when VAD is available, or `degraded-fallback` when VAD is missing. The `[dictation] model` override wins; non-faster-whisper providers get `model=None` so they never inherit a cross-provider model name (a real past 404 failure).
3. Partials stream into the composer (`set_voice_partial`); spoken commands with the `[dictation] command_prefix` (default "computer") can send, insert new-lines, or stop.
4. Stop (button, command, or limit) → `stop_and_transcribe()` blocks for the final transcript; failure offers a faster-whisper retry.
5. Insertion is caret-aware and trims only spaces/tabs (a full `.strip()` used to eat spoken `new-line` commands); for non-live sessions the draft is appended to the store and banked undo history is deliberately dropped.

Note: the `Event_Handlers/Audio_Events` dictation message family (`DictationEvent` + `VoiceCommandEvent`) serves the legacy dictation window (the voice widget was removed, task-34898) — the Console mic path is `Chat/console_voice_input.py` + `UI/Console_Modules/dictation.py`.

## Hands-free loop

Engine fork at entry: realtime (opt-in `[realtime] enabled`) or the pipeline FSM; a forced realtime engine with realtime disabled is refused loudly, never downgraded; the fork never re-resolves mid-loop. The pipeline cycle: listen → VAD/silence or countdown ends capture → send → stream reply → `SentenceSequencer` splits confirmed sentences → per-utterance `speak_utterance` (cooldown-free, one failure toast per reply) → mic reopens. A 30 s awaiting-reply watchdog recovers if a send silently refused; Esc exits unconditionally. There is **no acoustic echo cancellation**: re-entry silences in-flight reply audio because the recognizer would transcribe the assistant's own voice; in the degraded no-VAD mode, voice-cancel/barge-in are silently inert while keypress/spoken stop still work.

## Config keys (exact sections)

`[app_tts]` (the TTS section — there is **no** `[tts]`/`[speech]`), `[HiggsSettings]`, `[dictation]` (model, command_prefix, handsfree_engine, privacy.local_only), `[transcription]` (default_provider/model/language, provider knobs; legacy `[STT_settings]`), `[diarization]`, opt-in `[realtime]`, `[database] tts_profiles_db_path`. Auto-speak preferences are per-conversation session metadata, not config.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| No playable format locally | Capability gate refuses synthesis; hands-free warns once with the remedy copy |
| Sink failure mid-stream (WAV) | Silent fallback to the already-written file (PCM responses surface the error instead) |
| Provider reconfiguration during playback | Transition waits for the lease (bounded by one utterance's playback) |
| Stale speech snapshot | Bounded rejection code; no content leaks into the rejection |
| Configured dictation provider uninstalled | Uses the first installed local provider in declaration order, with the substitution toast and startup warning naming both providers; no installed local provider means unavailable with reason/remedy |
| Profile store integrity failure | Coded repository errors; migrations back up first; capability gate fails closed |
| httpx logging | Hard-filtered in network adapters to keep URLs/keys out of logs |

### Watchlists process custody on Windows

The qualified ffplay adapter creates each player suspended with a noninherited kill-on-close job assigned through the Windows process attribute list at birth. The adapter flushes a predecessor receipt through the held profile lock file, checks the current start permission again and resumes the primary thread. New synthesis checks that containment works using the pinned executable's version command.

`Subscriptions/article_playback_receipt.py` defines the device-local 20-byte companion payload. Bytes 0–3 are ASCII `ALP1` (format version 1), bytes 4–7 hold a positive unsigned PID, bytes 8–15 hold a positive unsigned process creation FILETIME, and bytes 16–19 hold the unsigned CRC32 of bytes 0–15. Integers use big-endian byte order. An empty payload represents no predecessor. Partial, malformed and unknown-version records refuse acquisition. Recovery classifies a valid receipt as intentionally excluded. Detached import and restore exclude the native lock file.

After parent death, a successor checks the exact process identity with query and synchronization rights, then waits the qualified 250 ms settlement interval after observing death, absence or PID reuse. A matching live process or an inconclusive observation keeps the gate closed. Normal retirement reaps the child, settles, clears its exact receipt and finishes the terminal checkpoint before releasing output. The native probe in `Tests/Subscriptions/native_article_listening_crash.py` observes this path in separate application processes. [ADR-367](../../backlog/decisions/367-watchlist-article-listening-and-controlled-playback.md)

An unstarted run can already own pinned files. When output admission is refused or becomes stale, the service keeps that run, the profile holder and any exact returned output grant until the runner confirms retirement. Stop also waits for an outstanding preparation to return its pins. A later Stop can confirm settlement before an explicit Retry.

If validation or exact-EOF preparation cannot confirm final pin closure,
`ControlledPreparationUnconfirmed` carries the original runner. A service-owned
readiness check can likewise report an ambiguous pin close before synthesis.
The listening service retains the attempt and profile holder in either case.
An ambiguous native handle is never retried by its numeric value. Shutdown
closes listening first, waits at most five seconds for it, and then closes every
other owner whatever the outcome (`app_article_listening.py`).

## Governing decisions

ADR-023 (TTS adapter registry + audio.cpp runtime boundary), ADR-294 (character TTS profile ownership), ADR-304 (global and studio settings ownership), ADR-306 (Speech Lab current result/auto-play), ADR-308 (audio.cpp generated model setup), ADR-051 (private TTS clone references), ADR-012 (provider credentials), ADR-025 (shared STT artifacts). Note duplicate ADR numbers exist — cite by filename. User guides: `Docs/User_Guide/console/voice-and-hands-free.md`, `Docs/User_Guide/console/attachments-images-voice.md`, `Docs/Features/Speech-Services-Guide.md`.

## Verified gotchas

1. `TTS/__init__.py` now exposes exact lazy exports. Its retained-WAV profile and audio-limit values load without optional UI/audio dependencies or native initialization; `Tests/Subscriptions/test_article_listening_format_imports.py` pins that inert boundary. Keep generation, playback owners and device initialization out of recovery and pure audio module imports.
2. The local-STT provider list once existed twice and drifted (wrong model warmed, another model transcribed) — `Utils/local_stt_providers.py` is now the single source.
3. Streaming holds the provider lease through playback; reconfiguration can be delayed by one utterance.
4. Chatterbox's child process silences stdout/stderr before imports and speaks JSON on the dup'ed fd — any library print corrupts the protocol.
5. Voice bundles are parsed with manual ZIP structs (member order, caps, 100× expansion ratio) — hostile-archive admission, not `zipfile` defaults.

Native completion also respects the final bounded valid DAC interval, with or
without portrait observation. CoreAudio qualification found finished callbacks about
24 ms ahead of that interval's end. Invalid native timing retains acknowledgement
fallback; amplitude-analysis errors cannot alter completion authority. The existing
notification queue tracks deferred close and preserves settle/Stop/replacement
contracts. See the dated Console radio qualification record for measured limits.
