# ADR-369: Managed speech-model artifacts load from the managed store first

Status: Accepted
Date: 2026-11-29
Task: TASK-33621.110.1 (parent TASK-33621.110; owner decisions 2026-11-29 and 2026-11-30)
Amends: ADR-025 (managed artifacts gain MLX and NeMo formats and a second STT consumer)

## Context

Console dictation's local providers fetch their models through each library's
own Hugging Face call. For parakeet-mlx that is `parakeet_mlx.from_pretrained`,
which downloads `config.json` and `model.safetensors` (2.4 GB for the default
model) with no pinned revision into the default Hugging Face cache. Chatbook
sees no bytes, cannot verify them, and holds no lease on them. ADR-025's
`ModelArtifactService` already provides exact descriptors, verified installs,
leases and Lab ▸ Models installation, but only for ONNX and GGUF.

The owner decided (2026-11-29) that speech models download through Chatbook's
own downloader, and (2026-11-30) that model names with no pin keep today's
library download.

## Decision

1. `ArtifactFormat` gains `mlx` and `nemo`. Format consumers compare by
   identity (`is ArtifactFormat.GGUF`), so existing consumers ignore the new
   values; the curated view only prints the value.
2. `STT/speech_model_artifacts.py` declares exact pins: repository, 40-hex
   commit, every file's size and SHA-256 (LFS digests from the repository's
   tree API; git-blob files hashed locally after their git object id matched),
   licence and runtime platform. MLX pins are `darwin`/`arm64` only. It imports
   only the synchronous artifact service at module scope.
3. The pins are registered in the curated registry, so Lab ▸ Models installs
   them through the existing verified acquisition path. The curated view shows a
   descriptor only where its `supported_os` and `supported_architectures` admit
   the host (`unassigned` admits any host).
4. Every parakeet-mlx load (file, buffer, stream) goes through one loader. When
   the exact pin is installed and active, it takes a shared artifact lease and
   loads the managed directory with the library's own local branch
   (`from_config` → `load_weights` → dtype cast, then materialized). It never
   calls `from_pretrained`, which tries the hub before a local path. The lease
   is held while the model is resident and released when the model is replaced
   or the service is cleaned up. Every load site transcribes on its own local
   reference to the model, taken under the model lock, so a concurrent
   cleanup or replacement cannot pull it out from under a file in progress.
   A model `from_pretrained` loads is materialized on the loading thread too:
   MLX streams are per thread, and a lazy model fails on another thread with
   "There is no Stream(cpu, N) in current thread".
5. Any other model name, or a pin that is not installed, keeps
   `from_pretrained` unchanged. An installed pin whose lease cannot be taken
   (being deleted, checked, or paused for Backup or Restore) fails the attempt
   with "The speech model is busy (being deleted or checked). Try again in a
   moment." and never falls back to a library download.
6. A held lease keeps a store operation open, which Backup's local pause waits
   on, so every holder releases at its real ownership boundary:
   - Console dictation builds a fresh service per press and cleans up its
     transcriber when the press ends (after its processors exit), so the model
     and lease are released when dictation stops or is abandoned. During
     Backup or Restore, Console's own producer pause refuses a new press
     before anything loads, so a Console user never sees the busy message
     there; a press already recording holds that producer drain instead.
   - A per-file Library transcription cleans up its service when the file ends.
   - Meetings keep one transcription service for the app's lifetime and never
     clean it up, so after a meeting its model stays resident and Lab Delete…
     stays refused until the app restarts or a Backup drops it (idle).
     Changing that is TASK-43702; this decision leaves Meetings' ownership as
     it is.
   - Every resident holder registers with `resident_speech_models`, a
     Backup/Restore participant, before it leases (the hands-free parent also
     reports itself busy while its lease is being taken). On pause it drops
     only idle holders' models and leases. A model mid-load,
     mid-transcription (counted per call) or claimed is never dropped. Claims
     (`hold_speech_model`) are taken by a live capture (dictation, a meeting)
     until its processors have exited (a failed start stops its processor),
     so a tail flush still running after a timed-out stop keeps it, and by a
     returned streaming transcriber until
     `close()` or collection. A replaced model's lease is closed only once no
     call or claim on that backend can still use it. The drain waits until
     its deadline and then refuses with the holder's reason
     (`RecoveryRequired("speech_model_in_use")` with the reason as `detail`,
     also in `resident_speech_models.refusal`, e.g. "A meeting is still
     transcribing; run Backup after it ends."). The monitor records the code
     in `app._backup_maintenance_error` and the reason in
     `app._backup_maintenance_detail`, the path a participant refusal takes,
     but nothing reads them yet, so the user still sees the generic
     `admission_timeout` copy; TASK-43700 owns that reader. The next load
     after resume leases again.
   - A lease whose holder is dropped without cleanup is released by a
     finalizer, and a lease whose release fails stays retryable. A Console
     transcriber whose cleanup fails keeps Backup's barrier closed until the
     process exits, as the model-preparation disposal does.
   - A resident model is reused while it stays loaded: a long-lived service
     that loaded the library download before a pin was installed keeps using
     it until it reloads (Meetings: TASK-43702). Console dictation and Library
     transcription build a fresh transcriber each time, so they pick up the
     managed copy at once.
7. The hands-free voice child runs with `child_environment()` and cannot see the
   profile's managed store. The parent (`ConsoleVoiceProcess`) resolves and
   leases the managed directory before spawning the child, sends its absolute
   path in the bootstrap record (optional `stt_model_dir`, with the resolved
   model id in `stt_model`), and releases the
   lease only after the child tree is confirmed gone; a child that is not
   confirmed gone keeps the lease for the life of the process. The child never
   resolves a store itself: with no directory from the parent it keeps the
   library download.

## Consequences

- Installing a pinned model from Lab ▸ Models gives an offline parakeet-mlx
  load with no hub access and nothing written to the Hugging Face cache.
- Deleting a managed speech model is blocked while it is resident, which for
  Console dictation means while a press is preparing, recording or
  transcribing.
- A Backup or Restore unloads idle resident models; a model in use makes it
  refuse instead (shown as the generic pause timeout until TASK-43700). A
  load during the pause reports the busy message (hands-free shows it as
  "Hands-free could not start. The speech model is busy…"), and the next
  load after it reloads from the managed store.
- A dictation press on a pinned model that is not installed still downloads
  through the library, without progress, until the dictation-owned download
  (TASK-33621.110.2) lands.
- An older app reading a store written by this one rejects descriptors with the
  new format values as invalid manifests; it does not load them.
- The local-branch loader relies on `parakeet_mlx.utils.from_config`, which the
  library does not export at top level. It was checked against parakeet-mlx
  0.5.2 (`~=0.5.2` in the pins); a library change surfaces as a load failure,
  not a silent hub download.

## Rejected

- Calling `from_pretrained(<absolute path>)`: it calls `hf_hub_download` first
  and treats any exception as "use the local path", so every managed load would
  still enter the hub client and hide why that call failed.
- Letting the voice child find the store from `HF_HOME` or its own config: its
  environment is deliberately not the profile's, so it would read another
  profile or none.
- Moving every name to the managed store: the owner kept off-manifest names on
  the library download so nothing that works today breaks.
