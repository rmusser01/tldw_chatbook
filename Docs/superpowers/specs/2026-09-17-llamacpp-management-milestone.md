# llama.cpp verified launch, tuning profiles, and diagnostics

The user accepted the first milestone from the Catapult comparison on 2026-09-17. This is architectural work implementing ADR-114 and adding the narrow persistence/diagnostic decisions in ADR-165.

## User flow

The existing Models/Lab llama.cpp pane retains its executable picker, managed/external GGUF controls, Start/Stop, and manual snapshot manager. Add a connection section with an explicit existing-server URL, Check connection, admissible discovered model selection, readiness status, Use in Console, and Make default. Local launch automatically checks the exact launched endpoint and reserved model alias; a live process alone remains Starting/Loading. An external connection grants no Stop authority. An explicit local launch defaults to loopback port 8080 when absent and preserves user-entered ports.

Use in Console stages a sanitized generation-bound target and adopts provider/model/base URL for the active session only. It must not use detected-server adoption that fills missing configuration. Make default stages the verified target in canonical Settings, where existing Save/Revert and endpoint checks own persistence. Failed or stale evidence disables both actions and never changes the Console or saved endpoint. Stopping a process invalidates readiness but does not rewrite an adopted session or durable defaults.

Readiness belongs to one lazy app-scoped llama.cpp owner. Its token identifies the exact endpoint/model choice and launch claim; target edits, source edits, process death, cancellation, recomposition or new checks invalidate earlier evidence. Intentional departure to consume the same checked handoff preserves just that valid generation until consumption, following vLLM's established store pattern. Rechecking local launch health handles HTTP 503 while loading within a bounded window. External checks are user-triggered only and do not scan networks.

## Profiles and controls

Add a collapsed Tuning section to avoid displacing primary launch actions. It contains profile selection, name, Save/Delete/Reload, and typed context, GPU layers, threads, parallel slots, flash attention, K/V cache and batch controls. Runtime defaults is the empty tuning state. Profiles store tuning only, under ADR-165; model and executable choices remain explicit. Selecting a profile changes the next-launch draft, never the running process. Disable launch-affecting controls during a claimed local launch; Stop releases them only when lifecycle ownership allows it.

Keep expert arguments in their existing editor. Merge them with structured values through one quote-aware validator. Reject duplicate authority for structured fields, aliases, host/port and primary model sources with bounded recovery text. Existing raw tuning remains valid when the corresponding structured value is unset. Snapshot-owned options remain governed by the existing snapshot admission layer.

## Diagnostics

The existing log area displays fixed sanitized diagnostic categories from the exact current/last local claim, plus exit status. Drain both output pipes concurrently, cap chunks/entries and never retain raw text in application metadata. Unknown output is suppressed; high-volume output cannot block process exit or accumulate memory. Pipe cleanup must not release a managed-artifact lease while a stubborn process still runs. The shared lifecycle behavior for other providers remains unchanged.

## Layout and boundaries

Use the existing stacked form, action row and status patterns with `$ds-space-*`, `$ds-status-*`, control-state and focus tokens. No new screen bindings override terminal/global keys. Canonical Settings is the only durable provider-settings destination. Implement feature helpers in `LLM_Management/` and `UI/LLM_Management/` rather than growing a second monolithic screen. Keep optional imports lazy where they cross app startup/preload paths.

## Acceptance and evidence

- Profiles survive reload and reject corrupt, future-version, duplicate-name and stale-write cases without destructive recovery.
- Structured fields and raw options produce deterministic argv, with reserved alias and explicit conflict failures.
- Ready requires compatible health and exact admissible model evidence; 503, bad models, auth failure, timeout and stale generations cannot adopt.
- Local Stop targets the exact claim; external connections cannot stop processes.
- Session-only handoff preserves a different saved endpoint; Make default opens the existing Settings commit flow.
- Source-mode leases, cancellation, shutdown and manual snapshots retain their existing behavior.
- Classified diagnostics cannot expose path, credential, prompt or rejected model-ID sentinels, including unterminated oversized output.
- Mounted tests demonstrate profile actions and launch/check/adopt navigation with keyboard-visible statuses; targeted test and lint checks pass.

Existing runtime installation, rollback, projector UI, benchmark comparison, publisher presets and automatic snapshots are outside this milestone. No full test suite is authorized by this scope.
