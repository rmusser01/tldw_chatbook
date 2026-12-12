# Catapult ideas for Chatbook llama.cpp management

Date: 2026-09-17

Scope: source-based feature and architecture comparison, not implementation or live qualification. Catapult was inspected at commit `e613fcec1452718d35fc254ef155ae14266aed7f`; Chatbook findings describe the current working tree, including existing uncommitted work. No application code was changed and no servers or test suites were run for this review.

## Recommendation

Use Catapult as a source of product ideas. Prioritize verified launch-to-Console flow, reusable launch profiles, and actionable diagnostics. Add managed runtime installation and rollback after that foundation. Preserve Chatbook's artifact integrity, process ownership, settings, and snapshot boundaries.

Catapult's maintainer now describes it as “mostly obsoleted” by upstream llama.cpp integration and tooling. This makes its source useful reference material, but a poor foundation for a new dependency. [Catapult README](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/README.md)

## What Chatbook already has

| Capability | Evidence in the current checkout | Implication |
| --- | --- | --- |
| Managed and external GGUF sources | `UI/LLM_Management_Window.py:954`; `Event_Handlers/LLM_Management_Events/gguf_source_modes.py` | Extend the current source selector; retain explicit ownership. |
| Hugging Face discovery, pinned revisions, SHA-256 metadata, complete shard groups | `Model_Artifacts/remote_huggingface.py:435` and `:630` | A second model browser/downloader would duplicate existing work. |
| Resumable bounded HTTP transport | `Model_Artifacts/fetch.py:112` | Preserve its validator and Content-Range checks. |
| Bounded GGUF structural inspection | `Model_Artifacts/gguf_admission.py:99` and `:157` | Enrich the existing reader instead of replacing it. |
| RAM scenarios and separate accelerator observations | `Model_Artifacts/machine_memory.py:626`; ADR-327 machine-fit decision | Hardware guidance exists; runtime-specific tuning is the missing layer. |
| Exact server process claims and managed-artifact leases | `Event_Handlers/LLM_Management_Events/server_lifecycle.py` | Retain these when adding runtime selection and diagnostics. |
| Manual prompt-cache snapshots with compatibility checks | `Docs/LLMs/llamacpp-snapshots.md`; ADR-119 | Preserve this capability and its deliberate qualification limits. |
| A working design pattern for profiles and verified Console adoption | `UI/LLM_Management/vllm_profiles.py`, `vllm_connection.py`, and `vllm_setup_view.py`; ADR-117 | Follow the existing vLLM patterns without building a generalized framework first. |

Paths above are relative to `tldw_chatbook/` unless they begin with `Docs/`.

## Ranked enhancements

Effort is relative scope, not a delivery estimate. Each proposal still needs its own implementation scope and acceptance criteria.

### 1. Complete verified readiness and explicit Console adoption — highest priority, medium/large

The current llama.cpp pane is primarily executable, model source, host, port, raw arguments, and Start/Stop. The launch handler defaults to port `8001`, while ADR-114 specifies `8080` for absent local-launch values. The command builder does not yet add ADR-114's reserved alias. Process activity drives controls; the ordinary launcher does not establish the full health/model/handoff contract. Snapshot readiness is a separate, narrower mechanism.

Implement the already accepted ADR-114: distinguish starting, loading, API/model ready, and adopted by Console; verify health and the exact model; add **Use in Console** and an explicit Settings route for **Make default**. Keep external-server connection distinct from process ownership. Preserve existing explicit ports instead of rewriting them.

Catapult uses log phrases to recognize startup. Adopt the convenient launch experience, but use HTTP/model evidence for Chatbook's readiness. [Catapult server lifecycle](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/server.rs#L201)

Evidence: `llm_management_events.py:257`, `:590`; `LLM_Management_Window.py:1090`, `:1997`; [ADR-114](../../../backlog/decisions/114-llamacpp-lab-console-connection-authority.md). TASK-31200 is completed **contract work**, not proof that its implementation shipped. The ADR's historical follow-up IDs should be reconciled before using them: several now name unrelated tasks.

### 2. Named launch profiles and a small structured configuration editor — high priority, medium

Catapult remembers the last preset used for a model and provides typed settings plus searchable advanced parameters. Chatbook currently exposes most llama.cpp tuning through one additional-arguments field and static help. [Preset implementation](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/lib.rs#L618), [parameter definitions](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/tui/params.rs)

Start with context, GPU layers/devices, CPU threads, parallel slots, flash attention, KV-cache types, and batch sizes. Support names such as “Coding 32K” and “CPU fallback,” reset-to-runtime-default behavior, and a redacted effective-command preview. Keep expert arguments, with explicit conflicts rejected before spawn.

Model the profile store on the existing vLLM implementation. Key managed-model associations by exact artifact reference. Keep sampling/request settings under Console's existing settings ownership; server defaults must not appear to override explicit request values.

ADR required: yes, for llama.cpp profile persistence and associations. ADR-025 explicitly rejects persisting external local source paths; a Catapult-style path-keyed model map cannot simply be copied. An initial profile can store tuning independently of model selection, or a later decision can define an explicit device-local path policy.

### 3. Useful startup diagnostics — high priority, medium

Catapult streams stdout/stderr and preserves exit context. Chatbook's shared launcher currently directs both streams to `DEVNULL`; its log widget mainly receives lifecycle summaries. This makes an unsupported flag, missing backend dependency, and model-load failure difficult to distinguish. [Catapult diagnostics](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/server.rs#L248)

Add bounded, sanitized Lab-local output, exit status, and recovery categories. Preserve responsive rendering with batched updates and fixed buffer limits. Redact credentials, paths, and prompt-bearing output before display or copy, following ADR-114. Do not route raw output into application logs.

Later, expose runtime properties and optional performance metrics: effective context, prompt/decode throughput, slots, and supported cache counters. Current upstream provides `/props` and an opt-in `/metrics` endpoint; unavailable metrics should remain unknown. [Upstream server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

Evidence: `server_lifecycle.py:504` and `:566`; ADR-114's Privacy and observability boundary. Existing ADR coverage is sufficient if that boundary is preserved.

### 4. Versioned runtime registry, installation, and rollback — high value, large

Catapult supports managed builds and custom binaries, identifying managed installations by build and backend. This is a substantial addition beyond Chatbook's Browse/Detect executable flow. [Runtime management](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/runtime.rs#L327), [runtime identities](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/config.rs#L9)

Stage it: first register custom binaries with version/backend evidence and profile associations; then offer explicit release installation, switching, and rollback. Retain a last-known-good installation and prevent deletion of an in-use runtime. Distinguish “installed,” “executable,” and “qualified with this model.” Updates should not replace a running process or silently invalidate snapshot compatibility.

Bind supported controls to the selected binary's bounded `--version`, `--help`, and device probes. Release asset naming alone is insufficient evidence of backend compatibility. This also prevents stale static help from advertising flags unavailable in an older build.

ADR required: yes, for executable acquisition/provenance, installation lifecycle, rollback, and process ownership. Reuse suitable download primitives while keeping executable runtimes distinct from GGUF model artifacts.

### 5. Rich model metadata and explicit projector selection — medium priority, medium/large

Catapult extracts parameter size, training context, and vision hints, and pairs projector files automatically. Chatbook's retained GGUF metadata currently concentrates on architecture, name, file type, variant, and data offset; vision launches are possible through raw `--mmproj` arguments. [Catapult metadata and pairing](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/models.rs#L40)

Extend bounded metadata retention for useful model details, cache observations with invalidation, and add a first-class projector picker. Display training context, configured runtime context, and observed effective context separately. A vision hint should offer setup guidance, not claim successful multimodal inference.

Pairing should use explicit bundle/revision relationships where available and user selection when uncertain. Catapult's filename-segment score is a suggestion heuristic, not compatibility proof. Managed projectors need their own verified identity and lease for the process lifetime; snapshot compatibility must include the chosen projector.

ADR required for durable associations and companion-artifact ownership; reuse ADR-025 and ADR-119 boundaries.

### 6. Runtime-aware tuning and measured profile comparison — medium priority, medium/large

Keep Chatbook's provider-neutral download estimates. Add a separate launch-time view for the selected model, runtime, context, cache precision, slots, and selected devices. Offer supported upstream fitting options and report the resulting effective settings. `--list-devices` and `--fit` are available in current upstream documentation, but must be checked against the installed binary. [Upstream options](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)

Do not copy Catapult's estimator: it sums GPU VRAM, reserves a fixed 512 MiB, and estimates partial offload using 32 layers. This conflicts with Chatbook's explicit unified-memory and multi-device rules. [Catapult estimator](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/hardware.rs#L499)

A later user-triggered comparison can measure time to first token and prompt/decode throughput for two profiles using a fixed benign prompt. Record build, model identity, context, cache state, and settings with results. Speculative decoding belongs behind measured benefit rather than a universal “faster” preset. This comparison is a proposed Chatbook extension, not an observed Catapult feature.

ADR required if the existing estimation contract changes or benchmark results become durable state. Automatic fitting may make snapshot Save/Restore unavailable until all compatibility-relevant effective values can be observed.

### 7. Reviewable publisher sampling presets — medium/lower priority, medium

Catapult fetches a repository's `presets.ini` after download and imports recognized sampling settings. This could reduce copying recommended temperatures and penalties from model cards. [Preset fetching and parsing](https://github.com/pwilkin/catapult/blob/e613fcec1452718d35fc254ef155ae14266aed7f/src-tauri/src/huggingface.rs#L509)

Fetch from the exact selected revision, bound the input, parse real INI sections, allowlist numeric settings, and show a preview before applying through Console settings. Keep imported values distinct from user overrides. Catapult fetches `main` and skips section headers, which can blend settings intended for different sections. No remote preset should gain authority over commands, paths, network exposure, or credentials.

ADR required for this new remote configuration input and its persistence/application precedence.

## Deliberate exclusions

- No second chat interface: Chatbook already owns richer conversation, tools, and RAG flows. Integrate through Console.
- No replacement downloader: Chatbook already has revision pinning, digest metadata, shard grouping, and validator-aware resume. Improve presentation or retry behavior only where a specific gap is demonstrated.
- No direct copy of Catapult's parser or raw-argument handling: its GGUF reader examines only the first 128 metadata entries and allocates arrays from file-provided lengths; its raw argument builder uses whitespace splitting. Retain Chatbook's bounded parser and quote-aware parsing.
- No automatic snapshot reuse in the initial milestone. TASK-31738 already records that deferred feature and requires separate conversation/slot ownership decisions.
- No multi-server orchestration or new launcher framework until the single-server flow is reliable and demand is established.

## Suggested delivery order and evidence

1. Implement ADR-114 readiness/handoff and bounded diagnostics. Prove that a living-but-loading process cannot be adopted, stale probes cannot replace a newer target, and explicit saved endpoints survive session-only adoption.
2. Add tuning-only launch profiles and structured common controls. Test persistence conflicts, unsupported flags, raw-option conflicts, and switching models/runtimes without silently changing Console defaults.
3. Add runtime registration, then managed installation/rollback. Qualify interrupted downloads, failed extraction, incompatible builds, in-use deletion, and rollback with an actual server.
4. Add model metadata/projector workflow, reviewed publisher settings, and measured tuning as independently scoped follow-ups.

Use targeted tests and isolated real-server checks for the affected paths. No full test sweep is needed to validate this source review, and this report does not claim live behavior was newly verified.

## Follow-up tracking — 2026-09-17

The first milestone is implemented in the current working tree; see its [verification report](2026-09-17-llamacpp-milestone-verification.md). The [delivery roadmap](../plans/2026-09-17-llamacpp-management-roadmap.md) maps all seven recommendations to completed work, 20 new scoped Backlog tickets, and existing deferred snapshot work. It records architecture gates, dependencies, qualification requirements and explicit exclusions without changing the point-in-time source findings above.
