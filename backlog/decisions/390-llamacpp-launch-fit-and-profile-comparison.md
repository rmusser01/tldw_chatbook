# ADR-390 — llama.cpp launch fitting and local profile comparison

- Status — Accepted for implementation planning
- Date — 2026-12-11
- Scope — Local llama.cpp Lab
- Design ticket — [TASK-32738](../tasks/task-32738%20-%20Define-llama.cpp-launch-fitting-and-profile-comparison-evidence.md)

## Context

The Remote model browser answers whether a download is plausible for a machine. The Lab answers a different question once the user has chosen a model, runtime, and launch settings. Available system memory, backend placement, cache types, prompt size, and concurrent slots can all affect that launch. The Lab already has runtime generation, process ownership, safe observations, and prompt-cache compatibility checks. Those authorities also matter when running a performance comparison. [ADR-327](327-model-machine-memory-fit-estimation.md) · [ADR-114](114-llamacpp-lab-console-connection-authority.md) · [ADR-119](119-llamacpp-prompt-cache-snapshot-ownership.md) · [ADR-378](378-llamacpp-runtime-ownership.md) · [ADR-385](385-llamacpp-model-associations-and-projector-authority.md)

## Decision

### Guidance and one-launch fitting

Keep the Remote 32K and 64K scenarios under ADR-327. In the Lab, show a separate advisory view keyed to the exact selected model and projector, runtime generation, context, cache types, slots, and device choice. Label known payload bytes, observed support and pressure, and unknowns. Count unified memory once under host memory. Report dedicated device capacities independently and attribute them to runtime selectors only where the match is proven. The view may suggest manual changes and gives no promise that the model will load.

The Lab offers an explicit one-launch fit choice only when fresh evidence establishes the selected build's option syntax and a reviewed device path. The runtime adjusts eligible settings left automatic. Display **Runtime default**, **Manual** when a supported off value can be requested, and **Fit on next Start** when supported. The default preserves existing launch behavior and may invoke native fitting according to the selected build. Unknown or unsupported runtimes keep the ordinary launch controls. A fit failure returns control to the user. Settings saved in profiles and used by the Console retain their existing authority. [Pinned llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/b13144/tools/server/README.md)

Show configured values and typed effective observations from the same owned child separately. The snapshot service continues to own compatibility and may publish a fingerprint only when every relevant runtime-determined value is known. Missing, conflicting, or stale evidence suspends Save and Restore and invalidates the current eligibility. Exact model, projector, runtime, and slot checks still apply. [ADR-119](119-llamacpp-prompt-cache-snapshot-ownership.md)

### Explicit local measurement

Compare two captured tuning configurations on one selected runtime generation and one managed model. Use serial, disposable Lab-owned processes, balanced run order, one fixed public prompt, one warmup per process, and a fixed measured token budget with verified zero prompt-cache reuse. The first supported comparison lane is the reviewed macOS arm64 CPU bundle and a single-file text GGUF. Compare local first-token latency and per-request prompt and decode rates. Disclose variation and unknowns. A failed, canceled, or unequal run has no comparative delta or saved result.

Keep a bounded device-private history of complete comparable runs with exact model, runtime, captured profile, effective settings, protocol, and validated timings. Results have no chat content, generated text, paths, credentials, or hardware identifiers. The user can delete a result. Benchmark children have a distinct Lab lifecycle purpose and publish no serving target, qualification receipt, or snapshot capability.

## Alternatives considered

- **Extend the Remote scenarios to provide a launch verdict.** A fixed download estimate has no authoritative device placement or runtime allocation evidence. The Lab can present selected settings and measured facts with their sources.
- **Try settings in the background until a server starts.** This would consume resources without an explicit action and obscure the configuration that actually loaded. Native fit is a single user-authorized launch, supported by manual changes.
- **Benchmark on the active server.** Other requests, prior cache contents, and server ownership would make both comparability and cleanup uncertain. Disposable processes let the Lab verify each sample and stop its own child.
- **Save full logs or a speed score.** Typed measurements and their provenance preserve the basis for comparison with less private data. Metric-specific deltas preserve trade-offs. Speculative decoding remains a possible separately measured experiment.

## Consequences

The feature can report incomplete evidence on a serving build. Fit and comparison can ship independently, with capability and native release evidence scoped to each lane. The comparison is a local measurement under stated conditions. It can consume meaningful time and cannot isolate global machine load. New backends, protocol versions, or benchmark variables require explicit evidence before they are offered. [Focused design](../../Docs/superpowers/specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md) · [Implementation plan](../../Docs/superpowers/plans/2026-12-11-llamacpp-launch-fit-and-profile-comparison.md)
