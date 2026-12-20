# ADR-411 — Local llama.cpp runtime identity, installation and rollback

**Status** Accepted 2026-12-10. The macOS 26.5.2 (25F84) arm64 CPU gate passed with b13144 and b13145 on 2026-12-11. Windows remains unqualified. [Native release gate](../../Docs/superpowers/reviews/2026-12-11-llamacpp-native-release-gate.md)

**Scope** The llama.cpp Lab owns user-registered executables and Chatbook-installed release bundles. The decision applies from the first registry release. [Design ticket](../tasks/task-32727%20-%20Define-llama.cpp-runtime-identity-acquisition-and-rollback-ownership.md) · [Design specification](../../Docs/superpowers/specs/2026-12-10-llamacpp-runtime-management-design.md) · [Implementation plan](../../Docs/superpowers/plans/2026-12-10-llamacpp-runtime-management.md)

## Decision

1. Assign a random, device-local runtime ID to one observed executable generation. Keep the custom locator private. Record a content fingerprint separately and revalidate it before use. A changed executable requires a new registration. Managed identity covers the entire installable bundle. The Lab distinguishes registration or installation, a successful executable probe, and an inference receipt for a particular runtime, model and launch configuration.
2. Offer explicit installation from a finite, Chatbook-reviewed catalog of official `ggml-org/llama.cpp` release assets. Pin the source commit, release and asset IDs, archive digest and expected layout. An install must match the reviewed digest. Claim publisher verification only when the asset has independently verified publisher evidence. The initial installer makes the narrower claim *matches Chatbook's pinned SHA-256*. Publish a validated bundle in a private immutable directory beside older builds. Installation grants neither selection nor execution.
3. Bind a launch to one exact runtime and its model resources before spawning. The existing launch claim holds the combined resources until verified process death. Every removal and replacement path honors these pins from the first release, including across cancellation, monitoring failure and Chatbook restart. When ownership is uncertain, retain the bytes. Unregistering a custom entry can only remove Chatbook's record.
4. Keep **selected for next launch**, **currently running**, and **last known good for this model and configuration** distinct. Only a successful inference through the verified owned server qualifies a runtime. Retain the previous distinct qualified generation so a successful upgrade can also be rolled back. Rollback explicitly selects a retained generation for the next Start. Stop, readiness, Console adoption and snapshot compatibility continue to require their respective evidence. [Process and connection authority](114-llamacpp-lab-console-connection-authority.md) · [Snapshot ownership](119-llamacpp-prompt-cache-snapshot-ownership.md)
5. The required initial managed lane is macOS on Apple Silicon, running CPU inference. It can be advertised only for the OS/build/backend combinations that pass the native lifecycle gate. Metal, Linux, Windows and other combinations have explicit status in the spec. This choice makes the first side-by-side upgrade and recovery test reproducible with one host and one model. Each additional lane needs its own evidence.

## Ownership and alternatives

| Choice considered | Decision and consequence |
| --- | --- |
| Use a release tag, path or executable name as the primary key | These can be reused and may disclose a user's directory layout. An opaque ID identifies a registration. Digests establish which bytes were observed. |
| Install runtimes as GGUF artifacts | Model deletion, import, leases and backup have different authority from native executable publication. Keep a separate runtime store. Reuse bounded streaming, egress validation, private-file primitives and the existing launch claim. [Model artifact ownership](025-shared-stt-artifacts-and-runtime-routing.md) · [Private data](029-local-private-data-boundary.md) |
| Replace the current binary or switch automatically on failure | Both approaches can change what the next Start executes without a deliberate choice. Side-by-side bundles need disk space but allow inspection, retries and rollback while the existing server keeps its files. |
| Fetch the newest matching filename or build from source | A reviewed asset pin and a native run provide an auditable release boundary. New pins ship with catalog updates. Custom registration covers externally maintained builds. |

The Lab owns execution choice. Console owns the session handoff, Settings owns durable provider defaults, and tuning profiles contain tuning values. Runtime state is device-bound under the recovery policy. [Profiles and diagnostics](165-llamacpp-tuning-profiles-and-startup-diagnostics.md) · [Local recovery](126-complete-local-backup-and-recovery.md)

Renumbering-Provenance: Renumbered from ADR-378 to ADR-411 in PR #4140. The older decision on native Chat attachments and managed Library Media originals retains ADR-378.
