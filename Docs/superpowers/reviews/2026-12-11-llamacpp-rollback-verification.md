# llama.cpp qualification, rollback and safe removal — TASK-32731

December 11, 2026 · [ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) · [Lab guide](../../User_Guide/lab.md#qualify-a-runtime-and-roll-back)

## Native CPU check

| Evidence | Observed |
| --- | --- |
| Host | macOS 26.5.2 (25F84), arm64 |
| Official b13145 bundle | `0c71416bbb7821cd6e5d2c38351ae5aea66a3b8c50d6a6af4ca80c572f9b5d05` |
| Observed build | `b13145 (efa8709c5)` |
| Test GGUF | `stories260K-f32.gguf` (1,185,376 bytes) from revision `0724641ef52d46f564590e6121ceaa22dc97e5d0` |
| GGUF SHA-256 | `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` |
| Explicit launch inputs | Context 512, GPU layers 0, two CPU threads, one slot, batch and microbatch 64, Flash attention off, fit off, device none, projector off |
| Effective evidence | CPU compute, one slot, 512 context tokens, f16 K/V cache, two generation and batch threads, batch and microbatch 64, Flash attention off |
| Result | Production installer revalidated the existing official archive and created an isolated bundle. Production Start served the reserved alias. The qualification action verified the child listener and recorded an inference receipt. Reading the registry returned the same receipt. Exact Stop invalidated the connection and retired the process claim. |

[Reviewed upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13145) · [Pinned upstream test model](https://huggingface.co/ggml-org-dev/test-model-stories260K/tree/0724641ef52d46f564590e6121ceaa22dc97e5d0) · [b13145 server options and API](https://github.com/ggml-org/llama.cpp/blob/b13145/tools/server/README.md)

The live GitHub metadata retry was unavailable. The CPU check used the exact archive previously downloaded and verified for TASK-32730. It checked the cached archive digest again before installation. The first native harness read the active configuration before binding its temporary registry and GGUF. Subsequent runs used a temporary profile plus the repository's real-profile write guard. An earlier harness cleanup omitted the Stop label, so the two temporary children were retired using their recorded birth identities and exact temporary executable paths. The isolated successful run used the normal Stop path.

The pinned server prints its tensor and context evidence at verbosity 4 with timestamp and severity prefixes. The launcher enables these diagnostics for eligible managed launches and projects only bounded CPU facts. The native run covered one managed build. Two-build native acceptance and the supported release gate belong to TASK-32732.

## Targeted verification

| Run | Result |
| --- | --- |
| Runtime registry, installs, qualification, diagnostics, snapshots, process lifecycle and private-file primitives | 346 passed, four opt-ins deselected |
| Mounted Lab, handoff and design/CSS governance | 42 passed, one loopback case deselected |
| Localhost production launcher and mounted Start/Stop | Five passed. All four lifecycle cases also passed after the final qualification error-reporting fix. |
| Static checks | Ruff F-rule and ratchet gates, scoped Ruff check, new Python module formatting and diff whitespace checks passed. |


- Production launcher fixtures covered failed Start, failed inference and successful qualification of B after qualifying A. The verified B continued serving while rollback selected A for next Start. Exact Stop, fresh A readiness and inference, explicit Console intent and incompatible snapshot admission were checked. A separate fixture refused to contact a listener owned by a different process.
- Registry fixtures covered context equality, previous good retention, changed or missing custom bytes, selected and pinned builds, acquisition racing removal, publication racing cancellation, recovery after partial removal and unknown links. Recovery left unknown files untouched and prevented a previous registry revision from restoring a retired build.
- The mounted Lab exercised qualification, cancellation, retry, readable history, rollback, destructive confirmations, stale modal return, and protection while a process claim is held. The normal Lab Start/Stop fixture ran with scoped loopback permission.

The loopback upgrade fixture uses a fresh port for each Start. Reusing a just-closed port can be rejected by existing launcher preflight while the old TCP connection is in TIME_WAIT. The Lab guide covers recovering by using an available port.
