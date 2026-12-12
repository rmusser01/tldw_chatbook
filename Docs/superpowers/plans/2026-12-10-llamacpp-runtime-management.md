# llama.cpp runtime management implementation plan

**Goal** Give a Lab user a reproducible choice of server binary and a recoverable upgrade. Registration, managed installation and rollback each ship through the existing launch path.

```text
ADR required: yes
ADR path: backlog/decisions/378-llamacpp-runtime-ownership.md
Reason: Downloading executable code and retaining runtime/model ownership across launch, failure and restart require one shared decision.
```

[ADR-378](../../../backlog/decisions/378-llamacpp-runtime-ownership.md) · [Design spec and limits](../specs/2026-12-10-llamacpp-runtime-management-design.md) · [Original roadmap](2026-09-17-llamacpp-management-roadmap.md)

## Execution order

| Ticket | Starts after | Independently deliverable outcome |
| --- | --- | --- |
| [32728](../../../backlog/tasks/task-32728%20-%20Register-custom-llama.cpp-runtimes-with-bounded-capability-evidence.md) | 32727 | Register, probe and launch a custom generation with exact pins, including recovery. |
| [32729](../../../backlog/tasks/task-32729%20-%20Add-runtime-aware-llama.cpp-device-controls-and-advanced-help.md) | 32725 and 32728 | Show help and device choices evidenced by the selected executable. |
| [32730](../../../backlog/tasks/task-32730%20-%20Install-selected-llama.cpp-releases-into-an-owned-runtime-store.md) | 32728 | Install a reviewed official release beside existing bundles. |
| [32731](../../../backlog/tasks/task-32731%20-%20Add-explicit-llama.cpp-runtime-switching-rollback-and-removal.md) | 32730 | Choose, qualify, roll back and retire a generation. |
| [32732](../../../backlog/tasks/task-32732%20-%20Qualify-llama.cpp-runtime-lifecycle-and-native-platform-support.md) | 32731 | Publish native evidence for the allowed matrix. |

The new modules and tests named below are implementation targets. Use Python ≥3.12, the existing Pydantic, httpx, psutil and portalocker dependencies, and the existing Textual Lab. For each slice, move its ticket to In Progress, add its own plan, write the indicated failing behavioral test, implement through the normal entry point, and run the targeted command from the repo root. Record the command, observed assertions and any unavailable native evidence on that ticket. Use the repository's [UI patterns](../../../backlog/docs/component-patterns.md) and [design language](../../../backlog/docs/design-language.md) for the mounted flows.

## TASK-32728 — Identity, registration and first-use protection

- [x] Create `tldw_chatbook/LLM_Management/llamacpp_runtimes.py`. Introduce `RuntimeRef(id, fingerprint)`, a path-free view, and `RuntimeRepository.register_custom(path, expected_revision)`, `select_next(ref, expected_revision)`, `resolve_for_launch(ref)` and `unregister(ref, expected_revision)`. Restrict path-bearing handles to the worker. Model v1 fields for version, revision, records, selection and qualification contexts now. Follow the private open, lock, strict decode and revision pattern in `llamacpp_profiles.py`. Exercise empty/legacy state, a future version, duplicate keys, capacity, corruption, concurrent writers and explicit recovery to a validated previous revision. A failed write must preserve the selected ID.
- [x] Create `LLM_Management/llamacpp_runtime_probe.py` with `probe_runtime(ref, cancel) -> ProbeEvidence`. Use real bounded subprocess fixtures to exercise flood on either pipe, unknown flags, timeout, cancellation and exit after monitor failure. Replace a binary at the same path, retarget a symlink and change bytes without changing length. Check that stale results cannot publish evidence or reach Start. Use `Tests/LLM_Management/test_llamacpp_runtimes.py` and `test_llamacpp_runtime_probe.py`.
- [x] Integrate `run_llamacpp_server_worker` in `Event_Handlers/LLM_Management_Events/llm_management_events.py` and the claim in `server_lifecycle.py`. Acquire runtime and managed model handles once and attach one closeable group. Persist the exact spawn-intent and child identity as described in the spec. Extend `Model_Artifacts/service.py` at removal/replacement and maintenance admission to consult model-store-local persistent pins under the existing artifact locking order. Exercise two independent processes, two profiles sharing one model store, parent exit before/after child identity publication, PID reuse, failed Stop, partial acquisition, stale callbacks and verified exit. Test real refusal to delete or replace both resources. Reuse the single resource slot for legacy model-only callers.
- [x] Fence snapshots on the first registered Start. Extend `snapshot_models.py`, `snapshot_admission.py` and `snapshot_store.py` to read v1/v2 sidecars, write generation-aware v2 for registered launches, and keep the manual-launch v1 path. Exercise registered/v1, v2 match, equal executable bytes with different bundle/registration, missing runtime evidence, stale Save before publication and manual v1 restore. Ensure old records can still be browsed/deleted.
- [x] Expose Register, Check executable, Select and Unregister in `UI/LLM_Management/llamacpp_setup_view.py`, using `UI/LLM_Management_Window.py` where existing Browse/Detect actions are owned. Bind workers to the current selection/generation. Verify mounted keyboard flows and absence of private paths in derived previews, global logs and handoff. In `Backup_Recovery/inventory.py` and the owning inventory rules, classify the device-local root and cover restore/replacement with outstanding claims. Keep ephemeral manual selection functional for an empty/blocked repository.

```sh
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtimes.py Tests/LLM_Management/test_llamacpp_runtime_probe.py Tests/LLM_Management/test_server_lifecycle_resources.py Tests/LLM_Management/test_snapshot_admission.py Tests/LLM_Management/test_snapshot_store.py Tests/Model_Artifacts/test_service.py Tests/Backup_Recovery/test_inventory.py Tests/UI/test_llamacpp_runtime_setup.py
```

## TASK-32729 — Current help and device controls

- [x] In `llamacpp_runtime_probe.py` expose normalized flags and session-only device choices keyed by exact ref and generation. In `llamacpp_setup_view.py` render searchable bounded help and distinguish unknown from observed unsupported. In the existing launch builder resolve device arguments against current observations and reject duplicate expert options. Keep tuning persistence under ADR-165.
- [x] Start with mounted tests that switch A → B while help for A is pending, reuse a stale device ID and reload a profile with a currently unsupported flag. Verify focus, the explicit expert path for unknown support, preview/actual argv agreement, and absence of persisted hardware identifiers.

```sh
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtime_probe.py Tests/LLM_Management/test_llamacpp_profiles.py Tests/LLM_Management/test_llamacpp_launch_contract.py Tests/UI/test_llamacpp_runtime_setup.py
```

[Verification](../reviews/2026-12-11-llamacpp-runtime-capability-verification.md)

## TASK-32730 — Pinned release acquisition

- [x] Add `LLM_Management/llamacpp_runtime_install.py` with `install_release(pin_id, cancel, progress) -> RuntimeRef` and `recover_installs()`. Package a v1 data catalog adjacent to it and verify it is included in a built wheel. Verify release/tag/asset identity and the reviewed archive and member digests. Catalog review must inspect the actual native package layout and license, minimum OS and backend evidence for each candidate. The reviewed macOS arm64 tarball in b13145 is the first catalog candidate. Native model qualification remains pending. [Upstream release](https://github.com/ggml-org/llama.cpp/releases/tag/b13145)
- [x] Extend `Model_Artifacts/fetch.py::stream_fetch` with an optional caller-supplied per-hop restriction on top of its existing egress validation. Enforce the runtime host/path/redirect ceiling before each request. Keep existing model-call defaults and resume semantics. Use a dedicated credential-free client and isolated staging, bounded timeouts (connect 10 s, read inactivity 30 s, overall 10 min) and cancellation. Test 200 vs CDN redirect, disallowed later hop, pin drift, interrupted transfer and no credential leakage.
- [x] Implement the spec's staged extraction, publication and cleanup with a single installer lock independent of the short registry commit lock. Write fixture archives for valid bundled libraries, reviewed relative links, unsafe or oversized members, truncated input, low disk, unexpected contents and duplicate/colliding names. Inject crashes before/after directory rename and registry replace, repeat installs concurrently, and assert that A stays launchable and selected on every failure. Exercise install/cancel/retry from the Lab.
- [x] In an isolated native profile install one reviewed release through the real installer. Record the exact source, digests, observed layout and verification label. Keep the candidate lane unpublished until TASK-32732 passes.

```sh
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtime_install.py Tests/LLM_Management/test_llamacpp_runtimes.py Tests/Model_Artifacts/test_stream_fetch.py Tests/UI/test_llamacpp_runtime_setup.py
```

**Transfer reuse decision.** The shared fetcher already streams, checks per-hop egress and byte limits, and strips sensitive cross-origin headers. Its generic egress check accepts more public hosts than the binary installer should contact. Add the narrowing policy at its request boundary. Model manifests, leases and removal refer to GGUF artifact identities and cannot publish executables. Keep archive extraction, immutable install manifests, trust labels and rollback in the runtime owner. V1 restarts a failed transfer in new staging, so executable installation adds no resume state.

[Verification and pinned release evidence](../reviews/2026-12-11-llamacpp-pinned-install-verification.md)

## TASK-32731 — Qualification, rollback and removal

- [x] In `llamacpp_runtimes.py` add `record_qualified(receipt, expected_revision)`, `rollback(context, expected_revision)`, `forget_history(context, expected_revision)` and `remove_owned(ref, expected_revision)`. Eligibility and retention follow the two distinct good records per exact context. A stale receipt, capability probe or downloaded release cannot advance either pointer. Reconcile tombstones and residual bytes on recovery without following unverified filenames.
- [x] In the Lab and `llamacpp_connection.py`, bind explicit qualification to the current verified owned target. Through the normal launcher, test A → failed B → A and A → qualified B → A. Prove selection leaves live B serving, Stop releases only B's exact handles, and A requires fresh readiness, inference and explicit adoption. Test removal racing acquisition, a stubborn child, missing custom bytes and denial for a retained previous build. Verify snapshot mismatch and stale action guards from TASK-32728 end to end.
- [x] Exercise the mounted actions and update `Docs/User_Guide/lab.md` with recovery from a failed update, a changed custom binary, a retained process and a full store. Include the explicit cost of forgetting a qualification record and the difference between unregistering a file and deleting an owned installation.

```sh
.venv/bin/python -m pytest -q Tests/LLM_Management/test_llamacpp_runtimes.py Tests/LLM_Management/test_llamacpp_runtime_install.py Tests/LLM_Management/test_server_lifecycle_resources.py Tests/LLM_Management/test_snapshot_admission.py Tests/UI/test_llamacpp_runtime_setup.py Tests/UI/test_llamacpp_handoff.py
```

[Verification and one-build native CPU evidence](../reviews/2026-12-11-llamacpp-rollback-verification.md)

## TASK-32732 — Native acceptance and release gate

- [x] Extend the production-worker smoke in `Tests/LLM_Management/test_llamacpp_live_smoke.py` with a separate opt-in harness in `test_llamacpp_runtime_live.py`. Reuse its explicit model selection. Add explicit reviewed catalog pins A/B, verify their digests, allocate a temporary profile/model store/loopback port, and release all owned handles in teardown. Opted-in runs require a pass with zero skips. Ordinary fixture CI may skip this harness.
- [x] On native macOS arm64, force CPU and verify actual execution evidence. Install two real builds. Qualify A, inject a deterministic failed candidate launch and recover A. Then qualify B, select A while B serves, Stop, relaunch and qualify A again, and adopt it in Console. Exercise active runtime and model deletion refusal, a retained child after monitor failure and safe removal. Keep the custom registration path and existing smoke in the evidence. Supply explicit pins, reviewed archives, a local GGUF and its digest.

```sh
CHATBOOK_TEST_RUNTIME_LIVE=1 \
  CHATBOOK_TEST_RUNTIME_A=b13144-macos-arm64-cpu \
  CHATBOOK_TEST_RUNTIME_B=b13145-macos-arm64-cpu \
  CHATBOOK_TEST_RUNTIME_ARCHIVES="$ARCHIVES" \
  CHATBOOK_TEST_LLAMA_MODEL="$GGUF" \
  CHATBOOK_TEST_LLAMA_MODEL_SHA256="$GGUF_SHA256" \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/LLM_Management/test_llamacpp_runtime_live.py
.venv/bin/python -m pytest -q -rs Tests/LLM_Management/test_llamacpp_diagnostics.py Tests/LLM_Management/test_server_lifecycle_resources.py
```

- [x] Publish the exact platform, asset, model, settings and stage results with reproduction commands. The Lab guide reflects the macOS 26.5.2 arm64 CPU evidence. Windows remains unqualified. [Native release gate](../reviews/2026-12-11-llamacpp-native-release-gate.md)

## Design acceptance cross-check

| TASK-32727 criterion | Normative location in the [spec](../specs/2026-12-10-llamacpp-runtime-management-design.md) | First delivery evidence |
| --- | --- | --- |
| 1. Identity, privacy and probes | Identity and evidence | 32728 store, child process and mounted tests |
| 2. Acquisition and atomic install | Acquisition and atomic publication | 32730 fixture failures and official native install |
| 3. Leases, retained good builds and snapshots | Process, model and snapshot ownership / Selection, qualification and removal | 32728 first-use protection, 32731 rollback, 32732 native run |
| 4. Finite platform claims | Native qualification matrix | 32732 report with passed, failed and not-run outcomes |
| 5. Interfaces, bounds, reuse and recovery | Private store and recovery / this plan | 32728 registry/sidecar fixtures, 32730 interrupted publication, 32731 recovery |
