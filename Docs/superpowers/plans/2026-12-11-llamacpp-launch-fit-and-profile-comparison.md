# llama.cpp Lab launch fitting and profile comparison implementation plan

> Steps use checkboxes for tracking. Open each linked Backlog implementation ticket before executing its track with the executing-plans workflow.

**Goal** — Give the Lab an explicit supported fit request, observed launch settings, and a reproducible local A/B comparison of tuning profiles.

**Architecture** — Serving launches keep their current ownership and snapshot contracts. Fit adds one immutable draft and verified effective settings. Comparison uses independent, purpose-scoped children and one device-private result catalog.

**Tech stack** — Python 3.12+, Textual, existing llama.cpp process leases and diagnostics, httpx, and private atomic JSON storage.

**Spec** — [Launch fitting and profile comparison design](../specs/2026-12-11-llamacpp-launch-fit-and-profile-comparison-design.md)

ADR required: yes

ADR path: `backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md`

Reason: Runtime-controlled fit, observed compatibility, comparison ownership, and private performance history are long-lived contracts.

## Shared requirements

- Implement the two tracks independently. Fit builds on bounded runtime and model evidence. Comparison reuses earlier readiness and diagnostics without waiting for the Fit UI or its snapshot changes.
- Hold the exact runtime and model authorities for each child and fence late callbacks by launch or run. Use off-thread work for filesystem and subprocess checks, and an exclusive UI worker per operation. Follow the existing Lab forms and status patterns. [Design language](../../../backlog/docs/design-language.md) · [Component patterns](../../../backlog/docs/component-patterns.md)
- The real acceptance cases run with explicit native opt-in, verified fixtures, scratch config and `[paths].data_dir`, fresh numeric loopback ports, real application navigation, and actual process cleanup. Mocked transport or a skipped native test supplies no release evidence. [Testing evidence](../../../backlog/docs/lessons-testing-evidence.md) · [Live verification](../../../backlog/docs/lessons-live-verification.md)

## Track A — Fit and effective settings

[TASK-32745](../../../backlog/tasks/task-32745%20-%20Add-capability-gated-llama.cpp-launch-fitting-and-effective-settings.md)

| File | Responsibility |
| --- | --- |
| `tldw_chatbook/LLM_Management/llamacpp_fit.py` (add) | Immutable source and fit draft, bounded advisory projection, typed fit argument validation. |
| `tldw_chatbook/LLM_Management/llamacpp_runtime_probe.py`, `tldw_chatbook/LLM_Management/llamacpp_launch_preview.py` | Parse positive fit value syntax for one generation. Share one preview and launch argument validator. |
| `tldw_chatbook/LLM_Management/llamacpp_diagnostics.py`, `tldw_chatbook/LLM_Management/llamacpp_observations.py` | Project typed effective facts from the exact child. Preserve the existing serving observation interface. |
| `tldw_chatbook/LLM_Management/snapshot_admission.py`, `tldw_chatbook/LLM_Management/snapshot_service.py` | Define required effective keys and revalidate generation-bound proof at compatibility publication and operation time. |
| `tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py` | Recheck capability before the already-owned spawn. Pass exact launch facts into the existing owners. |
| `tldw_chatbook/UI/LLM_Management/llamacpp_setup_view.py`, `tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py`, `tldw_chatbook/UI/Screens/llm_screen.py` | Show choice and advisory state, consume a valid draft once, invalidate owned evidence, and expose snapshot unavailability. |

- [x] Define `FitCapability` (`RuntimeRef`, reviewed form, mode and optional-value support, reviewed lane) on live `ProbeEvidence.fit`. Define `FitLaunchDraft` with an immutable selection revision, mode, minimum context and headroom. Add `fit_launch_args(draft: FitLaunchDraft, capability: FitCapability, tuning: LlamaCppTuning, expert: tuple[str, ...], environment: Mapping[str, str]) -> tuple[str, ...]`. Pass the selected draft through `prepare_launch_options` for both Preview and Start.
- [x] Test partial help that proves a value form, bare flags, changed registrations, unchecked default, conflicting alias and environment equivalents, the one-shot draft, and the absence of automatic retries. Run the new fit and existing runtime-probe tests, then implement the optional `--help` recheck and spawn handoff. Reuse the existing runtime worker and keep the same sanitized environment end to end.
- [x] Read `observe_machine_memory` off-thread and use the existing host working-budget helper. Given a model/projector/runtime selection and typed tuning, produce source-labelled facts for the setup view. Test current pressure, unknown pressure, one shared memory pool, two distinct dedicated devices, and an unprovable match.
- [x] Add `EffectiveLaunchSettings` and `project_effective_settings` in `llamacpp_observations.py` with typed `DiagnosticSink` values, `ServingProperties`, exact claim identity and checked runtime generation. Supply the proven compatibility values with `ReadinessObservation` only after exact-child proof. Verify current proof immediately before snapshot actions and through publication. Test shared KV, explicit and unknown fit, duplicated/conflicting evidence, a changed runtime value after eligibility, old snapshots, and Cancel between readiness and publish.
- [x] Mount the Lab through its normal route and test keyboard-accessible controls. Check runtime swaps and source invalidation, side-by-side requested and effective values, supported fit and ordinary manual launch, typed OOM, Stop, and blocked Save/Restore. Update the Lab user guide. Rebuild the modular CSS only if its source modules change.

```sh
.venv/bin/python -m pytest -q \
  Tests/LLM_Management/test_llamacpp_fit.py \
  Tests/LLM_Management/test_llamacpp_runtime_probe.py \
  Tests/LLM_Management/test_llamacpp_observations.py \
  Tests/LLM_Management/test_snapshot_admission.py \
  Tests/Model_Artifacts/test_machine_memory.py \
  Tests/UI/test_llamacpp_fit.py \
  Tests/UI/test_llamacpp_snapshot_manager.py \
  Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py
```

Before mounting the panel, verify the fit value flow from checked help through snapshot finalization. Use generation-bound diagnostic/readiness fixtures with exact model and runtime identities and projector disabled. A representative projection table is below.

```python
@pytest.mark.parametrize(
    ("runtime_values", "compatible"),
    [
        ({"ctx-size": "2048", "batch-size": "64", "ubatch-size": "64", "gpu-layers": "4"}, True),
        ({"ctx-size": "2048", "batch-size": "64", "gpu-layers": "4"}, False),
    ],
)
def test_fit_snapshot_requires_every_runtime_value(fit_snapshot, runtime_values, compatible):
    descriptor, readiness = fit_snapshot
    current = replace(readiness, runtime_values=tuple(sorted(runtime_values.items())))
    assert (finalize_launch(descriptor, current).compatibility is not None) == compatible
```

The fixture supplies explicit compatible cache, thread, device, projector-off, and slot choices and exact file identity. Exercise stale and conflicting observation fencing separately with the admitted claim.

### Native fitting gate

- [x] Add `Tests/UI/test_llamacpp_fit.py::test_native_lab_fit_and_snapshot_eligibility`. Use the reviewed b13144 macOS arm64 archive from the existing catalog and the pinned test GGUF. Select the actual Metal device reported by the checked build and use one slot. Start with context and GPU layers left automatic, 512-token minimum, 1,024 MiB headroom, f16 K/V, and explicit batch/microbatch 64 and two threads. Observe one native fit invocation, effective backend and model loading, selected and observed values, and readiness for the same child. Perform a small benign completion to verify it serves. Demonstrate Save/Restore eligibility and an exact-slot operation if compatibility is proven. If a compatibility value is unavailable in the real lane, capture the value and the actual blocked controls. Exercise a proven complete case and an invalidated one with targeted lifecycle fixtures in either case. Verify a normal manual Start after Stop and no setting/profile/Console-default writes.

```sh
CHATBOOK_TEST_LLAMA_FIT_LIVE=1 \
  CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE=/path/to/llama-b13144-bin-macos-arm64.tar.gz \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  CHATBOOK_TEST_LLAMA_DEVICE=MTL0 \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/UI/test_llamacpp_fit.py::test_native_lab_fit_and_snapshot_eligibility
```

The mounted fixture uses a larger test-only native probe budget. Production probe deadline tests remain separate. [Native fitting verification](../reviews/2026-12-11-llamacpp-fit-verification.md)

Substitute the actual probed Metal selector as needed. Assert the catalog's archive hash and model hash `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` before use. Record the build and verified settings in the evidence report without reporting user paths or device identifiers. Require actual fitter and placement evidence. The design feasibility check established this native lane can run the fitter. [Reviewed asset pin](../reviews/2026-12-11-llamacpp-native-release-gate.md)

## Track B — Compare profiles

[TASK-32740](../../../backlog/tasks/task-32740%20-%20Compare-llama.cpp-profiles-with-reproducible-local-measurements.md)

| File | Responsibility |
| --- | --- |
| `tldw_chatbook/LLM_Management/llamacpp_profile_comparison.py` (add) | Immutable run request, workload protocol, owned request reader, cancellation, evidence and result calculation. |
| `tldw_chatbook/LLM_Management/llamacpp_comparison_owner.py`, `llamacpp_comparison_lock.py` and the existing server lifecycle | Claim purpose, interlock and exact spawn and reap using runtime and artifact pins. |
| `tldw_chatbook/LLM_Management/llamacpp_runtimes.py`, `llamacpp_diagnostics.py` and `llamacpp_observations.py` | Runtime pins, path-free CPU tuning evidence and exact loopback listener checks. |
| `tldw_chatbook/LLM_Management/llamacpp_comparison_store.py` (add) | Strict versioned data, atomic publication, 20-result retention and expected-revision deletion. |
| `tldw_chatbook/Backup_Recovery/profile_paths.py`, `tldw_chatbook/Backup_Recovery/inventory.py` | Exclude comparison data via the existing private-root and recovery inventory contracts. |
| `tldw_chatbook/UI/LLM_Management/llamacpp_comparison_panel.py`, `llamacpp_setup_view.py` and `tldw_chatbook/UI/LLM_Management_Window.py` | Explicit A/B selection and confirmation, status and Cancel, result history and Delete. |

- [x] Define `ComparisonRequest` with exact `RuntimeRef` and `ArtifactRef`, two `CapturedProfile` values (`LlamaCppTuning` and optional UUID), and protocol version. Implement `validate_comparison(request: ComparisonRequest) -> None` and `run_comparison(request: ComparisonRequest, owner: ComparisonOwner, submission: ComparisonSubmission) -> ComparisonOutcome` on the owner worker. Use the installed bundle pin and bounded `inspect_gguf_structure` result to confirm the allowed text-only lane before admission. Hash the one admitted payload against the managed manifest off-thread within the run deadline.
- [x] Add fixture coverage for AB/BA/BA/AB, one fresh child per sample, identical warmup and timed requests, malformed SSE, clock and count bounds, nonzero cache, wrong slots, phase timeout, and missing first token. Implement `read_completion(response, started_ns, deadline, cancel) -> SampleEvidence` using streamed bounded SSE and a monotonic clock. Use `DiagnosticSink.cpu_qualification_settings()`, explicit observed context and bounded `/props` values for the comparison effective record. Keep alias and listener verification private to the run.
- [x] Add a comparison purpose to `reserve_server_launch`. Take a shared active-run lock for serving or an exclusive lock for comparison on supported hosts. Refuse uncertain retained server pins before the first sample. Hold the comparison lock and in-memory reservation between children. Reuse `RuntimeRepository.resolve_for_launch` and `ModelArtifactService.acquire_llamacpp_artifacts` to hold the exact run resources. Keep the outer leases while rotating existing child resource owners, each with a fresh write-ahead pin per sample. Reuse existing ProcessPin and private storage. Inherit neither serving credentials nor the request transport's proxy environment. Set the comparison purpose on the existing launch pin before spawn and accept older pin shapes. Refuse new same-profile Starts or comparisons while retired status is uncertain. Tie listener ownership and reaping to the exact child, including cancellation and recovery after an app exit. Test serving-first and comparison-first conflicts, foreign listener, cancellation in startup/warmup/streaming/between children, uncertain exit, and recovery without disturbing an independent process.
- [x] Define `ComparisonRepository.list() -> ComparisonCatalog`, `publish(result: ComparisonResult, submission: ComparisonSubmission) -> ComparisonCatalog`, and `delete(result_id: UUID, *, expected_revision: int) -> ComparisonCatalog`. Use the private storage admission and pinned atomic-write pattern from `llamacpp_associations.py`. Test stable round-trip, limits, 21st insert and pruning, concurrent insertion and deletion, cancellation on each side of commit, corruption, symlinks and backup/restore paths. In particular verify destination basename, ancestor selection, nested selection, and external restore cannot copy or replace private state.
- [x] Mount both profile choices and the confirmation summary in the Lab. Report progressing sample/phase, safe errors, missing evidence, and comparable signed deltas with medians and ranges. Include cancel and deletion paths and clear view-owned callbacks on leave. Derive display from one in-memory `ComparisonOutcome` and one private repository. Test an active serving run, a stale selection before confirming, the display of unknown versus measurable values, no ranking/publication after failure, no secret propagation, and lock release after reaping. Document the common launch settings, fixed protocol, privacy, and cleanup in the Lab user guide.

```sh
.venv/bin/python -m pytest -q \
  Tests/LLM_Management/test_llamacpp_profile_comparison.py \
  Tests/LLM_Management/test_llamacpp_comparison_store.py \
  Tests/LLM_Management/test_server_lifecycle_resources.py \
  Tests/UI/test_llamacpp_profile_comparison.py \
  Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py
.venv/bin/python -m pytest -q Tests/Backup_Recovery/test_inventory.py -k llamacpp
```

Use a valid fixed response fixture, then vary one field at a time to prove the comparison refuses cached work and missing or unequal token counters. Run the parser fixtures before starting lifecycle changes.

```python
def test_nonzero_prompt_reuse_cannot_produce_a_comparison_delta(valid_run):
    first = valid_run.samples[0]
    invalid_sample = replace(first, measured=replace(first.measured, cached_tokens=1))
    invalid_run = replace(valid_run, samples=(invalid_sample, *valid_run.samples[1:]))
    outcome = summarize_comparison(invalid_run)
    assert outcome.delta is None
    assert outcome.result is None
```

Expose `summarize_comparison(run: CompletedRunEvidence) -> ComparisonOutcome` as a pure check over the eight captured samples and their provenance. Keep cancellation and repository writes at the worker boundary.

### Native comparison gate

- [x] Add `Tests/UI/test_llamacpp_profile_comparison.py::test_native_lab_compares_profiles_and_cancels`. Import the pinned GGUF into a scratch profile and select its exact managed ref and installed b13144. Set both arms to context 512, batch/microbatch 64 with the common CPU constraints and set 2 versus 4 threads on a host with at least four logical CPUs. Start from the mounted Lab and require four comparable samples per arm, balanced order, observed arm-specific threads, equal prompt counts, 64 generated tokens and zero cache reuse for every request, and positive TTFT and rate inputs. Verify one catalog result survives remount. Run an explicit Cancel with an in-flight child, confirm no second record and exact child reaping, then delete the result and verify it remains gone after reload. Prove normal Start is available again. Record numbers and uncertainty without making a speed claim, independent of which configuration measures faster.

```sh
CHATBOOK_TEST_LLAMA_COMPARISON_LIVE=1 \
  CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE=/path/to/llama-b13144-bin-macos-arm64.tar.gz \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/UI/test_llamacpp_profile_comparison.py::test_native_lab_compares_profiles_and_cancels
```

Use the same catalog and fixture checks as the fitting gate. Before closing either implementation ticket, run `ruff check` and `ruff format --check` on the changed Python files and run `git diff --check`. Review the changes against ADR-390 and the ticket acceptance criteria, and attach the native and targeted evidence. Obtain separate authorization for a full test sweep.

[Mounted comparison and regression evidence](../reviews/2026-12-11-llamacpp-profile-comparison-verification.md)
