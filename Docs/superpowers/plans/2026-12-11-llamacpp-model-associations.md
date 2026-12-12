# llama.cpp model associations and projector implementation plan

**Goal** Ship explicit next-launch recall for an exact managed model and an independently usable projector picker.

**Architecture** The association store records references to existing owners. Projectors enter the existing GGUF store as exact companion dependencies and join the existing launch claim. Snapshots use their established content-digest evidence.

**Stack** Python 3.12+, Textual, Pydantic, portalocker, private JSON and the existing artifact and process services.

ADR required: yes

ADR path: `backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md`

Reason: durable cross-owner references and projector lifetime extend existing artifact and snapshot contracts.

[ADR-385](../../../backlog/decisions/385-llamacpp-model-associations-and-projector-authority.md) · [Specification](../specs/2026-12-11-llamacpp-model-associations-design.md)

The paths below are relative to the repo root. Run targeted commands per
ticket. Use the existing Textual form and disclosure patterns, worker
boundaries and stable status copy for the Lab. The two tickets can land
independently after their existing prerequisites. [Design language](../../../backlog/docs/design-language.md) · [Component patterns](../../../backlog/docs/component-patterns.md)

## TASK-32736 — Remember a managed model’s tuning and runtime

### Files and interfaces

Create `tldw_chatbook/LLM_Management/llamacpp_associations.py`. Use the
existing `ArtifactRef`, profile UUID validator and `RuntimeRef`. The
module exposes these frozen data values and synchronous interfaces.

```python
LlamaCppAssociation(model_ref: ArtifactRef,
                    profile_id: str | None,
                    runtime_ref: RuntimeRef | None)
LlamaCppAssociationDocumentV1(version: Literal[1],
                              revision: int,
                              associations: tuple[LlamaCppAssociation, ...])
LlamaCppAssociationResolution(row: LlamaCppAssociation,
                              tuning: LlamaCppTuning | None,
                              unresolved: tuple[Literal["model", "profile", "runtime"], ...])

LlamaCppAssociationRepository(root: Path | None = None)
    load() -> LlamaCppAssociationDocumentV1
    remember(row: LlamaCppAssociation, *, expected_revision: int,
             publication_scope: Callable[[], ContextManager[None]] | None = None)
        -> LlamaCppAssociationDocumentV1
    forget(model_ref: ArtifactRef, *, expected_revision: int,
           publication_scope: Callable[[], ContextManager[None]] | None = None)
        -> LlamaCppAssociationDocumentV1
    recover_previous(*, publication_scope: Callable[[], ContextManager[None]] | None = None)
        -> LlamaCppAssociationDocumentV1

resolve_association(row: LlamaCppAssociation, *,
                    managed_models: frozenset[ArtifactRef],
                    profiles: LlamaCppProfileDocumentV1,
                    runtimes: RuntimeCatalog) -> LlamaCppAssociationResolution
```

The resolution contains the row, the resolved `LlamaCppTuning` or null, and
a tuple of unresolved owners drawn from `model`, `profile` and `runtime`.
A null saved profile resolves to empty tuning. Use the exact catalog runtime
ref and accept only `registered` or `executable` status. Runtime Start still
verifies the bytes. Missing resource rows are valid persisted state.

Mount `tldw_chatbook/UI/LLM_Management/llamacpp_association_controls.py` from
`llamacpp_setup_view.py` with a current-managed-ref callback from
`tldw_chatbook/UI/LLM_Management_Window.py`. Reuse
`LlamaCppProfileRepository.load`, the ready managed inventory and
`RuntimeRepository.select_next(ref, expected_revision=..., publication_scope=...)`.
The scope fences only the final atomic replace. In
`tldw_chatbook/UI/LLM_Management/llamacpp_runtime_controls.py`, reuse the next-Start
catalog update to clear stale device evidence and show the accepted runtime.
Add the association directory to `tldw_chatbook/Backup_Recovery/profile_paths.py`
and `tldw_chatbook/Backup_Recovery/inventory.py` as an intentionally excluded
device-local owner. Include it in the private-root filter for manual external
backup selections, including a directly selected child. Confirm recovery
replacement and sync skip the subtree.

### Work and verification

- [x] Pin strict bounded v1 reads, atomic CAS persistence and explicit recovery
  in `Tests/LLM_Management/test_llamacpp_associations.py`. Use two repository
  instances on one temporary root. Commit from A, refuse B’s stale save and
  forget, and reopen to verify the newer row. Inject interruption before
  primary replacement, recover with a higher revision, and assert a future
  version, unsafe leaf and corrupt watermark survive byte for byte.
- [x] Resolve rows against current owners. Assert a same-name replacement
  profile, new runtime registration, different variant and different shard
  group all leave the intended row unresolved. Assert profile rename/edit
  keeps linkage and applies current values on explicit Recall. An identical
  restored model ref resolves only after the current inventory admits it.
- [x] Add `Tests/UI/test_llamacpp_association_setup.py`. Mount the production
  Lab in an isolated profile. Remember with the exact selected ref, reopen,
  switch models and verify the draft holds until explicit Recall. Test a
  cancelled confirmation, a stale result after a source edit or navigation,
  runtime CAS failure without tuning changes, runtime defaults, Keep current
  runtime, and Forget for an orphaned row. Assert Recall on a running claim
  changes next Start only. Verify that observed writes stay confined to
  association persistence and the existing next-runtime selection.
- [x] Extend `Tests/Backup_Recovery/test_inventory.py` with exclusion and
  unsafe-directory cases. Inspect serialized bytes for forbidden fields,
  preserve tuning document v1, and update the Lab guide and provider
  architecture with the two independent source and selection boundaries.

```sh
.venv/bin/python -m pytest -q \
  Tests/LLM_Management/test_llamacpp_associations.py \
  Tests/LLM_Management/test_llamacpp_profiles.py \
  Tests/LLM_Management/test_llamacpp_runtimes.py \
  Tests/UI/test_llamacpp_association_setup.py Tests/UI/test_llamacpp_setup_view.py
.venv/bin/python -m pytest -q Tests/Backup_Recovery/test_inventory.py -k 'llamacpp or device_local'
```

## TASK-32737 — Select and launch with an exact projector

### Files and interfaces

Create `tldw_chatbook/Event_Handlers/LLM_Management_Events/llamacpp_projector_sources.py`.
Reuse `GGUFSourceSelection`, `ArtifactRef`, the no-follow GGUF reader and
`snapshot_models.FileIdentity`. Introduce a distinct immutable
`ProjectorSelection` with modes `unset`, `managed` and `external`. Require
the exact ref in managed mode, and the path and a `GGUFSourceIdentity` stamp
in external mode. The Lab also stamps the chosen managed payload while
holding a short shared lease. Keep file evidence private and bind the
selection to the current model draft.

```python
ManagedProjectorChoice(reference: ArtifactRef, label: str,
                       evidence: Literal["bundle", "same_revision", "manual"])
projector_choices(model: ArtifactDescriptor | None,
                  installed: Iterable[InstalledArtifact])
    -> tuple[ManagedProjectorChoice, ...]

inspect_projector(path: Path, *, expected_stamp: GGUFSourceIdentity | None = None,
                  expected_sha256: str | None = None,
                  cancelled: Callable[[], bool]) -> FileIdentity

# Extend ModelArtifactService in Model_Artifacts/service.py
import_local_projector(source_file: Path, *,
                       cancelled: Callable[[], bool] = ...)
    -> LocalGGUFImportResult
acquire_llamacpp_artifacts(model_ref: ArtifactRef | None,
                           projector_ref: ArtifactRef | None, *,
                           cancelled: Callable[[], bool])
    -> LeasedLlamaCppArtifacts
pin_local_server_artifacts(leased: LeasedArtifactHandle | LeasedLlamaCppArtifacts,
                           marker: ProcessPin) -> LocalServerArtifactPin
```

`LeasedLlamaCppArtifacts` owns the sorted shared lease set, exact closure
and contained ordered model paths, and optional projector path and manifest
digest. These paths are private. It exposes an idempotent `close()`. It
requires at least one managed ref. Reuse the existing staging/copy/verification
flow for explicit companion import. Use an immutable dependency descriptor
with `consumer=llamacpp-projector` and a distinct digest-derived ref, then
expose that descriptor through the existing managed artifact inventory.
Use a reviewed manifest dependency as bundle evidence. Reuse canonical
Hugging Face pinned repository and commit validation for same-revision
evidence when both roles are already explicitly admitted. Generic downloaded
GGUFs keep their current role. No downloader or second manifest format is
needed.

Extend `prepare_launch_options(..., projector: ProjectorSelection | None = None)`
in `tldw_chatbook/LLM_Management/llamacpp_launch_preview.py` and carry the
validated projector selection/flag in `LlamaCppLaunchOptions`. Resolve the
typed selection in `run_llamacpp_server_worker` in
`tldw_chatbook/Event_Handlers/LLM_Management_Events/llm_management_events.py`.
Place the picker in the mounted llama.cpp source area in
`tldw_chatbook/UI/LLM_Management_Window.py`. Use the existing
`selected_gguf_identity` probe from `gguf_source_modes.py` to invalidate
an external model’s companion on replacement, independently of the
model-details disclosure.
When present, inject the one resolved projector argv value before preparing
snapshots. Start and Preview use the same conflict parser and child
environment. Extend the existing claim resource owner so
`tldw_chatbook/Event_Handlers/LLM_Management_Events/server_lifecycle.py` calls
the same prepare/record/group-gone/close hooks for the manual-managed
projector case. Keep `RuntimeUse` optional in that owner. Use the same
`LocalServerArtifactPin` record and process nonce for the complete closure.
Reuse `ArtifactOperationLeaseSet` in
`tldw_chatbook/Model_Artifacts/leases.py`. Keep raw mode on the existing
ordinary launch path.

Thread the verified `FileIdentity` for a typed projector into
`snapshot_admission.prepare_launch(..., *, projector_identity: FileIdentity | None = None)`.
Require its path to match final argv and keep the exact projector authority on
the claim. Revalidate through existing `revalidate_files` and
`finalize_launch` before Save publication and Restore submission. Preserve
`CompatibilityEvidence` v1 and `RegisteredCompatibilityEvidence` v2. Use
the existing digest field. Keep CPU runtime qualification receipts scoped
to their current text-only contract.

### Work and verification

- [x] In `Tests/LLM_Management/test_llamacpp_projector_sources.py`, exercise
  typed roles and real isolated managed import, exact digest checking,
  replaced/symlinked external files, and read-only selection. Test same
  immutable revision, exact reviewed bundle evidence, mismatched revisions
  and filename-only or hint-only candidates. A pure inventory refresh must
  select nothing.
- [x] Use `Tests/LLM_Management/test_gguf_server_sources.py` and
  `Tests/LLM_Management/test_server_lifecycle_resources.py` for all managed
  and external mixtures and complete shard groups. Inject failure on a
  later key, corrupt projector bytes, stale or cancelled handoff, Popen
  failure, oversized claim closure, and marker-update failure after spawn.
  Cover a typed external path into the managed store. Use a real helper child
  to prove both managed artifacts resist deletion while in use and that
  process-group death releases both. Cover a manual executable and a
  registered generation, failed Stop, monitor loss, stale cleanup, and
  owner exit with markers still holding exact refs. Assert the published
  marker has no external paths.
- [x] Extend `Tests/LLM_Management/test_llamacpp_launch_preview.py` for
  aliases, token and inline forms, frozen environment precedence, known
  unsupported runtime help, and the same Start refusal before spawn.
  A raw local projector with Unset still uses the current expert route.
  Confirm the preview contains authority and a placeholder only.
- [x] Extend `Tests/LLM_Management/test_snapshot_admission.py`,
  `test_snapshot_store.py` and `test_snapshot_service.py` under that same
  test directory. Test same verified bytes across source modes, exact
  digest mismatch, explicit no-projector versus unknown identity,
  changed file after launch, and owner loss before Save/Restore. Assert a
  mismatch submits no Restore POST, stale Save commits no sidecar and
  prune does not run, and v1/v2 records stay available in the catalog.
  Mount the snapshot manager with a different verified projector digest and
  check that it keeps the saved record visible and disables Restore.
- [x] Add `Tests/UI/test_llamacpp_projector_setup.py` to mount the real Lab.
  Exercise keyboard selection, import, remove-from-draft, source changes,
  stale inspection, missing companion, safe statuses, and conflicting raw flags.
  Replace the external projector after selection and verify Start requires
  a new choice. Use a session-local external projector in one run and reopen
  an isolated app to prove the path is gone. Update the Lab guide and
  provider architecture.

```sh
.venv/bin/python -m pytest -q \
  Tests/LLM_Management/test_llamacpp_projector_sources.py \
  Tests/LLM_Management/test_gguf_server_sources.py \
  Tests/LLM_Management/test_server_lifecycle_resources.py \
  Tests/LLM_Management/test_llamacpp_launch_preview.py \
  Tests/LLM_Management/test_snapshot_admission.py \
  Tests/LLM_Management/test_snapshot_store.py \
  Tests/LLM_Management/test_snapshot_service.py \
  Tests/UI/test_llamacpp_projector_setup.py \
  Tests/LLM_Management/test_snapshot_live.py
.venv/bin/python -m pytest -q \
  Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py
```

### Required native image gate

Add `test_lab_typed_projector_image_snapshot_roundtrip` to
`Tests/LLM_Management/test_snapshot_live.py`, reusing the existing isolated
profile/loopback and `assert_media_reuse` helpers. Drive projectors through
the production picker. Use the reviewed macOS arm64 b13144 bundle and
the pinned SmolVLM-500M Instruct Q8 model and companion projector. Generate two checkerboard PNGs
with distinct bytes. Read the archive and executable digests from the
existing release catalog and pin the model and projector to one immutable
upstream revision. The original raw-argument gate stays available with the
previous b10816/Gemma 4/BF16 fixture.
[Prior native UAT](../reviews/2026-09-05-llamacpp-slot-snapshots-uat.md#runtime-identity-and-scope)

1. Before launch verify the binary/bundle identity, model and projector
   digests. Start through the Lab and require verified owned listener
   readiness and `chatbook-llamacpp` from `/v1/models`. Use a local
   image data URL and require a real nonempty completion plus prompt/cache
   counters. Import the projector into the isolated managed store and
   select its exact ref in the picker. Use one slot and fixed prompt and
   sampling. Use explicit model and projector CPU settings (`--device none`,
   `--n-gpu-layers 0`, `--mmproj-device none`, `--no-mmproj-offload`)
   supported by the pinned binary. Keep the run local.
2. Record cold image A and the native A→B text-prefix baseline. Save A
   through the Lab, observe the sidecar’s exact projector digest, stop and
   reap. Restart the same bytes and settings, then restore before sending A.
   Compare actual `timings.cache_n` and `prompt_n`. Start a separate clean
   child for restored A→B. Match totals across paired requests and require
   same-image reuse above both the cold and different-image prefix controls.
   Show that a different projector identity disables Restore before slot
   submission in the companion mounted regression case.
3. Record OS, architecture, build and asset digests, exact model and projector
   SHA-256, effective settings, readiness/lease and stop boundaries, and the
   four counters. Keep private locators and payload bytes out of the report.
   The protected pair is one image configuration. The opted-in test must
   pass with zero skips to close the projector ticket.

```sh
TLDW_LLAMA_PROJECTOR_LIVE=1 \
  TLDW_LLAMA_SNAPSHOT_ARCHIVES=/path/to/reviewed-release-archives \
  TLDW_LLAMA_SNAPSHOT_SERVER=/path/to/reviewed/llama-server \
  TLDW_LLAMA_SNAPSHOT_MODEL=/path/to/pinned-model.gguf \
  TLDW_LLAMA_SNAPSHOT_MMPROJ=/path/to/pinned-projector.gguf \
  TLDW_LLAMA_SNAPSHOT_IMAGE_A=/path/to/fixture-a.png \
  TLDW_LLAMA_SNAPSHOT_IMAGE_B=/path/to/fixture-b.png \
  TLDW_LLAMA_SNAPSHOT_SERVER_SHA256="$SERVER_SHA256" \
  TLDW_LLAMA_SNAPSHOT_MODEL_SHA256="$MODEL_SHA256" \
  TLDW_LLAMA_SNAPSHOT_MMPROJ_SHA256="$PROJECTOR_SHA256" \
  .venv/bin/python -m pytest -q -rs \
  Tests/LLM_Management/test_snapshot_live.py::test_lab_typed_projector_image_snapshot_roundtrip
```

The three SHA-256 variables refer to reviewed fixture pins checked before
execution. Keep the original raw-launch smoke as an independent regression.
Run scoped Ruff and `git diff --check` for each implementation and record the
actual evidence under its own Backlog ticket.

[Native gate results](../reviews/2026-12-11-llamacpp-typed-projector-native-gate.md)
