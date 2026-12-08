# Console file authority and project instructions

This document describes what files a Console agent run may touch: the private per-chat scratch space, Named Workspaces with explicit folder bindings, the admitted-roots contract, the AGENTS.md / AGENTS.override.md project-instruction system with its activation ledger, and workspace assistant defaults (personas + permission profiles). Governed by ADR-317, ADR-325, and ADR-382.

## Authoritative files

| File | Role |
| --- | --- |
| `Chat/console_scratch_space.py` | `ConsoleScratchSpaceManager`, immutable `ConsoleScratchSnapshot` (root + token + `(dev, inode)` identity), `lease()`, tombstone/dispose |
| `Agents/scratch_admission.py` | Native scratch/writer association, selected-profile admission, independent worker handoff and fixed run-log storage composition |
| `Chat/console_chat_controller.py` | `capture_run_admitted_workspace_roots()` — builds the immutable `RunAdmittedWorkspaceRoot` tuple for a run |
| `Workspaces/registry_service.py` | `LocalWorkspaceRegistryService` — workspace CRUD, folder bindings, assistant defaults provisioning |
| `Workspaces/models.py` | `WorkspaceRecord`, `WorkspaceRuntimeBinding`, `WorkspaceAssistantDefaults` |
| `Workspaces/assistant_defaults.py` | `resolve_effective_assistant_default()`, posture preview |
| `Tools/workspace_file_roots.py` | ContextVars for run bindings; `run_workspace()`, `allowed_file_roots()`, `frozen_workspace_roots()`, `workspace_context_note()` |
| `Chat/console_project_instructions.py` | `ProjectInstructionControlState`, domain-separated fingerprints, strict JSON, persistence column |
| `Agents/project_instruction_resolver.py` | `ProjectInstructionResolver.resolve_startup()` / `resolve_targets()` — pinned discovery + lazy nested activation |
| `Agents/project_instruction_runtime.py` | `InstructionActivationLedger` — shared budget, per-chain delivery, `prepare()` |
| `Agents/persona_policy.py` | Persona policy parsing, `evaluate_tool_policy()`, `persona_floor_state()` |
| `Agents/run_tool_policy.py` | `RunToolPolicy.check()` — run-id-keyed call caps |

Governance: `backlog/decisions/317-console-project-instruction-local-state-and-preflight.md`, `325-workspace-assistant-defaults.md`; spec `Docs/superpowers/specs/2026-08-20-agents-md-support-design.md`.

## File authority model

Every live Console Chat gets **private temporary scratch** (ADR-082). Named Workspaces may add **explicit folder bindings**, addressed by their advertised `root_alias` in `fs_*`/git tools. Selecting a project-instruction folder narrows the run to that binding. Built-in relative file paths resolve in private scratch. `[console] workspace_root` is compatibility-only outside this Console path and **never grants a Console Chat access** (it still configures the standalone MCP server and legacy non-Console callers).

### Scratch space

Scratch is keyed by the live native Console `session_id`: the controller passes
`_scratch_spaces.snapshot(session_id)` into the run context
(`Chat/console_chat_controller.py:21311`). A phone/browser tab or saved-conversation
identity does not own this temporary root. The manager-issued snapshot binds its
token and `(dev, inode)` generation; actual `lease()` contexts keep it alive through
filesystem work. Closing a session tombstones its generation and schedules cleanup
after leases drain. Hard-crash residue is never attached by another process.
Scratch also hosts tool-result spill (see [tool-catalog.md](./tool-catalog.md)).

`Agents/scratch_admission.py` authenticates the stock writer's native manager/lease
association and composes it with current selected-config and history admission.
Core, Runs, Workspace and MCP sources still use ordinary admission; imported holds
and tool permissions remain enforced. `capture_worker()`/`worker_entry()` in the
actual `Agents/activation.py` decorators validate the handoff and acquire fresh
worker scratch and ordinary leases. Once entered, independent worker leases remain
live through waiter cancellation; copying a ContextVar alone grants no authority.
The three `RunLogWriter` storage sites—bind, `_write_bytes`, and append—use
`writer_storage()` for only the exact issued root/log directory/current segment or
manifest, with ordinary `acquire_storage` retained for other writers.

The manager checks its creation PID before taking its inherited condition lock at
public lifecycle entries (`Chat/console_scratch_space.py`). A foreign fork cannot
lease, close, tombstone or dispose the parent's scratch, deadlock on that lock, or
schedule its deletion. Temporary scratch is not enrolled as a persistent registry
root, so cleanup leaves no registry entry pointing at a deleted directory. These
boundaries follow [ADR-082](../../backlog/decisions/082-console-per-chat-private-scratch-space.md),
[ADR-126](../../backlog/decisions/126-complete-local-backup-and-recovery.md) and
[ADR-244](../../backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md).

### Admitted roots

At run start, `capture_run_admitted_workspace_roots` freezes the run's authority as an immutable tuple of `RunAdmittedWorkspaceRoot` records — workspace id, binding id/alias, root path, locator fingerprint, root identity (name/dev/ino/mode), `allow_write`, and a guard closure that re-checks registry membership, locator, identity, and access on use. The Default/global workspace admits `()` — path tools are simply not advertised. With a project-instruction binding selected, that binding is the run's **only** admitted root. Frozen roots are revalidated at use: existing, non-symlink, non-drifted, identity-matching.

### Raw shell deletion guard

The model's `shell_exec` safety floor protects all local folder bindings of the
owning chat's workspace, including read-only or currently missing bindings. It
uses the owning workspace ID, independent of the active tab, the initial shell
directory, and the narrower root selection for structured file tools. Binding
locators are read before approval and refreshed at dispatch. An unavailable
binding lookup refuses the model request without disclosing the paths.

`Tools/workspace_shell_guard.py` recognizes literal Bash/sh, PowerShell, and
cmd deletion targets, including a bound folder, a recursive ancestor, a
whole-folder selection, and an explicit set that removes every immediate
child. A refusal applies even with a session grant. The executor checks the
bindings from dispatch against the shell argv it passes to the worker.

This is a prelaunch check for recognizable commands under
[ADR-094](../../backlog/decisions/094-raw-and-virtual-cli-execution-boundaries.md).
The raw shell still has host authority. Arbitrary programs, dynamic shell
expressions, external tools, SSH bindings, and concurrent changes to the
filesystem or workspace registry can fall outside the check. User-authored
commands keep their existing authority.

### Native Windows root identity

The workspace helper retains a no-follow directory handle and verifies its
volume/file identity before and after selecting its current directory. On
Python 3.12+, `workspace_root_pin._windows_open_directory` reads
`GetFileInformationByHandleEx(FileIdInfo)` so its 64-bit volume serial and
128-bit file identifier match `os.stat`/`os.lstat`. The older handle-information
query remains for reparse attributes; its truncated volume/file fields are not
used for identity. Missing native metadata still refuses the operation and
closes the retained handle. See ADR-101 and TASK-37174.

### Read-only bindings

`allow_write=False` (or no writable root) filters every mutating spec — `fs_write`, `fs_edit`, `fs_mkdir`, `fs_patch`, todo tools are not advertised at all ("read-only binding omits patching entirely").

### Directory creation (TASK-35081)

`fs_mkdir` is the family's one directory creator (`mkdir -p` semantics; an existing directory is a success no-op, a non-directory at the target is refused). Every writer other than it still requires an existing parent — spec 2026-08-04 §2's typo-catching divergence. Its guards: the write-intent choke point (confinement, sensitive-path denylist, `.git` metadata refusal) plus `refuses_new_directory_chain` applied to the target itself — the TASK-849 shadow-directory guard the family's old "no mkdir" tripwire demanded be re-sited if a creator ever appeared. It rides the same pinned-worker wire (local and SSH roots) as the rest of the family.

### Model-facing workspace note

`workspace_context_note()` (TASK-33940.1, TASK-35080) tells the model how to address what it can reach: for a named workspace, each bound folder by the `root_alias` its fs_*/git_* tools accept; for the Default/global workspace — which admits no roots and therefore offers no path tools — an explicit no-project-folders note with the remediation (bind folders in a named workspace), so the model says it cannot access project files instead of confabulating.

ADR-241 adds exploration guidance only after the owning run's final tool filters.
When authorized workspace read tools remain, natural project questions should
inspect the relevant admitted folder, README/manifests and source as needed
before claiming project information is unavailable. Multiple folders retain
distinct aliases; built-in private-scratch paths use a separate coordinate
system. The note grants no authority, reads no folder contents on attachment,
and does not replace AGENTS.md trust, exclusions, approval or read-only gates.
Library evidence may accompany file results without becoming their exclusive
grounding source. Saved Library choices and source scopes stay independent.

Native Windows admission captures the full Python filesystem identity through
`os.lstat`. Root pinning now reads complete native handle metadata and matches
that captured identity at initial pin and again after chdir. The old handle
query truncated the volume serial; the Python capture was not truncated.
The root-pinning and actual worker tests qualify that narrow prerequisite.
Metadata availability and existing private-profile/platform admission limits
still apply.

## Project instructions (AGENTS.md / AGENTS.override.md)

Project instructions are **untrusted, ephemeral user context** bounded by one selected local-filesystem binding. They never grant tool permission; guidance delivery is separate from and runs before the unchanged security review.

### Control state and consent

`ProjectInstructionControlState` persists locally (the `conversations.console_project_context_json` column — local-only, absent from every sync trigger and payload). It stores the enabled flag, the selected binding id, a **locator fingerprint** (canonical path identity — the registry may retarget a locator under an existing id, so the id alone is insufficient), and a **notice key** = locator fingerprint × provider-destination fingerprint (credential-free endpoint identity). A provider/endpoint change therefore requires renewed consent; a model-only change does not. A retargeted/missing/unauthorized binding demands explicit re-selection.

### Discovery and lazy nested activation

`resolve_startup` pins the binding root canonically (no-follow ancestor identity capture) and reads `AGENTS.override.md` first, falling back to `AGENTS.md` only when the override is absent or oversized (an oversized override also suppresses the same-directory fallback). `resolve_targets` implements lazy nested activation: when a tool call targets a path inside the binding, the resolver walks root→target chains, `lstat`-ing every component (directories, non-symlink, non-reparse), resolving broad-to-specific scopes under a byte budget with a staleness cutoff, and snapshotting promotions with pre/post read plus ancestor re-verification.

### Activation ledger

`InstructionActivationLedger` is the single shared registry-ownership path feeding tool review:

- ONE lock-owned budget shared by **all** dispatch model chains (parent and sub-agents), with a monotonic `activation_revision`.
- Per-chain state tracks delivered sources and exact payload/token state; `initial_context_for_chain` stages everything active-but-unseen for a chain, so a spawned child gets its own delivery.
- `prepare(calls, chain_id, registry, payload_state)` maps each call through `ToolCatalogRegistry.resolve_owner_for_name` — the same first-registrant-wins owner mapping dispatch uses — then asks only `PathAwareToolProvider.path_targets(tool_id, args)` for validated scopes. Provider mapping exceptions mark the call `outside` with no content.
- When anything is newly required, the runtime appends protocol-safe deferral rows plus ephemeral rows and re-asks the model **without** reviewing or dispatching; the runtime (not the hook) synthesizes the deferral results, so call ids, ordering, and cardinality have one owner. `mark_payload_sent` advances a chain only for the exact issued receipt — forged or stale rows raise.
- Instruction bodies never enter tool results, steps, or logs; ephemeral rows carry an origin key and are stripped from final messages. Preparation failures emit a content-free UI warning and proceed to the unchanged security review.

Built-in `read_file`/`list_directory`/`write_file` participate via `BuiltinToolProvider.path_targets` (exact/directory kinds, `outside` when beyond the instruction root); `fs_glob`/`fs_grep` use only the binding root; opaque process/skill-script tools get startup guidance only.

### Lesson promotion

A managed-skill promotion path lets the agent propose an instruction/lesson edit through the local tools: foreground-primary-only, tool-call-id-keyed `approve_once` stamp consumed exactly once, snapshot revalidation (binding/activation/target/chain change → stale refusal), CAS write via `fs_write`'s `expected_sha256`/`expected_absent`, max 8 proposals per run. Lesson text remains untrusted evidence and grants no filesystem, Notes, or managed-skill authority by itself.

## Workspace assistant defaults (ADR-325)

Explicit workspaces carry reference-backed `assistant_defaults` (persona + permission profile); Default/global stays unset. Resolution mirrors the server (`resolve_effective_assistant_default`, with degraded reasons like `persona_deleted`, `persona_feature_disabled`). Persona policy rules **narrow only**:

- deny-by-default advertising activates only when the tool kind has at least one allow rule; bounded `prefix*` wildcards;
- `require_confirmation` floors allow→ask (origin `persona_policy`), never widens;
- `max_calls_per_turn` takes the minimum across matched rules, enforced per run id by `RunToolPolicy` so concurrent children keep independent budgets;
- profiles inherit unset keys from `default`; every existing gate/floor applies first.

The fixed narrowing order: config gates → ephemeral restrictions → ADR-317 binding access → kill switch → profile grant resolution → persona policy floor → call caps. Read-only bindings still strip mutating fs tools even when persona rules would allow them.

## Dataflow: discovery → ledger → review

1. The session enables project instructions and selects one workspace folder binding; control state persists with fingerprints.
2. `resolve_startup` pins the root instruction file into the ledger's startup source; the first-use notice shows before the first provider request.
3. Per model turn, `LoopDeps.prepare_tool_calls` fires with the complete tool batch; the ledger resolves owners, pulls `path_targets`, lazily activates nested chains under the shared budget, and returns retry-with-context plus ephemeral rows and a delivery receipt when anything new is needed.
4. The runtime re-asks the model with the delivered guidance; once nothing is new, the batch proceeds to the unchanged `review_tool_calls` permission gate and normal dispatch.

## Verified gotchas

1. A registry locator can be retargeted under an existing binding id — consent must fingerprint the locator, not trust the id.
2. An oversized `AGENTS.override.md` suppresses the same-directory `AGENTS.md` fallback too.
3. `workspace_context_note` renders each admitted folder's tool `root_alias` and JSON-escapes workspace names against prompt injection. It does not render paths relative to the launch directory or disclose absolute host paths.
4. The ledger's owner mapping must be the registry's cached mapping — a parallel lookup could disagree with dispatch about who owns a tool.
5. Persona `require_confirmation` floors can only narrow; a persona can never lift a permission-store ask or deny.

## Console-approved external folders

The foreground primary assistant in a named workspace can request one-turn
search and read authority through `search_external_files`. The ordinary
Console approval queue carries a typed scope review. Directory identities stay
with the review owner and a presentation token binds its exact selection and
revision. `read_external_match` takes an attempt-owned reference issued by a
search. The selected roots, verified file revisions, provider route, work
allowance, and exclusion floor stay in memory for the originating attempt.

Each physical worker call runs under `OrdinaryTurn.external_read_scope`. The
worktree arbiter treats the same turn's captured claim as compatible, fences
other writers, and retains unproven cleanup coverage. The local one-shot
worker pins the root, verifies regular-file opens, and truncates work at its
entry, byte, time, and result limits. The search path requires POSIX
descriptor-relative traversal and no-follow opens. Console checks the live
read policy and intersecting workspace exclusions at dispatch and release.
The originating turn retains the reviewed provider, model and base path after
its first file result. Adapter dispatch pins that base and rejects redirects
for calls carrying scoped evidence. Citation repair and semantic response
checks use the same reviewed destination or retain the original answer without
a helper call. Local rules still run. An automatic correction cannot carry
this evidence into another turn. Hooks and tool diagnostics receive status
metadata. Enabled conversation trace capture follows its normal policy.

`propose_workspace_folder` uses a separate typed **Pin folder** decision.
`LocalWorkspaceRegistryService` uses the same immediate write transaction for
Settings adds and reviewed Console pins. It checks workspace lifecycle, the
reviewed identity and Change Review revision, and overlapping binding paths
before storing a read-only pin. Registry, index and Change Review notifications
follow commit. The submitting turn retains its captured roots and later turns
can capture the saved binding normally. [ADR-382](../../backlog/decisions/382-console-approved-external-folder-access.md)

## Optional folder keyword indexes

Workspace folder indexing is a separate, explicit binding capability. Its derived cache does not extend Console filesystem authority: each `fs_search_index` call still obeys the requesting run's effective read permission, retained exclusions, exact binding/root identity and live registry state. Candidate locations are ranked only after the exclusion floor, and evidence is reread through the native Capture worker before disclosure. See [project-indexing.md](./project-indexing.md) for management, CAS, admission/retirement, storage bounds and the Console status handoff.

## Captured code-review authority (ADR-281)

The host-only `ReviewGitReader` and its entry records live in
`Agents/code_review_source.py`; they reuse `Tools/git_tool_impls.py`'s bounded
byte runner without joining the remote worker closure.

`Agents/code_review_source.py` captures PR/range exact commits, patch bytes with
matching preimage, or selected working-tree layers and explicit mutable context.
Children receive opaque refs into that frozen view. Bounded list/literal-search/
resolve/range reads retain exclusions and current source permission. Committed
unchanged context can load from the pinned commit; missing mutable context is an
explicit gap. Provider-validated original paths activate existing nested project
instructions before evidence delivery; a ref or instruction body grants no access.

`ReviewStore` owns source, originals, raw output, private verification maps and
checkpoints under the existing Console scratch generation and leases. Limits are
64 MiB source/check content, 16 MiB reports/metadata, 1 MiB participant output,
80 MiB total and 2,048 files per review; 160 MiB and four contexts per tab, including
reservations/staging/copies. Explicit release tombstones access before cleanup;
failed deletion and native leases retain their charge. Stop/close/source fences
prevent late publication or automatic replay. Saved conversation references cannot
restore an expired bundle; explicit Markdown export preserves the requested report.

The stock Raw CLI cannot enforce an aggregate disposable-output quota, so executable
review checks report unavailable before copying/launching. Source verification
remains available. A check is evidence only with an actual executed native receipt
fully delivered to the same live verifier; proposals and unavailable receipts prove
no execution. Deterministic executable-boundary controls and live limitations are
separated in the [QA record](../superpowers/qa/2026-10-18-multi-model-code-review/README.md).


### Native SSH request custody (Task8D2 prerequisite S)

An actual AgentService model fs_* call retains its original native tool operation
through the selected stock provider/RemoteRoot/adapter/executor, every ping/request,
original cache/result host return and operation.finish return. Exact original
request identity, validated remote terminal cleanup and local request/IO retirement
are separate required facts. The same original worker/storage stays retained on
unknown cleanup; timeout, local SSH death and result text are not proof.

Finite native ssh -G and ssh -O checks reuse ProcessTreeController on the original
worker, preserving argv/configuration/timeout semantics. The existing ControlMaster
manager and session registry own healthy shared infrastructure: a private acceptance
observation binds original invocation/source and actual launcher/IO return to real
publication or verified exact adoption. Registration, path existence or zero exit
alone does not establish acceptance. Unlearned/ambiguous setup and unpublished
session starts require real cleanup or retain native uncertainty. Healthy shared
connections need not exit for a request to finish. No new owner, protocol, poller,
permission, binary restriction or master-lifetime service is introduced.

This qualifies existing operation/source retirement, not early ordinary worktree
coverage. Ordinary covering claims, separately scheduled recovery probes, remote
guidance and complete child/late integration remain mandatory. Task7 currently
accepts local roots only and is not SSH positive evidence. Native platform limits
remain; uncertainty may retain worker/storage/capacity and disposal indefinitely.

## Imported bindings (ADR-244)

Workspace11 stores import holds against exact runtime binding IDs. Registry
reads project an unreviewed binding as `BLOCKED` with
`import_review_required=True`, retaining its locator, exclusions and historical
row. Disk readiness, display-state recomputation, ordinary save, and SSH status
caches cannot release this hold. Root advertisement, frozen-root revalidation
and project-instruction binding admission exclude the held projection. A fresh
manual turn retains its own scratch authority; it does not approve imported
folders. No reviewed-release flow is installed.
