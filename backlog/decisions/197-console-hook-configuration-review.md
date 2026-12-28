# ADR-197: Console hook configuration review and local consent

Date: 2026-09-27
Status: Accepted following written-spec review and requested audit (2026-09-27)
Amended by: [ADR-210](210-console-region-ownership.md) (accepted 2026-10-01)
Task: [TASK-33151](../tasks/task-33151%20-%20Design-Console-hook-settings-and-persistent-review.md)
Spec: [Console hook settings and review](../../Docs/superpowers/specs/2026-09-27-console-hook-settings-and-review-design.md)
Implementation: [TASK-33163](../tasks/task-33163%20-%20Add-Console-hook-settings-and-consent-review.md), [plan](../../Docs/superpowers/plans/2026-09-27-console-hook-settings-and-review.md)
Extends: [ADR-345](345-console-run-hooks.md)
Follows: [ADR-303](303-settings-commit-models-three-honestly-labeled.md),
[ADR-029](029-local-private-data-boundary.md),
[ADR-317](317-console-project-instruction-local-state-and-preflight.md), and
[ADR-150](150-design-token-system-and-design-language.md)

## Context

The existing user-scope hooks execute validated external argv commands through one
ConsoleRuntime engine, but have no consent store, guided Settings editor, or visible
permissions control. The user approved a native Console toolbar icon, a review
modal, canonical Settings editing, one-time review of existing hooks, and review of
new/changed hooks on the next Send. Approvals must survive restarts.

The existing Approvals chip belongs to tool requests, the composer has bounded
width, and Settings already owns category/detail/impact panes and config writes.
An editor-only or screen-only gate would leave shared/background execution open.

## Decision

1. Add Hooks beside Settings in the visible ConsoleControlBar, with an enabled
   pending count and access to current permissions. Use one native review modal
   with expandable exact definitions and a canonical Settings Hooks deep-link.
   Hook configuration uses Settings' staged Save/Revert contract.
2. Require explicit consent for every enabled user hook, including existing
   definitions. Automatic review happens before next manual Send/queue acceptance,
   preserving drafts on cancellation. No immediate discovery popup or grandfathered
   execution. Background submissions require the same consent without opening UI.
3. Scope each grant to the effective user config file, hook identity, and a
   versioned fingerprint of event, ordered argv, matcher, and timeout. Add optional
   stable IDs and per-hook enable flags while preserving legacy config parsing.
   IDs and enable switches never confer authority. Legacy identity is definition
   plus duplicate occurrence, never raw array position. Changes to a legacy
   duplicate group's size invalidate that group's grants rather than guessing
   which occurrence survived. Guided stable IDs remove this ambiguity.
4. Store observed metadata and current grants in a small private, atomic local
   JSON file owned by the shared runtime, separate from user TOML and MCP tool
   profiles. Protect its canonical live path with the existing sensitive-path
   exclusions. Missing/corrupt/unsupported state or persistence failure cannot
   permit hook execution. Settings retains the existing config writer, stale
   snapshot checks, and truthful post-replacement outcomes. Cross-process decisions
   re-read state under its lock; stale caches cannot restore revoked grants.
5. Enforce consent at shared admission and serialize the final definition/consent
   check with actual process creation against consent changes. Read an authoritative
   lossless config inventory; neither a stale app dictionary nor a parser's omitted
   invalid entries establishes clearance. Pending/invalid guards remain restrictive,
   and consent failure cannot inherit UserPromptSubmit's execution-error fail-open.
   Revocation/disable seal current-runtime admission before persistence; a write
   failure cannot reopen that seal or claim durable cross-process success. Pin
   notification targets at event admission, recheck them at launch, and preserve
   existing bounded queues. Already launched processes retain timeout/shutdown
   ownership. Cancelled modal generations cannot resume a Send or overwrite a
   newer revocation.
6. Preserve ADR-345's six-event, argv-only, user-scope, deny-only protocol and its
   execution-error semantics. Consent is an earlier admission requirement, not a
   tool permission grant or executable-content signature. Project instructions
   cannot approve hooks. Managed plugins and v2 effects remain governed by
   [ADR-162](162-managed-agent-plugins.md) and
   [ADR-163](163-expanded-console-hook-runtime.md), outside this implementation.

The exact local JSON/lock owner participates in ADR-126 admission and drain.
Nested consent work retains the outer config lease without widening its paths.
Backup discovery recognizes the permission file and lock as intentionally excluded;
this installed owner rejects restored payloads. Portable configuration therefore
requires fresh hook review and cannot import grant authority.

## Alternatives

| Alternative | Reason not chosen |
| --- | --- |
| Settings editor alone | Leaves configured commands running without the requested review. |
| Approval in the screen only | Direct, queued, recovered, and background execution could bypass it. |
| Popup immediately when definitions change | Interrupts work; the user explicitly chose next Send. |
| Approval flags in TOML or array-index grants | Configuration edits/reordering could manufacture or misapply authority. |
| Store hooks as synthetic MCP tools | Hooks execute at lifecycle events and have distinct scope and protocol. |
| Reuse the full managed-plugin trust system | Adds package authentication/lifecycle machinery to standalone user commands. |
| Sign script contents or kill active hooks on revoke | Expands this configuration-consent feature into executable integrity and process cancellation. |

## Consequences

Existing enabled hooks pause until their one-time review; reviewed unchanged
definitions remain approved across restarts. Invalid rows stay visible for repair.
Changes discovered during a run are checked again before launch, with guards
remaining restrictive and observers reporting skipped execution.

The grant store and config writer have separate atomic commits. Interruption can
require review again but cannot broaden permission. No database migration or new
dependency is required. This feature consents to exact command definitions;
same-path script/environment changes remain outside its detection boundary. Older
Chatbook versions and arbitrary same-user processes are outside this runtime's
enforcement boundary; this store follows the existing local permission-store model.

The linked spec defines modal actions, legacy identity migration, draft custody,
revocation limits, concurrency, and verification. The user reviewed the written spec
positively on 2026-09-27 and requested an audit before continuing; the resulting
clarifications preserve the approved layout and feature scope. ADR-345 remains
authoritative
for hook execution after consent; its accepted text is not rewritten.


## Current-dev integration: standalone v2 consent (TASK-32679)

The Console next-Send review and canonical F9 Hooks settings include standalone
`hooks.handler` v2 definitions as well as legacy `hooks.hook` entries. V2 consent
uses the existing app-owned HookPermissions store and grant epochs; its fingerprint
covers the complete normalized closed-schema definition, including event, effects,
arguments, environment, matcher, required policy and timeout. Legacy fingerprints
and grants remain unchanged. A rejected v2 batch stays visible and cannot be
approved or partially activated. V2 definitions have the schema's master switch,
without inventing a per-handler enable field.

Runtime admission reads the canonical saved configuration, rather than an app's
possibly stale dictionary. Configured v2 engines capture exact grants. The existing
permission owner serializes actual subprocess creation against config/consent
changes; revocation and changed definitions fence staged effects and queued work.
Host-injected engines retain their explicit authority resolver and never become
standalone config grants. Lifecycle session replacement remains idle-only.

The [TASK-33648 bounded disposal policy](163-expanded-console-hook-runtime.md#task-33648-saved-standalone-sessionend-during-host-disposal)
retains only an authentic host-issued, effect-free SessionEnd command notification
after ordinary admission closes. Its original grant is re-read and serialized
with actual process creation by this same permission owner; changed or revoked
authority still refuses, and no ordinary target or model authority reopens.


### Current PR3023 integration: initial-review runtime lifetime

Under accepted ADR230, the initial waiting-for-Send review uses the existing runtime InterruptRoundHost decision registry and FIFO. Disposable views hold only exact presentation tokens; detaching or cancelling the waiter grants no dispatch and does not discard a physically issued consent operation. Ready requires the original fresh HookPermissions verification, and launch still performs its existing live configuration/consent checks. Explicit Settings/manual review and custom three-argument callbacks retain their prior contracts. No worker waits for human input; exact native operation outcomes retire before creator Close/dispose. This changes coordination only, not consent authority or event error policy.

### 2026-11-21 note (TASK-40608, owner-approved): on Windows a tool call may reuse the last full read

Status: **approved by the owner on 2026-11-21** ("Reuse while unchanged").

Every tool call ran the full authority read (`HookPermissions.targets`): the config lock, the store lock and both file reads, even with no hook configured. Inside a Console turn that was about 0.2 s per tool call and half of the agent thread's work between "tool started" and the worker launch.

On Windows (`hook_permissions._TOOL_CALL_REUSE`; every other platform runs the full read for every event and keeps nothing from it) `targets()` now reuses the last full read for the two tool-call events only (`PreToolUse`, `PostToolUse`), under the rule the Console visit snapshot already uses (TASK-33642): the stamp taken before that read equals the one taken after it, both files' last change has settled, the read reported no recovery row, and a stamp taken now is still equal. The stamp covers both files' type, permissions, owner, identity, size and change times, taken with the checked stat (until 2026-11-28 it came from the standard `os.lstat`, which on Windows has no owner or permissions and reports the creation time as the change time, so a same-size rewrite that put the modified time back went unseen), both lock files and every parent component, the config selection and generation, the environment, the storage admission epoch and holds, and the in-memory sealing, refresh and closed state, which is read again under its lock before a kept read is used. Any difference, a maintenance pause, or a stamp that cannot be taken for any reason runs the full read as before. A kept read refuses a tool call exactly as the full read would (a pending hook the call applies to still refuses it).

Unchanged: Send (`authority_read`, and `targets("UserPromptSubmit", ...)`), review (`snapshot`), launch guards, and every other event always run the full read.

### 2026-12-27 note (TASK-52013): a config file without settings is not "no hooks"

An empty, comment-only or missing `config.toml` used to read as "no hooks configured": a Send went out without the approved hooks, and the next reconcile deleted their approvals. An editor that empties the file while it saves, or a full disk, was enough.

Such a file now counts as unavailable (point 5) while the running profile's permission store holds an approval for that config path, or while that store cannot be read. The approvals stay. The file cannot name its profile, so the running profile's store is the one that is read. "Retry refresh" does not publish such a file, because the defaults would replace the running settings and with them the profile.

With no stored approval nothing changes: a config kept empty on purpose still sends. A file that holds settings but no `[hooks]` section still counts as a removal, because it cannot be told from a deliberate one.

Known limit: any setting the app saves while the file is empty, even a collapsed rail, writes a file that holds only that setting, and quitting writes a missing file anew from the template. The hooks then count as removed. The settings file's writers cause this, not the hook check. An approval of a hook that was later switched off counts as an approval here, which is the strict side.
