# ADR-159: Native reasoning prefill has explicit provider and turn ownership

Status: Accepted — written spec approved by the user
Date: 2026-09-12
Task: [TASK-32521](../tasks/task-32521%20-%20Design-native-reasoning-prefill-for-Console.md)
Spec: [Console native reasoning prefill](../../Docs/superpowers/specs/2026-09-12-console-native-reasoning-prefill-design.md)
Plan: [Implementation tasks and verification](../../Docs/superpowers/plans/2026-09-12-console-native-reasoning-prefill.md)
Extends: ADR-063, ADR-064, ADR-090, ADR-334, ADR-095

## Context

Console already supports answer prefill, displayable thinking, and protected
provider reasoning continuation. A user-authored reasoning prefix is a distinct
input: a capable backend must continue at an unfinished reasoning boundary.
Merely accepting `reasoning_content` or replaying a prior thinking block does not
prove this capability. Existing answer-prefill code can disable thinking and
bypass tools, so adding another text field to that path would violate the feature.

The approved scope is native-only support across qualified targets, both
next-send and pinned lifetimes, and tool-enabled runs when that combination is
supported. Review identified ambiguous consumption timing, stale retries, queued
ownership, seed duplication during tool replay, destructive recovery, and unclear
portability. These require explicit shared contracts.

## Decision

1. Adapters own native-prefill capability and serialization for the exact target
   and execution combination. Results distinguish Supported, Unsupported, and
   Unverified. An enabled seed blocks when native support is unavailable; no
   ordinary-prompt fallback, silent omission, automatic endpoint/mode change, or
   implicit disabling of tools/thinking is allowed. Target identity binds the
   actual destination/API route and current server/template evidence, not a
   saved endpoint label; changed destinations invalidate qualification.
2. Conversation configuration, accepted submission, and provider continuation
   are separate owners. The conversation pin is durable. The next-send slot is
   live-session state with an opaque revision. An accepted manual/queued turn
   reserves a next-send revision exclusively and captures its seed and target.
3. Completion or a stop after dispatch consumes only the owned revision. Failure
   retains it for retry/release; undispatched cancellation releases it. Unknown
   delivery keeps recovery ownership. A newer armed value survives an older
   run's terminal callbacks. Retries use the failed turn's captured seed, while
   regeneration uses the current pin. Continue injects no fresh seed. Each retry
   has a distinct attempt identity under the same reservation; stale/duplicate
   attempt callbacks are no-ops and cannot settle the active retry.
4. The first model call receives the seed once. Tool rounds replay completed
   reasoning under the existing exact assistant/tool owner as required by the
   adapter; they never inject the configured seed again. Parent configuration
   is not inherited by child agents, automatic follow-ups, forks, or new chats.
5. Displayable thinking contains generated continuation only. Exact adapter echo
   semantics separate any echoed input; generic string deduplication is forbidden.
   Required continuation may retain the seed inside its existing protected
   record. Optional replay cannot substitute a suffix-only display record for
   the full reasoning when the target requires the seed.
6. Count the native seed once in the actual input projection. Never report it as
   generated output or truncate it silently. Preserve accepted whitespace;
   reject blank-only, invalid-control, and over-4,000-code-point seeds. Translate
   validation errors at the boundary without exposing seed bodies in exception
   strings, structured errors, chained exceptions, notices, or logs.
7. Store the pin as a versioned `reasoning_prefill` object in conversation
   metadata containing version, exact text, and enabled state. Merge this object
   and its content-free `reasoning_prefill_configured_version: 1` sibling under
   existing optimistic ownership. The marker survives explicit clear/reset so
   Sync can distinguish a clear intent from never-configured absence without
   retaining seed history. First incoming clear also persists the marker even
   when the pin is already absent; subsequent replay remains idempotent. Preserve
   disabled text. The pin
   round-trips through lossless conversation export/import and Sync v2 under
   content protection, and is excluded from model/global defaults and fork
   inheritance. Temporary chats remain non-durable until promotion.
   Sync publishes the latest committed whole-pin source intent. Superseded edits
   that never reached the durable outbox may coalesce; the CAS base comes from
   the scoped last projected envelope or accepted remote head, never today's
   edited pin. Already-enqueued envelopes retain their exact ordered chain.
   A missing baseline permits only create-if-absent behavior. Source-version
   ordering prevents an older reconciliation from following a newer projection.
8. Unknown pin versions are preserved but not executed; malformed/unknown stored
   pins require explicit recovery. Persistent backends must support lossless
   round-trip before accepting the setting. Human-readable answer exports,
   search, summaries, speech, notices, and routine diagnostics exclude seed text.
9. Next-send configuration and accepted seed snapshots are memory-only, including
   exclusion from disk screen snapshots. If process loss prevents exact retry,
   recovery offers an explicit new generation or discard rather than rebuilding
   from today's pin. A failed seeded assistant stores only the flag
   `reasoning_prefill_retry_required` in its existing message metadata. Retry
   and Resend require the matching live input before changing that failed turn.
   A pin edit after the first save takes its snapshot must remain a draft
   until the conversation identity is available for a versioned write.
   Existing opt-in request capture and mandatory continuation
   retain their established input-storage rules; this is not a no-retention
   promise for data actually sent to a model.
10. Context and `/reasoning-prefill` open one editor with independent Next send
    and Pinned values, enable controls, Save/Clear, origin guards, and dirty-draft
    recovery. The explicit Next Send preview identifies user-authored seed text.
    Section saves keep the editor open, refresh its revision, and preserve the
    other draft; dismissal guards both drafts. Existing response-prefill commands
    keep their meanings.

The spec defines queue reservation, terminal outcomes, exact recovery, and the
verification matrix. Runtime state transitions belong in focused shared code,
not duplicated between the editor, screen, direct gateway, and agent bridge.

## Protected local continuation compatibility

Local native tool continuation extends the existing protected checkpoint with
schema version 4, retaining its owner fields and ordered rounds. The additional
`native_target` contains only `endpoint_key`, `server_version`,
`template_sha256`, and `served_model_sha256`; provider, model, and protocol
remain in their existing fields. Restore requires current fresh matching
identity. Accepted snapshots, submission identities, slot revisions, and editor
configuration are not persisted in this checkpoint. As with native admission,
the observed served-model identity is a hash of the server-reported model path,
not a digest of model-file bytes.

Hosted checkpoints retain the existing managed versions. Local version 4
requires `chat.provider_continuation.v4`. Its wire format preserves the version
2 and 3 contracts already used by managed continuation. Replay-ineligible display thinking
requires `chat.thinking.v2`. Actual device registration and committed source-intent
projection must enforce these capabilities before enqueue or partial mutation.
An older peer leaves incompatible intent pending; it never receives a lossy
downgrade. Ordinary thinking without the new semantics remains canonical v1.

## Required replay projection and provenance

The existing prepared-request serializer owns native required replay on the wire.
A pure projection within each existing semantic unit returns rows and their exact
original source-index groups, together with IDs of the owners actually projected.
It validates the canonical owner and ordered tool contents, then composes the
same mapping with existing runtime-guidance transformations for capture. Each
rewritten row retains the causal source and protected continuation attachment;
no separate payload owner or synthetic provenance is introduced. Required bytes
are counted on that final wire once, and trimming removes their whole existing
conversation unit. A repeated tool ID in another owner is not authority to match
or overwrite its reasoning.
The typed `CONTINUATION_REPLAY` provenance transform has one or two exact
source-row descriptors followed by exactly one `CONTINUATION_ATTACHMENT`, whose
sole owner matches a source. Its artifact is `CONTINUATION`. The last source
supplies the rewritten row's category; admission still traverses every source
and attachment. Existing `MESSAGE_REWRITE` restrictions remain unchanged.
The replayed row uses the existing persisted `message` component so native
readers reconstruct it as a wire message, while its in-memory artifact policy
and admission source remain `CONTINUATION`. The actual checkpoint attachment
keeps its separate continuation component. All reference creation and matching
use the same component classification. Generic artifact reconstruction and
reuse must prove compatibility; excluded causal input cannot be promoted into
the new message artifact.

The existing runtime role boundary establishes an explicit primary-call scope;
child scopes suspend and restore its native state. Prompt text and shared call
counts cannot confer primary ownership. Runtime continuation events tag the
first assistant row of the validated owner, including recovered history, and
service preparation preserves that exact marker. Matching later tool IDs is
insufficient to create or move native continuation ownership. These are ephemeral
routing markers for the existing owner, not additional persisted seed state.

Native agent preview uses the existing full first-request assembly before the
common serializer. A catalog-only message/tool projection cannot claim the full
request's estimate. Runtime-only inputs that cannot be resolved without a real
run retain explicit preview-unavailable behavior. Detached Context transcript
snapshots omit protected continuation bodies; the actual stored owner and its
input-retention policy are unchanged. Native preview preparation stays disposable,
with only content-free summaries crossing ordinary snapshot boundaries.

## Alternatives considered

| Alternative | Reason rejected |
| --- | --- |
| Fall back to ordinary guidance | The user explicitly requested native prefill only. |
| Send `reasoning_content` to every compatible-looking endpoint | Acceptance does not prove continuation, and unsupported fields can be ignored or rejected. |
| Reuse answer-prefill behavior unchanged | It can disable thinking, bypass tools, and consume staged input before the agreed terminal boundary. |
| Read the current pin on retry or every tool round | Changes accepted intent and can duplicate or corrupt reasoning history. |
| Persist every next-send draft for transparent recovery | Expands an explicitly ephemeral configuration lifetime; honest recovery is preferred. |
| Put seed text into ordinary answer content or generated-thinking display | Misattributes user input and contaminates speech/export/history semantics. |
| Add a standalone historical seed column | Existing protected continuation owns the seed when replay requires it; editor configuration does not justify another historical body store. |
| Require clearing unsupported text | Disable preserves reusable work while making execution intent explicit. |

## Consequences and evidence

The UI can serve all providers without claiming all providers support the native
operation. Qualification remains bounded to tested and documented combinations,
including local template/server constraints, API mode, tools, and answer prefill.
No live qualification has been performed as part of this ADR. At least one native
target must be qualified before shipping enabled execution; tools need their own
multi-round proof. Establish a native candidate with a bounded feasibility gate
before the main implementation; final qualification still requires the complete
Console path. Thinking-envelope v2 retains v1 compatibility for ordinary history
and must never downgrade away the new replay-ineligibility semantics.

No SQL migration is specified for configuration: the pin uses existing metadata.
The existing conversation Sync log retains only its current version. Preserve
that retention policy: this feature synchronizes current configuration, not an
additional history of authored seeds. Existing content-free remote heads and
projection receipts provide the delivery baseline for coalesced unprojected edits.
Any serialized envelope extension must increment its version and update validators,
capability advertisements, and round-trip tests. Actual schema changes, if needed
by implementation, follow the repository migration rules before landing.

Related evidence:

- [SillyTavern PR 6001](https://github.com/SillyTavern/SillyTavern/pull/6001)
- [DeepSeek native prefix contract](https://api-docs.deepseek.com/api/create-chat-completion/)
- [vLLM continuation controls](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/chat_completion/protocol/)
- [Provider continuation ownership](063-hosted-provider-wire-and-durable-tool-continuation.md)
- [Thinking display and replay ownership](090-console-thinking-block-ownership-and-replay.md)
- [Fork exclusions](334-console-chat-fork-copy-and-authority-boundary.md)
- [Conversation settings ownership](095-conversation-owned-console-generation-settings.md)

When runtime-only inputs prevent exact native agent memory preflight, automatic compaction is skipped while selected effective memory is preserved; accounting is explicitly unavailable and manual compaction refuses. Sending still uses the actual prepared request and its existing capacity check before provider dispatch. Preview availability does not itself grant or deny native support.
