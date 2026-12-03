# ADR-095: Own Console conversation settings and explicit defaults separately

Status: Accepted (amended 2026-09-26: pristine open chats converge; `max_tokens` joins the quick mask)
Amended by: [ADR-210](210-console-region-ownership.md) (accepted 2026-10-01)
Date: 2026-08-27
Related Task: TASK-22515
Extends: ADR-006, ADR-033, and ADR-052

## Decision

An explicit `Apply to this chat` from either the Console Provider/Model popover or
the full Console Settings modal updates the exact originating Console conversation's
generation settings immediately. Any consumer that resolves its execution settings
after that commit observes the new values. Work that already captured an immutable
execution context continues with that captured context.

The settings surfaces also expose two explicit default actions. `Save as model
default` first performs the same exact-origin live Apply, then field-masked-patches
`api_settings.<provider>.model_defaults[<exact model id>]`. `Make default for new
chats` performs that model-profile patch and atomically changes
`chat_defaults.provider` plus `chat_defaults.model`. Ordinary Apply never mutates
configuration, and compaction is excluded from both default actions.

Every blank new-chat creation path without an explicit source-settings intent uses
the saved global provider/model and its exact model profile. This includes Ctrl+T,
temporary chats, workspace-created blank chats, and the initial pristine Console
chat after startup. Existing/open conversations do not rebase. Duplicate, Branch,
Continue, and handoff operations carrying explicit settings remain source-owned and
are not eligible blank-chat creation.

Persisted conversations store a versioned `console_generation_settings` object in
`conversations.metadata`. The object is an allowlisted snapshot of safe,
user-editable generation fields:

- `provider`
- `model`
- `temperature`
- `top_p`
- `min_p`
- `top_k`
- `max_tokens`
- `seed`
- `presence_penalty`
- `frequency_penalty`
- `reasoning_effort`
- `reasoning_summary`
- `verbosity`
- `thinking_effort`
- `thinking_budget_tokens`
- `streaming`

The snapshot never contains `base_url`, credentials, credential references,
`source`, character identity, system prompt, or pinned prefill. Endpoint and
credential resolution remains provider-configuration-owned. System prompt and
pinned prefill keep their existing conversation-owned persistence paths.

Both Console settings surfaces call one conversation-settings Apply orchestration.
Each surface submits its validated target values, discriminated action, and field
mask;
neither surface rebases settings itself. The session controller is the sole
provider/model-rebase owner. It serializes the resulting complete safe allowlist so
a provider or model change cannot leave stale values in the durable overlay.

Whenever provider or model changes, the controller starts from the selected
provider/model's established default chain, resolves that provider's endpoint
afresh, overlays only deliberately edited fields supported by the target, and clears
unsupported reasoning/thinking fields. Untouched fields therefore load the target
model profile; deliberate edits remain visibly marked. An open settings transaction
keeps a process-local draft map keyed by canonical provider plus literal model ID so
A → B → A restores A's unfinished edits. `Full settings…` transfers that draft map,
field provenance, compaction draft, and exact origin into the full Model view without
applying or discarding it. Conversation resume performs the same provider-first
rebase before applying the saved safe snapshot.

The quick model-profile field mask is temperature, max_tokens, and streaming
(amended 2026-09-26, D3; originally temperature and streaming). The full Model
mask is every supported sampler, reasoning/thinking, token-limit, and streaming
field it exposes. Blank profile values delete the exact override so lower-precedence
defaults apply; the conversation still stores the effective value resolved at Apply
time as a complete snapshot. Full Settings therefore represents streaming as
Inherit, On, or Off.

Default mutation rereads config under the existing lock and patches only the exact
masked profile fields, global provider/model when applicable, and an eligible
endpoint. It preserves sibling profiles, unexposed fields, unrelated concurrent
edits, and literal model IDs containing punctuation. Only full Settings `Make
default for new chats` may include an endpoint, and only when it was explicitly
edited and the user left the scoped checkbox checked. Its UI and logs contain only
a sanitized host plus a syntactic Local/LAN/Remote-or-unknown classification; no DNS
lookup, credential, userinfo, path, query, or fragment is used.

Each live Apply increments a process-local settings revision on the exact session.
Metadata persistence carries that revision plus the captured conversation identity.
A retry proceeds only while both still match and the owned metadata value has not
been superseded; sibling-only version conflicts may reload, merge, and retry within
the existing bounded policy. Missing or malformed objects fail closed to current
defaults. A future unsupported version is preserved and is never overwritten by an
older client without an explicit user reset.

An unsaved ordinary session stages its live generation settings and writes the
safe snapshot when the conversation is first persisted. A temporary conversation
remains non-durable; promotion writes its current safe snapshot into the promoted
conversation.

Apply from the quick popover includes compaction mode (amended 2026-09-26, D3: the
quick surface no longer edits it, and Apply still commits the unchanged snapshot).
Compaction remains a sparse
`ConsoleContextPolicyOverrides` value in its existing
`console_conversation_context_policy` owner; it is never copied into
`console_generation_settings`. The Apply orchestration commits generation settings
and the complete context-policy snapshot live to the exact origin before yielding,
then persists generation metadata and that complete policy snapshot through their
respective existing owners. One durable failure cannot roll back or veto the other
live component or modal dismissal.

Each session retains a bounded process-local durability record whose component keys
are `generation_settings` and `context_policy`. The collapsed Model section shows a
warning badge; its expanded rail displays the failed components and a `Retry save`
action until the still-current component snapshots save successfully, a newer change
supersedes them, or the session closes. A quick-popover context-policy failure may be
labeled `compaction`; a full-modal failure is labeled `context settings` when it
contains other policy edits. Retrying context policy writes the complete still-current
policy snapshot and is guarded by its policy revision plus the captured conversation
identity, so it cannot overwrite a newer non-compaction policy change or clear a
newer failure.

Unsaved ordinary sessions stage both components without displaying a failure.
First persistence includes generation metadata with conversation creation and uses
the existing context-policy post-create flush; a failed component enters the same
visible durability state. Temporary sessions remain non-durable until promotion.
Promotion includes generation metadata in the conversation bundle and persists
compaction through its existing owner afterward; a compaction failure leaves the
successful promotion intact and visible as `compaction` not saved.

Default configuration failures use a separate bounded app-level record because the
failed owner affects future chats rather than one conversation. Failure before file
replacement reads `Not written to disk` and offers `Retry default save` plus
`Discard retry`. Failure after successful file replacement reads `Saved on disk;
running app refresh failed` and offers cache-only `Refresh running app` plus
`Dismiss`; it never repeats the disk mutation, and restart loads the saved values.
Discard and Dismiss acknowledge the pending recovery state and never imply rollback
of live or already-durable values. A newer explicit default action supersedes an
older failed intent, while locked reread and exact-field patching prevent stale retry
from overwriting unrelated or newer config edits.

## Context

The Provider/Model popover currently creates a new in-memory
`ConsoleSessionSettings` value and dismisses it to `ChatScreen`. The screen updates
the active session, but provider/model generation settings are not restored when a
conversation is reopened after restart. Resume currently restores only the system
prompt and pinned prefill.

The mouse path can also fail before the semantic Apply handler because an Input may
retain Textual mouse capture. The full Settings modal already contains the required
input-release and redirected-click pattern. The quick popover does not. Live
testing also exposed a deferred `_sync_fold_hint` callback that can query the
dismissed popover and raise `NoMatches`.

The current quick Apply uses `dataclasses.replace`, which preserves `base_url` when
the provider changes. That can route a newly selected provider through the previous
provider's endpoint. Persisting the full settings dataclass would make the problem
worse and could copy configuration-owned or sensitive values into conversation
data.

The existing per-model profile schema already has the required precedence and full
Settings support, but current Console default saving writes broader provider/global
sections instead of the exact profile. Current Ctrl+T blank-chat creation also clones
the active session, so a global default can be saved successfully without controlling
the next obvious new chat. This decision makes blank-chat creation resolve the saved
default and reserves source cloning for explicitly source-owned flows.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Keep settings in process memory | Fails the required reopen-after-restart behavior and continues to make Apply appear ineffective. |
| Make ordinary Apply also mutate the global default | Silently changes future chats and contradicts the explicit exact-conversation scope; global mutation is allowed only through `Make default for new chats`. |
| Add a new preset/profile schema | Duplicates the existing exact-model profile owner and creates another precedence layer without user value. |
| Keep Ctrl+T cloning the active session | Makes `Make default for new chats` false for the primary blank-chat path; explicit Duplicate/Branch/Continue already cover intentional carryover. |
| Add a dedicated conversation-settings table | Adds a migration and repository surface without improving the required single-conversation lookup; versioned conversation metadata already provides the needed ownership and merge rules. |
| Store the full `ConsoleSessionSettings` dataclass | Would persist endpoints and runtime-only fields and would couple the storage schema to an internal Python type. |
| Put generation settings in the compaction policy store | Mixes independent owners and makes an unrelated context policy capable of blocking Provider/Model Apply. |

## Consequences

- Provider/Model Apply becomes durable for persisted conversations without a
  schema migration.
- Quick and full Console Settings can no longer disagree about whether their safe
  generation fields survive restart.
- Exact-model defaults reuse the existing model-profile schema; no new preset owner
  or precedence layer is introduced.
- `Make default for new chats` controls every eligible blank-chat path in the current
  process after runtime publication and across reboot. Existing/open and explicitly
  source-owned conversations remain unchanged.
- Provider endpoints remain configuration-owned. Only full Settings `Make default
  for new chats` may persist an explicitly edited, checked endpoint.
- Apply remains successful in live session state even when either durable write
  fails. The user sees the exact failed components persistently after the popover
  closes and can retry their still-current generation or complete context-policy
  snapshot.
- A per-session settings revision prevents an older persistence completion or
  retry from overwriting a newer Apply or a rebound conversation identity.
- Metadata parsing and serialization require a small versioned helper with an
  explicit allowlist and sibling-preserving merge.
- Provider changes must use one provider-aware rebase path from both settings
  surfaces and conversation hydration; model changes use the same path and draft
  provenance rules.
- Default config failure is app-global and distinguishes not-written state from
  already-written/runtime-stale state, while conversation durability remains local
  to the owning session.
- The popover interaction needs captured-click recovery and teardown-safe deferred
  callbacks, using the existing full-modal pattern rather than a new event system.
- Compaction keeps its existing schema and repository, while the shared Apply
  orchestration and session-local durability record coordinate honest outcomes
  across the two owners.

## Amendment 2026-09-26: pristine open chats converge; `max_tokens` joins the quick mask

These are owner decisions D1 and D3 of the model-configuration redesign
([spec](../docs/spec-2026-09-26-model-config-redesign.md); evidence in
`qa/model-config-ux-review-2026-09-26/`).

### D1: an untouched open chat converges to newly saved defaults

This ADR already gives the saved defaults to "the initial pristine Console chat
after startup". A chat the user has never touched is that same blank chat,
seen from their seat. Today the only path that refreshes such a chat is the
task-177 recovery, `_maybe_refresh_stale_default_console_settings` in
`UI/Console_Modules/session.py`, and it runs only while the chat's provider is
blocked (`:3786-3791`, `:3814`). A provider can read Ready without being
reachable; keyless llama.cpp does even when its server is down. An untouched
chat on such a provider kept its old provider, model and sampling after a
Settings save, and nothing on screen said so.

**Ruling: a pristine open chat converges to the saved defaults, whatever its
readiness. A chat with any work keeps its settings and offers `Use saved
defaults`.**

"Pristine" uses the refresh's existing eligibility test, unchanged. The chat
has no messages, no user work, and settings that still equal the canonical
baseline captured when it was created (no edited fields).

What changes:

- **The readiness gates leave the refresh.** Three checks are removed:
  - the early return when the current settings can already send;
  - the `_CONSOLE_REFRESHABLE_BLOCKED_LABELS` filter;
  - the requirement that the re-derived defaults can send.

  A pristine chat now receives exactly what a blank chat created at that
  moment would receive, whether or not those settings can send. This is the
  blank-chat rule above, applied to a chat that is still blank.
- **Two sentences now mean chats with work.** "Existing/open conversations do
  not rebase" (Decision) and "Existing/open ... conversations remain
  unchanged" (Consequences) now mean existing or open conversations that hold
  any work.
- **Chats with work get an explicit way in: `Use saved defaults`.** Chat
  settings offers this action for the chat's current provider and model.
  - It rebases the draft onto exactly what a newly created chat on that
    provider and model would resolve (`build_default_console_session_settings`).
    That is the full saved default chain, in precedence order: the model profile,
    the saved Console provider defaults (`[console.provider_defaults.<provider>]`),
    any applicable extra sources (ADR-344 registry params), `chat_defaults`, and
    then the raw provider settings.
  - It uses the controller's existing rebase path, and carries over no
    deliberate edits.
  - It changes only the draft. Nothing reaches the conversation until `Apply
    to this chat`, which stays an ordinary Apply and writes no configuration.
  - It never changes the provider or the model. Choosing a model stays the
    switcher's job.
- **Surfaces print the scope.** Every commit surface prints what it applies
  to. The Settings save says that open chats with work keep their own
  settings.

What stays:

- **Chats with work never rebase silently.** This covers chats with messages,
  user work or edited settings. Duplicate, Branch, Continue and handoff chats
  stay source-owned.
- **Convergence keeps the chat's identity signals.** A Persona chat keeps its
  Persona, and a provider change still posts the task-16475 notice.
- **The refresh's other checks are untouched, including the creation-time
  default-generation check.** A pristine chat created before a Console `Make
  default for new chats` is still skipped. D1 did not address Console default
  actions; extending convergence to them needs its own owner ruling.
- **Everything else is unchanged:** Apply, both default actions, the snapshot
  allowlist and the durability rules.

### D3: `max_tokens` joins the quick default mask

The redesigned quick surface, "Switch model", shows Max tokens as an editable
value beside Temperature and Streaming. If the mask stayed at temperature and
streaming, `Save as model default` would drop a visible edit without saying so.

**Ruling: the quick model-profile field mask is `temperature`, `max_tokens` and
`streaming`.** Implemented by
[TASK-33004.1](../tasks/task-33004.1%20-%20Make-the-quick-default-mask-temperature-max_tokens-and-streaming-D3.md).

What changes:

- **`QUICK_MODEL_DEFAULT_FIELDS` gains `max_tokens`**
  (`Chat/console_settings_apply.py`). This applies to both default actions
  on the quick surface: `Save as model default` and `Make default for new
  chats`.
- **The quick surface's editable fields and its default mask are the same
  set.** A field becomes editable on the quick surface only together with an
  amendment that adds it to this mask.
- **A blank Max tokens (no cap) deletes the exact profile override,** as a
  blank does in the full mask. It is the only quick field that may be blank:
  every quick field must still be present in each quick default intent,
  and Temperature and Streaming may not be blank
  (`_validate_intent`, `Chat/console_settings_defaults.py`). The quick rebase
  resolves a blank Max tokens without the exact model profile
  (`quick_blank_field_default`, `Chat/console_settings_apply.py`), so the
  live chat takes the value the deleted override leaves, not the cap it had.
- **The quick surface stops editing compaction mode.** Switch model shows
  only the quick mask, so its context/compaction block is removed (spec §8).

What stays:

- **`Apply to this chat`** still sends an empty default mask
  (`ConsoleModelPopover._submit`, `Widgets/Console/console_model_popover.py`).
- **Quick Apply still includes compaction mode.** It commits the unchanged,
  complete context-policy snapshot with the generation settings, through the
  same owner, durability record and `compaction` failure label as before. The
  durable behaviour of the quick-Apply compaction rule above is unchanged; only
  the control that edited it is gone.
- **The rest of the mask rules:** the full Model mask is unchanged, compaction
  stays excluded from both default actions, and only full Settings `Make
  default for new chats` may carry an endpoint.

## Note 2026-12-03: on the phone, refused drafts count as untouched

This records a coordinator ruling of 2026-11-28 (option (a), phone only), made
in the code review of TASK-34100.5.3.2.2 (finding I1). It extends D1 for the
served phone companion only.

- **The phone applies D1 before each send,** through the desktop's own
  predicate, `follows_saved_defaults` (`Chat/console_chat_store.py`), called
  from `Web_Server/mobile_service.py`.
- **On the phone, refused drafts do not count as work.** A phone chat whose only
  rows are refused drafts and their refusal system rows still follows the saved
  provider and model at its next send, if its settings still equal its creation
  defaults (`refused_drafts_count_as_untouched=True`). A refused draft is a
  failed user row; the store fails a user row only when a send is refused
  (`mark_message_send_blocked`).
- **Why:** a refused draft never reached a provider, so there is no work to
  keep. And the phone has no `Use saved defaults` or provider control. Without
  this, a chat refused before first-run setup could never leave the refusing
  provider.
- **What stays:** an accepted user row, an assistant row or a tool row keeps
  the provider on the phone too. The phone passes explicit-default generation
  0, because it has no `Make default for new chats`.
- **The desktop is unchanged.** A desktop chat with a refused draft has work,
  keeps its settings and offers `Use saved defaults`, as D1 says.

## Links

- [Design spec](../../Docs/superpowers/specs/2026-08-27-console-provider-apply-persistence-design.md)
- [TASK-22515](../tasks/task-22515%20-%20Make-Console-provider-Apply-update-and-persist-conversation-settings.md)
- [ADR-006: Provider-aware generation settings](006-provider-aware-generation-settings.md)
- [ADR-033: Application session state ownership](033-application-session-state-ownership.md)
- [ADR-052: Conversation memory and compaction policy](052-conversation-memory-and-compaction-policy.md)
- [Model configuration redesign spec (2026-09-26 amendment)](../docs/spec-2026-09-26-model-config-redesign.md)
