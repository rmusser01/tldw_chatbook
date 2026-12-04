# Console compaction: automatic default + per-model thresholds — design

Date: 2026-10-18 (revised same day after code-verification review)
Status: Approved in brainstorm (chat); revised per design review, pending re-review
Parity context: `qa/hermes-parity-2026-10-18/report.md` rows D1/D2 (hermes multi-layer compaction, on by default)
ADR required: yes — **ADR-367** (amends ADR-052 clause "Ask is the default and offers a
decision before a cost-bearing summary call"). Path:
`backlog/decisions/237-console-compaction-automatic-default.md`

## Problem

ADR-052 fixed the Console compaction default at ASK: every conversation that outgrows
its budget interrupts the user with a compaction prompt. Hermes defaults to automatic,
multi-layer compaction. Separately, trigger/target ratios are global even though
sensible values differ by model class (huge-window models tolerate later triggers
because compaction is lossy; tiny-window models want earlier ones).

## Verified ground (code-anchored, 2026-10-18)

- `compaction_mode = "ask"` sits inside `CONFIG_TOML_CONTENT` (`config.py:4109`),
  written verbatim to the user's file on first run (`config.py:7090-7118`) and
  **never re-materialized** — template changes reach existing installs only through
  the in-memory deep-merge, and every normal install has the key materialized
  explicitly. A migration is therefore required for the flip to reach anyone
  (missing keys fall back to the current template value at load,
  `Tests/test_config_console_defaults.py:181-191`).
- Micro-compaction is double-gated: mode must be AUTOMATIC
  (`console_context_compaction.py:740-741`) **and** cadence
  `[console] micro_compaction_every_turns` must be > 0 — cadence defaults 0
  (`config.py:4116`) and is read once at controller construction
  (`console_chat_controller.py:4538-4547`).
- The sanctioned migration machinery is TASK-26040: top-level `config_schema_version`
  (`config.py:4057`, `6814-6815`), `_CONFIG_MIGRATIONS` (`:6821`), in-memory
  `migrate_config_forward()` on every load before cache publish (`:7071-7073`), and
  `migrate_config_file_if_needed()` persisting once at boot under the config write
  lock with backup + atomic write (`:6890-6930`, called from `app_entry.py:392-402`).
- Policy-parse failures at call sites fall back to **all** overrides = `None` → app
  defaults (`console_chat_controller.py:18846-18849`,
  `console_context_compaction.py:3513-3516`) — the failure boundary of any new
  validation matters.
- Decision-bearing `resolve_context_policy` call sites already hold the model id
  (`console_context_compaction.py:3517, 4091` via `resolution.model`;
  `console_chat_controller.py:18850`). UI/preview sites
  (`console_context_controls.py:320, 337`, `settings_context_memory.py:140`) do not.
- ADR-052 rules the default ASK and assigns default ownership to "Global Console
  Behavior settings"; nothing in it forbids amendment through a successor ADR.

## Decisions

1. **Default flips to AUTOMATIC.** `ConsoleContextPolicyDefaults.compaction_mode`
   becomes `ContextCompactionMode.AUTOMATIC` (`Chat/console_context_policy.py:59`)
   and the template's `[console] compaction_mode` becomes `"automatic"`
   (`config.py:4109`). `off` remains the explicit escape hatch; ASK remains
   selectable. **Micro-compaction cadence stays 0 by default** — its gate is
   independent and flipping two behavioral defaults in one ADR couples unrelated
   risk; enabling cadence by default is a separate, explicit follow-up decision.
   This spec activates automatic main-pass compaction only.

2. **Migration rides TASK-26040's config schema version, not a new marker key.**
   Bump `_CURRENT_CONFIG_SCHEMA_VERSION` 1 → 2 with a `_CONFIG_MIGRATIONS[2]` entry:
   if `[console] compaction_mode == "ask"`, rewrite to `"automatic"` in-memory on
   load (before the defaults merge, so warm reads see migrated values) and persist
   once at boot via the existing `migrate_config_file_if_needed()` path (backup +
   atomic write + cache republish). Values `off` or `automatic` are untouched but
   the version still advances for them. **Accepted cost, recorded in ADR-367:** the
   boot persist is a full-file serialization rewrite that strips hand-written
   comments (`config.py:6878-6882`) — a one-time cost for every upgrading install
   with a pre-migration value. Accepted edge: a deliberate pre-release `"ask"` is
   indistinguishable from the factory default and gets flipped; post-migration
   `"ask"` choices are never re-flipped because the version gate is one-time.
   **Conversation-level overrides are untouched by design** — a per-conversation
   persisted `compaction_mode` is explicit user intent (sparse overrides only exist
   where set) and keeps prompting until changed in that conversation.

3. **Per-model thresholds: a separate reader with per-entry failure isolation.**
   New `[console] compaction_model_thresholds`: model key →
   `{ trigger_ratio, target_ratio }`, registered under
   `_FREEFORM_CONFIG_PREFIXES` (`config.py:6704-6705`, the
   `reasoning_*_overrides` precedent) so entries don't flag as unknown keys.
   - **Not** a field on `ConsoleContextPolicyOverrides` — any field there
     round-trips through `to_dict` into persisted per-conversation overrides. The
     map is global-scope only with its own standalone reader at the send-path
     resolve sites; the nine-key override reader and its controller keys tuple
     are untouched (no lockstep registration, no stale-memo risk).
   - Resolution gains one layer: **conversation > global > per-model > app**,
     applied only where the model id is available (the two send-path resolve sites);
     sites without a model skip the layer, documented. The layer only adjusts
     ratios; it cannot disable compaction or override conversation/global values.
   - Key matching v1: exact match after whitespace-strip + case-fold, tried against
     both the bare model id and `provider/model` form (both forms appear in user
     config, e.g. `config.py:4137`). No wildcard patterns.
   - Validation is **per-entry and isolated**: each entry passes the same hysteresis
     validation (`_validate_hysteresis`); an invalid entry is dropped with a logged
     warning and an unknown-key-style advisory, never raised through the shared
     policy parse — one bad entry must not silently revert budget mode and failure
     behavior for the whole config (the all-overrides-None fallback blast radius).
   - Config-only surface in v1; a models.dev-derived auto-threshold layer is future
     work on the existing catalog seam.

4. **Existing preview surfaces get an honesty note, not new plumbing.** The Settings
   Context & memory preview and Console context controls merge without a model id,
   so once per-model entries exist their displayed trigger/target can diverge from
   send-path actuals. V1 rule: when the threshold map is non-empty, those surfaces
   render a one-line "per-model thresholds may apply on send" note; threading model
   ids into them is future work.

## Components

- `Chat/console_context_policy.py` — default flip; threshold-map parsing (per-entry,
  isolated); optional `model_thresholds` parameter on `resolve_context_policy` /
  `merge_context_policy` (optional so no-model call sites compile unchanged).
- `config.py` — template default `"automatic"`; `compaction_model_thresholds`
  template entry + `_FREEFORM_CONFIG_PREFIXES` registration; schema version 2 +
  `_CONFIG_MIGRATIONS[2]` entry.
- `Chat/console_chat_controller.py` — thread a standalone
  `read_controller__compaction_model_thresholds` accessor (a plain
  `get_cli_setting` read) into the compaction service deps. The nine-key
  override reader and its controller keys tuple are untouched, per Decision 3.
- `UI/Screens/settings_context_memory.py`, `Widgets/Console/console_context_controls.py`
  — the divergence note from Decision 4.
- No changes to `Chat/console_context_compaction.py` service behavior.

## Error handling

- Migration: idempotent (version-gated once, only-if-equals guard); a failed persist
  leaves the in-memory migration effective and the next boot retries the file write.
- Threshold map: invalid entries dropped + warned, never fatal; empty/absent map is
  the common case.
- AUTOMATIC failure behavior unchanged: `STOP_AND_ASK` still stops the send and asks
  (existing failure copy reports the failed summary call's spend); automatic never
  silently drops context.

## Testing

- Default + resolution: default is AUTOMATIC; four-layer chain order; per-entry
  hysteresis rejection drops only the bad entry; bare-id and `provider/model` key
  matching; no-model sites skip the layer.
- Migration (via `config_schema_version`): untouched `ask` → `automatic` + version
  persisted; `off` untouched; pre-existing `automatic` untouched; version 2 config
  with `ask` → untouched (deliberate post-migration ask); second load no-ops;
  in-memory migration visible to warm reads before boot persist.
- Template/default tests updated: `Tests/test_config_console_defaults.py:181-191,
  :453`; ASK-mode tests pin ASK explicitly rather than relying on the default
  (watch list in the plan; includes `test_console_compaction_ask_hold.py`,
  `test_console_context_compaction.py`, `test_console_context_budget_routes.py`,
  `test_console_shared_context_policy.py`, `test_settings_context_memory_controls.py`,
  `test_context_policy_config_lifetime.py`).
- Live verification per `backlog/docs/lessons-live-verification.md`: one long
  default-config conversation compacts without prompting; a per-model threshold
  entry demonstrably shifts the trigger on send while the Settings preview shows
  the note.

## Non-goals

- Flipping `micro_compaction_every_turns` (separate decision); Settings UI for
  thresholds; models.dev auto-derivation; threading model ids into preview merges;
  changing OFF/failure-behavior semantics; new compaction representations;
  prompt-caching breadth (report D2) is a separate effort.
