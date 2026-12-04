# ADR-367: Console compaction defaults to automatic — amending ADR-052

Status: Accepted
Date: 2026-10-18
Renumbered: 237 -> 367 (2026-12-03). Numbered 237 when drafted (2026-10-18, pre-merge); dev independently took 237 for kanban-board-port-and-data-ownership (same Date, earlier add-commit — TASK-18934-era), so per the 2026-10-25 owner rule that ADR keeps 237 and this one renumbers to the next free number. All references updated in the same change.
Amends: [ADR-052](052-console-conversation-memory-and-compaction-policy.md) — its clause
"**Ask** is the default and offers a decision before a cost-bearing summary call"
Spec: [2026-10-18-console-compaction-automatic-default-design.md](../../Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md)

## Decision

1. **The Console compaction default becomes AUTOMATIC.** ADR-052's ASK default is
   superseded: a conversation that outgrows its budget compacts with one bounded
   auxiliary summary call instead of interrupting the user. ASK remains selectable;
   `off` remains the explicit escape hatch; `STOP_AND_ASK` failure behavior is
   unchanged (automatic compaction that fails still stops the send and asks — it
   never silently drops context).
2. **Existing installs migrate via the config schema version, only-if-untouched.**
   `config_schema_version` advances 1 → 2 (TASK-26040 machinery). Migration rewrites
   `[console] compaction_mode` `"ask"` → `"automatic"` only where the value still
   equals the old factory default; `off` and existing `automatic` values are
   untouched. In-memory on every load; persisted once at boot through
   `migrate_config_file_if_needed()`.
3. **Accepted costs of the migration, owned here:**
   - The boot persist is a full-file serialization rewrite that **strips
     hand-written comments** from config.toml — a one-time cost for every upgrading
     install whose file predates schema version 2.
   - A deliberate pre-release `"ask"` is indistinguishable from the untouched
     factory default and gets flipped. Users who want ASK back set it once,
     post-migration; the version gate guarantees they are never re-flipped.
4. **Per-conversation overrides are untouched.** A conversation-level persisted
   `compaction_mode` is explicit user intent (sparse overrides exist only where
   set) and keeps its behavior until changed in that conversation.
5. **Micro-compaction cadence stays 0 (off) by default.** Its gate is independent
   of mode (`micro_compaction_every_turns`); flipping two behavioral defaults in
   one decision couples unrelated risk. Enabling cadence by default is a separate
   future decision, not smuggled in here.
6. **Per-model compaction thresholds are added as a global-only config layer.**
   `[console] compaction_model_thresholds` (model key → trigger/target ratios)
   resolves as **conversation > per-model > global > app** (with `"provider/model"`
   checked before bare `"model"`), applies only where the model id is available
   (send path), never disables compaction, and is never persisted per-conversation.
   Sitting above global is required because `default_config.toml` materializes
   global `compaction_trigger_ratio` / `compaction_target_ratio` into every
   loaded config; per-conversation overrides still win. Validation is per-entry
   and isolated: an invalid entry is dropped with a warning rather than failing
   the shared policy parse (whose failure fallback would silently revert budget
   mode and failure behavior for the whole config).

## Context

The hermes parity audit (`qa/hermes-parity-2026-10-18/report.md`, row D1) found
chatbook ask-by-default and single-layer where hermes is automatic and multi-layer;
ask-by-default is friction precisely in the long local sessions the Console serves.
Code verification established that every existing install materialized
`compaction_mode = "ask"` on first run and never receives template changes, so the
flip reaches no one without migration; and that TASK-26040's schema-version
machinery is the sanctioned migration path. ADR-052 assigns default ownership to
Global Console Behavior settings and is silent on amendment procedure — this ADR
is the normal successor-ADR vehicle.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Template flip only, no migration | Almost nobody gets the new default — configs are materialized on first run and never re-templated. |
| Force-migrate every `"ask"` | Overrides deliberate user choices with no way to distinguish intent; violates the sparse-override contract. |
| New `[console]` internal marker key instead of schema version | Surfaces as an unknown-key advisory in Settings; TASK-26040 already provides the versioned, tested, one-time machinery. |
| Flip `micro_compaction_every_turns` in the same decision | Couples two independent behavioral defaults; cadence is read once at construction and its risk profile (send-path work every N turns) deserves its own decision. |
| Strict-parse validation for the threshold map (raise on any bad entry) | The policy parse's failure fallback drops ALL global overrides to app defaults — one typo would silently revert budget mode and failure behavior. |

## Consequences

- Default-config conversations compact automatically after the trigger ratio
  (0.80 of the effective budget) with the existing admission fence, retry fence,
  and failure copy — no new compaction machinery.
- The ADR-052 test surface asserting `"ask"` as the template/default value is
  updated with this change; ASK-mode behavioral tests pin ASK explicitly.
- Upgrading installs with a pre-schema-v2 config pay the one-time comment-strip
  cost of the migration persist.
- Settings previews that merge without a model id render a "per-model thresholds
  may apply on send" note once the threshold map is non-empty (honesty over
  plumbing; threading model ids into previews is future work).
- ADR-052's remaining rulings (budget modes, 80/55 ratios, 1024-token summary cap,
  stop_and_ask, representation modes) are unaffected.

## Links

- Spec: `Docs/superpowers/specs/2026-10-18-console-compaction-automatic-default-design.md`
- Plan: `Docs/superpowers/plans/2026-10-18-console-compaction-automatic-default.md`
- Parity evidence: `qa/hermes-parity-2026-10-18/report.md` §D
