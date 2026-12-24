# ADR-068: Console Text Selection and Annotations

Status: Accepted
Amended by: [ADR-210](210-console-region-ownership.md) (accepted 2026-10-01)
Date: 2026-08-14
Related Task: TASK-17166
Supersedes: N/A

## Decision

Console transcript text selection uses per-row selection delegates with a
transcript-level `SelectionManager`. Each row widget owns its text and its
highlight rendering; the manager, a pure-logic object with no Textual
imports, coordinates drag begin/extend/finish across rows and reports the
active or finished selection. The selection domain is the row's displayed
text: offsets map to what is on screen, and the same string is what gets
quoted, sent to a side chat, or stored in an annotation. There is no mapping
back to markdown source.

Granularity is character-level on plain rows and line-level on markdown rows
in phase 1 — cell-to-offset mapping through Textual's `Markdown` renderer is
not stable enough for character-level, so markdown drags snap to whole
rendered source lines; later phases may tighten this. Selections are
single-row only (v1): drags crossing row boundaries clamp to the origin row.
Selections on actively-streaming rows clamp to the last stable text, and a
selection on a replaced row clears.

The selection action menu is a floating widget mounted in the transcript's
overlay region (the jump-pill pattern), not a `ModalScreen`. It is anchored
at the mouse-release cell, overlay-docked so its offset is
container-relative. Escape and click-outside dismiss it with no side
effects, per the task-16211 modal contract applied to the floating widget.

`Add to chat` inserts the quoted selection into the composer draft at the
caret via the composer's existing `_insert_literal_at_cursor` seam (the
caret always exists in the segment model, so an unfocused composer appends
at the end of the draft). Quotes are capped
(`SELECTION_QUOTE_CAP = 4000`, truncated with an explicit marker).

Persisted annotations are anchored by a deterministic `(session_id,
row_key)` pair derived from persisted data (for example
`message:<db_message_id>` or `tool:<tool_call_id>`), never from Python
object identity or mount order. The annotations table and its schema bump
are deferred to phase 4, which begins with a spike inventorying row kinds
for durable keys; any row kind without one is excluded from annotation
persistence.

No new keybindings are introduced in phase 1 (keyboard selection is
phase 5), so ADR-299 compliance is unchanged.

## Context

The Console transcript is a custom stack of row widgets — plain text rows
and markdown rows, plus banners, tool rows, and other non-text regions —
not a single text surface. Textual provides no character-level selection
over such a stack, so the Console currently has no way to select part of a
message. Review-style workflows (the plannotator/codex pattern) are
select-then-act: quote a span into the composer, ask about it, leave
structured feedback on it. Without a selection domain, none of those
interactions can be built on the transcript.

Because each row kind renders text differently (plain `Static`, `Markdown`,
diff fences), any selection system must let rows own both their text and
their highlight rendering while something above them coordinates the drag
across the stack.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Transcript-wide virtual text buffer (flat start/end offsets into flattened text) | Simpler selection math, but it maintains a shadow copy of every row's text that drifts during streaming and reflow, and markdown/diff rows need custom flatten/unflatten anyway — the drift problem gets worse, not better. |
| `ModalScreen` for the selection menu | Modals are layer-centered and cannot anchor at a screen cell; the menu must appear at the release cell next to the selection. |
| Keyboard-only selection | Not the codex/plannotator interaction; mouse-drag is primary. Keyboard fallback is deferred to phase 5 rather than rejected. |

## Consequences

- The selection core (`console_selection.py`) is pure logic with no Textual
  imports, unit-testable without widget mounts; row widgets and the
  transcript feed it events and render what it produces.
- Rows gain a small selection protocol (display text, highlight range,
  selection text); protected/non-text rows never start a selection.
- Click versus drag must be disambiguated: drag mode arms after movement,
  and rows suppress their existing `on_click` message-selection toggle
  during or just after a drag.
- The floating menu means no new modal layer and no focus steal; dismissal
  follows the established Escape/backdrop contract.
- Annotation persistence (schema bump, badge/popover UI) is explicitly
  phase 4; phases 1–3 ship selection, menu, side chat, and feedback routing
  without schema changes.
- Markdown rows are selectable at line granularity only until a later
  phase tightens cell-to-offset mapping; this is a recorded phase-1
  simplification, not a permanent ceiling. Implemented as decided in
  phase 1 (TASK-17166): `ConsoleMarkdownMessage` snaps selections outward
  to whole markdown source lines (`_snap_to_line_bounds`) and renders the
  highlight as a reverse-video `Static` strip below the Markdown widget
  (the Markdown renderer's block widgets are left untouched); pointer
  cells map to source lines by distributing the body-local row evenly
  across the source lines with a nearest-line clamp, because the
  `Markdown` widget does not expose per-source-line layout — the
  whole-line snap bounds the quoting error of that approximation. A
  streaming append that grows the markdown source re-snaps the stored
  line range, so a selection touching the last line intentionally GROWS
  with the stream, while plain rows hold their last stable range.
- Phase 2 (ephemeral side chat) landed: `More Details` / `Ask in Side
  Chat` push `ConsoleSideChatModal`, whose `ConsoleSideChatService` is
  gateway-only and persistence-free (`stream_chat` alone; the reply
  never leaves the modal), and whose worker runs in the
  non-exclusive `console-side-chat` group so it never cancels or
  blocks `console-run-{session_id}` session workers.
- Phase 3 (review feedback) landed: selections in agent output (tool
  and diff rows) offer `Request changes | LGTM | Comment` in the
  selection menu (run-gated with a visible hint when no run is
  active), and the composed feedback (action header + quoted
  selection + optional comment) routes as the next user message
  through the prompt-queue dispatch seam — it queues behind an active
  run and never touches the composer draft or `submit_draft` (which
  refuses during runs and would clobber in-progress typing). Feedback
  gating widened to assistant prose (ASSISTANT-role rows; USER rows still
  excluded) per product decision 2026-08-16. Phase 4
  adds annotation persistence.

## Links

- [Console Text Selection, Selection Menu, Side Chat, and Annotations — Design](../../Docs/superpowers/specs/2026-08-14-console-selection-annotations-design.md)
- [ADR-299: TUI Keybinding and Footer-Hint Conventions](299-tui-keybinding-and-footer-hint-conventions.md) — no new keybindings in phase 1
- [TASK-17166](../tasks/task-17166%20-%20Console-text-selection-phase-1.md)

## Amendments (2026-08-15, live-terminal spike)

The automated suites (pilot-driven, incl. a real-ChatScreen smoke test) all
passed while the feature was broken in real terminals. Three successive
user-run spike rounds found and fixed defects invisible to synthetic events:

1. **Real-terminal press events carry no widget.** Textual's screen
   forwarding dispatches MouseDown/MouseUp without setting `event.widget`
   (only the translated MouseMove path assigns one), so arming logic keyed
   on `event.control` no-oped in kitty/iTerm2/Terminal while pilot events
   stayed green. The arm now hit-tests from screen coordinates
   (`get_widget_at`), with `event.control` as the synthetic fallback.
2. **Markdown selections are character-level, not line-snapped.** Whole-line
   snapping made any partial drag on a one-line reply select the entire
   message. The cell-to-offset map already resolves character positions;
   ranges map verbatim (clamped), and the highlight strip spells the exact
   range out below the markdown body.
3. **Anchored floating widgets must use `position: absolute` +
   `absolute_offset`** (the tooltip mechanism, where region/paint/clip
   agree). `dock` + `styles.offset` paints translated while clipping and
   hit-testing at the un-translated dock slot -- one visible button, the
   rest obscured and unclickable. The menu mounts on the owning screen at
   the release cell, posts action/dismissal messages directly to the owning
   transcript, releases the transcript's tail-follow anchor for its
   lifetime, and supports keyboard navigation (first button focused,
   up/down cycle, Enter activates, Escape closes).
4. **Suppression of the synthesized drag-release Click** uses a dedicated
   one-shot token: Textual can synthesize the release Click late, after an
   intervening press consumed any shared flag.
5. **Idle Speak lives in the selected-message action row** (swaps to
   speak-stop while that message is speaking); the header hosts only
   active-playback lifecycle status.

### Amendment 3 (2026-08-16, live "black bar" spike): screen-mounted overlays must also carry `overlay: screen`

The phase-1 screen-mount mechanism (Amendment 2, item 3) had a hidden cost:
textual 8.2.8's vertical layout excludes `position: absolute` children from
sibling stacking but still feeds their height into the fr denominator, so the
menu silently subtracted its own height from `#screen-content`'s `1fr` --
with a selection menu open, the composer floated above dead rows between it
and the docked footer (the user-reported "black bar under the composer").
The fix adds `overlay: screen` to the menu's CSS: the style that removes an
overlay from the container's flow math entirely, while `position: absolute` +
`absolute_offset` continue to own anchoring, paint, and hit-testing. General
rule for this codebase: any widget mounted directly on a screen as an overlay
must set both `position: absolute` and `overlay: screen`. Regression test
`test_screen_mounted_menu_steals_no_flow_height` pins the 1fr budget against
a screen-shaped app. Attributed via a temporary F12 layout dump that listed
every direct screen child -- the screen-children view is what named the
consumer; the fixed-chain view could not.

### Amendment 4 (2026-08-17, task-17169): feedback persists to BOTH the trajectory sidecar and an annotations table

Phase 3 shipped the feedback actions (Request changes / LGTM / Comment) as
pure dispatch: the composed message went to the prompt queue and nothing
remained. **Maintainer decision (2026-08-17): both candidate homes, not
either one** — every feedback action writes a `user_feedback` event to the
ADR-066 trajectory sidecar (chronological audit, per run), and Comment
actions additionally persist a `transcript_annotations` row (this ADR's §
persistence sketch) rendered as an inline marker on the anchored row. The
two serve different needs and barely overlap: the ledger answers "what did
the operator say about this run, in order"; the annotation answers "which
rows carry review notes" while reading the transcript.

One earlier claim is corrected here rather than repeated: an annotations
table is NOT inherently a synced surface. Sync triggers in ChaChaNotes are
opt-in per table, so `transcript_annotations` ships local-only exactly like
the sidecar unless triggers are deliberately added later.

Sidecar half — two load-bearing details, both found by tests:

1. **A feedback row is keyed to the message it critiques, so it must NEST
   rather than be treated as that message's own sidecar row.** The
   projection buckets rows by message id (`message_rows[mid] = row`), so a
   `user_feedback` row landing in that bucket would *displace* the anchor's
   real `assistant` row and take its timing and turn attribution with it.
   Feedback joins `_NESTED_KINDS` alongside the tool kinds and renders at
   depth 1 under its anchor, ordered by ledger seq — which also means
   repeated feedback on one message accumulates instead of overwriting
   (`seq=None` auto-assign keeps the `(message_id, event_kind, seq)` primary
   key distinct).
2. **The audit record is never allowed to cost the user their feedback.**
   The write happens after the comment modal resolves (a cancelled modal
   abandons the whole feedback, so there is nothing to audit) and before the
   queue dispatch, and both the store seam and the screen hook swallow their
   own failures. A missing anchor — a feedback request with no origin row —
   skips the record and still dispatches.

The annotations half (migration, `row_key` spike, badge/popover UI) is the
second slice of task-17169; its details land here as they are built.

### Amendment 5 (2026-08-18, task-18156): keyboard selection mode + Create note

Phase 5 ships **single-row** keyboard selection — the 2026-08-14 spec §42's
"shift+j/k grows a row-range" wording is superseded by the maintainer's
2026-08-18 scope decision (recorded in the 2026-08-18 design spec): multi-row
selection stays out, keyboard reaches exactly the states the mouse can.
`s` on the j/k-selected message arms a vim-style mode whose motions
(h/l/w/b/0/$ chars on plain AND markdown rows — markdown's live-spike
char-range storage made the original line-granularity wording stale —
j/k lines everywhere, `o` swaps ends) drive the SAME `SelectionManager`
via `begin_drag`/`extend_drag` re-anchoring; Enter replays the
mouse-release path by posting `TranscriptTextSelected` with row-region
coordinates.

Three load-bearing facts for future key work, each test-pinned:

1. `_active_selection_row()` resolves rows through the manager's state, so
   any input path that bypasses the manager opens a menu whose actions all
   silently no-op.
2. While the mode is armed, EVERY printable character plus enter/up/down
   must be consumed — up/down alias the j/k selection-nav bindings (they do
   not scroll), and an unclaimed key desyncs the mode from message
   selection (found live by the Task-2 review).
3. `finish_drag()` arms a one-shot release-click suppression token for the
   mouse path; a keyboard finish must drain it (plus `just_finished`) or
   the next genuine row click's selection toggle is eaten.

The selection menu also gains a fourth base action, **Create note**
(maintainer request): title = first line capped at 48 chars, body = quote +
provenance line, written off-thread through the store's persistence DB —
the same seam as the annotation write, with the same never-raises contract.


### Amendment 6 (2026-08-18, task-18515): review-note management surface

Amendment 4 deferred Option B's management UI; it ships here. The ✎ marker
became a real widget (`ConsoleAnnotationMarker`) that posts
`ConsoleReviewNotesRequested` and joined `PROTECTED_CLICK_CLASSES` —
closing a phase-4 papercut where clicking the marker toggled message
selection instead. `n` opens the same modal from the keyboard.
`ConsoleReviewNotesModal` takes injected `on_edit`/`on_delete` callables
and imports no DB code; the screen owns the off-thread fetch, the
never-raises wrappers, and the forced preview reload.

Two invariants are test-pinned rather than merely intended:

1. **The sidecar is immutable.** Editing or deleting an annotation leaves
   its `user_feedback` trajectory row byte-identical (full `TrajectoryRowRead`
   comparison, `payload_json` included). The ledger records what the
   operator said during the run; the annotation is the living copy.
2. **The quote is immutable.** Only the comment is editable; `quote_text`
   is read once for display and never written.

Recurring-trap note: the flow needed an inflight latch against rapid
double-trigger — the THIRD occurrence in this program (feedback dispatch,
keyboard Enter, now notes). The pattern is that the non-exclusive-worker
*rationale* gets copied from `_console_selection_feedback_flow` while its
`_inflight` guard does not; both halves are load-bearing.

## Amendment — contextual side questions and explicit retention (TASK-38932 and TASK-38933)

A side question may start from the composer or a transcript selection. Capture a bounded snapshot of visible conversational text on the active branch at opening. Keep instructions, internal reasoning, tool payloads, attachments and live configuration out of this snapshot. Restrict disclosure to the authorized provider destination and the selected model's capacity. Compare an observed parent destination by its exact provider and effective endpoint, including its path, using a credential-free fingerprint held in live state. Show the user when history is omitted. A side request runs independently of the primary turn, uses no tools, and rechecks the same request owner before a provider fallback.

The user may explicitly create a Note from an answer or append the answer to the originating chat's unsent draft. Partial answers stay identifiable. These actions reuse the existing Notes and composer owners, recheck the destination, and claim no parent-message provenance for generated side text. A queued note handoff carries that check until the destination screen takes ownership. We chose explicit retention over persistent side transcripts so that dismissal remains disposable.

## Amendment — one-off advisor consultations (TASK-38934)

An explicit question can use a configured provider and model for one consultation.
Side Chat owns this choice. The main chat keeps its model and the consultation
has no tools or agent delegation. The gateway resolves the chosen identity and
prepares the bounded request once. Before sending, the user can inspect the
destination and the parent messages that survived disclosure and capacity
checks. Refuse a missing or substituted choice and recheck ownership on dispatch.
An unreadable stream may already have incurred a charge. Require a fresh
review for a non-streaming retry instead of automatically generating twice.

Report each consultation's own provider usage and catalog estimate, identifying
missing usage or pricing. Keep this receipt in the disposable side chat. Reusing
the same request and retention path avoids a second conversation store or
granting the advisor the agent permissions described by ADR-344 and ADR-281.
