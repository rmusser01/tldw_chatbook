# The Library shell

This document describes the Library destination: the rail/canvas navigation model, the adaptive reader shell, media browsing and read-it-later, the prompts and skills surfaces, collections, and the durable ingest job queue with its parse/write stages.

## Authoritative files

| Concern | File | Key symbols |
| --- | --- | --- |
| Screen | `UI/Screens/library_screen.py` | `LibraryScreen(BaseAppScreen)`; `apply_navigation_context`, `_build_library_entry_active_child` (composes exactly one canvas child) |
| Rail state | `Library/library_shell_state.py` | pure (Textual-free) `build_library_shell_state`; the `LIBRARY_ROW_*` row ids (browse-conversations/-media/-notes/-prompts/-skills/-search/-collections, create-*, ingest-*) |
| Nav controller | `UI/Library_Modules/library_navigation_controller.py`, `screen_constants.py` | route admission, pending character-repair lifecycle, `LIBRARY_NAV_MODE_TO_ROW_ID` (the 60-line comment above it is the authoritative live-vs-forward-compat mode list) |
| Canvases | `Widgets/Library/*` | notes/skills/prompts canvases, `LibraryMediaViewer`, `LibraryBrowseReaderShell`, search/RAG panel, ingest canvas, collections capture/reader |
| Stage-pick focus | `UI/Library_Modules/screen_helpers.py` | `land_stage_pick`: both reader controllers receive the required callback; the screen keeps pending identity and user-input withdrawal, and supplies its live defining globals |
| Focus through a Notes repaint | `UI/Navigation/base_app_screen.py`, `Widgets/Library/library_canvas_sync.py` | `BaseAppScreen.focus_place`: the control focus was last put on, or was meant for when a repaint had just removed it, which Textual's own moves off a removed or disabled control leave alone; `follow_notes_focus`: a Notes repaint gives focus back to that control, not to the one focused when the repaint was asked for; `WaitingKeys` (one per screen; the app asks it through `LibraryScreen.holds_key` before it hands a key out, in `DetachedFocusGuard`, and `on_key` asks again): a key typed in Notes waits for a repaint that is on its way and for the key before it, and waiting keys act in the order they were typed. A click on a control drops those that wait. If focus has moved from where a key was aimed when it was typed, Enter, Space, r and x are dropped, and in a text box all that the box would use itself: what is typed at the list while a note opens must not end up in the note. That goes for a key that waited and for one that comes up to the app, except one typed in a text box that did not wait: Tab and Enter typed there in one go belong together. Code that parks focus on a control nobody chose does it with `park_focus`, as "Load more" does (`_request_library_notes_tree_slice`): after `set_focus` the next key goes to that control. A key waits for a repaint, not for focus that is still parked after one: leaving a note puts focus back itself (`_exit_library_note_editor_guarded`), `n` and Undo for a deleted note do not yet (TASK-51367). The Import once page never writes its state into a text box that focus was put on (`_typed_in`): the state can be some letters behind. To wait means to be called back from a widget's queue, or when that queue ends, because an error in a handler ends it and the callback never comes. `BaseAppScreen.set_focus` gives a text box that was rebuilt the cursor of the old one (a note's Title and Keywords put it at the end whenever they get focus), and the Notes canvas reads the filter's unsubmitted text when it rebuilds the box, not when the repaint is asked for. The Import once page in the work pane repaints by itself, and only if it has something new to show: `repainting_notes_canvas` names the canvas that a focus restore has to wait for, and `_NOTES_PANES` lists the canvases that keys wait for. An exit to the Notes list (`_arm_library_list_entry_focus` with **New** as its empty target) clears whatever control is focused, unless a click or Tab chose it |
| Folder Files status | `Widgets/Library/library_file_notes_status.py` | `resolve_file_note_status_channels`, re-exported by the workspace; content, folder authority and safe action retain independent precedence and existing display bounds |
| Canvas state | `Library/library_*_state.py` | pure display contracts per canvas (media list/viewer/reader/ingest/prompts/skills/conversations/notes) |
| Notes list mount | `Widgets/Library/library_canvas_sync.py` | `repaint_if_notes_tree_moved`: opening Notes starts the folder and note reads before the list is mounted, and a read that ends before then finds no list to repaint, so the list checks the tree once from its `on_mount` |
| Media seam | `Media/local_media_reading_service.py`, `Media/media_reading_scope_service.py` | reading progress; read-it-later lifecycle (ADR-014 scope authority) |
| Collections | `DB/Library_Collections_DB.py` (schema v8), `Library/library_collections_service.py`, `Library/personal_collections.py` | Reading List items, tags, highlights, saved searches, offline files, review sets and editable personal collections. The original v1 rows support recovery, export and reviewed import. [Personal collections](../Development/Personal-collections-sync.md) |
| Ingest jobs | `DB/Library_Ingest_Jobs_DB.py` (schema v8), `Library/library_ingest_jobs.py`, `app_ingest_queue.py` | durable job rows, in-memory registry, `plan_restore` |

## Navigation model (dataflow)

ADR-432 keeps the optional task shortcuts on the landing canvas under
the same guarded row dispatch as Browse. The results shortcut reads the
current visible evidence. Opening a source may retain a single in-memory
return origin for the same authority. Its purpose is to restore focus
without replaying retrieval or generation. This is separate from durable
recent search history and reading progress.

1. Another destination posts `NavigateToScreen("library", context)` with keys from `Constants.py`: `mode`, `conversation_id`, `note_id`, `notes_create`, `open_source_type`/`open_source_id`, `ingest_media`, character repair/inspection/browse contexts.
2. The controller rejects context application while a prompts mutation is in flight, bumps a generation counter (stale async applies drop), and gives character contexts dedicated admission branches.
3. Row resolution starts from the mode→row map, then applies priority overrides (conversation_id → conversations; `notes_create` → create-note; ingest → ingest row; any note_id → browse-notes; a validated open-source pair → its browse row). Unknown modes resolve to no-op — quiet degrade by contract.
4. Leaving side-effects: media browse invalidates unless the target is media; collections capture unmounts unless the target is collections. When mounted, context application runs as a worker that first flushes pending editor saves — a save-guard refusal aborts the switch and keeps the current route.
5. Row selection → `build_library_shell_state` → one canvas child (conversations / media / notes / prompts / skills / export / search / ingest / landing). **Collections is the exception** — it changes whole-route topology (rail scopes + Items + Work panes) and goes through the central recompose path instead of the one-child seam.

`LibraryLandingCanvas.sync_state` adopts the latest display state before deciding
how to publish it. Pending recomposition or the native recompose lock uses the
existing recompose path, preserving the queued snapshot completion while children
are absent or still describe the older widget set. Settled canvases retain the
in-place patch path. This keeps the current generation/route completion fence
intact when onboarding refreshes the retained landing during snapshot rendering.

Library visits with saved graduation keep the full rail and refresh the live
source snapshot and landing attention. The onboarding refresh settles without
starting the separate content-evidence worker. First-time visits and graduation
awaiting a successful save still gather evidence through the existing
generation-fenced worker and retain the persistence retry (ADR-076).

A source count refresh can update the mounted full rail when its controls and
diagnostics are stable, including on the graduated landing. This keeps the
Library search input and rail rows in place while the counts arrive. A queued
or running recompose or its focus follow-up keeps ownership of the rail's
children.

The desktop Library snapshot reads the local Notes page and exact total on
one finite worker connection. The stock route reuses the matching initialized
profile database until a per-user owner exists. Both queries retain the
local Notes list policy check, and worker completion retires connections
opened by that worker. A count failure leaves the page available with an
unknown total. In-memory and custom services use their configured callbacks.

The Workspace panel reads memberships for the visible source snapshot by exact
`(item_type, item_id)` pairs through the existing workspace registry connection
(ADR-353). It projects every source in display order using the same workspace
labels and Console handoff eligibility rules. If the grouped read fails, the
projection retries individual sources through the existing recovery path.

## Notes-sync preparation

Library construction reuses an already-built Notes-sync owner without invoking
the app's lazy property. The preparing projection uses shared snapshot models
that carry no dependency on the runtime or executor. When needed, the first
mounted refresh calls the safe reader through the finite Library service worker,
then attaches the same app-owned runtime to the sync controller on the UI loop.
Construction failures retain their distinct failed status. Unmounting discards
late presentation, while runtime lifecycle remains owned by the app. Direct Notes
attention/location reads also prepare the owner through that finite-worker
boundary. Synchronous listener access reads only an
already-built owner; a failed preparation preserves known attention. The app's
safe reader serializes failure publication as well as construction so concurrent
initial readers share one outcome.

One-time Notes import has a separate lazy app-session owner. Library visits
attach a presentation callback and detach it on unmount; approved execution
continues off-screen. The owner pins the reviewed Database Notes and local
receipt ledger, verifies exact existing authority before recovery, and drains
finite workers before SQLite retirement. Recovery cannot create a new session
for a missing or unverifiable approval. See [ADR-059](../../backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md#amendment-2026-12-10-import-once-execution-and-recovery).

## Adaptive reader

`LibraryBrowseReaderShell` is **one resident shell** shared by the Media and Notes routes (route-neutral id, marker classes, single writer `apply_route`) — the decomposition spec records that per-route shells previously caused 177 mounts per media switch, 55 of them pure rebuild waste. Reader modes: read / analysis / highlights / info. Pane visibility and widths persist to `[library.reader]` and per-destination `[library.<dest>_reader]` sections.

## Media, read-it-later, progress

Media canvas views: list / viewer / trash through one shared builder. Read-it-later is a `MediaReadItLaterState` row in the media DB (Home deep-links via the browse-subview context); reading progress is upserted per item and surfaced through the reading service. Saving a single reading item deliberately restores a trashed duplicate (an explicit user decision); the **bulk** import path stays non-restoring.

`LibraryMediaController._restore_library_media_focus` delegates its captured
focus restoration to the existing `canvas_sync` owner. The synchronous focus
write records the exact programmatic target until its native focus event is
consumed, so rebuilding Items preserves the loaded Reader. Same-target no-ops
create no marker; failed focus writes clear only their own marker. Genuine
keyboard focus changes retain the ordinary row-selection and loading path.
Rail entry also uses its existing `keep_media_reader` decision to omit a
competing explicit first-row intent when preserving a settled reader or dirty
form. Fresh entry keeps the original first-row argument.

## Notes, prompts and skills surfaces

- Notes Markdown/text export captures its payload, validated destination and existing Notes operation token before admitting a screen-owned `library-note-export` worker in `UI/Library_Modules/library_file_export.py`. FileSave and explicit Replace callbacks return after admission; only the synchronous atomic write runs in a thread. Late no-clobber collisions reopen the existing confirmation on-loop; metadata recheck failures use recoverable export feedback. Notes keeps its single-operation admission and region-scoped result handling; a later worker does not cancel an accepted write. Native screen retirement stops UI publication while an already-running atomic write can finish. Mounted private-profile regressions use the real picker/writer with seeded Notes service stand-ins, verify App key dispatch before writer release, literal output bytes/source preservation, failure/retry, collisions and changed result owners. Existing format and newline policy remain with the shared writer.
- The local Prompt library stores schema-v3 `text_mixin` artifacts with a literal body and before/after placement. Their canonical definition is projected to an empty System field and literal User field; Prompt insertion and System replacement require `artifact_type=prompt`. `PromptScopeService.read_mixin_records` reads exact active UUIDs and versions in one local SQLite snapshot under the detail policy.
- Library dispatches supported schema-v3 mix-ins to the shared literal `PromptMixinEditor`; the parent retains private raw drafts, expected versions and exact source objects. Type filtering is part of the count/page scope. `ConsoleMixinEnableRequest` shares the Prompt one-shot slot and TTL, carries only a source reference plus exact session/incarnation/preference revision and transient scope/backend/DB identity fences, and is consumed through runtime `enable_reference` CAS; it never applies Prompt lanes.
- Literal Mix-ins expose Author and Keywords regardless of the ordinary Prompt editor mode. Retained History recognizes the literal editor as compatible, restores through the existing expected-version/source/dirty gates, and opens the restored artifact kind as a new current version.
- Prompts canvas consumes `PromptsDatabase` row shapes with typed conflicts (`ExpectedVersionConflictError`, `PromptNameConflictError`) classified at save; create vs browse is an editor-view sentinel, not a separate canvas. Prompt insertion into the Console is covered in [chat-pipeline.md](./chat-pipeline.md).
- Pending Prompt Save uses `UI/Library_Modules/prompt_save_ack.py`: the existing scope service writes the submitted snapshot, then the controller adopts the committed identity/version while retaining newer raw metadata and Basic/Advanced block controls as dirty. The next Save updates that same record. Basic first-block mounts and Save acknowledgement re-read both live lanes after structural awaits and refresh every affected Advanced card; obsolete queued semantic projections cannot replace the current child state. Back/navigation/quit use the existing dirty guards.
- Saved Prompt Markdown export captures the live editor payload and picked destination in `UI/Library_Modules/library_file_export.py`. Both FileSave and explicit Replace callbacks synchronously hand the write to a screen-owned `library-prompt-export` worker; only `write_export_text` runs in a thread. No-clobber collisions reopen the existing Replace confirmation on the UI loop. Completion and failure use the captured Prompt identity through the existing reporter, preserving the current editor's status/focus after navigation. Independent exports keep their own payload/destination and are not cancelled by a later export.
- Skills canvas consumes `LocalSkillsService` envelopes (available/blocked + trust fields); import staging lives on the screen. Skills was retired as a destination into Library (ADR-015; route alias `skills` → `library`). Automatic failed keyring unlocks cool down for 60 seconds after completion; the trust header’s explicit Retry refreshes transient key/marker caches through the posture worker, retaining restored-root review gates (ADR-009). A successful current Retry also refreshes the latest requested browse scope so row trust and blocked totals reflect the recovered session without reverting a newer pending filter or page.

Managed Parakeet installation keeps its consented artifact/preference lifecycle. `UI/Library_Modules/parakeet_install_selection.py` selects INT8 for the requesting form only when form identity, accepted-edit generation, source and live transcription controls still match. An obsolete completion retains current choices and reports installation without claiming current-batch selection.

## Ingest job queue (dataflow)

1. **Submit** (UI thread only): directory sources expand to one job per file; a missing media DB fails immediately with exact copy; an origin mismatch raises (fail-closed Research authority). Job enters `QUEUED`.
2. **Parse stage** (UI thread coordination): a lazily created spawn-context multiprocessing pool; ebook batches get one-worker generations. Parse failures classify in-worker and go straight to FAILED; successes stash payloads.
3. **Write stage**: exactly one background writer thread claims the oldest payload-ready job via a **single synchronous UI-thread call** (`call_from_thread`) that atomically transitions PARSING → WRITING — one WRITING job ever, honoring SQLite's single-writer nature. The writer persists through `persist_parsed_media` (the pipeline documented in [media-ingestion.md](./media-ingestion.md)).
4. **Persistence**: the registry writes through to `Library_IngestJobsDB` (upsert); `research_source_operation_id` is immutable once persisted; a durable `dispatch_held` release cannot be re-held.
5. **Restore on boot**: a worker (never blocking boot) loads persisted jobs (capped at 500), plans the restore — in-flight jobs become retryable FAILED "Interrupted by app restart"; held Research rows are exempt from both interruption and pruning — applies it, then attaches the store **before** merging so jobs submitted in the mount window persist too. Research-held jobs reconcile afterwards.

Quit semantics (accepted v1 limits): a WRITING job finishes its DB write; PARSING/QUEUED jobs are lost and nothing resumes them next launch.

## Config keys

`[library]`: `ingest_directory_scan_limit` (1000), `ingest_url_preflight_probe` (**false** by default — a pasted link never auto-probes a host), `ingest_options`, `ingest_parse_workers` (`min(3, cpu-1)`), `ingest_heavy_lane_max_workers` (1). `[library.reader]` (+ legacy `[library.media_reader]` fallback) and per-destination `[library.<dest>_reader]` with env overrides. DB path overrides: `library_collections_db_path`, `library_ingest_jobs_db_path`.

## Boundaries

- Library owns user-facing import UI + canvases; **job lifecycle authority is the media reading scope service** (ADR-014); Settings owns durable ingestion-source administration (ADR-013/014).
- Unsupported imports persist as skipped with their reason and completion time. Queue restore keeps this terminal outcome and offers no retry. See [ADR-371](../../backlog/decisions/371-durable-skipped-library-imports.md).
- The job registry is UI-thread-only with no internal locking; background threads marshal through `call_from_thread`; returned jobs are copies.
- Parse workers never touch the media DB; the writer never touches parse workers.
- The RAG search surface is documented in [rag.md](./rag.md) — this shell only hosts the canvas.

## Failure behaviors

| Case | Behavior |
| --- | --- |
| Corrupt ingest store | Registry starts empty and store-less with a warning; boot continues |
| Restore-window race | Store attaches before merge so window-submitted jobs displace stale rows |
| Collections count read failure | Renders "(—)" with a deadline sentence, never a fake 0 |
| Save guard refuses on nav switch | Switch aborts; current route kept |
| Same-key Escape bindings | Resolved in declaration order with disjoint `check_action` gates — position is the contract (10+ chained bindings) |

## Governing decisions and docs

ADR-013 (`013-library-ingest-ownership-and-job-lifecycle.md`, superseded), ADR-014 (`014-library-ingest-service-authority-and-recovery.md`), ADR-015 (destination IA; Skills folded into Library). Key specs: `2026-08-13-library-compose-once-design.md`, `2026-08-24-library-destinations-adaptive-reader-design.md`, `2026-09-01-library-screen-decomposition-design.md`, `2026-07-10-library-f3-parallel-parse-design.md`, `2026-07-12-library-persistent-job-history-design.md` (all under `Docs/superpowers/specs/`). User guide: `Docs/User_Guide/library.md` + `Docs/User_Guide/library/`.

## Verified gotchas

1. **Skipped jobs persist** under ADR-371. Version eight preserves the reason and completion time. Older ambiguous rows cannot be reconstructed from their filenames.
2. The writer-claim must stay one synchronous UI-thread call — a two-call exit path previously stranded jobs behind a stale runner flag.
3. v2→v3 of the jobs store is a table **rebuild** (SQLite can't alter a CHECK) with an explicit column list.
4. The ingest store runs with `isolation_level = None`; `transaction()`'s explicit BEGIN is the only transaction owner.

### Dreams artifacts

Library's Artifacts → Dreams row uses the existing artifact controller and
composite catalog. The local Dreams owner supplies bounded story, tracked-watch
and empty-collection metadata windows through `Library/dreams_artifact_snapshot.py`.
One read snapshot covers count/rank/candidate queries; selected bodies and
persisted degradation notes are read on demand. Library's finite service worker
includes lazy owner construction, retaining borrowed handles. The existing
Dreams story/goals modals retain writes and capability-specific actions, with
captured profile/owner getters and a refresh deferred until modal return.
ADR-196 extends the ADR-172 fixed composite; no aggregate store or schema is added.

Mixin edits affect future captures, including Regenerate and explicit Continue; queued/running attempts and original Retry retain their captured definitions. Workbench and Library share `PromptMixinEditor`. Held completions are fenced to the current mode/view/editor and raw draft; a save returns its exact saved record without discarding newer unsaved typing. The [integrated QA record](../superpowers/qa/2026-11-01-prompt-mix-ins/verification.md) distinguishes production PTY interactions from deterministic adapters and prior Pilot captures.


## Chatbook creation and export management

The creation wizard loads 100 items per content type on each worker page. Load
more items extends the selection pool. Search and category filters apply to
the loaded tree, and selected IDs survive filter changes and subsequent pages.
The export manager offers Copy Path, Open Location and Delete on existing files.
Share and Re-export have visible availability hints and no shortcuts.
