# Calendar Sync v2 Local↔Server Mirroring Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver explicit, review-first, crash-resumable bidirectional Calendar mirroring between `calendar.local` (`LocalCalendarDB`) and companion `tldw_server` `/api/v1/calendar/*` (`ServerCalendarService`), backed by `SyncStateRepository` (`tldw_chatbook_sync_state.db`) and surfaced via `CalendarMirrorModal` (`M` on F11 Calendar).

**Architecture:** Three isolated layers: (1) pure immutable mirror models + canonical SHA-256 digests + read-only `LocalCalendarDB.list_items_for_mirror` + `CalendarMirrorStore` reusing `SyncStateRepository`'s existing public tables (zero schema bumps, zero edits to `sync_state_repository.py`), (2) `CalendarMirrorService` implementing policy-gated three-way planning, `partial=True`/out-of-window delete suppression, `provider`/`linked_projection` exclusion, recurring push-once safety, and journaled crash-resume execution with `metadata["tldw_mirror_uuid"]` deduplication, plus lazy `CalendarServiceWiringMixin.calendar_mirror_service`, and (3) a lazy-imported `CalendarMirrorModal` wired via `M` on `CalendarScreen` using `$ds-*` tokens with zero edits to `calendar_sync_view.py` / `calendar_screen_sync_ops.py`.

**Tech Stack:** Python 3.12, Textual 8.x, SQLite (`LocalCalendarDB` + `SyncStateRepository`), Pydantic v2 (`tldw_api.calendar_schemas`), Rich `Text`, pytest / pytest-asyncio.

**Spec:** `Docs/superpowers/specs/2026-12-21-calendar-sync-mirror-design.md`

```text
ADR required: yes
ADR path: backlog/decisions/417-calendar-local-server-sync-mirroring.md
Reason: Defines the Calendar local↔server sync contract, identity mapping, review-first conflict policy, journaled crash-resume durability, and ownership rules (TASK-47973 AC #1).
```

## Global Constraints

- **Worktree:** All edits and tests execute in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/calendar-sync-mirror` on branch `feat/calendar-sync-mirror`. Never touch the root checkout.
- **Zero schema churn / PR #4315 collision safety:** Do NOT modify `LocalCalendarDB` `SCHEMA_VERSION` or DDL, do NOT modify `Sync_Interop/sync_state_repository.py` (pinned at 4,172 LOC), do NOT modify `Calendar_Interop/recovery.py`, and do NOT modify `UI/Calendar/calendar_sync_view.py` or `UI/Calendar/calendar_screen_sync_ops.py`.
- **Zero cold-boot DB creation:** Constructing `TldwCli()` must create neither `tldw_chatbook_calendar.db` nor `tldw_chatbook_sync_state.db` (`Tests/App/test_boot_no_feature_db_files.py`).
- **Zero pre-import payload growth:** Add zero new top-level imports to `tldw_chatbook/UI/Calendar/calendar_screen.py` (import `CalendarMirrorModal` function-locally).
- **Zero `getattr`/`hasattr` on app-like receivers (`test_app_string_lookup_census.py`):** Never call `getattr`/`hasattr` on receivers named `app`, `app_instance`, `tldw_app`, `_app`, or `_app_instance` inside `tldw_chatbook/`.
- **Runtime policy discipline (never bypass `ServicePolicyEnforcer`):** `preview()` enforces `sync.v2.dry_run.server`; `apply()` / `resume_pending_journal()` enforce `sync.v2.push.server`. Local replica reads/writes go directly through `LocalCalendarDB`; remote calls go through `ServerCalendarService`.
- **Review-first & ownership safety:** Never silently auto-resolve conflicts (default `"defer-later"`), never adopt unmapped rows by title/name/native ID, never push/overwrite `provider`-owned CalDAV items or `linked_projection` Scheduled Tasks, and suppress remote-missing deletes whenever `remote_partial` is `True` or an item falls outside the scanned window.
- **Markup safety, `$ds-*` tokens, zero repeating timers:** Use `markup=False` on `Static` and `rich.text.Text` on `Button` labels displaying user titles; use exclusively `$ds-*` tokens in `css/features/_calendar.tcss` and rebuild CSS bundles via `python tldw_chatbook/css/build_css.py`; zero `set_interval` calls.

---

## File Structure

- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_db.py` — add read-only `list_items_for_mirror(window_start, window_end, include_item_ids=())`.
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_models.py` — immutable dataclasses, `MIRROR_UUID_METADATA_KEY`, canonical SHA-256 digest functions, JSON journal serialization.
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_store.py` — `SyncStateRepository` persistence adapter (identity maps + superseded baselines + journal + conflicts + mirror reports).
- Create: `Tests/Calendar/test_calendar_mirror_models_and_store.py` — unit & persistence tests for Task 1.
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_service.py` — `CalendarMirrorService` (three-way planner, journaled crash-resume executor, overlay sync, policy gate).
- Modify: `tldw_chatbook/app_calendar_wiring.py` — lazy `calendar_mirror_service` property on `CalendarServiceWiringMixin`.
- Create: `Tests/Calendar/test_calendar_mirror_service.py` — bidirectional sync, conflict/resolution, provider/projection exclusion, partial-window safety, recurring safety, policy gate, and crash-resume tests.
- Create: `tldw_chatbook/UI/Calendar/calendar_mirror_modal.py` — `CalendarMirrorModal(ModalScreen[bool])`.
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py`, `calendar_screen_view.py`, `calendar_screen_ops.py` — `Binding("M", "open_mirror_modal", "Mirror")`, `check_action` gate, function-local modal launch.
- Modify: `tldw_chatbook/css/features/_calendar.tcss` (+ `_variables.tcss` only if needed) & rebuild CSS bundles via `python tldw_chatbook/css/build_css.py`.
- Create: `Tests/UI/test_calendar_mirror_modal.py` — modal UI, binding gate, markup safety, resume banner, conflict resolution, and AST timer guard tests.

---

### Task 1: Pure Mirror Models, Canonical Digests, `LocalCalendarDB.list_items_for_mirror`, and `CalendarMirrorStore`

**Files:**
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_db.py:960-1060`
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_models.py`
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_store.py`
- Create: `Tests/Calendar/test_calendar_mirror_models_and_store.py`

**Interfaces:**
- Consumes: `LocalCalendarDB` (`CalendarItemRow`), `SyncStateRepository` (`record_identity_mapping`, `list_identity_mappings`, `get_remote_pull_cursor`, `set_remote_pull_cursor`, `record_sync_v2_conflict_review`, `list_sync_v2_conflict_reviews`, `record_mirror_report`), `SourceAuthority`.
- Produces:
  - `LocalCalendarDB.list_items_for_mirror(self, window_start: str, window_end: str, include_item_ids: Sequence[int] = ()) -> list[CalendarItemRow]`
  - `MIRROR_UUID_METADATA_KEY = "tldw_mirror_uuid"`
  - `CalendarMirrorScope`, `CalendarMirrorOpKind`, `CalendarMirrorConflictKind`, `CalendarMirrorResolution`, `CalendarMirrorOperation`, `CalendarMirrorConflict`, `CalendarMirrorSkipped`, `CalendarMirrorPlan`, `CalendarMirrorJournalStep`, `CalendarMirrorJournal`, `CalendarMirrorApplyResult`
  - `canonical_item_digest(fields: Mapping[str, Any]) -> str`, `canonical_overlay_digest(*, local_tags, links, annotations) -> str`, `canonical_calendar_digest(fields: Mapping[str, Any]) -> str`
  - `CalendarMirrorStore(repo: SyncStateRepository)` with `load_identity_maps`, `bind_identity_once`, `load_baselines`, `save_baselines`, `load_journal`, `save_journal`, `record_conflict`, `list_open_conflicts`, `record_report`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_calendar_mirror_models_and_store.py`**

Cover:
1. `canonical_item_digest`: identical digest for UTC `"Z"` vs `"+00:00"` equivalent timestamps; ignores `metadata["tldw_mirror_uuid"]`, `updated_at`, `id`; changes when `title`/`start_at`/`status`/`location` changes.
2. `canonical_overlay_digest`: order-independent on `local_tags`, `links`, `annotations`; ignores empty-body (`""`, `"   "`) tag-overlay annotation rows; changes when a real annotation, tag, or link is added/removed.
3. `CalendarMirrorJournal.to_dict()` / `from_dict()` exact round-trip including steps, `correlation_uuid`, `conflict_key`, and `payload`.
4. `LocalCalendarDB.list_items_for_mirror`: returns active items inside `[window_start, window_end)` AND soft-deleted (`deleted_at IS NOT NULL`) or out-of-window items explicitly listed in `include_item_ids`, without duplicating rows or altering `SCHEMA_VERSION` (`1`).
5. `CalendarMirrorStore` against real in-memory `SyncStateRepository(":memory:")`:
   - `bind_identity_once` records mapping once; repeated call with same pair is a no-op (zero rows in `sync_conflict_reports`!).
   - `load_identity_maps` reflects superseded `remote_id`/`local_id` replacements saved in `baselines` without returning dead IDs.
   - `save_baselines`/`load_baselines` and `save_journal`/`load_journal` round-trip via `remote_pull_cursors`.
   - `record_conflict` + `list_open_conflicts` persist and update status (`open` → `keep-local`, `accept-remote`, `duplicate-fork`, `defer-later`) in `sync_v2_conflict_reviews`.
   - `record_report` writes `mirror_reports` without modifying `sync_state_repository.py`.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/Calendar/test_calendar_mirror_models_and_store.py -v
```
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `LocalCalendarDB.list_items_for_mirror`, `calendar_mirror_models.py`, and `calendar_mirror_store.py`**

1. In `tldw_chatbook/Calendar_Interop/local_calendar_db.py`, add read-only `list_items_for_mirror(self, window_start: str, window_end: str, include_item_ids: Sequence[int] = ()) -> list[CalendarItemRow]` reusing `_parse_temporal_bound` and returning active window rows plus any chunked `id IN (...)` rows (including soft-deleted rows) deduplicated by `row.id`.
2. Create `tldw_chatbook/Calendar_Interop/calendar_mirror_models.py` with all frozen dataclasses, digest functions, and JSON journal serialization (`to_dict`/`from_dict`).
3. Create `tldw_chatbook/Calendar_Interop/calendar_mirror_store.py` implementing `CalendarMirrorStore` purely over `SyncStateRepository`'s public methods.

- [ ] **Step 4: Run Task 1 tests and ratchet check**

Run:
```bash
pytest Tests/Calendar/test_calendar_mirror_models_and_store.py Tests/Architecture/test_module_size_ratchet.py -k "mirror or sync_state_repository" -q
```
Expected: PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add tldw_chatbook/Calendar_Interop/local_calendar_db.py tldw_chatbook/Calendar_Interop/calendar_mirror_models.py tldw_chatbook/Calendar_Interop/calendar_mirror_store.py Tests/Calendar/test_calendar_mirror_models_and_store.py
git commit -m "feat(calendar): add Sync v2 mirror models, LocalCalendarDB mirror query, and SyncStateRepository store"
```

---

### Task 2: `CalendarMirrorService` (Three-Way Planner, Journaled Crash-Resume Executor, Policy Gate) & Lazy App Wiring

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/calendar_mirror_service.py`
- Modify: `tldw_chatbook/app_calendar_wiring.py:100-150`
- Create: `Tests/Calendar/test_calendar_mirror_service.py`

**Interfaces:**
- Consumes: Task 1's `calendar_mirror_models.py`, `CalendarMirrorStore`, `LocalCalendarDB.list_items_for_mirror`; `LocalCalendarDB` CRUD (`create_calendar`, `create_item`, `update_item`, `soft_delete_item`, `set_actor_local_tags_in_tx`, `list_annotations`, `create_annotation`, `list_links`, `create_link`, `delete_link`, `get_recurrence_in_tx`); `ServerCalendarService` (`list_calendars`, `create_calendar`, `get_agenda`, `create_item`, `update_item`, `delete_item`, `update_local_tags`, `list_annotations`, `create_annotation`, `list_links`, `create_link`, `delete_link`).
- Produces:
  - `CalendarMirrorService(local_service, server_service, sync_state_repo, *, scope_provider, policy_enforcer=None)` with:
    - `async def preview(self, *, window_days: int = 365, now: datetime | None = None) -> CalendarMirrorPlan`
    - `async def apply(self, plan: CalendarMirrorPlan, resolutions: Mapping[str, CalendarMirrorResolution] | None = None) -> CalendarMirrorApplyResult`
    - `def pending_journal(self) -> CalendarMirrorJournal | None`
    - `async def resume_pending_journal(self) -> CalendarMirrorApplyResult`
    - `def list_open_conflicts(self) -> list[dict[str, Any]]`
  - `CalendarServiceWiringMixin.calendar_mirror_service` (lazy property in `app_calendar_wiring.py`).

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_calendar_mirror_service.py`**

Build an in-memory `FakeServerCalendarService` backed by a second `LocalCalendarDB(":memory:")` (faithfully enforcing PR #3019 server constraints: no `get_item`, `/views/agenda` returning `CalendarViewItemResponse` without `updated_at`/`recurrence`, configurable `partial=True`, and optional fault injection hooks for crash simulation!) and test:
1. **Clean bidirectional sync + idempotency:** Local calendar + event + todo + tags + links + annotations AND server calendar + event + tags + links + annotations mirror cleanly in one `preview()` + `apply()`, preserving all existing user `metadata` keys; second `preview()` produces 0 ops and 0 conflicts.
2. **All 3 conflict classes × all 4 resolutions:**
   - `both_modified` resolved with `keep-local`, `accept-remote`, `duplicate-fork` (asserting unmapped `"(Local copy)"` created + remote pulled cleanly), and `defer-later` (zero mutation, remains open in `sync_v2_conflict_reviews`).
   - `local_deleted_remote_modified` resolved with `keep-local` (deletes remote), `accept-remote` (restores local copy & supersedes mapping cleanly), `duplicate-fork` (restores `"(Remote copy)"`), and `defer-later`.
   - `remote_deleted_local_modified` resolved with `keep-local` (re-creates remote & supersedes mapping cleanly), `accept-remote` (soft-deletes local), and `defer-later`.
3. **Partial-window (`partial=True`) & out-of-window delete safety:** Remote missing item when `remote_partial=True` OR when item's anchor falls outside `[window_start, window_end)` does NOT emit `pull_item_delete` and adds an explicit warning.
4. **Ownership & recurrence guardrails:**
   - `provider`-owned CalDAV items (`source_owner="provider"`, `provider_owned=True`) and `linked_projection` items on either side are strictly excluded from ops, counted in `plan.skipped`, and never overwritten or duplicated.
   - Local recurring `tldw` item pushes once with `recurrence` and is marked `recurring_push_only`; subsequent `preview()` skips server recurring occurrences with explicit notice and zero duplicates.
5. **Crash-resume recovery:**
   - Crash *after* remote `POST /items` succeeds but *before* identity mapping commits → `pending_journal()` returns the interrupted journal; `resume_pending_journal()` finds the remote item by `metadata["tldw_mirror_uuid"]`, binds the mapping WITHOUT creating a duplicate, and completes remaining steps cleanly!
   - Crash *mid-batch* after op 1 of 3 → `resume_pending_journal()` skips op 1 (`done`) and applies ops 2–3 cleanly with intact `LocalCalendarDB`.
   - Attempting a fresh `apply()` while a pending journal exists raises `CalendarSyncError` (forcing explicit resume).
6. **Runtime policy enforcement:** With a real `ServicePolicyEnforcer` in `local` mode, `preview()` raises `PolicyDeniedError` (`sync.v2.dry_run.server`); in `server` mode (configured/reachable/authenticated), `preview()` and `apply()` succeed end-to-end without `wrong_source` deadlock!
7. **Cold-boot laziness:** Constructing `TldwCli`-like `CalendarServiceWiringMixin` does not create `tldw_chatbook_calendar.db` or `tldw_chatbook_sync_state.db`.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/Calendar/test_calendar_mirror_service.py -v
```
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `CalendarMirrorService` and lazy `calendar_mirror_service` wiring**

1. Create `tldw_chatbook/Calendar_Interop/calendar_mirror_service.py` implementing:
   - Policy enforcement (`sync.v2.dry_run.server` on `preview`, `sync.v2.push.server` on `apply`/`resume_pending_journal`).
   - Direct local owner-store access via `self._local_db()` (`local_service.db`) + remote calls via `self._server_service`.
   - Full three-way planner (`preview`), overlay sync (tags, links diff, append-only non-empty annotations), journaled crash-resumable executor (`apply`, `pending_journal`, `resume_pending_journal`), dynamic calendar ID map resolution across calendar+item creates in the same run, and `tldw_mirror_uuid` deduplication on resumed `in_progress` creates.
2. Update `tldw_chatbook/app_calendar_wiring.py` with lazy `_calendar_mirror_service: Any = None` and `@property def calendar_mirror_service(self) -> Any` (respecting `app_string_lookup_census.py` and zero cold-boot DB creation).

- [ ] **Step 4: Run Task 2 tests & boot/census guardrails**

Run:
```bash
pytest Tests/Calendar/test_calendar_mirror_service.py Tests/Calendar/test_calendar_app_wiring.py Tests/App/test_boot_no_feature_db_files.py Tests/Architecture/test_app_string_lookup_census.py -q
```
Expected: PASS.

- [ ] **Step 5: Commit Task 2**

```bash
git add tldw_chatbook/Calendar_Interop/calendar_mirror_service.py tldw_chatbook/app_calendar_wiring.py Tests/Calendar/test_calendar_mirror_service.py
git commit -m "feat(calendar): add CalendarMirrorService with 3-way sync, conflict review, and crash-resume journal"
```

---

### Task 3: `CalendarMirrorModal`, `CalendarScreen` `M` Binding, `$ds-*` CSS Tokens & Full Guardrail Verification

**Files:**
- Create: `tldw_chatbook/UI/Calendar/calendar_mirror_modal.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py:125-140, 480-542`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_view.py:566-638`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_ops.py` (add `open_mirror_modal` helper)
- Modify: `tldw_chatbook/css/features/_calendar.tcss` (+ rebuild CSS bundles via `python tldw_chatbook/css/build_css.py`)
- Create: `Tests/UI/test_calendar_mirror_modal.py`

**Interfaces:**
- Consumes: `CalendarMirrorService` (`preview`, `apply`, `pending_journal`, `resume_pending_journal`), `CalendarMirrorPlan`, `CalendarMirrorConflict`, `CalendarMirrorResolution`, `CalendarMirrorApplyResult` (Task 2).
- Produces:
  - `CalendarMirrorModal(ModalScreen[bool])`
  - `CalendarScreen.action_open_mirror_modal()` bound to `Binding("M", "open_mirror_modal", "Mirror")`, gated by `check_action`.

- [ ] **Step 1: Write failing UI & guardrail tests in `Tests/UI/test_calendar_mirror_modal.py`**

Cover:
1. `CalendarScreen` `M` binding: `check_action("open_mirror_modal", ())` returns `False` when server is unconfigured and `True` when configured; zero new top-level imports in `calendar_screen.py`.
2. `CalendarMirrorModal` preview & apply flow: displays creates/updates/deletes/skipped counts and warnings; renders `[red]Board [Sync][/red]` literally (`markup=False` / `rich.text.Text`); Apply executes `apply(plan, resolutions)` and dismisses `True`.
3. Conflict resolution UX: conflicts default to `"defer-later"` (never silently overwriting!); cycling/selecting `"keep-local"` / `"accept-remote"` / `"duplicate-fork"` passes exact resolution map to `apply()`.
4. Crash-resume banner: when `pending_journal()` is non-None, modal renders `"Resume Interrupted Sync"` banner/button and invokes `resume_pending_journal()` cleanly.
5. Local-mode / policy-denied graceful notice: when `preview()` raises `PolicyDeniedError(reason_code="wrong_source")`, modal renders a clear non-crashing notice (`Switch to Server mode (s) to mirror with companion server.`) and keeps Apply disabled.
6. AST guard: parses `calendar_mirror_modal.py`, `calendar_mirror_service.py`, `calendar_mirror_store.py`, and `calendar_mirror_models.py` asserting zero `set_interval` calls.

- [ ] **Step 2: Run tests to verify failure**

Run:
```bash
pytest Tests/UI/test_calendar_mirror_modal.py -v
```
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `CalendarMirrorModal`, `CalendarScreen` wiring, and `$ds-*` CSS rules**

1. Create `tldw_chatbook/UI/Calendar/calendar_mirror_modal.py` (`CalendarMirrorModal(ModalScreen[bool])`) with preview summary, warnings, resume banner, per-conflict selector defaulting to `"defer-later"`, `Refresh Preview` / `Apply` / `Close` buttons, `markup=False` on all `Static` widgets, `rich.text.Text` on conflict/item labels, and redacted error copy (never interpolating raw `str(exc)`).
2. Add `Binding("M", "open_mirror_modal", "Mirror")` to `CalendarScreen.BINDINGS`, gate `"open_mirror_modal"` in `calendar_screen_view.py::check_action`, and implement `action_open_mirror_modal` delegating to `calendar_screen_ops.open_mirror_modal(self)` (which function-locally imports `CalendarMirrorModal`, zero new top-level imports in `calendar_screen.py`).
3. Add `$ds-*` modal styling rules to `tldw_chatbook/css/features/_calendar.tcss` (reusing existing `$ds-*` tokens from `_variables.tcss`) and rebuild CSS bundles via `python tldw_chatbook/css/build_css.py`.

- [ ] **Step 4: Run full targeted & guardrail verification suite**

Run:
```bash
pytest Tests/Calendar/test_calendar_mirror_models_and_store.py Tests/Calendar/test_calendar_mirror_service.py Tests/UI/test_calendar_mirror_modal.py Tests/UI/test_calendar_screen.py Tests/Calendar/test_calendar_app_wiring.py Tests/App/test_boot_no_feature_db_files.py Tests/Performance/test_screen_preimport_payload_budget.py Tests/Architecture/test_module_size_ratchet.py -k "mirror or calendar or sync_state_repository or boot or preimport or calendar_screen" -q
pytest Tests/Architecture/test_app_string_lookup_census.py Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py -q
python scripts/check_adr_numbers.py
python scripts/check_persistent_diagnostic_inventory.py
python scripts/check_timestamp_writers.py
python Tests/lint/ruff_gate.py
python Tests/lint/mypy_gate.py
```
Expected: ALL PASS with zero regressions.

- [ ] **Step 5: Commit Task 3**

```bash
git add tldw_chatbook/UI/Calendar/calendar_mirror_modal.py tldw_chatbook/UI/Calendar/calendar_screen.py tldw_chatbook/UI/Calendar/calendar_screen_view.py tldw_chatbook/UI/Calendar/calendar_screen_ops.py tldw_chatbook/css/features/_calendar.tcss tldw_chatbook/css/screen_feature_calendar.tcss Tests/UI/test_calendar_mirror_modal.py
git commit -m "feat(calendar): add CalendarMirrorModal UI and F11 Calendar M binding (TASK-47973, ADR-417)"
```
