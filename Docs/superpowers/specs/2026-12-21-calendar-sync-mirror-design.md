# Calendar Sync v2 Local↔Server Mirroring — Design Spec

- **Task:** `TASK-47973` (Calendar: Sync v2 local-server mirroring)
- **Date:** 2026-12-21
- **Status:** Approved
- **Governing ADR:** `backlog/decisions/417-calendar-local-server-sync-mirroring.md` (extends `backlog/decisions/386-calendar-local-server-interop-and-screen.md`)

```text
ADR required: yes
ADR path: backlog/decisions/417-calendar-local-server-sync-mirroring.md
Reason: Defines the Calendar local↔server sync contract, identity mapping, review-first conflict policy, journaled crash-resume durability, and ownership boundaries (TASK-47973 AC #1).
```

---

## 1. Goal & Scope

Deliver explicit, review-first, crash-resumable bidirectional mirroring between `calendar.local` (`LocalCalendarService`) and companion `tldw_server` `/api/v1/calendar/*` (`ServerCalendarService`), surfaced through a dedicated `CalendarMirrorModal` (`M` on F11 Calendar) and persisted in `SyncStateRepository` (`tldw_chatbook_sync_state.db`).

### In Scope
- `tldw`-owned calendars (`GET`/`POST /calendars`) and non-recurring `tldw`-owned events and dated todos over a configurable 365-day window (default `now - 30d` to `now + 335d`).
- Overlays on mirrored items: `local_tags` (`PUT /items/{id}/local-tags`), canonical links (`GET`/`POST`/`DELETE /items/{id}/links`), and append-only annotations (`GET`/`POST /items/{id}/annotations`).
- Safe one-time push for local recurring `tldw` series (`POST /items` with `recurrence`) marked `recurring_push_only`; explicit preview skip notices for server-side recurring occurrences.
- Strict exclusion of `provider`-owned CalDAV items and `linked_projection` Scheduled Tasks.
- Three-way digest reconciliation (`local`, `baseline`, `remote`) with explicit preview before apply, `partial=True` & out-of-window delete suppression, conflict persistence in `sync_v2_conflict_reviews` (`keep-local`, `accept-remote`, `duplicate-fork`, `defer-later`), and durable journaled crash-resume with `metadata["tldw_mirror_uuid"]` deduplication.
- Lazy `CalendarMirrorModal` UI on F11 Calendar (`M` keybinding) with preview, resume banner, per-conflict selector, and explicit Apply.

### Out of Scope
- Modifying `LocalCalendarDB` schema, `SyncStateRepository` (`sync_state_repository.py`), `calendar_sync_view.py`, or `calendar_screen_sync_ops.py` (stays collision-free with PR #4315).
- Background repeating sync polling timers on CalendarScreen (explicit user-triggered preview/apply only; zero `set_interval`).
- Server-side recurring `rrule` pulls or calendar rename/delete mirroring (blocked on `tldw_server` endpoints not present in PR #3019).

---

## 2. Architecture & Module Specifications

### 2.1 Pure Models & Canonical Digests (`tldw_chatbook/Calendar_Interop/calendar_mirror_models.py`)

Stdlib-only module defining immutable dataclasses and deterministic SHA-256 digest functions:

- **`CalendarMirrorScope` (frozen dataclass):**
  - `server_profile_id: str` (non-empty)
  - `authenticated_principal_id: str | None`
  - `workspace_scope: str | None = None`
  - `source_authority: SourceAuthority = "server"` (`Literal["local", "server"]`)
- **`CalendarMirrorOpKind` (Literal):**
  - `"push_calendar_create"`, `"pull_calendar_create"`
  - `"push_item_create"`, `"pull_item_create"`
  - `"push_item_update"`, `"pull_item_update"`
  - `"push_item_delete"`, `"pull_item_delete"`
  - `"advance_baseline"`
  - `"resolve_duplicate_fork"` (creates a fresh unmapped counterpart copy for `"duplicate-fork"` resolution and re-syncs the mapped pair to remote)
- **`CalendarMirrorConflictKind` (Literal):**
  - `"both_modified"`, `"local_deleted_remote_modified"`, `"remote_deleted_local_modified"`
- **`CalendarMirrorResolution` (Literal):**
  - `"keep-local"`, `"accept-remote"`, `"duplicate-fork"`, `"defer-later"`
- **`CalendarMirrorOperation` (frozen dataclass):**
  - `op_id: str`, `op_kind: CalendarMirrorOpKind`, `entity_type: Literal["calendar", "item"]`, `local_id: int | None`, `remote_id: int | None`, `local_calendar_id: int | None`, `remote_calendar_id: int | None`, `title: str`, `summary: str`, `correlation_uuid: str | None = None`, `conflict_key: str | None = None`, `payload: dict[str, Any]` (JSON-serializable snapshot for durable journal execution).
- **`CalendarMirrorConflict` (frozen dataclass):**
  - `conflict_key: str`, `kind: CalendarMirrorConflictKind`, `entity_type: Literal["item"]`, `local_id: int | None`, `remote_id: int | None`, `item_label: str`, `cause: str`, `local_summary: str`, `remote_summary: str`, `local_digest: str | None`, `remote_digest: str | None`, `baseline_digest: str | None`, `local_payload: dict[str, Any] | None`, `remote_payload: dict[str, Any] | None`.
- **`CalendarMirrorSkipped` (frozen dataclass):**
  - `entity_type: Literal["calendar", "item"]`, `side: Literal["local", "remote"]`, `entity_id: str`, `title: str`, `reason: str`.
- **`CalendarMirrorPlan` (frozen dataclass):**
  - `plan_id: str`, `scope: CalendarMirrorScope`, `window_start: str`, `window_end: str`, `remote_partial: bool`, `operations: tuple[CalendarMirrorOperation, ...]`, `conflicts: tuple[CalendarMirrorConflict, ...]`, `skipped: tuple[CalendarMirrorSkipped, ...]`, `warnings: tuple[str, ...]`, `has_pending_journal: bool`.
- **`CalendarMirrorJournalStep` & `CalendarMirrorJournal` (frozen dataclasses)** with `to_dict()` / `from_dict()` JSON round-tripping:
  - `run_id: str`, `scope: CalendarMirrorScope`, `window_start: str`, `window_end: str`, `status: Literal["running", "completed", "failed"]`, `started_at: str`, `updated_at: str`, `steps: tuple[CalendarMirrorJournalStep, ...]`.
- **`CalendarMirrorApplyResult` (frozen dataclass):**
  - `run_id: str`, `applied_count: int`, `skipped_count: int`, `resolved_conflicts: int`, `deferred_conflicts: int`, `warnings: tuple[str, ...]`, `errors: tuple[str, ...]`, `resumed: bool`.
- **Canonical digest helpers:**
  - `MIRROR_UUID_METADATA_KEY = "tldw_mirror_uuid"`
  - `canonical_item_digest(fields: Mapping[str, Any]) -> str`: deterministic SHA-256 over normalized `(kind, title, description or "", location or "", normalized_start_at, normalized_end_at, normalized_due_at, bool(all_day), status)` (normalizing ISO timestamps to UTC when tz-aware and explicitly stripping `MIRROR_UUID_METADATA_KEY` and volatile fields).
  - `canonical_overlay_digest(*, local_tags, links, annotations) -> str`: deterministic SHA-256 over sorted unique trimmed `local_tags`, sorted canonical link tuples `(target_type, target_id, label or "", url or "")`, and sorted canonical annotation tuples `(body.strip(), tuple(sorted(tags)))` **ignoring any empty-body (`not (body or "").strip()`) actor-local tag-overlay rows**.
  - `canonical_calendar_digest(fields: Mapping[str, Any]) -> str`: deterministic SHA-256 over `(name, description or "", color or "", timezone, visibility)`.

### 2.2 Persistence Adapter (`tldw_chatbook/Calendar_Interop/calendar_mirror_store.py`)

Wraps `SyncStateRepository` (never modifying `sync_state_repository.py`):

- `DOMAIN = "calendar"`
- `BASELINES_CURSOR_COLLECTION = "calendar_mirror_baselines"`
- `JOURNAL_CURSOR_COLLECTION = "calendar_mirror_journal"`
- `CONFLICT_DATASET_ID = "calendar.local_server_mirror"`
- Methods:
  - `load_identity_maps(scope) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, int]]]`: merges `list_identity_mappings(domain="calendar", ...)` with active live pairs in `calendar_mirror_baselines` (where an explicit conflict-resolution re-create/restore supersedes an earlier deleted remote/local ID without leaving stale dead IDs active).
  - `bind_identity_once(scope, entity_type, local_id, remote_id, details=None)`: checks existing mappings first; calls `record_identity_mapping(..., mapping_status="mapped")` **only** when neither `local_id` nor `remote_id` already has a mapping row (preventing duplicate-insert false identity conflicts in `sync_conflict_reports`), while `save_baselines(...)` records the active live pair (including any superseded-ID replacement after conflict resolution).
  - `load_baselines(scope) -> dict[str, dict[str, Any]]` / `save_baselines(scope, baselines)`: reads/writes JSON in `remote_pull_cursors` (`remote_collection=BASELINES_CURSOR_COLLECTION`).
  - `load_journal(scope) -> CalendarMirrorJournal | None` / `save_journal(scope, journal)`: reads/writes JSON in `remote_pull_cursors` (`remote_collection=JOURNAL_CURSOR_COLLECTION`).
  - `record_conflict(scope, conflict, resolution_status="open")` & `list_open_conflicts(scope)`: uses `record_sync_v2_conflict_review` / `list_sync_v2_conflict_reviews(domain="calendar", ...)`.
  - `record_report(scope, *, dry_run: bool, payload: Mapping[str, Any])`: calls `record_mirror_report(domain="calendar", ...)`.

### 2.3 Reconciliation & Execution Engine (`tldw_chatbook/Calendar_Interop/calendar_mirror_service.py`)

`CalendarMirrorService(local_service, server_service, sync_state_repo, *, scope_provider, policy_enforcer=None)`:

0. **Runtime policy boundary (`ServicePolicyEnforcer`, matching `Sync_Interop` / ADR-377):**
   - `preview()` enforces `sync.v2.dry_run.server`; `apply()` and `resume_pending_journal()` enforce `sync.v2.push.server` (requiring `active_source == "server"` + configured/reachable/authenticated server — never bypassing `ServicePolicyEnforcer`).
   - All local reads/writes operate directly on `local_service.db` (`LocalCalendarDB`, the owner store) so `*.local` policy checks never deadlock with `active_source == "server"`, while remote `/api/v1/calendar/*` calls go through `server_service` (which passes `calendar.*.server`).
   - Add a read-only `LocalCalendarDB.list_items_for_mirror(window_start, window_end, include_item_ids=()) -> list[CalendarItemRow]` query (zero schema changes) returning both active items in window AND all mapped `include_item_ids` (even when `deleted_at IS NOT NULL` or shifted outside the window).

1. **`async def preview(self, *, window_days: int = 365, now: datetime | None = None) -> CalendarMirrorPlan`:**
   - Enforces `sync.v2.dry_run.server` (when `policy_enforcer` is wired); resolves `CalendarMirrorScope`; verifies server is configured.
   - Clamps `window_days` to `[1, 365]` (strictly within server's 370-day ceiling), computing `window_start = now_utc - timedelta(days=min(30, window_days // 2))` and `window_end = window_start + timedelta(days=window_days)`.
   - Loads local calendars (`include_archived=True`) & local raw items via `LocalCalendarDB.list_items_for_mirror(window_start, window_end, include_item_ids=mapped_local_item_ids)` + local overlays (tags, links, non-empty annotations) and recurrences.
   - Loads remote calendars (`list_calendars(include_archived=False)`) & remote agenda (`get_agenda(window_start, window_end, include_scheduled_tasks=False)`), capturing `remote_partial = bool(agenda.partial)`. For non-recurring remote `tldw` items (`source_owner == "tldw"`, `recurrence_id is None`, `calendar_item_id is not None`), loads remote annotations & links (reusing `item.links` when present or `list_links` / `list_annotations`).
   - Filters out `provider`-owned (`source_owner == "provider"` or `provider_owned=True`) and `linked_projection` items on both sides, recording them in `skipped`.
   - Classifies calendars (new local → `push_calendar_create`, new remote → `pull_calendar_create`, already mapped → matched; no rename/delete ops because server lacks `PATCH`/`DELETE /calendars/{id}`).
   - Classifies items using the 3-way decision matrix (ADR-417 Section 2):
     - Unmapped local non-recurring `tldw` non-deleted items in window → `push_item_create` (with fresh `correlation_uuid`).
     - Unmapped local recurring `tldw` non-deleted items → `push_item_create` marked `recurring_push_only=True` (with `recurrence` payload).
     - Unmapped remote non-recurring `tldw` items → `pull_item_create` (with fresh `correlation_uuid`).
     - Unmapped remote recurring occurrences (`recurrence_id is not None`) → `skipped` (`"recurring metadata unavailable on server"`).
     - Mapped items marked `recurring_push_only` → `skipped` (`"recurring series already pushed; server pull unsupported"`).
     - Mapped non-recurring items: compare `(local_item_digest, local_overlay_digest)` & `(remote_item_digest, remote_overlay_digest)` against stored `baseline`:
       - Exact match → no-op.
       - Convergent equal change → `advance_baseline`.
       - One side changed → `push_item_update` or `pull_item_update`.
       - Both sides changed divergently → `CalendarMirrorConflict(kind="both_modified")`.
       - Local deleted (`deleted_at is not None`): if remote unchanged → `push_item_delete`; if remote modified → `CalendarMirrorConflict(kind="local_deleted_remote_modified")`; if remote already absent → `advance_baseline` (`deleted=True`).
       - Remote absent from window: if `remote_partial` is `True` or baseline anchor falls outside `[window_start, window_end)` → suppress delete & append warning! Else if local unchanged → `pull_item_delete`; else if local modified → `CalendarMirrorConflict(kind="remote_deleted_local_modified")`.
   - Persists open conflicts in `sync_v2_conflict_reviews` and records a dry-run `mirror_reports` entry.
   - Returns immutable `CalendarMirrorPlan` (including `has_pending_journal = self.pending_journal() is not None`).

2. **`async def apply(self, plan: CalendarMirrorPlan, resolutions: Mapping[str, CalendarMirrorResolution] | None = None) -> CalendarMirrorApplyResult`:**
   - Refuses to start a new run if an incomplete journal already exists (caller should invoke `resume_pending_journal()` first).
   - Converts `plan.operations` + resolved `plan.conflicts` into ordered `CalendarMirrorJournalStep`s:
     - Calendar creates execute BEFORE item creates/updates; `_execute_journal()` resolves parent `remote_calendar_id` / `local_calendar_id` dynamically from the live calendar ID map after each calendar create step (failing dependent item steps cleanly if parent calendar creation failed).
     - Metadata preservation: when stamping `metadata["tldw_mirror_uuid"] = correlation_uuid` on `push_item_create` / `pull_item_create`, merge into existing user metadata (`{**(existing_metadata or {}), MIRROR_UUID_METADATA_KEY: correlation_uuid}`).
     - Conflict resolutions (explicit across all 3 conflict kinds):
       - `"keep-local"`: pushes local state (`both_modified`), deletes remote (`local_deleted_remote_modified`), or re-creates local on server and supersedes old `remote_id` in baselines (`remote_deleted_local_modified`).
       - `"accept-remote"`: pulls remote state (`both_modified`), restores remote as a fresh local item and supersedes old `local_id` in baselines (`local_deleted_remote_modified`), or soft-deletes local (`remote_deleted_local_modified`).
       - `"duplicate-fork"`:
         - `both_modified`: creates an unmapped local duplicate (`title + " (Local copy)"`) with its own `fork_correlation_uuid`, then pulls remote into the mapped local item and advances baseline.
         - `local_deleted_remote_modified`: pulls remote as a fresh unmapped local item (`title + " (Remote copy)"`) and marks the old mapping deleted in baselines.
         - `remote_deleted_local_modified`: re-creates local on server (identical to `"keep-local"` since only local survives).
       - `"defer-later"` (or omitted): keeps conflict row `"open"` / `"defer-later"` in `sync_v2_conflict_reviews` and emits zero mutations for that item.
   - Writes durable journal (`status="running"`) via `store.save_journal(...)` BEFORE executing step 1.
   - Executes `_execute_journal(journal)` step-by-step (marking `in_progress` → executing with `tldw_mirror_uuid` dedup check on resumed creates → binding identity mapping + updating baselines + updating conflict review status → marking `done`).
   - Marks journal `status="completed"`, records apply `mirror_reports` row, and returns `CalendarMirrorApplyResult`.

3. **`def pending_journal(self) -> CalendarMirrorJournal | None`** & **`async def resume_pending_journal(self) -> CalendarMirrorApplyResult`:**
   - Detects any saved journal with `status == "running"` or `"failed"` and incomplete steps.
   - Re-scans destination `tldw_mirror_uuid` tags before retrying any `in_progress` create step so an interrupted `POST /items` or `create_item` never creates duplicates.
   - Completes all remaining steps and marks the journal `completed`.

4. **Overlay synchronization rules (deterministic, idempotent):**
   - `local_tags`: `PUT /items/{id}/local-tags` / `local.update_local_tags(item_id, ...)` with exact canonical tag set of the winning side.
   - `links`: diff by canonical tuple `(target_type, target_id, label or "", url or "")` — create missing links and delete removed links on the destination side.
   - `annotations` (append-only on server, no server `DELETE /annotations`): filter out any empty-body (`not (body or "").strip()`) tag-overlay rows, diff by canonical `(body.strip(), tuple(sorted(tags)))`, and append only missing non-empty annotations to the destination side (never duplicates existing annotations or triggers 422 on empty bodies!).

### 2.4 Lazy App Wiring (`tldw_chatbook/app_calendar_wiring.py`)

- Add lazy `calendar_mirror_service` property on `CalendarServiceWiringMixin`:
  - Lazily imports `CalendarMirrorService` and `SyncStateRepository` ONLY when first accessed.
  - Uses `self.local_calendar_service`, `self.server_calendar_service`, and `self.sync_state_repository` (or lazily constructs `SyncStateRepository(_source_wiring.get_user_data_dir() / "tldw_chatbook_sync_state.db")` if not wired on `self`).
  - Resolves `CalendarMirrorScope` from `server_context_provider` / `runtime_source_state` / `app_config` (safe fallback `"default"` profile ID).
  - Never accesses or creates either DB at `TldwCli.__init__` time.

### 2.5 Dedicated Modal UI (`tldw_chatbook/UI/Calendar/calendar_mirror_modal.py` & `CalendarScreen`)

- **`CalendarScreen` (`calendar_screen.py`, `calendar_screen_view.py`, `calendar_screen_ops.py`):**
  - Add `Binding("M", "open_mirror_modal", "Mirror")` (ADR-299 safe: single-letter, non-terminal-convention, gated truthfully in `check_action`: returns `True` only when `screen._is_server_configured()`).
  - `action_open_mirror_modal` function-locally imports `CalendarMirrorModal` (0 new top-level imports in `calendar_screen.py`) and pushes it with `on_dismiss` triggering `screen.refresh_calendar()` if changes were applied.
- **`CalendarMirrorModal(ModalScreen[bool])`:**
  - Header (`Static`, `markup=False`): `"Calendar Sync Mirror (Local <-> Server)"`.
  - Resume banner (shown only when `pending_journal()` exists) with `"Resume Interrupted Sync"` button.
  - Preview summary (`Static`, `markup=False`): counts of creates, updates, deletes, skipped (provider/projection/recurring), conflicts, and partial-window warnings.
  - Scrollable preview & conflict list: each item/conflict label rendered with `markup=False` / `rich.text.Text(...)`; each conflict row has a `Select` / cycle button for `Keep Local` / `Accept Remote` / `Duplicate Both` / `Defer` (default `"defer-later"` so accidental Apply never silently overwrites a conflict!).
  - Action bar: `Refresh Preview`, `Apply` (disabled while loading or when nothing actionable is selected), `Close` (`Escape`).
  - CSS rules added to `tldw_chatbook/css/features/_calendar.tcss` using exclusively `$ds-*` tokens from `_variables.tcss`, rebuilt via `python tldw_chatbook/css/build_css.py`.
  - Zero edits to `calendar_sync_view.py` or `calendar_screen_sync_ops.py`.

---

## 3. Verification & Acceptance Criteria Traceability

| AC | Verification |
|---|---|
| **AC #1** (ADR defining contract, identity mapping, review-first conflict policy, durability, ownership) | `backlog/decisions/417-calendar-local-server-sync-mirroring.md` + `scripts/check_adr_numbers.py` |
| **AC #2** (Explicit reconciliation previewing additions, updates, deletes, and both-sides-changed conflicts before apply) | `Tests/Calendar/test_calendar_mirror_service.py` + `Tests/UI/test_calendar_mirror_modal.py` |
| **AC #3** (Provider-owned & linked projections never overwrite/duplicate; interrupted applies resume safely without corrupting `LocalCalendarDB`) | `Tests/Calendar/test_calendar_mirror_service.py` (provider/projection exclusion tests + crash-before-mapping `tldw_mirror_uuid` dedup + mid-batch crash-resume tests) |
| **AC #4** (Automated tests covering clean bidirectional sync, conflicts & resolutions, idempotent re-runs, crash-resume recovery) | `Tests/Calendar/test_calendar_mirror_service.py`, `Tests/UI/test_calendar_mirror_modal.py`, `Tests/App/test_boot_no_feature_db_files.py`, `Tests/Performance/test_screen_preimport_payload_budget.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Architecture/test_app_string_lookup_census.py`, `Tests/UI/test_design_token_governance.py`, `Tests/UI/test_css_bundle_sync_guard.py`, `ruff_gate.py`, `mypy_gate.py` |
