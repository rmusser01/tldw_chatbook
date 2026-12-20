# Calendar Local-Mode Read-Only CalDAV Import Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement guarded read-only CalDAV calendar import in Chatbook's `local` Calendar mode (`TASK-47970`), including DB v1→v2 migration, fail-closed OS keyring credential storage, full ADR-126 Backup/Recovery `include`/`exclude` support, `runtime_policy` `SEPARATED_SOURCES` promotion, and local-mode `CalendarSyncView` + opt-in overdue sync-on-open.

**Architecture:** Isolate security-sensitive concerns into four pure, lazily-imported modules under `tldw_chatbook/Calendar_Interop/` (`caldav_egress.py`, `caldav_credentials.py`, `caldav_protocol.py`, `local_caldav_sync.py`) behind `LocalCalendarService` and `CalendarScopeService`, backed by `LocalCalendarDB` (`SCHEMA_VERSION = 2`) and wired cleanly into `Backup_Recovery` and `UI/Calendar/`.

**Tech Stack:** Python ≥3.12, SQLite (`SQLiteStoreKernel`), `httpx`, `defusedxml`, `keyring`, `pydantic`, Textual 8.x, `pytest` + `pytest-asyncio`.

**Spec:** `Docs/superpowers/specs/2026-12-20-calendar-local-caldav-design.md`

**ADR:**
```text
ADR required: yes
ADR path: backlog/decisions/414-calendar-local-caldav-import.md
Reason: Schema migration v1→v2 on calendar.local, fail-closed OS keyring credential storage and ADR-126 Backup/Recovery include/exclude policy, CalDAV SSRF/egress policy, and runtime_policy calendar_external_sync transition from REMOTE_ONLY_SOURCES to SEPARATED_SOURCES.
```

## Global Constraints

- **Zero new dependencies:** Use only stdlib and existing core dependencies (`httpx`, `defusedxml`, `keyring`, `pydantic`, `zoneinfo`).
- **Zero startup cost / zero startup DB creation:** No CalDAV or DB imports at app boot; `tldw_chatbook_calendar.db` is created only on first Calendar use.
- **ADR-097 lazy screen budget:** Keep `UI/Calendar/calendar_screen.py` slim; keep new UI flows in lazily imported `calendar_screen_sync_ops.py` / `calendar_screen_ops.py` / `calendar_screen_runtime.py`.
- **ADR-126 Backup & Recovery:** Zero plaintext CalDAV secrets in SQLite, config, logs, or UI. `exclude` mode strips `secret_ref` to `recovery:setup_required` and sanitizes `server_url`; `include` mode captures active keyring entries, validates archived DB refs on restore, remaps on live restore, and retains without touching host keyring under `isolated=True`.
- **ADR-150 / ADR-161 / ADR-299:** Use only `$ds-*` tokens/canonical CSS classes; zero repeating timers in `CalendarScreen`; truthful footer hints and `SafeModalDismissMixin`.
- **Read-only CalDAV invariant:** Only `OPTIONS`, `PROPFIND`, `REPORT`, and `GET` verbs are permitted; mutating HTTP methods are unconditionally rejected.
- **Testing policy:** Run targeted tests for touched modules and governance gates; never run a full repo pytest sweep unless the user asks.

---

### Task 1: Guarded CalDAV Egress & SSRF Client (`caldav_egress.py`)

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/caldav_egress.py`
- Test: `Tests/Calendar/test_caldav_egress.py`

**Interfaces:**
- Consumes: `tldw_chatbook.Utils.egress` (`METADATA_HOSTNAMES`, `_classify_ip`, `_config_allowed_hosts`, `_hop_headers`, `_resolve`, `_StickyOriginPolicy`, `log_origin`, `strip_cross_origin_request_headers`), `tldw_chatbook.Calendar_Interop.errors` (`CalendarSyncError`, `CalendarValidationError`).
- Produces:
  - `ALLOWED_CALDAV_METHODS: frozenset[str]` (`OPTIONS`, `PROPFIND`, `REPORT`, `GET`)
  - `MAX_CALDAV_REDIRECTS: int = 5`
  - `MAX_CALDAV_RESPONSE_BYTES: int = 5 * 1024 * 1024`
  - `CalDavResponse(status_code: int, headers: Mapping[str, str], content: bytes, final_url: str)`
  - `is_http_allowed_for_caldav_url(url: str) -> bool`
  - `validate_caldav_url(url: str, *, is_redirect: bool = False, initial_ip_class: str | None = None, resolver: Callable[[str], list[str]] | None = None) -> tuple[str, str]` (returns `(normalized_url, resolved_ip_class)`)
  - `caldav_request(method: str, url: str, *, client: httpx.Client, headers: Mapping[str, str] | None = None, content: bytes | str | None = None, auth: httpx.Auth | tuple[str, str] | None = None, max_bytes: int = MAX_CALDAV_RESPONSE_BYTES, max_redirects: int = MAX_CALDAV_REDIRECTS, resolver: Callable[[str], list[str]] | None = None) -> CalDavResponse`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_caldav_egress.py`**

Cover:
1. HTTPS public URL passes (`validate_caldav_url` returns `(url, "public")`).
2. HTTPS RFC1918 LAN URL (`https://192.168.1.10/dav/`) passes on initial hop (`resolved_ip_class="private"`).
3. Plain HTTP URL rejected by default (`CalendarValidationError` / `CalendarSyncError`), allowed when host is in `[web_security] allowed_hosts`.
4. Loopback (`https://127.0.0.1/dav/`, `https://localhost/dav/`) rejected by default, allowed when host is in `[web_security] allowed_hosts`.
5. Cloud metadata (`https://169.254.169.254/latest/`, `https://metadata.google.internal/`, IPv6 `fd00:ec2::254`) and link-local unconditionally blocked even if host is in `allowed_hosts`.
6. Embedded URL credentials (`https://alice:secret@caldav.example.com/dav/`) rejected, and error string never contains `"secret"`.
7. Mutating HTTP methods (`PUT`, `POST`, `DELETE`, `MKCALENDAR`) rejected with `CalendarValidationError`.
8. Redirect from public HTTPS → private IP (`192.168.1.5`) or loopback (`127.0.0.1`) blocked.
9. Redirect from HTTPS → HTTP downgrade blocked.
10. Cross-origin redirect strips `Authorization` and `Cookie` headers (and passes `auth=None`) and refuses to forward non-empty `PROPFIND`/`REPORT` body cross-origin.
11. Response exceeding `max_bytes` aborts streaming with `CalendarSyncError` without loading unbounded memory.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_egress.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'tldw_chatbook.Calendar_Interop.caldav_egress'`)

- [ ] **Step 3: Implement `tldw_chatbook/Calendar_Interop/caldav_egress.py`**

Implement `validate_caldav_url`, `is_http_allowed_for_caldav_url`, `CalDavResponse`, and `caldav_request` using `httpx.Client` (`follow_redirects=False`, streaming `iter_bytes()`, explicit timeout defaults `(5.0, 15.0, 10.0, 5.0)`, `_StickyOriginPolicy`, `strip_cross_origin_request_headers`, and `log_origin` redaction on every error).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_egress.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/caldav_egress.py Tests/Calendar/test_caldav_egress.py
git commit -m "feat(calendar): add guarded CalDAV egress and SSRF request helper"
```

---

### Task 2: Fail-Closed OS Keyring Credential Store (`caldav_credentials.py`)

**Files:**
- Modify: `tldw_chatbook/Calendar_Interop/errors.py`
- Create: `tldw_chatbook/Calendar_Interop/caldav_credentials.py`
- Test: `Tests/Calendar/test_caldav_credentials.py`

**Interfaces:**
- Consumes: `tldw_chatbook.runtime_policy.server_credentials` (`_INSECURE_KEYRING_MODULE_PARTS`, `_SECURE_KEYRING_MODULE_PARTS`, `RECOVERY_SETUP_REQUIRED`).
- Produces:
  - `CalendarCredentialStoreError(CalendarSyncError)` with `reason_code = "credential_store_unavailable"`
  - `CALENDAR_CALDAV_KEYRING_SERVICE = "tldw_chatbook.calendar.caldav"`
  - `CALDAV_SECRET_REF_PATTERN: re.Pattern[str]` (`^caldav:(?:recovery_)?[0-9a-f]{32}$`)
  - `CalDavSecret(auth_type: Literal["basic", "bearer", "none"], username: str | None = None, secret: str | None = None)` with masked `__repr__` and `build_auth_headers() -> dict[str, str]`
  - `CalDavCredentialStore` with:
    - `store_credentials(*, username: str | None = None, password: str | None = None, token: str | None = None, existing_ref: str | None = None) -> str | None`
    - `load_credentials(secret_ref: str | None) -> CalDavSecret | None`
    - `delete_credentials(secret_ref: str | None) -> None`
    - `is_valid_ref(secret_ref: str | None) -> bool`
  - `build_default_caldav_credential_store() -> CalDavCredentialStore`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_caldav_credentials.py`**

Cover:
1. Store/load/delete round-trip with Basic (`username` + `password`) and Bearer (`token`) secrets using an injected in-memory keyring backend.
2. `store_credentials` with neither password nor token returns `None` without touching keyring.
3. `existing_ref` rotation overwrites or replaces cleanly without leaking old secret.
4. Insecure keyring backends (`fail`, `null`, `plaintext`, `file`) fail closed with `CalendarCredentialStoreError` (`reason_code == "credential_store_unavailable"`).
5. Keyring backend raising an exception containing secret text is caught and re-raised as `CalendarCredentialStoreError` with redacted opaque message (never leaking secret text).
6. `CalDavSecret.__repr__` masks `secret` as `"***"`.
7. `load_credentials(RECOVERY_SETUP_REQUIRED)` returns `None`; invalid/tampered `secret_ref` raises `CalendarValidationError`.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_credentials.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `CalendarCredentialStoreError` and `caldav_credentials.py`**

Add `CalendarCredentialStoreError` to `errors.py` and implement `caldav_credentials.py` with strict backend validation, opaque JSON payload serialization, and redaction.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_credentials.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/errors.py tldw_chatbook/Calendar_Interop/caldav_credentials.py Tests/Calendar/test_caldav_credentials.py
git commit -m "feat(calendar): add fail-closed OS keyring store for local CalDAV credentials"
```

---

### Task 3: Pure WebDAV/CalDAV Client & Bounded iCalendar Parser (`caldav_protocol.py`)

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/caldav_protocol.py`
- Test: `Tests/Calendar/test_caldav_protocol.py`

**Interfaces:**
- Consumes: `caldav_egress.caldav_request`, `caldav_egress.validate_caldav_url`, `caldav_credentials.CalDavSecret`, `tldw_api.calendar_schemas.ExternalCalendarDiscoveryItem`.
- Produces:
  - `MAX_CALDAV_ITEMS_PER_SYNC = 5000`
  - `CalDavVerifyOutcome(verified: bool, status: str, error: str | None = None, principal_url: str | None = None)`
  - `ParsedCalDavEvent(source_uid: str, title: str, description: str | None, location: str | None, start_at: str | None, end_at: str | None, timezone: str | None, all_day: bool, status: str, source_etag: str | None, source_updated_at: str | None, rrule: str | None, rdate: list[str], exdate: list[str], recurrence_id: str | None, metadata: dict[str, Any])`
  - `CalDavFetchOutcome(ctag: str | None, unchanged: bool, partial: bool, events: list[ParsedCalDavEvent], seen_source_uids: set[str], skipped_count: int, warnings: list[str])`
  - `parse_ics_vevents(ics_text: str, *, default_timezone: str = "UTC", source_etag: str | None = None) -> tuple[list[ParsedCalDavEvent], list[str]]`
  - `verify_caldav_account(server_url: str, secret: CalDavSecret | None, *, client: httpx.Client | None = None, resolver=None) -> CalDavVerifyOutcome`
  - `discover_caldav_calendars(server_url: str, secret: CalDavSecret | None, *, client: httpx.Client | None = None, resolver=None) -> list[ExternalCalendarDiscoveryItem]`
  - `fetch_caldav_calendar_events(calendar_url: str, secret: CalDavSecret | None, *, window_start: datetime, window_end: datetime, default_timezone: str = "UTC", known_ctag: str | None = None, known_etags: Mapping[str, str | None] | None = None, force_full_scan: bool = False, client: httpx.Client | None = None, resolver=None) -> CalDavFetchOutcome`

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_caldav_protocol.py`**

Cover:
1. XXE / DTD / entity expansion payload in WebDAV XML rejected by `defusedxml` (raises `CalendarSyncError`).
2. `verify_caldav_account`: 207 multistatus succeeds; 401/403 returns `verified=False, status="auth_failed"`; 405 falls back to `OPTIONS`.
3. `discover_caldav_calendars`: full 3-step `PROPFIND` (`current-user-principal` → `calendar-home-set` → collections); filters out `VTODO`-only collections; includes collections advertising `VEVENT` or omitting `supported-calendar-component-set`; direct calendar collection URL fast-path works.
4. `fetch_caldav_calendar_events`:
   - `getctag` unchanged with `force_full_scan=False` returns `unchanged=True` without issuing `REPORT`.
   - `REPORT calendar-query` parses returned `VEVENT`s + `getetag`.
   - Fallback to `PROPFIND` Depth 1 (`getetag`) + `REPORT calendar-multiget` skips unchanged hrefs when `known_etags` match.
   - `MAX_CALDAV_ITEMS_PER_SYNC` truncation sets `partial=True`.
5. `parse_ics_vevents`:
   - Folded lines (CRLF + space/tab), escaped `\,`, `\;`, `\n`, `\\`.
   - `VTIMEZONE` + `TZID` conversion, UTC `Z`, floating timestamps (uses `default_timezone`), `VALUE=DATE` all-day events (single-day and multi-day exclusive `DTEND`), `DURATION` (`PT1H30M`, `P1D`).
   - `RRULE`, `RDATE`, `EXDATE` extraction.
   - `RECURRENCE-ID` override gets distinct `source_uid = f"{uid}::recurrence::{rec_id}"`.
   - Nested `VALARM` block's `SUMMARY`/`DESCRIPTION` does NOT overwrite `VEVENT` fields.
   - Malformed `VEVENT` (missing `UID` or unparseable `DTSTART`) is skipped with warning while sibling valid `VEVENT`s succeed.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_protocol.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `tldw_chatbook/Calendar_Interop/caldav_protocol.py`**

Implement WebDAV XML builders/parsers (using `defusedxml.ElementTree`), discovery/verify/fetch orchestration via `caldav_egress.caldav_request`, and the bounded RFC 5545 `VEVENT`/`VTIMEZONE` parser.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_caldav_protocol.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/caldav_protocol.py Tests/Calendar/test_caldav_protocol.py
git commit -m "feat(calendar): add pure WebDAV/CalDAV client and bounded VEVENT parser"
```

---

### Task 4: `LocalCalendarDB` Schema Migration v1 → v2 & Recovery Schema (`local_calendar_db.py`, `recovery.py`)

**Files:**
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_db.py`
- Modify: `tldw_chatbook/Calendar_Interop/recovery.py`
- Test: `Tests/Calendar/test_local_caldav_db_and_recovery.py`

**Interfaces:**
- Consumes: `LocalCalendarDB` (`SQLiteStoreKernel`), `Calendar_Interop/recovery.py`.
- Produces:
  - `SCHEMA_VERSION = 2` in `local_calendar_db.py`
  - Typed rows: `ExternalCalendarAccountRow`, `ExternalCalendarBindingRow`, `CalendarSyncEventRow`
  - DB methods on `LocalCalendarDB`:
    - `create_external_account(...)`, `get_external_account(...)`, `list_external_accounts(...)`, `update_external_account(...)`, `revoke_external_account(...)`, `soft_delete_external_account(...)`
    - `create_external_binding(...)`, `get_external_binding(...)`, `list_external_bindings(...)`, `list_due_external_bindings(now_iso: str)`, `update_external_binding(...)`, `soft_delete_external_binding(...)`
    - `record_sync_event(...)`, `list_sync_events(binding_id: int, limit: int = 50)`
    - `upsert_provider_item(...)` (preserves user-owned `local_tags`, `calendar_annotations`, `calendar_links`, updates `calendar_recurrences` when `rrule`/`rdate`/`exdate` present, clears `remote_deleted_at`)
    - `tombstone_missing_provider_items(binding_id: int, seen_source_uids: set[str], *, window_start: str, window_end: str, now_iso: str) -> int`
    - `list_binding_item_etags(binding_id: int) -> dict[str, str | None]`
  - `Calendar_Interop/recovery.py`: `versions=(1, 2)` and exact v2 `_SCHEMA` tuple matching `sqlite_schema` output.

- [ ] **Step 1: Write failing migration & DB CRUD tests in `Tests/Calendar/test_local_caldav_db_and_recovery.py`**

Cover:
1. Opening a fresh `LocalCalendarDB` initializes `schema_version == 2` and passes `_CalendarAdapter.validate()` with `()`.
2. Opening an existing v1 SQLite database (with pre-existing calendars, items, annotations, links) migrates cleanly to v2, preserves all v1 rows, and passes `_CalendarAdapter.validate()`.
3. A v1 backup database STILL passes `_CalendarAdapter.validate()` (backward compatibility).
4. Opening a DB with `schema_version = 99` raises `CalendarValidationError`.
5. Account/binding/sync-event CRUD, `upsert_provider_item` preserves `local_tags`/`annotations`/`links`, `tombstone_missing_provider_items` sets `remote_deleted_at` only for vanished items in the synced binding/window, and reappearing UID clears `remote_deleted_at`.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_db_and_recovery.py -v`
Expected: FAIL

- [ ] **Step 3: Implement schema v2 migration, CRUD methods, and `recovery.py` v2 schema**

Update `local_calendar_db.py` (`SCHEMA_VERSION = 2`, new DDL tables/indexes, migration guard, row dataclasses, and CRUD/upsert/tombstone methods) and update `recovery.py` (`versions=(1, 2)` + exact v2 `sqlite_schema` tuple).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_db_and_recovery.py Tests/Calendar/test_local_calendar_db.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/local_calendar_db.py tldw_chatbook/Calendar_Interop/recovery.py Tests/Calendar/test_local_caldav_db_and_recovery.py
git commit -m "feat(calendar): migrate LocalCalendarDB to v2 with external CalDAV tables"
```

---

### Task 5: ADR-126 `Backup_Recovery` Include/Exclude Credential Integration

**Files:**
- Modify: `tldw_chatbook/Backup_Recovery/credential_policies.py`
- Modify: `tldw_chatbook/Backup_Recovery/credentials.py`
- Test: `Tests/Calendar/test_local_caldav_db_and_recovery.py` (append Backup_Recovery round-trip tests)

**Interfaces:**
- Consumes: `CALENDAR_CALDAV_KEYRING_SERVICE`, `CALDAV_SECRET_REF_PATTERN` from `caldav_credentials.py`, `RECOVERY_SETUP_REQUIRED`.
- Produces:
  - `CALENDAR_CALDAV_OWNER = "calendar.local"` and `CALENDAR_CALDAV_SERVICE = "tldw_chatbook.calendar.caldav"` in `credential_policies.py`.
  - `SQLiteCredentialColumn` entries for `("calendar.local", "external_calendar_accounts", "secret_ref", "caldav")` and `("calendar.local", "external_calendar_accounts", "server_url", "url")`.
  - Full `exclude` sanitization + `include` capture, `_material()` DB validation, `plan_credential_scopes()` remap/reuse/retain, and `restore_credential_values()` keyring write + staged SQLite `secret_ref` update in `Backup_Recovery/credentials.py`.

- [ ] **Step 1: Write failing Backup/Recovery credential tests in `Tests/Calendar/test_local_caldav_db_and_recovery.py`**

Cover:
1. `exclude` mode (`apply_credential_policy(..., mode="exclude")`): rewrites `external_calendar_accounts.secret_ref` to `recovery:setup_required` (leaving `NULL` refs as `NULL`), strips userinfo/secret query params from `server_url`, preserves all calendar items/bindings, and passes SQLite candidate validation.
2. `include` mode (`apply_credential_policy(..., mode="include")`): captures active non-revoked/non-deleted account's keyring value into `credential-recovery.json` as `kind="caldav"`, skips revoked/deleted accounts, never writes plaintext secret into SQLite.
3. Live restore (`isolated=False`, `fresh=True`): `plan_credential_scopes` plans `action="create"` with fresh `caldav:recovery_<32hex>`, and `restore_credential_values` writes the secret to keyring under the new ref AND updates `external_calendar_accounts.secret_ref` in the staged DB.
4. Live restore (`isolated=False`, `fresh=False` with matching existing keyring value): plans `action="reuse"`.
5. Isolated restore (`isolated=True`): plans `action="retain"`, emits `credential_manual_recovery_required:<id>`, and makes zero writes to the host keyring.
6. Tampered `credential-recovery.json` (unknown `secret_ref` not present in archived `external_calendar_accounts`) is rejected with `ValueError("credential_reference_changed")`.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_db_and_recovery.py -k "backup or credential" -v`
Expected: FAIL

- [ ] **Step 3: Implement `credential_policies.py` and `credentials.py` support for `kind="caldav"`**

Update `SQLiteCredentialColumn`, `SQLITE_CREDENTIAL_COLUMNS`, `_sanitize_column`, `_rewrite_database` (export path skipping revoked/deleted rows), `_material` (DB + ref regex check), `plan_credential_scopes`, and `restore_credential_values` (updating staged SQLite `secret_ref` via `connect_private_sqlite` + `validate_candidate`).

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_db_and_recovery.py Tests/Backup_Recovery/test_credentials.py -v` (or matching existing credential test file)
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Backup_Recovery/credential_policies.py tldw_chatbook/Backup_Recovery/credentials.py Tests/Calendar/test_local_caldav_db_and_recovery.py
git commit -m "feat(backup): add ADR-126 include/exclude support for local CalDAV credentials"
```

---

### Task 6: Local CalDAV Sync Service, `runtime_policy`, `CalendarScopeService`, & Config

**Files:**
- Create: `tldw_chatbook/Calendar_Interop/local_caldav_sync.py`
- Modify: `tldw_chatbook/Calendar_Interop/local_calendar_service.py`
- Modify: `tldw_chatbook/Calendar_Interop/server_calendar_service.py`
- Modify: `tldw_chatbook/Calendar_Interop/calendar_scope_service.py`
- Modify: `tldw_chatbook/runtime_policy/registry.py`
- Modify: `tldw_chatbook/config.py`
- Modify: `Tests/Calendar/test_calendar_server_and_scope.py`
- Modify: `Tests/RuntimePolicy/test_runtime_policy_core.py`
- Create: `Tests/Calendar/test_local_caldav_sync.py`

**Interfaces:**
- Consumes: `LocalCalendarDB` (v2), `caldav_egress`, `caldav_credentials`, `caldav_protocol`, `tldw_api.calendar_schemas`.
- Produces:
  - `LocalCalDavSyncService` implementing all 15 external CalDAV operations + `update_external_calendar_account_credentials(account_id, payload)` + `sync_due_external_bindings(reason="auto_sync_on_open") -> list[CalendarSyncTriggerResponse]`.
  - `LocalCalendarService` exposes the exact canonical operation names matching `CALENDAR_OPERATION_SPECS` (lazily instantiating `LocalCalDavSyncService`).
  - `CALENDAR_OPERATION_SPECS`: `remote_only=False` on all external CalDAV operations + `update_external_calendar_account_credentials` (`calendar.external_accounts.update.server`).
  - `runtime_policy/registry.py`: `calendar_external_sync` uses `sources=SEPARATED_SOURCES` and `calendar.external_accounts` includes `UPDATE`.
  - `config.py`: `[calendar]` section default `auto_sync_caldav_on_open = False` (`TLDW_CALENDAR_AUTO_SYNC_CALDAV_ON_OPEN`).

- [ ] **Step 1: Write failing tests in `Tests/Calendar/test_local_caldav_sync.py`**

Cover:
1. Full end-to-end local CalDAV lifecycle via `CalendarScopeService(mode="local")` with mocked `httpx.MockTransport` and in-memory keyring:
   - `create_external_calendar_account` (with `verify_before_create=True` and `False`) — verify no password/token appears in `account_metadata`, SQLite file bytes, or response model.
   - `list_external_calendar_accounts`, `verify_external_calendar_account`, `discover_external_calendars`.
   - `create_external_calendar_binding`, `list_external_calendar_bindings`, `update_external_calendar_binding`, `disable_external_calendar_binding`, `enable_external_calendar_binding`.
   - `trigger_external_calendar_sync`: imports `VEVENT`s as `source_owner="provider"`, `provider_owned=True`, visible in `get_agenda` / `get_week`, refuses direct `update_item`/`delete_item` (`CalendarItemReadOnlyError`), allows `update_local_tags`, `create_annotation`, `create_link`, and `copy_item` to editable local copy.
   - Second sync with identical `ctag`: skips fetch (`items_upserted=0`), records sync event.
   - Third sync with updated `etag` and one vanished event: updates modified event while preserving user tags/annotations/links, sets `remote_deleted_at` on vanished event (disappears from agenda/week), records `items_tombstoned=1`.
   - `get_external_calendar_binding_sync_status` and `list_external_calendar_binding_sync_events`.
   - `sync_due_external_bindings`: syncs only enabled bindings with `next_scan_at <= now` on active accounts; skips disabled, future `next_scan_at`, and `reauth_required`/`revoked` accounts.
   - `revoke_external_calendar_account` deletes keyring secret and prevents subsequent sync; `update_external_calendar_account_credentials` restores `active`/`verified` state; `delete_external_calendar_account` deletes keyring secret and soft-deletes account + disables bindings.
2. `CalendarScopeService.get_capabilities(mode="local")` no longer returns `calendar.external_sync.local`, while keeping `calendar.memberships.local`.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_sync.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `local_caldav_sync.py` and wire service, scope, policy, and config**

Create `local_caldav_sync.py`; wire delegation into `local_calendar_service.py`; set `remote_only=False` in `server_calendar_service.py`; update `_LOCAL_UNSUPPORTED_CAPABILITIES` in `calendar_scope_service.py`; flip `calendar_external_sync` to `SEPARATED_SOURCES` + `UPDATE` in `runtime_policy/registry.py`; add `[calendar]` default in `config.py`; update snapshot expectations in `Tests/Calendar/test_calendar_server_and_scope.py` and `Tests/RuntimePolicy/test_runtime_policy_core.py`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_local_caldav_sync.py Tests/Calendar/test_calendar_server_and_scope.py Tests/RuntimePolicy/test_runtime_policy_core.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/Calendar_Interop/local_caldav_sync.py tldw_chatbook/Calendar_Interop/local_calendar_service.py tldw_chatbook/Calendar_Interop/server_calendar_service.py tldw_chatbook/Calendar_Interop/calendar_scope_service.py tldw_chatbook/runtime_policy/registry.py tldw_chatbook/config.py Tests/Calendar/test_local_caldav_sync.py Tests/Calendar/test_calendar_server_and_scope.py Tests/RuntimePolicy/test_runtime_policy_core.py
git commit -m "feat(calendar): wire local CalDAV sync service, runtime policy, and scope routing"
```

---

### Task 7: Calendar TUI Local CalDAV Workbench, Re-Auth Modal, & Opt-In Auto-Sync-on-Open

**Files:**
- Modify: `tldw_chatbook/UI/Calendar/calendar_sync_view.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_modals.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_sync_ops.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_ops.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen_runtime.py`
- Modify: `tldw_chatbook/UI/Calendar/calendar_screen.py`
- Modify: `Tests/UI/test_calendar_modals_and_sync.py`
- Modify: `Tests/UI/test_calendar_screen.py`
- Create: `Tests/Calendar/test_calendar_screen_local_caldav.py`

**Interfaces:**
- Consumes: `CalendarScopeService` (`mode="local"` & `mode="server"`), `caldav_egress.is_http_allowed_for_caldav_url`, `config.get_cli_setting` / `config.save_config_value` (or project config setter).
- Produces:
  - `CalendarSyncView` renders full CalDAV Sync workbench in both `local` and `server` modes (`External CalDAV Sync (Local)` / `(Server)`), emits `AutoSyncOnOpenToggled(enabled: bool)` in local mode, shows `Due` badge on overdue bindings, and renders a `Re-auth` button for accounts in `reauth_required` / `revoked` / `error` status.
  - `CalDavAccountModal(source_mode: str = "server", ...)` shows mode-accurate credential storage placeholder and permits `http://` in `local` mode only when host is allowlisted in `[web_security] allowed_hosts`.
  - `CalDavReauthModal(account_id: int, display_name: str, server_url: str | None = None, username: str | None = None)` collects updated password/token (masked, cleared on dismiss/unmount, `SafeModalDismissMixin`) and submits `CalDavAccountVerifyRequest`.
  - Opt-in auto-sync-on-open worker in `calendar_screen_sync_ops.py` triggered once on `CalendarScreen` mount/resume in `local` mode only when `[calendar] auto_sync_caldav_on_open` is `True` — zero repeating timers.

- [ ] **Step 1: Write failing TUI tests in `Tests/Calendar/test_calendar_screen_local_caldav.py`**

Cover:
1. Opening `CalendarScreen` in `local` mode and pressing `3` renders `External CalDAV Sync (Local)`, `+ Add Account` button, accounts, bindings (with `Due` indicator for overdue `next_scan_at`), sync events, and the `Auto-sync overdue bindings on open` checkbox.
2. Adding a local CalDAV account, discovering remote calendars, binding one, and clicking `Sync Now` invokes `scope` with `mode="local"` (never hardcoded `"server"`).
3. Account with `status="reauth_required"` displays a `Re-auth` button; activating it opens `CalDavReauthModal`, masks & clears secrets on dismiss, and invokes `update_external_calendar_account_credentials`.
4. With `auto_sync_caldav_on_open = False` (default), mounting `CalendarScreen` in `local` mode does NOT invoke `sync_due_external_bindings`.
5. With `auto_sync_caldav_on_open = True`, mounting `CalendarScreen` in `local` mode invokes `sync_due_external_bindings` once in the background and does NOT create any repeating timers.

- [ ] **Step 2: Run failing tests**

Run: `.venv/bin/pytest Tests/Calendar/test_calendar_screen_local_caldav.py -v`
Expected: FAIL

- [ ] **Step 3: Implement UI updates across `UI/Calendar/`**

Update `calendar_sync_view.py`, `calendar_modals.py`, `calendar_screen_sync_ops.py`, `calendar_screen_ops.py`, `calendar_screen_runtime.py`, and minimal delegator hooks in `calendar_screen.py` (keeping `calendar_screen.py` well within ADR-097 LOC budget). Update existing assertions in `Tests/UI/test_calendar_modals_and_sync.py` and `Tests/UI/test_calendar_screen.py` that previously expected the local-mode "server required" placeholder notice.

- [ ] **Step 4: Run UI tests to verify pass**

Run: `.venv/bin/pytest Tests/Calendar/test_calendar_screen_local_caldav.py Tests/UI/test_calendar_modals_and_sync.py Tests/UI/test_calendar_screen.py Tests/UI/test_calendar_models.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tldw_chatbook/UI/Calendar/calendar_sync_view.py tldw_chatbook/UI/Calendar/calendar_modals.py tldw_chatbook/UI/Calendar/calendar_screen_sync_ops.py tldw_chatbook/UI/Calendar/calendar_screen_ops.py tldw_chatbook/UI/Calendar/calendar_screen_runtime.py tldw_chatbook/UI/Calendar/calendar_screen.py Tests/Calendar/test_calendar_screen_local_caldav.py Tests/UI/test_calendar_modals_and_sync.py Tests/UI/test_calendar_screen.py
git commit -m "feat(calendar): enable local-mode CalDAV sync workbench, re-auth modal, and opt-in sync-on-open"
```

---

### Task 8: Final Verification, Governance Gates, & Backlog Task Update

**Files:**
- Modify: `backlog/tasks/task-47970 - Calendar local-mode read-only CalDAV import.md` (link spec, ADR-414, plan, check off ACs, add concise implementation notes)
- Modify: `backlog/decisions/414-calendar-local-caldav-import.md` (update status to `Accepted ... (implemented)`)

- [ ] **Step 1: Run targeted test suite + governance checks**

Run:
```bash
.venv/bin/pytest Tests/Calendar/ Tests/UI/test_calendar_modals_and_sync.py Tests/UI/test_calendar_screen.py Tests/UI/test_calendar_models.py Tests/RuntimePolicy/test_runtime_policy_core.py Tests/App/test_boot_no_feature_db_files.py -v
.venv/bin/python scripts/check_adr_numbers.py
.venv/bin/python scripts/check_backlog_task_ids.py
.venv/bin/python scripts/check_backlog_task_files.py
.venv/bin/ruff check tldw_chatbook/Calendar_Interop/ tldw_chatbook/Backup_Recovery/credential_policies.py tldw_chatbook/Backup_Recovery/credentials.py tldw_chatbook/UI/Calendar/ tldw_chatbook/runtime_policy/registry.py Tests/Calendar/ Tests/UI/test_calendar_modals_and_sync.py Tests/UI/test_calendar_screen.py
```
Also run the ADR-097 pre-import payload test and `Tests/UI/test_design_token_governance.py`.

- [ ] **Step 2: Update `TASK-47970` and `ADR-414` status & commit**

```bash
git add "backlog/tasks/task-47970 - Calendar local-mode read-only CalDAV import.md" backlog/decisions/414-calendar-local-caldav-import.md
git commit -m "docs(calendar): mark TASK-47970 complete and finalize ADR-414"
```
