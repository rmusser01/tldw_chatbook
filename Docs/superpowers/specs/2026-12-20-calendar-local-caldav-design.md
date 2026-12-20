# Calendar Local-Mode Read-Only CalDAV Import Design

- **Date:** 2026-12-20
- **Task:** `TASK-47970` (`backlog/tasks/task-47970 - Calendar local-mode read-only CalDAV import.md`)
- **ADR:** `backlog/decisions/414-calendar-local-caldav-import.md` (amends `ADR-386`)
- **Status:** Approved (Approach A)
- **Compatibility Target:** `rmusser01/tldw_server#3019` (`feat(calendar): add local calendar and guarded CalDAV import`)

---

## 1. Goal & Scope

Enable users running Chatbook in **`local` Calendar mode** (offline / without a companion `tldw_server`) to connect read-only CalDAV accounts, discover remote calendars, bind them to local calendars, and import `VEVENT` schedules with the same ownership semantics (`source_owner="provider"`, `provider_owned=True`, read-only imported items, preserved local tags/annotations/links, `Copy to Local Editable`) and security posture established by `tldw_server#3019` and ADR-386.

### In Scope
1. Local CalDAV account lifecycle: `create`, `list`, `verify`, `discover`, `revoke`, `delete`, plus `update_credentials` (re-auth / password rotation).
2. Local CalDAV binding lifecycle & sync: `create`, `list`, `update`, `enable`, `disable`, `delete`, `trigger_sync`, `get_sync_status`, `list_sync_events`.
3. `LocalCalendarDB` schema migration `SCHEMA_VERSION` 1 → 2 (`external_calendar_accounts`, `external_calendar_bindings`, `calendar_sync_events`) + `Calendar_Interop/recovery.py` v2 schema validation (keeping v1 valid for legacy backups).
4. Guarded CalDAV egress/SSRF module (`caldav_egress.py`) built on `Utils/egress.py` + `httpx`.
5. Fail-closed OS keyring credential storage (`caldav_credentials.py`) + full ADR-126 `Backup_Recovery` `include` / `exclude` support.
6. Pure `defusedxml` WebDAV + bounded iCalendar (`VEVENT` / `VTIMEZONE` / `RRULE` / `RDATE` / `EXDATE`) client (`caldav_protocol.py`) using zero new third-party dependencies.
7. `runtime_policy` transition of `calendar_external_sync` from `REMOTE_ONLY_SOURCES` to `SEPARATED_SOURCES` + `CalendarScopeService` routing in both `local` and `server` modes.
8. Manual `Sync Now` + opt-in automatic overdue sync-on-open (`[calendar] auto_sync_caldav_on_open = false`, zero repeating timers per ADR-299/ADR-386).
9. `CalendarSyncView`, `calendar_screen_sync_ops.py`, and `CalDavAccountModal` / `CalDavBindingModal` support for both `local` and `server` modes, including re-authentication for `reauth_required` / `revoked` / `error` accounts.

### Out of Scope (Deferred to Other Backlog Tasks)
- Outbound CalDAV writes (`PUT`/`DELETE`), `VTODO` import, OAuth interactive browser flows, Google/Microsoft native connectors (`TASK-47975`).
- Console agent Calendar tools (`TASK-47971`), Home dashboard upcoming widget (`TASK-47972`), Sync v2 local↔server mirroring (`TASK-47973`), Month/Day/Free-busy views (`TASK-47974`).
- Repeating background poll timers inside `CalendarScreen` (explicitly forbidden by ADR-299/ADR-386).

---

## 2. Global Constraints

- **Python & Dependencies:** Python ≥3.12; zero new third-party packages (`httpx`, `defusedxml`, `keyring`, `pydantic`, `zoneinfo` are already installed core dependencies).
- **Zero Startup Cost:** No CalDAV or DB imports at app startup; zero startup DB creation (`tldw_chatbook_calendar.db` is created only on first Calendar use).
- **ADR-097 Payload Budget:** Keep `calendar_screen.py` slim; keep all new CalDAV sync logic in lazily imported `Calendar_Interop/` modules and `calendar_screen_sync_ops.py`.
- **ADR-126 Backup & Recovery:** Zero plaintext secrets in SQLite, config, logs, or UI. `Backup_Recovery` `exclude` mode must strip `secret_ref` to `recovery:setup_required` and sanitize `server_url`; `include` mode must capture and safely remap/restore keyring entries without touching host keyring under `isolated=True`.
- **ADR-150 / ADR-161 / ADR-299:** All UI additions use existing `$ds-*` tokens and canonical component patterns; zero repeating timers in `CalendarScreen`; truthful footer hints and `SafeModalDismissMixin`.
- **Read-Only Protocol Invariant:** Local CalDAV client may ONLY issue `OPTIONS`, `PROPFIND`, `REPORT`, and `GET` HTTP verbs; mutating WebDAV methods (`PUT`, `POST`, `DELETE`, `MKCALENDAR`, `PROPPATCH`) are rejected unconditionally by `caldav_egress.py`.

---

## 3. Architecture & Module Decomposition

```text
tldw_chatbook/Calendar_Interop/
  caldav_egress.py        # Guarded CalDAV URL validation + httpx redirect/streaming runner
  caldav_credentials.py   # Fail-closed OS keyring adapter (tldw_chatbook.calendar.caldav)
  caldav_protocol.py      # Pure WebDAV/CalDAV (defusedxml) + bounded VEVENT/VTIMEZONE parser
  local_caldav_sync.py    # LocalCalDavSyncService: account/binding/sync orchestration
  local_calendar_db.py    # SCHEMA_VERSION = 2 migration + external account/binding/event CRUD
  local_calendar_service.py # Delegates external CalDAV operations to LocalCalDavSyncService
  server_calendar_service.py # remote_only=False for external CalDAV operations
  calendar_scope_service.py  # Removes calendar.external_sync.local unsupported notice
  recovery.py             # Adds v2 DDL alongside v1 in _SCHEMA and versions=(1, 2)
```

### 3.1 `caldav_egress.py` — Guarded SSRF & Egress Policy

Builds on `tldw_chatbook.Utils.egress` (`_config_allowed_hosts`, `_classify_ip`, `_resolve`, `strip_cross_origin_request_headers`, `_hop_headers`, `same_origin`, `log_origin`, `EgressBlockedError`, `EgressFetchError`).

**Validation Rules (`validate_caldav_url`):**
1. Parse with `urllib.parse.urlsplit`; reject empty host, non-`http`/`https` schemes, embedded credentials (`user:pass@host` in URL), and control characters.
2. Check host against `[web_security] allowed_hosts` (via `egress._config_allowed_hosts()`).
3. **Scheme policy:**
   - `https`: allowed by default.
   - `http`: **rejected** unless hostname matches `[web_security] allowed_hosts`.
4. **Metadata & special-address policy (unconditional):**
   - Reject `METADATA_HOSTNAMES` (`metadata.google.internal`, `metadata.azure.com`) and resolved IPs classified as `metadata`, `link_local`, `multicast`, or `unspecified`.
5. **Loopback & private-IP policy:**
   - Resolve hostname via `egress._resolve(host)` (fail closed on DNS resolution failure).
   - `loopback` (`127.0.0.0/8`, `::1`, `localhost`): **rejected** unless hostname matches `[web_security] allowed_hosts`.
   - `private` (RFC1918 `10/8`, `172.16/12`, `192.168/16`, IPv6 ULA `fc00::/7`, CGNAT `100.64/10`):
     - On initial hop (`is_redirect=False`, user-entered origin) over `https`: **allowed** (supports self-hosted LAN/Tailscale Radicale/Baïkal/Nextcloud).
     - On redirect hop (`is_redirect=True`): if the initial origin resolved to a `public` IP, redirecting to a `private` or `loopback` IP is **unconditionally blocked** (prevents public→LAN SSRF pivots).
   - `public`: allowed over `https` (or `http` if host is allowlisted).
6. **HTTP Verb & Redirect Enforcement (`caldav_request`):**
   - Allowed methods: `frozenset({"OPTIONS", "PROPFIND", "REPORT", "GET"})`; any other verb raises `CalendarValidationError`.
   - `follow_redirects=False`; manual loop up to `MAX_CALDAV_REDIRECTS = 5`.
   - On redirect (`301`, `302`, `303`, `307`, `308`):
     - Resolve relative `Location` via `urljoin(current_url, location)`.
     - Reject `https` → `http` downgrade unconditionally.
     - Re-validate destination with `is_redirect=True` and initial IP class.
     - Compute `is_same_origin = origins.hop_carries_credentials(next_url)`.
     - On cross-origin redirect: strip `Authorization`, `Cookie`, and non-allowlisted headers (`strip_cross_origin_request_headers`), pass `auth=None` explicitly, and refuse to forward non-empty `PROPFIND`/`REPORT` bodies cross-origin (raise `CalendarSyncError` rather than leaking query payloads or converting unpredictably).
   - **Timeouts & Response Caps:**
     - Default timeouts: connect `5.0s`, read `15.0s`, write `10.0s`, pool `5.0s`.
     - Stream response body with ceiling `MAX_CALDAV_RESPONSE_BYTES = 5 * 1024 * 1024` (5 MiB); abort immediately if exceeded.
   - **Redacted errors:** All raised `CalendarSyncError` / `EgressBlockedError` messages use `log_origin(url)` (scheme + host + port only; never query params or credentials).

### 3.2 `caldav_credentials.py` — Fail-Closed OS Keyring Store

- **Service name:** `CALENDAR_CALDAV_KEYRING_SERVICE = "tldw_chatbook.calendar.caldav"`
- **Ref format:** `caldav:<32-hex-uuid4>` (validated by `CALDAV_SECRET_REF_PATTERN = re.compile(r"^caldav:(?:recovery_)?[0-9a-f]{32}$")`).
- **Secure backend enforcement:** Reuses `runtime_policy.server_credentials` backend validation logic (rejecting `fail`, `null`, `plaintext`, `file`, or missing `keyring` module). Raises `CalendarCredentialStoreError` (subclass of `CalendarSyncError`, `reason_code="credential_store_unavailable"`) on unavailable or insecure keyring — **never** falls back to plaintext files or SQLite columns.
- **Stored JSON envelope:**
  ```json
  {"v": 1, "auth_type": "basic", "username": "alice@example.com", "secret": "..."}
  ```
  (or `auth_type="bearer"` with `"secret": token`, or `auth_type="none"` if neither password nor token was supplied — in which case no keyring write is required and `secret_ref` stays `None`).
- **Operations:** `store_credentials(...) -> str`, `load_credentials(secret_ref: str) -> CalDavSecret | None`, `delete_credentials(secret_ref: str) -> None`.
- **Redaction:** `CalDavSecret.__repr__` masks `secret` as `"***"`; exceptions raised by keyring backends are caught and re-raised with opaque error text (`"CalDAV credential store operation failed"`) without interpolating backend exception text.

### 3.3 `caldav_protocol.py` — WebDAV/CalDAV Client & Bounded iCalendar Parser

Pure stateless module (accepts a request callable / `httpx.Client` for deterministic `httpx.MockTransport` testing).

**WebDAV / CalDAV Operations:**
1. **`verify_account(server_url, auth, *, client=None) -> CalDavVerifyResult`:**
   - Sends `PROPFIND` (Depth `0`) requesting `DAV:current-user-principal` and `DAV:resourcetype` (falling back to `OPTIONS` if server returns `405` on root).
   - Maps `401`/`403` → `verified=False, status="auth_failed"`, `4xx/5xx`/network/SSRF → `verified=False, status="error"`.
2. **`discover_calendars(server_url, auth, *, client=None) -> list[ExternalCalendarDiscoveryItem]`:**
   - Step 1: `PROPFIND` Depth `0` on `server_url` for `DAV:resourcetype`, `DAV:displayname`, `DAV:current-user-principal`, `CALDAV:calendar-home-set`, `CALDAV:supported-calendar-component-set`, `CS:getctag`.
   - Fast path: if `server_url` itself has `<CALDAV:calendar/>` in `resourcetype`, return it directly as a discovered calendar.
   - Step 2: Follow `current-user-principal` → `PROPFIND` Depth `0` for `CALDAV:calendar-home-set`.
   - Step 3: `PROPFIND` Depth `1` on `calendar-home-set` for `DAV:resourcetype`, `DAV:displayname`, `CALDAV:supported-calendar-component-set`, `CS:getctag`, `DAV:sync-token`.
   - Keep collections containing `<CALDAV:calendar/>` that either advertise `VEVENT` or omit `supported-calendar-component-set` (per RFC 4791 §5.2.3, omitting it implies `VEVENT` support).
   - Resolve relative `href`s via `urljoin` and validate each candidate URL with `caldav_egress.validate_caldav_url` before returning.
3. **`fetch_calendar_events(calendar_url, auth, *, window_start, window_end, known_ctag=None, known_etags=None, client=None) -> CalDavFetchResult`:**
   - Step 1: `PROPFIND` Depth `0` on `calendar_url` for `CS:getctag` (optional fast-path: if `known_ctag` matches AND caller did not change window/force full scan, return `unchanged=True`).
   - Step 2: `REPORT` Depth `1` (`CALDAV:calendar-query`) filtering `VEVENT` within `[window_start, window_end]` requesting `DAV:getetag` and `CALDAV:calendar-data`.
   - Fallback: if server returns `400`/`501`/`415` on inline `calendar-data` or omits payloads, fall back to `PROPFIND` Depth `1` (`DAV:getetag`) + batched `REPORT` (`CALDAV:calendar-multiget`, batch size 50) for hrefs whose `etag` changed or is new (skipping unchanged hrefs!).
   - Cap total events processed per sync at `MAX_CALDAV_ITEMS_PER_SYNC = 5000` (if truncated, mark `partial=True` in sync event metadata and do **not** tombstone unseen UIDs so we never falsely delete remote items on a truncated sync!).

**XML Security:**
- Use `defusedxml.ElementTree.fromstring` with `forbid_dtd=True`, `forbid_entities=True`, `forbid_external=True`.

**Bounded iCalendar (`VEVENT` + `VTIMEZONE`) Parser:**
- RFC 5545 line unfolding (`CRLF`/`LF` followed by space/tab), max line count `200_000`, max single property length `65_536`.
- Parse `VTIMEZONE` blocks first to build a local `tzid -> ZoneInfo | fixed_offset` fallback map (preferring IANA `ZoneInfo(tzid)`, then common Windows TZ aliases / `VTIMEZONE` `STANDARD`/`DAYLIGHT` `TZOFFSETTO` fallback).
- Parse each `VEVENT` (ignoring nested `VALARM` blocks so `VALARM` `SUMMARY`/`DESCRIPTION`/`TRIGGER` never overwrite `VEVENT` fields!):
  - Required: `UID` (skip malformed event if missing), `DTSTART`.
  - All-day detection: `VALUE=DATE` or 8-digit `YYYYMMDD` → `all_day=True`, inclusive `end_at` / RFC 5545 exclusive `DTEND` normalized to Chatbook's civil date/ISO convention (mirroring `local_calendar_db.py` / `view_service.py`).
  - Timed events: UTC (`Z`), `TZID=...`, or floating (interpreted in target calendar's timezone), plus `DTEND` or `DURATION` (`P[n]W` / `P[n]DT[n]H[n]M[n]S`).
  - Text unescaping (`\\`, `\n`/`\N`, `\,`, `\;`).
  - `STATUS` normalized to `confirmed | tentative | cancelled`.
  - Recurrence: `RRULE` (stored on `calendar_recurrences` if supported or preserved cleanly), `RDATE`, `EXDATE`.
  - Recurrence overrides (`RECURRENCE-ID` VEVENTs sharing the same `UID`): compose deterministic `source_uid = f"{uid}::recurrence::{recurrence_id}"` so standalone overrides do not collide with the master series row in `ux_calendar_items_external_source`!
  - Malformed single `VEVENT`: increment `skipped_count`, record sanitized reason in sync event metadata, continue parsing remaining events.

### 3.4 `LocalCalendarDB` Schema Migration (`SCHEMA_VERSION` 1 → 2)

Add three tables matching `tldw_server#3019`'s column semantics:

1. **`external_calendar_accounts`:**
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `tenant_id TEXT NOT NULL DEFAULT 'local'`
   - `user_id INTEGER NOT NULL DEFAULT 1`
   - `provider TEXT NOT NULL` (`'caldav'`)
   - `display_name TEXT NOT NULL`
   - `server_url TEXT NOT NULL`
   - `username TEXT`
   - `secret_ref TEXT` (opaque `caldav:<hex>` or `recovery:setup_required` or `NULL` — **never plaintext secret**)
   - `account_metadata_json TEXT NOT NULL DEFAULT '{}'`
   - `status TEXT NOT NULL DEFAULT 'active'` (`active | verified | error | revoked | reauth_required`)
   - `revoked_at TEXT`
   - `deleted_at TEXT`
   - `created_at TEXT NOT NULL`
   - `updated_at TEXT NOT NULL`
2. **`external_calendar_bindings`:**
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `account_id INTEGER NOT NULL REFERENCES external_calendar_accounts(id) ON DELETE CASCADE`
   - `calendar_id INTEGER NOT NULL REFERENCES calendars(id) ON DELETE CASCADE`
   - `remote_calendar_id TEXT NOT NULL`
   - `remote_display_name TEXT`
   - `sync_enabled INTEGER NOT NULL DEFAULT 1`
   - `sync_interval_minutes INTEGER`
   - `lookback_days INTEGER NOT NULL DEFAULT 90`
   - `lookahead_days INTEGER NOT NULL DEFAULT 365`
   - `provider_capabilities_json TEXT`
   - `sync_cursor TEXT`
   - `last_sync_at TEXT`
   - `next_scan_at TEXT`
   - `last_error TEXT`
   - `disabled_at TEXT`
   - `deleted_at TEXT`
   - `created_at TEXT NOT NULL`
   - `updated_at TEXT NOT NULL`
3. **`calendar_sync_events`:**
   - `id INTEGER PRIMARY KEY AUTOINCREMENT`
   - `binding_id INTEGER REFERENCES external_calendar_bindings(id) ON DELETE CASCADE`
   - `account_id INTEGER REFERENCES external_calendar_accounts(id) ON DELETE CASCADE`
   - `event_type TEXT NOT NULL` (`manual_sync | auto_sync_on_open | verify | discover | revoke`)
   - `status TEXT NOT NULL` (`succeeded | failed | skipped`)
   - `started_at TEXT`
   - `finished_at TEXT`
   - `items_seen INTEGER NOT NULL DEFAULT 0`
   - `items_upserted INTEGER NOT NULL DEFAULT 0`
   - `items_tombstoned INTEGER NOT NULL DEFAULT 0`
   - `error_message TEXT`
   - `metadata_json TEXT`
   - `created_at TEXT NOT NULL`

**Indexes:**
- `idx_external_calendar_accounts_owner ON external_calendar_accounts(tenant_id, user_id, deleted_at, id)`
- `idx_external_calendar_bindings_account ON external_calendar_bindings(account_id, deleted_at, id)`
- `idx_external_calendar_bindings_calendar ON external_calendar_bindings(calendar_id, deleted_at, id)`
- `ux_external_calendar_bindings_active ON external_calendar_bindings(account_id, calendar_id, remote_calendar_id) WHERE deleted_at IS NULL`
- `idx_calendar_sync_events_binding ON calendar_sync_events(binding_id, id DESC)`

**Migration Path:**
- On open, `LocalCalendarDB._initialize_schema()` runs all `CREATE TABLE IF NOT EXISTS` and `CREATE INDEX IF NOT EXISTS` statements inside a single transaction, checks `local_calendar_schema_meta.schema_version`:
  - If absent or `1`: upgrades cleanly to `2` and writes `schema_version = '2'`.
  - If `> 2`: raises `CalendarValidationError` (fail closed on newer unknown schema).
- `Calendar_Interop/recovery.py` updates `versions=(1, 2)` and appends the exact v2 `sqlite_schema` tuple to `_SCHEMA` alongside v1 so existing v1 backups remain valid and restorable.

### 3.5 ADR-126 `Backup_Recovery` Integration

- **`Backup_Recovery/credential_policies.py`:**
  - Add `CALENDAR_CALDAV_OWNER = "calendar.local"` and `CALENDAR_CALDAV_SERVICE = "tldw_chatbook.calendar.caldav"`.
  - Add `kind: Literal[..., "caldav"]` to `SQLiteCredentialColumn`.
  - Add two `SQLITE_CREDENTIAL_COLUMNS` entries for `"calendar.local"`:
    - `SQLiteCredentialColumn(CALENDAR_CALDAV_OWNER, "external_calendar_accounts", "secret_ref", "caldav")`
    - `SQLiteCredentialColumn(CALENDAR_CALDAV_OWNER, "external_calendar_accounts", "server_url", "url")`
- **`Backup_Recovery/credentials.py`:**
  - **`exclude` mode (`_sanitize_column`):**
    - For `kind == "caldav"`: if `value` is `None` or `""`, keep as-is (account has no secret); otherwise rewrite to `RECOVERY_SETUP_REQUIRED` (`"recovery:setup_required"`).
    - For `kind == "url"`: already strips any userinfo and sensitive query params via `_sanitize_url`.
    - On read in `LocalCalDavSyncService`: any active account whose `secret_ref == RECOVERY_SETUP_REQUIRED` reports `status="reauth_required"` (and refuses sync with a clear re-authentication message until credentials are updated).
  - **`include` mode (`_rewrite_database(..., export=...)`):**
    - For `kind == "caldav"`: skip `None`, `""`, or `RECOVERY_SETUP_REQUIRED`, and skip rows where `deleted_at IS NOT NULL OR revoked_at IS NOT NULL`.
    - For each active account with a valid `CALDAV_SECRET_REF_PATTERN` value, capture from OS keyring `(CALENDAR_CALDAV_SERVICE, value)` as a `kind="caldav"` record with `remappable=True`.
  - **Restore validation (`_material`):**
    - For `kind == "caldav"`: verify `service == CALENDAR_CALDAV_SERVICE`, `remappable is True`, `CALDAV_SECRET_REF_PATTERN.fullmatch(username)`, and verify via `open_recovery_validation` that the archived `calendar.local` SQLite DB passes `_check` and has a live row `SELECT 1 FROM external_calendar_accounts WHERE secret_ref=? AND deleted_at IS NULL AND revoked_at IS NULL`.
  - **Restore planning & apply (`plan_credential_scopes` & `restore_credential_values`):**
    - Under `isolated=True`: `action="retain"` (never mutates host keyring; emits `credential_manual_recovery_required:<id>`).
    - Under live restore (`isolated=False`): check host keyring for `(CALENDAR_CALDAV_SERVICE, record["username"])`:
      - If `not fresh` and existing value equals `record["value"]`: `action="reuse"`, `target_ref=record["username"]`.
      - Otherwise: `action="create"`, `target_ref=f"caldav:recovery_{uuid4().hex}"` (collision-checked via keyring read).
    - In `restore_credential_values`: for `action == "create"`, store `record["value"]` in keyring under `(CALENDAR_CALDAV_SERVICE, plan["target_ref"])` and update `external_calendar_accounts.secret_ref = plan["target_ref"]` in the staged SQLite database (`Path(staging) / record["file"]`) before commit!

### 3.6 `runtime_policy`, `CalendarScopeService`, Config & UI

- **`runtime_policy/registry.py`:**
  - Change `calendar_external_sync` seed from `sources=REMOTE_ONLY_SOURCES` to `sources=SEPARATED_SOURCES`.
- **`Calendar_Interop/server_calendar_service.py` & `calendar_scope_service.py`:**
  - Set `remote_only=False` on all 15 external CalDAV operations in `CALENDAR_OPERATION_SPECS`, plus add `update_external_calendar_account_credentials` (local-supported re-auth operation; raises `CalendarSyncError` on server if unsupported).
  - Remove `calendar.external_sync.local` from `_LOCAL_UNSUPPORTED_CAPABILITIES` (leaving only `calendar.memberships.local` as `not_implemented_locally`).
- **`Calendar_Interop/calendar_config.py` (keeps `config.py` untouched for module-size ratchet):**
  - Exposes `get_auto_sync_caldav_on_open()` (reading `TLDW_CALENDAR_AUTO_SYNC_CALDAV_ON_OPEN` → `get_cli_setting("calendar", "auto_sync_caldav_on_open", False)` → `False`) and `set_auto_sync_caldav_on_open(enabled: bool)` (`save_setting_to_cli_config("calendar", "auto_sync_caldav_on_open", bool(enabled))`).
- **Sync Triggering (`local_caldav_sync.py` & `CalendarScreen`):**
  - Manual `Sync Now` calls `scope.trigger_external_calendar_sync(binding_id, mode=mode)` in an async worker; in local mode this executes synchronously in a worker thread (`asyncio.to_thread`), records a `calendar_sync_events` row, updates `last_sync_at` & `next_scan_at`, and returns `CalendarSyncTriggerResponse(binding_id=..., queued=False, status="succeeded"|"failed")`.
  - **Opt-in auto-sync-on-open:** On `CalendarScreen` mount/resume in `local` mode, if `get_cli_setting("calendar", "auto_sync_caldav_on_open", False)` is truthy, fire one non-blocking background worker (`exclusive=True`, group `"calendar-auto-sync"`) that calls `local_service.sync_due_external_bindings(reason="auto_sync_on_open")`. That method queries enabled, non-deleted bindings belonging to active (non-revoked, non-reauth-required) accounts whose `next_scan_at IS NULL OR next_scan_at <= utc_now_iso()`, runs each sequentially under its per-binding lock, and refreshes the screen once if any binding upserted/tombstoned items. **Zero repeating timers.**
- **UI (`CalendarSyncView`, `calendar_screen_sync_ops.py`, `CalDavAccountModal`, `CalDavBindingModal`):**
  - Remove the `source_mode != "server"` block in `CalendarSyncView.compose()` — render the full CalDAV Sync workbench in both `local` and `server` modes (`External CalDAV Sync (Local)` vs `External CalDAV Sync (Server)`).
  - In `local` mode header, include a compact `Checkbox` (`Auto-sync overdue bindings on open`) bound to `[calendar] auto_sync_caldav_on_open` (persisted via `config.py`).
  - Show a `Re-auth` action button on local accounts whose status is `reauth_required`, `revoked`, or `error`, opening a compact credential-update modal (`CalDavReauthModal` or `CalDavAccountModal(reauth_account=...)`) that updates the keyring secret and optionally re-verifies.
  - Show a `Due` indicator next to bindings whose `next_scan_at` is in the past.
  - Replace hardcoded `mode="server"` in `calendar_screen_sync_ops.py` and `calendar_screen_ops.py` with `mode = screen._effective_source_mode()`.
  - Update `CalDavAccountModal` password placeholder (`stored in OS keyring` in local mode vs `sent to server; never stored locally` in server mode) and permit `http://` in local mode only when the host is in `[web_security] allowed_hosts` (otherwise keeping the client-side `https://` requirement).

---

## 4. Verification & Testing Plan

1. **SSRF & Egress (`Tests/Calendar/test_caldav_egress.py`):** HTTPS enforcement, LAN HTTPS allowed, cloud metadata & link-local blocked, loopback blocked unless allowlisted in `[web_security] allowed_hosts`, HTTP blocked unless allowlisted, public→private redirect blocked, HTTPS→HTTP downgrade blocked, cross-origin `Authorization` stripped, mutating HTTP verbs rejected, 5 MiB size cap enforced, credential-free error strings.
2. **Credentials & Redaction (`Tests/Calendar/test_caldav_credentials.py`):** Secure keyring round-trip, insecure backend (`fail`/`null`/`plaintext`/`file`) fail-closed (`credential_store_unavailable`), delete on revoke/delete, zero plaintext secrets in SQLite/repr/logs/responses.
3. **Protocol & iCalendar Parser (`Tests/Calendar/test_caldav_protocol.py`):** `defusedxml` XXE/DTD rejection, discovery (`current-user-principal` → `calendar-home-set` → `VEVENT` filter + direct collection URL), `getctag` fast-path, `calendar-query` + `calendar-multiget` fallback, folded lines, `VTIMEZONE` + `TZID`, all-day `VALUE=DATE`, `DURATION`, `RRULE`/`RDATE`/`EXDATE`, `RECURRENCE-ID` override separation, `VALARM` isolation, malformed single-event skip.
4. **DB Migration & Backup/Recovery (`Tests/Calendar/test_local_caldav_db_and_recovery.py`):** v1 → v2 migration preserving existing rows, `Calendar_Interop/recovery.py` validation for both v1 and v2, ADR-126 `Backup_Recovery` `exclude` mode (strips `secret_ref` to `recovery:setup_required` + marks `reauth_required`, sanitizes URL) and `include` mode (captures, validates, remaps on live restore, retains without touching keyring on `isolated=True`).
5. **End-to-End Local Sync (`Tests/Calendar/test_local_caldav_sync.py`):** Full `httpx.MockTransport` lifecycle through `CalendarScopeService(mode="local")`: create → verify → discover → bind → sync → unchanged ctag no-op → updated etag update → remote vanished item tombstoned (`remote_deleted_at`) → preserved user `local_tags`, `annotations`, `links` → `Copy to Local Editable` → `sync_due_external_bindings` overdue check → re-auth after `reauth_required`.
6. **TUI & Governance (`Tests/Calendar/test_calendar_screen_local_caldav.py` + existing gates):** `CalendarScreen` / `CalendarSyncView` in `local` mode, opt-in auto-sync-on-open (off by default, fires once when enabled & overdue), zero startup DB creation, ADR-097 pre-import payload budget, ADR-299 timer/keybinding guards, `runtime_policy` registry tests, and `ruff`.
