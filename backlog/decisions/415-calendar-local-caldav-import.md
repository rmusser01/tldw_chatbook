# ADR-415: Calendar Local-Mode Read-Only CalDAV Import

Status: Accepted 2026-12-20 (implemented)
Date: 2026-12-20
Renumbering-Provenance: Originally drafted as ADR-414; renumbered to ADR-415 under the 2026-10-25 oldest-Date ownership rule because `414-static-typecheck-gate.md` (2026-12-14) owns ADR-414.
Task: `TASK-47970`
Spec: [Calendar Local-Mode Read-Only CalDAV Import Design](../../Docs/superpowers/specs/2026-12-20-calendar-local-caldav-design.md)
Plan: [Calendar Local-Mode Read-Only CalDAV Import Plan](../../Docs/superpowers/plans/2026-12-20-calendar-local-caldav.md)
Amends: [ADR-386](386-calendar-local-server-interop-and-screen.md)
Preserves: [ADR-097](097-startup-import-and-lazy-screen-budget.md), [ADR-126](126-complete-local-backup-and-recovery.md), [ADR-150](150-design-token-system-and-design-language.md), [ADR-161](161-component-pattern-library.md), [ADR-299](299-tui-keybinding-and-footer-hint-conventions.md), [ADR-353](353-sqlite-store-kernel.md)

## Context

ADR-386 shipped Chatbook's Calendar v1 with full server-mode CalDAV management and reserved provider-provenance columns in `LocalCalendarDB`, while gating `calendar_external_sync` as `REMOTE_ONLY_SOURCES` (`server_required`) in `local` mode. Users operating Chatbook offline or without a companion `tldw_server` need read-only CalDAV calendar import directly in `local` mode without weakening SSRF defenses, leaking credentials into SQLite or backup archives, adding third-party dependencies, or introducing repeating background timers into `CalendarScreen`.

## Decision

1. **Dedicated lazy CalDAV modules under `Calendar_Interop/` with zero new third-party dependencies.**
   Implement local-mode read-only CalDAV import across four focused modules (`caldav_egress.py`, `caldav_credentials.py`, `caldav_protocol.py`, `local_caldav_sync.py`) built on Chatbook's existing core dependencies (`httpx`, `defusedxml`, `keyring`, `pydantic`, `zoneinfo`). Modules are imported lazily on first CalDAV operation so startup import payload (ADR-097) and zero-startup-DB guarantees remain intact.

2. **Desktop-aware guarded CalDAV SSRF / egress policy (`caldav_egress.py`).**
   Layer CalDAV-specific rules over `Utils/egress.py`:
   - Enforce `https://` by default; allow explicitly user-entered LAN/private RFC1918/ULA hosts over HTTPS (for self-hosted Radicale/Baïkal/Nextcloud).
   - Unconditionally block cloud metadata endpoints, link-local, multicast, and unspecified addresses.
   - Allow plain `http://` or loopback hosts (`127.0.0.1`, `::1`, `localhost`) only when explicitly listed in `[web_security] allowed_hosts`.
   - Disable automatic redirects (`follow_redirects=False`, max 5 hops), re-validating every hop, unconditionally blocking `https` → `http` downgrades and public → private/loopback redirects, stripping `Authorization`/`Cookie` headers across cross-origin redirects, and refusing cross-origin XML request body forwarding.
   - Restrict HTTP verbs strictly to read-only methods (`OPTIONS`, `PROPFIND`, `REPORT`, `GET`) with bounded timeouts and a 5 MiB response body ceiling.

3. **Fail-closed OS keyring storage and full ADR-126 `Backup_Recovery` integration.**
   - Store CalDAV passwords/tokens solely in a secure OS keyring under service `tldw_chatbook.calendar.caldav`, referenced from `external_calendar_accounts.secret_ref` by an opaque `caldav:<uuid4>` key. Reject insecure keyring backends (`fail`, `null`, `plaintext`, `file`) fail-closed with `credential_store_unavailable`. Delete secrets on account `revoke` or `delete`.
   - Register `calendar.local` (`external_calendar_accounts.secret_ref` kind `"caldav"` and `server_url` kind `"url"`) in `Backup_Recovery/credential_policies.py` and `Backup_Recovery/credentials.py`:
     - `exclude` mode rewrites non-null `secret_ref` to `recovery:setup_required` and sanitizes `server_url`; restored accounts surface as `reauth_required` until the user re-enters credentials.
     - `include` mode captures active keyring entries into encrypted `credential-recovery.json`, validates archived DB references on restore, remaps restored secrets to fresh `caldav:recovery_<hex>` slots on live restore without clobbering existing host credentials, and retains without mutating host keyring under `isolated=True`.

4. **`LocalCalendarDB` schema migration `SCHEMA_VERSION` 1 → 2.**
   Add `external_calendar_accounts`, `external_calendar_bindings`, and `calendar_sync_events` tables and indexes idempotently in `LocalCalendarDB`, bumping `SCHEMA_VERSION` from `1` to `2`. Retain both v1 and v2 schema definitions in `Calendar_Interop/recovery.py` so existing v1 backups validate and restore cleanly alongside v2 databases.

5. **`runtime_policy` transition and zero-timer opt-in sync-on-open.**
   - Transition `calendar_external_sync` in `runtime_policy/registry.py` from `REMOTE_ONLY_SOURCES` to `SEPARATED_SOURCES` and remove `remote_only=True` from CalDAV operations in `CalendarScopeService` / `ServerCalendarService` (keeping `calendar.memberships` server-only).
   - Support manual on-demand `Sync Now` in both modes, plus an opt-in `[calendar] auto_sync_caldav_on_open = false` setting (default off). When enabled, entering `CalendarScreen` in `local` mode runs one non-blocking background sync pass for enabled bindings whose `next_scan_at <= now` — preserving ADR-299/ADR-386's zero-repeating-timer rule.

## Alternatives Considered

- **Third-party `caldav` + `icalendar` optional extra:** Rejected because it introduces two external dependencies, makes enforcing our exact per-hop SSRF/redirect/body-size rules awkward inside third-party HTTP sessions, and makes local CalDAV unavailable in default installs.
- **Strict public-IP-only SSRF (blocking all LAN hosts unless allowlisted):** Rejected for Chatbook's desktop/local runtime because self-hosted LAN/Tailscale CalDAV servers over HTTPS are a primary local-mode use case; public→private redirects and metadata endpoints remain unconditionally blocked.
- **`Backup_Recovery` exclude-only (never capturing CalDAV secrets) or local `0600` keyfile fallback:** Rejected in favor of fail-closed OS keyring storage with full ADR-126 `include`/`exclude` backup parity so encrypted full backups can cleanly restore local CalDAV accounts without introducing plaintext/file-backed credential storage.
- **Automatic background polling timer in `CalendarScreen`:** Rejected because ADR-299/ADR-386 forbid repeating screen timers and silent background network requests violate local-first user expectations; opt-in overdue sync-on-open gives convenience without timers or surprise traffic.

## Consequences

- **Positive:** Offline/local-first users gain full read-only CalDAV import with parity across `CalendarSyncView`, strict SSRF/XXE/keyring security, clean ADR-126 backup/restore behavior, and zero new dependencies or startup cost.
- **Trade-offs:** Adds a v1→v2 SQLite schema migration and ADR-126 credential policy entries for `calendar.local`, and requires maintaining a bounded RFC 5545 `VEVENT`/`VTIMEZONE` parser in-repo (scoped strictly to read-only `VEVENT` import; `VTODO` and outbound writes remain deferred to `TASK-47975`).
