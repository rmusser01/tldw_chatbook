# Web Server Module for tldw_chatbook

This module provides web server functionality for running the tldw_chatbook Textual TUI application in a web browser using `textual-serve`.

## Installation

To use the web server functionality, install the optional dependencies:

```bash
pip install tldw_chatbook[web]
```

Or if installing from source:

```bash
pip install -e ".[web]"
```

## Usage

### Method 1: Using the --serve flag

Run the main CLI with the `--serve` flag:

```bash
tldw-cli --serve
```

Additional options:
```bash
tldw-cli --serve --host 127.0.0.1 --port 9000 --web-title "My TUI App"
```

### Method 2: Using the dedicated tldw-serve command

```bash
tldw-serve
```

With options:
```bash
tldw-serve --host 127.0.0.1 --port 9000 --title "My TUI App" --debug
```

## Configuration

You can configure default settings in your `~/.config/tldw_cli/config.toml`:

```toml
[web_server]
enabled = true
host = "localhost"
port = 8000
title = "tldw chatbook"
font_size = 16
debug = false
# Required for non-loopback access. Prefer the dedicated environment variable
# or OS keyring to storing this credential in plaintext here.
access_token = ""
# Exact browser-facing origin. Required for wildcard binds.
public_url = ""
# Set both for direct TLS, or neither when a trusted proxy terminates TLS.
tls_certificate = ""
tls_private_key = ""
# Literal immediate-proxy IP addresses only; forwarded headers from all other
# peers are ignored.
trusted_proxy_addresses = []
# Emergency plaintext development override; keep false for normal use.
allow_insecure_remote_http = false
# Phone companion surface at /m (page, REST API, stream). Set false to
# disable the surface; its routes then 404 as unregistered.
mobile_surface = true
```

`font_size` controls the browser terminal text size in CSS pixels. The default
is `16`, approximately the same text size as a terminal configured to 12 points.
Font family, display scaling, and the available character grid can still affect
appearance and wrapping.

A valid `?fontsize=12` URL parameter overrides the saved setting for that page;
otherwise `[web_server] font_size` takes precedence over the default. Existing
saved sizes are preserved. To adopt the new default on an existing profile, set
**Settings → Appearance → Web font size (px)** to `16`, or update the config and
reload the page. Valid sizes are whole numbers from `6` to `32`.

## Remote access and authentication

The default `localhost` bind is local-only and permits automatic login from a
loopback browser. A non-loopback bind fails closed unless all of these are true:

1. a dedicated Chatbook web access token is available;
2. `public_url` names the exact browser-facing origin for a wildcard bind; and
3. the connection uses direct TLS or an HTTPS-terminating trusted proxy.

The admission token is resolved in this order:

1. `TLDW_CHATBOOK_WEB_ACCESS_TOKEN`;
2. `[web_server].access_token`;
3. OS keyring service `tldw_chatbook_web`, account `access_token`.

Use a password manager, service secret facility, or the dedicated keyring entry
to provision the value. Do not reuse an LLM-provider, MCP, or tldw API key, and
do not put the credential in a URL or command-line argument. Remote browsers log
in at `/auth/login`. Chatbook may also issue a one-use `/auth/bootstrap` link;
the nonce expires after 120 seconds, is consumed on exchange, and is removed from
the visible URL.

For direct TLS, configure both `tls_certificate` and `tls_private_key`. Behind a
TLS-terminating reverse proxy, set HTTPS `public_url` and list only the proxy's
literal immediate-peer IP address in `trusted_proxy_addresses`. The proxy must
overwrite forwarded client, host, and scheme headers. Authentication does not
encrypt traffic. `allow_insecure_remote_http = true` is an emergency development
override that exposes terminal, chat, Canvas, and credentials to network
observers and emits a warning; a firewall does not make plaintext equivalent to
TLS.

Successful login creates an opaque browser session. Sessions persist across
restarts in `web_sessions.json` in the user data dir, which stores cookie
digests only and is written with mode 0600. Sessions expire after 30 days idle
(sliding with activity) or 180 days absolute by default; configure whole-day
values with `[web_server] session_idle_timeout_days = 30` and
`session_absolute_timeout_days = 180` (minimum 1; the absolute value must be at
least the idle value). Stopping the served process closes live channels but no
longer revokes sessions — sign out or revoke devices on `/auth/devices`. The
trusted Canvas preview's explicit inner **Close** control revokes that Canvas
view, not the browser's full Chatbook session. The served page's outer
**Hide Canvas** control only hides its pane; the iframe and authority remain
live. Closing an ordinary browser tab is not a guaranteed revocation action.
The dedicated token admits the full Chatbook app on this host; it is not a
multi-user account, filesystem, or database isolation system. Canvas
capability URLs are narrower: a copied or guessed URL cannot reuse another
browser session's Canvas authority.

Passkeys (WebAuthn) are an alternative sign-in path. Register one from
`/auth/devices` with **Add a passkey** (registration routes require an
authenticated session plus the CSRF token) and sign in from `/auth/login`
with **Use passkey**; a completed ceremony mints the same persistent
device session as token login, labelled with a `(passkey)` suffix. The
WebAuthn relying party is the `public_url` host, and relying-party ids
must be registrable domains: with the default localhost bind, an unset
`public_url`, or an IP-literal host, the pages omit the passkey controls,
`/auth/devices` shows a "Passkeys need a domain origin" notice, and QR
pairing or token login remain the path. The server stores public key
material only, in `webauthn_credentials.json` in the user data dir
(written with mode 0600). Losing or deleting that file logs every passkey
out — QR/token login still works, and individual credentials can also be
removed on `/auth/devices`. Each login must advance the credential's
stored signature counter; a counter regression (a cloned authenticator)
rejects the assertion. Passkeys need the `fido2` library (`>=2,<3`),
installed with the `web` extra.

### Incident response

If a token, browser session, proxy, or served host may be compromised:

1. stop the served Chatbook process **and** revoke every device — use
   **Revoke all** on `/auth/devices`, or delete `web_sessions.json` from the
   user data dir while the process is stopped (stopping alone no longer
   revokes persisted sessions);
2. rotate the dedicated token in its actual source and remove the old value —
   token rotation additionally invalidates bootstrap pairing;
3. verify the certificate/private key, exact `public_url`, and literal trusted
   proxy list, then restart;
4. inspect host and reverse-proxy logs using your normal operational controls
   before admitting remote browsers again.

Turning off **Settings > Privacy & Security > Enable Canvas tools, actions, and
browser delivery** immediately revokes Canvas delivery and execution and keeps
stored artifacts. It does not revoke full Chatbook browser access. Re-enabling
Canvas requires saving the setting and restarting Chatbook.

Canvas runtime build, catalog, policy, and verified executable bytes are captured
for the process lifetime. After a packaged runtime or policy update, stop and
restart the served parent **and all children** (or the native Chatbook host).
Browser refresh or reopening a preview does not load a new policy. The private
parent/child protocol requires matching snapshot identities; mixed versions or
snapshots leave Canvas unavailable while the terminal remains usable. Unknown,
missing, and revoked profiles preserve source/history/export without substituting
another runtime. Scripts-disabled V2 openings show inert source. The packaged
`canvas-v2-mermaid-1` subset is admitted as the diagram default after local
Chromium qualification; this does not claim hosted-CI or cross-engine coverage.
Neither an environment variable nor a conversation archive can install or enable
a profile.

After revocation, preserve or export the original source/history and explicitly
create a new Canvas under an allowed profile; never edit an old profile's pinned
bytes to substitute a renderer. Complete process replacement invalidates old
shell loads and pending confirmation receipts. The qualification record in
[Canvas V2 verification](../../Docs/Canvas/V2_VERIFICATION.md) distinguishes
separate-parent/all-child replacement tests from mounted routing and packaging
checks; a browser refresh is not evidence of a policy update.

## Privilege boundary

Served mode runs the full trusted Chatbook application with the permissions of
its host process; it is not an OS sandbox. User-armed raw CLI and Terminal
features retain their documented full host authority when available. The strict
zero-egress promise applies only to generated code inside the bounded Canvas V1/V2 runtimes:
that code has no network, host filesystem, cookies/storage, Chatbook API, or
parent-DOM access. Trusted Chatbook code and user-confirmed Canvas submit or
download actions sit outside that generated runtime. See the
[Canvas user guide](../../Docs/User_Guide/console/canvas.md) and
[V1 compatibility boundary](../../Docs/Canvas/V1_RUNTIME_COMPATIBILITY.md) and
[V2 compatibility boundary](../../Docs/Canvas/V2_RUNTIME_COMPATIBILITY.md).

## Mobile companion surface

`/m` is a phone-first companion page for a served Chatbook: chat and
tool-call approvals for conversations initiated from the phone, plus reading
of this server run's mobile conversations (earlier runs' conversations are
listed and restored on demand — see the limits below). It is not the full
served terminal. The
mobile surface runs its own engine over its own databases under
`<user data dir>/mobile/`, so it shows only mobile-initiated conversations;
desktop conversations stay on the desktop surfaces.

Reach it through the **Phone view** link on the login page (shown on narrow
screens) or at `/m` directly. It uses the same browser sign-in as the rest
of the served app. `tldw-serve --pair` prints a one-use QR that signs a
phone in before serving (this requires `public_url`).

Chats, notes and media use named buttons that work with Tab, Enter and touch. **Load more** requests the next page, and returning to the list preserves the pages already opened.

The login and terminal pages show **Phone view** on narrow screens when the server registered the mobile route.

**Library tab (Phase 2b).** Next to Chats, a bottom-tab **Library** view
offers read-only browsing of the main desktop libraries — unlike the chat
engine, it reads the app's own notes and media databases, not the
mobile-only data dir. Notes (`GET /api/v1/mobile/notes`, full reader at
`/notes/{id}`) and media items (`GET /api/v1/mobile/library`, detail with
transcripts at `/library/{media_id}`) list 50/25 per page with a
Load-more button. These four GET routes are the surface's only library
access: no write, create, edit, delete, or ingest path to notes or media
exists on `/m`, and reading views refresh on open only (no extra
polling). Everything renders as plain text (`textContent` only), so note
and transcript bodies are always inert.

**Desktop approval relay (Phase 2c, ADR-236).** When Canvas browser
delivery is enabled, approval rounds raised by desktop terminal sessions
(served child Apps) reach `/m`'s approvals inbox alongside mobile-initiated
ones — each card tagged **desktop** or **phone** — and a decision made on
the phone routes back over the parent's loopback control broker to the
owning desktop session, releasing the waiting agent run there. Desktop run
completions also push to the phone as live cross-surface events (the
`run_status` event over the existing stream), which resync an open chat and
refresh the approvals inbox; this is update-level sync, not token-level
transcript streaming. The relay covers rounds raised for the ACTIVE session
while its Console view is mounted. Rounds raised while the Console screen
is unmounted, and rounds for parked background sessions, are not relayed.
Fail-closed is the rule on every failure: a disconnecting or unresponsive
child (2 s routing budget) drops its rounds from the phone and the desktop
child's own timeout/deny semantics govern, and with Canvas disabled the
relay is entirely inert — no broker exists, and desktop approvals stay
invisible on the phone (a documented limitation, not an error). The phone's
decision authority equals the desktop user's: same single operator, riding
the authenticated mobile API and the child-secret loopback hop.

v1 limits:

- Desktop approvals reach the phone only through the relay above — only
  while Canvas is enabled and the round's Console view is mounted; every
  other desktop round (unmounted Console screen, parked background
  session) waits on the desktop user, exactly as before.
- Conversations survive a server restart: the sessions list also shows
  persisted conversations from `<user data dir>/mobile/` (pre-existing rows
  were written under the same schema), listed lazily without loading their
  trees — a conversation's history is restored on first read or send
  through the same resume machinery the desktop uses.
- Desktop activity reaches the phone at completion level via the relay's
  run-status pushes; the 12-second/focus-regain polling syncs within
  mobile-initiated conversations (the isolated mobile databases cannot see
  desktop conversations). Not live transcript streaming. The phone's own
  runs do stream over a WebSocket while it is connected.
- There is no service worker and no offline support; with no connection the
  page shows the last synced state.
- REVIEWED run hooks never fire on mobile sends (`ensure_run_hooks` is not
  wired on this path). Hooks that are unreviewed or fail their configuration
  check still refuse sends, fail-closed.
- Approval rounds mount only for the most recently activated session.
- Conversations created without an explicit workspace (the default) expose
  no local `fs_*`/`git_*` tools to the agent.
- `[web_server] mobile_surface = true` (the default) enables the surface.
  With `false` the page, its assets and manifest, the REST API under
  `/api/v1/mobile/*`, and the stream all 404 as unregistered routes.
- A web app manifest and icons are served, so a phone browser's
  add-to-home-screen installs `/m` as a standalone app.

## Binary Distribution

When packaged as a binary (future feature), users will be able to:

1. Download a single binary file
2. Run it with `--serve` to launch in web mode
3. Access the TUI through their browser without installing Python or dependencies

## Troubleshooting

If you get an import error, ensure textual-serve is installed:

```bash
pip install textual-serve
```

To check if web server dependencies are available:

```python
from tldw_chatbook.Web_Server import WEB_SERVER_AVAILABLE
print(f"Web server available: {WEB_SERVER_AVAILABLE}")
```
