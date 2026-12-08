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

The mobile API supervises the same retained native Console as the served
terminal. It uses the existing browser sign-in, same-origin/CSRF gates and
`[web_server] mobile_surface` exposure gate. With that gate disabled, `/m`, assets,
manifest, API and stream are unregistered (404).

The canonical HTTP protocol is version **1**. An explicit Create/Open action first
uses `POST /api/v1/mobile/console/host` with exactly `{protocol_version: 1}` to
verify cutover and native execution admission. It then issues one exact-host
command ticket and submits once. `GET /console/snapshot` discovers live identities;
`POST /commands/tickets` and `/commands` route to the native owner;
`GET /commands/{command_id}` observes uncertain outcomes. These paths are
relative to `/api/v1/mobile`. Old create/send/cancel/decide requests and stale
protocols return `reload_required`; they cannot silently run old browser mutations.
The phone page opens on Chats and uses these canonical controls.

Chats, notes and media use named buttons that work with Tab, Enter and touch, and returning to a list restores focus.

The login and terminal pages show **Phone view** on narrow screens when the server registered the mobile route.

GET sessions/history, notes and media use canonical native read-only services,
without creating DBs, migrating schemas, starting a child or selecting a terminal
tab. `GET /conversations/{id}/workers` reads at most 20 native history headers
with an explicit keyset continuation; `/workers/{run_id}` reads only the selected
conversation-bound child result in windows of at most 2000 Unicode code points.
Finished history never grants live controls, even when its recorded status lags. History is bounded and paginated. Notes and media remain read-only; their
bodies render as inert plain text. No notes/media create, edit, ingest or delete
route is exposed. Missing/incompatible stores refuse rather than creating them.

Live native projections include background/viewless work and ordinary decisions
supported by the native owner. Unsupported scopes require Open terminal. Streams
carry bounded change/reset hints; full snapshots recover state. Losing a browser
subscription revokes that client's answerability without stopping native runs or
other phones. Loss/overflow cannot create authority or supply a command outcome.
Reconnect never replays a command; query its receipt and require another explicit
action if the result remains unavailable.

The retired mobile engine, provider gateway and `<user data dir>/mobile/` DB
construction no longer execute. Existing legacy data requires the explicit reviewed
consolidation operator flow; API reads never migrate it. The native App retains
execution ownership, normal hooks, source checks and permission decisions. There is
no service worker or offline execution. The manifest/icons still support a phone
browser's add-to-home-screen feature.

The Chats view merges saved/live identities, labels Global separately from a named
Default workspace, and shows latest activity plus textual availability. Selecting
a chat or worker only changes this page. Main-agent Send, Steer, Redirect and Stop
carry the confirmed chat incarnation and applicable run/turn; worker guidance and
Stop carry the exact handle and run. Supported approvals/questions use the native
choices, while unsupported reviews retain an Open terminal link.

Drafts stay in page memory per owner/chat/incarnation and, for workers, handle/run.
Only acceptance of the exact submitted draft revision clears it. Preparing is not
acceptance; queued guidance does not confirm consumption; Stop requested does not
confirm physical exit. Lost responses retain the command ID for receipt queries.
Reconnect refreshes snapshots and queries without bootstrap, reticket or replay.
Uncertain/disconnected state pauses controls and keeps drafts. Fresh admitted
native target metadata can restore exact controls while the page honestly shows
loading history; bulk transcript completion is independent of target confirmation.
Both projection and receipt pagination must finish before history acknowledgement,
and their existing end cursors support retries without replaying bodies. While
older history loads, a separate latest-output excerpt remains visible: at most
2000 Unicode code points and 8 KiB serialized, from the same admitted native
message visibility. It prefers the current native assistant even when tool rows
follow it. This explicit content window is absent from discovery and disappears
only when coherent chronological history contains that exact window. Reload/closing the
page has no draft-durability promise; no browser storage or offline queue is used.

Browser equivalents of the native design language reuse the existing semantic
palette and single-column layout, alongside the unchanged Library:

| Native semantic pattern | Browser equivalent |
| --- | --- |
| Action rest / hover | Existing surface/accent variables; hover changes brightness only for enabled controls |
| Non-obscuring focus | Two-pixel external `--focus` outline; keyboard-visible on buttons, links, disclosure, fields and transcript |
| Disabled | `--disabled-bg` and readable `--disabled-text`, full opacity; explicit connection/target reason |
| Status / attention | Text labels and polite live regions; last confirmed update independent of transport state |
| Messages / tool activity | Inert text nodes, wrapping bodies and native disclosure with bounded scroll area |
| Navigation / composer | Labelled Back, touch targets of at least 44 CSS pixels, safe-area insets and visual-viewport sizing |

The transcript owns scrolling, so long output and a reduced keyboard viewport keep
the composer reachable. On macOS Safari/WebKit, Option-Tab reaches all controls
when the system's ordinary Tab preference skips buttons. Browser-engine checks
are separate from physical iPhone/Safari, Android/Chrome and VPN qualification.

### Qualification status

Task11 has driven an actual TLS server and retained native AppService child with
one selected canonical profile and a controlled provider. Its fresh unseeded
first Send, phone continuation, terminal reattachment and terminal interaction
checks are recorded in the [qualification packet](../../Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md).
Cold Create/immediate Send and four distinct owned-process shutdown/crash cases
also pass. Separate actual-browser epochs qualify two chats/two workers, an
admitted local tool and decision, original-ID queries after lost acknowledgements,
expiry/revocation, stale attachments, bounded overflow and mobile-off behavior.
The packet records exact source epochs and final review status. Physical
phone/VPN operation is unverified; a narrow Chromium viewport does not establish that hardware/network result.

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
