# Shared served Console and mobile qualification

Qualification summary for [PR #3345](https://github.com/rmusser01/tldw_chatbook/pull/3345) ([ADR-244](../../../../backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md), [TASK-39433](../../../../backlog/tasks/task-39433%20-%20Design-shared-Console-ownership-and-mobile-agent-supervision.md)).

## Verified software scope

- **Shared execution ownership & served lifecycle:** `ConsoleExecutionOwner` OS lease on the physical `agent_runs.db` resource; read-only store isolation (`open_read_only`); retained `TldwCli` AppService child across terminal WebSocket disconnect, takeover, mouse/paste/resize, and Canvas disablement (`Tests/Web_Server/test_served_console_hosts.py`, `test_console_web_driver.py`, `test_served_shell_browser.py`).
- **Authenticated control transport & mobile API:** Private control protocol v3 and HTTP `/api/v1/mobile` protocol v1; 5-minute HMAC command tickets and `console_command_receipts` deduplication; bounded snapshots, pagination, and exact-target Send/Steer/Redirect/Stop/subagent controls without desktop tab switching or draft clobbering (`Tests/Web_Server/test_mobile_shared_console.py`, `test_mobile_service.py`).
- **Legacy mobile consolidation & recovery:** Read-only preflight (`profile_paths.py`) refusing incompatible unmerged previews before writer setup; `consolidate-mobile --preview/--apply` and `recover` with exclusive ADR-126 maintenance admission, two-partition capture/rollback, receipt-first idempotent resume, imported `agents.history` custody, and immutable `mobile_import_authority_holds` across runs, chains, goals, wakes, and workspace bindings (`Tests/Backup_Recovery/test_mobile_*`, `Tests/DB/test_mobile_*`).
- **Served browser & mounted App UAT:** Production TLS server + retained `TldwCli` AppService child against an unseeded canonical profile with a scripted provider, verifying terminal/phone continuity, cold phone Create + Send, live decision handling, worker controls, auth/CSRF/origin gates, Notes startup candidates, and persisted-message reopen.

## Out of scope / unverified boundaries

The following are outside automated software qualification and remain out of scope for this release:

- Physical iPhone/Safari, Android/Chrome, and live VPN sessions
- Live external LLM provider runs and real-user profile migration
- Native (non-served) Console phone attachment (Phase 2)
- Full-repository test sweep (CI runs the repo's tiered PR lanes; local runs remain targeted unless explicitly requested)
