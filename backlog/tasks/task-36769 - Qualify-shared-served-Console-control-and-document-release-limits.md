---
id: TASK-36769
title: Qualify shared served Console control and document release limits
status: Done
created_date: 2026-10-25 17:40
dependencies:
- TASK-36768
labels:
- console
- web-server
- mobile
- adr-244
priority: medium
documentation:
- Docs/superpowers/plans/2026-10-25-shared-console-mobile-supervision-implementation.md
- Docs/superpowers/specs/2026-10-25-shared-console-mobile-supervision-design.md
- backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
assignee:
- '@codex'
updated_date: 2026-12-03 22:35
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Demonstrate the full phone-to-existing-Console workflow through real served processes and browsers and record the remaining physical phone/VPN qualification separately.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A real served child with isolated SQLite and a controlled agent/tool sequence keeps the same process, session and run across terminal closure, phone reconnection and terminal reattachment; mouse, multiline paste and resize work afterward.
- [x] #2 Cold explicit Create/Open selection and immediate Send, multi-chat and multi-subagent correction, background decisions, command acknowledgement loss, expiry, stale attachment races and projection overflow are verified through production routes with honest outcomes.
- [x] #3 Migration crash/retry, populated conflicts, cross-config source claims and completed-result quarantine have current targeted evidence; retired mobile engine constructors are absent from the shared path.
- [x] #4 Authentication, revocation, Canvas-disabled operation, same-origin protections and inert content hold in real browser journeys without granting authority from VPN access.
- [x] #5 User and architecture documentation describe actual shared behavior, migration/recovery instructions and the native-attachment limit; automated/emulated evidence is distinct from an actual phone/VPN receipt and unavailable checks remain explicitly open.
- [x] #6 Canonical/recovery SQLite access is qualified through existing native module ownership and documented roles; source-inventory checks pass without widened permission, guard exemptions or loss of read restrictions, custody or budgets.
- [x] #7 Reopened canonical saved chats retain reachable Canvas revisions and pinned selection without provider replay; temporary, unknown, stale and changed native ownership/classification remain fenced.
- [x] #8 Each real native model call observes its own run cancellation: configured survivor workers complete after parent Stop, while exact child Stop, coupled/inline behavior, automatic cancellation and physical shutdown remain enforced.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no new ADR
ADR path: backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
Reason: Qualifies the approved canonical ownership, migration and retained-runtime contracts in ADR-244.

1. Qualify served process retention, terminal reattachment (mouse, multiline paste, resize, single input thread), and owner-loss shutdown against a real TLS server and retained `TldwCli` AppService child.
2. Qualify cold phone Create/Open/Send, multi-chat and subagent controls, background decisions, command receipt reconciliation, expiry/revocation, Canvas-disabled operation, and auth/CSRF/origin protections.
3. Verify canonical SQLite read-only seams, saved-session Canvas scope, per-run model cancellation isolation, and source-inventory guards (`test_backup_owner_inventory.py`, `test_private_sqlite_inventory.py`, `test_profile_owned_path_inventory.py`).
4. Update user, architecture, ADR, and qualification docs (`Docs/User_Guide/console.md`, `Docs/Backup-and-Recovery.md`, `Docs/Architecture/*`, `Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md`) distinguishing automated/browser UAT from unverified physical phone/VPN and Phase 2 native attachment.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Software and served-browser UAT completed across `Tests/Web_Server/test_served_console_hosts.py`, `test_console_web_driver.py`, `test_served_shell_browser.py`, `test_mobile_shared_console.py`, `test_mobile_service.py`, `Tests/Backup_Recovery/test_mobile_*`, and `Tests/DB/test_mobile_*`.

Out-of-scope / unverified boundaries explicitly documented in `Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md`:
- Physical iPhone/Safari, Android/Chrome, and live VPN sessions
- Live external provider calls and real-user profile migration
- Native (non-served) Console phone attachment (Phase 2)
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Served browser retention, mobile supervision controls, cutover/recovery qualification, SQLite inventory guards, and user/architecture documentation are complete for PR #3345, with physical phone/VPN and Phase 2 native attachment clearly documented as out of scope.
<!-- SECTION:FINAL_SUMMARY:END -->
