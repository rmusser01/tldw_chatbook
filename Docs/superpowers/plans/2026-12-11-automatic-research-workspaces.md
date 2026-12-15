# TASK-1602.16.12 — [Automatic Research workspace sync](../../../backlog/decisions/393-automatic-research-workspaces.md)

ADR required: yes
ADR path: backlog/decisions/393-automatic-research-workspaces.md
Reason: Recurring exchange must respect the exact owned workspace selection and independent consent for dependent libraries.
1. Test durable opt-in, scope changes, disabled categories, failures, overlaps and stop during a pass.
2. Bind Settings consent to the selected account, enrollment, stores and choices. Use the existing app timer and native workspace exchanges in dependency order, retaining review and file checks.
3. Exercise an authenticated home with local and remote writes, restart, server-only edits and stopping. Run targeted Settings and sync regressions and document the result.

## Verification

Both [authenticated timer scenarios](../../../Tests/Sync_Interop/test_automatic_research_live.py) passed against a disposable tldw_server at `6150f4bc86`. The first used independent Notes and Media schedules plus all seven workspace selections. A second timer pass returned native edits and both versions of the Studio image, a restart received a server-only change, and Stop kept later changes separate. The other scenario retained the original share and its grant, excluded a private draft and recipient content, and preserved both sides of a rename conflict.

The [control tests](../../../Tests/Sync_Interop/test_automatic_research.py) include a recovery pause, revocation during capture and a disconnected home. Focused Settings tests, preflight, changed-line Ruff and Bandit passed. A baseline comparison reproduced the same 26 mypy diagnostics in sync_state_repository.py and app_manual_sync.py at `87c2e11362`.
