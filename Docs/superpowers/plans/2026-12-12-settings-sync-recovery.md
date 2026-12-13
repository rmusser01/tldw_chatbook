# TASK-1602.28 — Settings sync recovery

ADR required: yes
ADR path: backlog/decisions/399-settings-sync-recovery.md
Reason: introduce a common Settings workflow and explicit reviewed decisions within existing native owner transactions.

1. Exercise the Settings entry, cancellation and stale decisions with targeted tests.
2. Reuse existing owner comparisons and retry controls. Add scoped two-version review for competing native Notes, Chat conversations and Media, preserving recovery gates and the deletion ledger.
3. Qualify on two real installations with one authenticated disposable home. Resolve competing changes, exchange follow-up edits in both directions and document limitations.

## Verification on December 12

The [paired test](../../../Tests/Sync_Interop/test_settings_sync_recovery_live.py) ran against tldw_server `580c5c6312`. Each scenario enrolled two independent file-backed Chatbook profiles against one authenticated, disposable loopback home. Both changed the same seven records before the second reconnected.

- Choosing home through the mounted Settings dialogs passed in 231.63 seconds. The test inspected both values in every comparison before selecting the home copy.
- Keeping offline edits through the Settings owner services passed in 249.18 seconds. An earlier setup attempt stopped before conflicts because the second device did not expose automatic Media sync. The rerun completed both enrollments. The setup failure remains unexplained.
- Both scenarios checked the chosen values on the server and both devices, then sent new edits from each device through the home to the peer. Chat attachments and managed originals retained their bytes. The test invoked production polling callbacks explicitly.
- The paired cases used a Database Note, conversation title, Media title, bookmark title, personal collection description, recipe details and owned workspace description. Routing tests cover the seven separate Research choices. These cases do not exercise every nested artifact or a deployed server.
- Nine native owner cases and eight Settings cases passed. Checks include declined or stale comparisons, frozen Notes and Chat requests, enrollment boundaries, changed targets, and individual Research routes.

The worker contract initially mistook the Settings helper for the Console worktree action because they shared a name. The Settings helper now has a specific name. Recovery notifications use literal text. Both affected preflight checks passed on rerun with unchanged baselines. Ruff found the same nine existing findings in settings_screen.py as at HEAD. The other touched modules passed lint. Formatting was checked for new files and changed regions. Bandit at medium severity and above and git diff whitespace checks passed.

The broader targeted run passed 157 tests across Notes first link, collision handling, Chat replicas, Media, automatic exchange and Settings. Two frozen-request cases and three Research routing and status cases were added afterward and passed in the focused runs. With the two live scenarios, this covers 164 distinct cases. No full suite was run.
