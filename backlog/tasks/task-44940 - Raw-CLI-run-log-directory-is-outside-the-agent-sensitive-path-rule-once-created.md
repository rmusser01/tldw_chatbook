---
id: TASK-44940
title: Raw CLI run-log directory is outside the agent sensitive-path rule once created
status: In Progress
assignee:
  - '@claude'
created_date: '2026-12-03 21:00'
labels:
  - console
  - raw-cli
  - security
priority: medium
dependencies:
  - TASK-44900
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-44900 made the Raw CLI create its private run-log directory, `.local-command-runs`, directly in the profile's user data directory (ADR-094's app-private home for these logs). The logs hold the exact command text and its output, which can include secrets.

Once that directory exists, the agent-facing sensitive-path rule no longer covers it. The rule exempts every existing directory in the user data directory, and refuses only loose files directly inside it. `is_sensitive_path` therefore returns False for the directory and for every log file under it. Two things currently keep agents out:
- The sandboxed file tools refuse any dotted path component.
- A workspace binding that contains the user data directory is refused.

Neither is a statement that these logs are protected. A user-set `[tools] file_sandbox_root` at or above the data directory is not checked against the protected directories the way a workspace binding is. The log files are also written 0644 inside 0755 run directories; only the container itself is 0700.

The skill trust store had the same shape and got a whole-subtree carve-out (`_sensitive_skill_trust_dir`). That carve-out would also refuse the run-log writer, which deliberately reuses the agent check for its own paths, so the writer would need to bind through an app-private check instead.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every agent-facing file tool refuses the Raw CLI run-log directory and every file under it, whatever sandbox root or workspace binding is configured
- [x] #2 Raw CLI commands still write their run logs there on a fresh and on an existing profile
- [ ] #3 Run-log directories and files under the Raw CLI container are owner-only
- [x] #4 Tests show a configured sandbox root at or above the user data directory cannot read a Raw CLI log
<!-- AC:END -->

## Implementation Plan

1. Add a config accessor for the Raw CLI container (`get_user_data_dir() / profile_paths.LOCAL_COMMAND_RUN_LOG_CONTAINER`), so the kernel-layer denylist can resolve it without importing Backup_Recovery.
2. `Utils/sensitive_paths`: resolve that container lazily (like `_sensitive_skill_trust_dir`) into the context's whole-subtree `dirs`. Every consumer -- `is_sensitive_path`, `sensitive_exclusions_under` (git pathspecs, workspace worker, scans), `find_root_binding_conflict`, `refuses_new_directory_chain` -- then refuses it with no per-tool change.
3. Add `app_private_run_log_context(base, context)`: when `base` is exactly that container (resolved, not a link), return the agent context minus that one carve-out; otherwise `None`. Outside the container the two contexts give identical verdicts, so the writer can open no new path.
4. `RunLogWriter._bind_under_scope`: bind through that context when it applies (agent rule otherwise, unchanged), and in that case create run directories 0700 and files (segments, MANIFEST, .gitignore) 0600.
5. Regenerate the remote worker bundle; allow the new accessor's stubbed config import in the bundle test.
6. Tests: unit rule tests (container, run dir, log, exclusions, binding gate, writer context equivalence outside the container); both tool families refusing a real Raw CLI log under a configured sandbox root / workspace root at, above and inside the user data directory, each with a permissive control; Raw CLI on a fresh and an existing profile with owner-only modes. Mutation-check each.
7. Architecture guards, preflight, notes; report the existing-log permission question to the owner.

## Implementation Notes

**Awaiting the owner (AC #3, left unchecked).** Everything the run-log writer creates under the Raw CLI directory is now owner-only (run directories 0700; segments, MANIFEST and `.gitignore` 0600), on fresh and existing profiles. Logs written before this change (TASK-44900 onward, 2026-12-03; the directory never existed before that, because the writer's bind refused it) keep the modes they were written with: 0755 run directories, 0644 files and `.gitignore`. They sit inside the 0700 directory, inside the user data directory that config hardens to owner-only on every resolution, so another local user cannot reach them today, and agent tools are now refused them like every other entry there. Whether to tighten those existing entries is the open question:
- A (recommended): leave them. Access is already owner-only through two 0700 ancestors; nothing is lost.
- B: tighten them once: chmod existing run directories and files under the directory to 0700/0600 on the first Raw CLI bind after upgrade (a walk of all history, made one-off by a marker or repeated per command).
- C: on each bind, only re-assert 0700 on the directory itself (one `chmod`), which keeps the protection the old entries rely on if that mode ever drifts.

**Approach: one rule, one app-private exception.**
- `Utils/sensitive_paths`: the Raw CLI directory (`config.get_local_command_run_log_dir()`, new; `get_user_data_dir() / profile_paths.LOCAL_COMMAND_RUN_LOG_CONTAINER`) joins the context's whole-subtree `dirs`, resolved lazily like the skill trust store (`_sensitive_local_command_run_log_dir`). Every consumer of the context therefore refuses it with no per-tool change: `is_sensitive_path` (both file-tool families and their enumerators, Console `@` references), `sensitive_exclusions_under` (git pathspecs, the pinned workspace worker's exclusions, project-index and external scans), `find_root_binding_conflict` (folder bindings, notes sync) and `refuses_new_directory_chain`. The accessor lives in config because the kernel-layer denylist may not import `Backup_Recovery` (layer-direction allowlist only shrinks).
- `app_private_run_log_context(base, context)`: returns the context without that one entry only when `base` is exactly the Raw CLI directory (resolved, exact equality, not a link); otherwise `None`. Only `dirs` entries equal to it are dropped, so outside the directory it decides every path exactly as the agent context does, and the direct-child rule still refuses the directory until the Raw CLI owner has created it (the writer still cannot create it, as TASK-44900 designed). A cheap parent check skips the ~1 ms config read for every other base (measured: 1,160 us to 22 us per agent-run bind).
- `RunLogWriter._bind_under_scope` checks both its paths with that context when it applies and with the unchanged agent rule otherwise; the same decision sets owner-only creation (`mkdir(mode=0o700)`, an `open()` opener with 0600). No writer method was added, so the stock-writer anchors (`activation._explicit_writer_root`'s 12 methods) are unchanged.
- Other callers of the agent check only gain refusals inside the directory; none reads it. Model-facing `search_run_log` never resolves `local_command` runs (cross-run search lists primary runs only).

**Verification.**
- AC #1/#4: `Tests/Chat/test_console_raw_cli_run_log_privacy.py` writes a log through the real Raw CLI controller at the production root on a fresh private profile. `[tools] file_sandbox_root` saved through `save_setting_to_cli_config` at, above and inside the user data directory: `read_file` (relative and absolute), `list_directory(include_hidden, recursive)`, `glob_files`, `grep_files`, `write_file` all refuse or omit it, beside a control file the same calls read. Workspace roots above, at, the directory and inside it: `fs_read`/`fs_write`/`fs_list`/`fs_glob`/`fs_grep` refuse or omit it, and the Console executor refuses the path before starting a worker and hands enumerations the subtree exclusion. Rule-level pins in `Tests/Utils/test_sensitive_paths.py` (tree refused once it exists, every consumer, writer context equivalence, writer cannot create the directory). At and above, family 1's reads were already refused by its dotted-component policy; its include-hidden listing (every run id) and every family-2 read, and a sandbox root inside the directory, read the log before this change.
- AC #2/#3: `test_local_command_keeps_its_run_log_in_a_fresh_user_data_directory` (now asserts every mode) and `test_local_command_keeps_logging_on_a_profile_that_already_has_run_logs` (existing directory with 0644/0755 history: new run logged owner-only, history untouched). Live, isolated profile (HOME, XDG, `TLDW_CONFIG_PATH`, null keyring): `! printf ...` on a fresh profile, then again after a relaunch, both logged with no "persistence was incomplete", every entry `drwx------`/`-rw-------`. The live run covers the custody path (`custody.log_root`), which the unit tests do not.
- Mutations, each red at its assertion and restored by Edit: carve-out removed (rule, consumer, writer-context, existing-profile and both tool-family tests; inside-root `read_file` returned the log); writer's app-private context disabled (Raw CLI tests: "Raw CLI persistence was incomplete."); equality check dropped, link check dropped, all `dirs` dropped (writer-context test); owner-only off, run directory default mode, `.gitignore` default mode (mode tests).
- Locally red identically on clean base 5f89b829c1: 13 nodes in `Tests/Tools/test_file_tool_sandbox.py` / `test_local_tool_sensitive_paths.py` and 2 in `Tests/Notes/test_notes_sync_legacy_migration.py` (no `bootstrap_profile`), and 6 `Tests/Architecture` nodes (agents/chat boundary, app string census x3, watchlists size row, recovery entrypoints).
- Remote worker bundle regenerated; its size row raised by exactly the growth (5,875 to 5,935); the new accessor joins the bundle test's stub allowlist. Producer census rows for `run_log.py` updated. ADR-094 and the User Guide's Raw CLI paragraph say agents are refused the log.

**TASK-44941 interaction.** The owner-only modes ride the same path-based `mkdir`/`open` calls that task will move to `dir_fd`/`O_NOFOLLOW`; it must carry the 0700/0600 modes and the app-private context decision across.
