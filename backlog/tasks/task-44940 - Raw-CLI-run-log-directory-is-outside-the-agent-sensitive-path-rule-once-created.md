---
id: TASK-44940
title: Raw CLI run-log directory is outside the agent sensitive-path rule once created
status: Done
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
- [x] #3 Run-log directories and files under the Raw CLI container are owner-only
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

**Owner decision, 2026-12-13 (AC #3): option A, leave older logs as they are.** Everything the run-log writer creates under the Raw CLI directory is owner-only (run directories 0700; segments, MANIFEST and `.gitignore` 0600), on fresh and existing profiles. Logs written before this change (TASK-44900 onward, 2026-12-03; the directory never existed before that, because the writer's bind refused it) keep the modes they were written with (0755 run directories, 0644 files and `.gitignore`). They sit inside the 0700 directory, inside the user data directory config hardens to owner-only, and agent tools are refused them like every other entry there. The options weighed were A (leave them), B (chmod existing history once after upgrade) and C (re-assert 0700 on the directory on each bind).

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

**Review round (2026-12-13), four fixes.**
- One source for the Raw CLI log root. The custody (`Chat/console_raw_cli_custody.py`), which production always uses, read the root lexically from the config cache, and from `{}` when the cache was cold or from another file (any config write that has not been republished, such as `_restore_previous_config_unlocked`). With a custom `[general] users_name` or `[paths] data_dir` that chose the default profile's directory, which no rule protects. It now calls `config.get_user_data_dir()`, the accessor `get_local_command_run_log_dir()` and the wiring's `_raw_cli_run_log_root()` already use. Observed on the old code with a cold cache: the cache reloaded during the call and the custody's selection check refused the command; the new code runs it and logs in the protected directory (`test_the_native_custody_logs_where_the_rule_protects`, real custody root).
- Fail closed. `RunLogWriter(app_private=True)` leaves the writer inactive, before creating anything, unless the base is the protected directory; the Raw CLI passes it, so any other root takes the existing "Raw CLI persistence was incomplete." path and the durable row still lands (`test_local_command_logs_nowhere_the_agent_rule_does_not_protect`, `test_an_app_private_writer_binds_only_the_protected_directory`). Tests that needed a kept log on a temporary stand-in root now use the production root on a private profile: five in `Tests/Chat/test_console_raw_cli_persistence.py` (including the three `_store_controller` users) and three in `Tests/UI/test_console_raw_cli_send.py` (four nodes). Tests that never read the log or its error keep their stand-in and now take the persistence-incomplete path.
- The workspace-root test runs the pinned worker's own `_glob_relative_files`, `_grep_relative_files` and `_list_relative_directory`, fed the exclusions the executor builds; with the subtree exclusion removed, the worker glob listed `logs.0001.txt` and the test went red.
- The User Guide says owner-only on macOS and Linux, and that an approved host-shell command can still read the log; ADR-094 notes Windows does not apply the modes.
- `_raw_inputs()` returns a `_RawInputs` named tuple; the writer context reads `.local_command_run_log_dir`, not position 5.
- Mutations, each red and restored by Edit: old custody derivation (custody test refused); writer ignoring `app_private`; Raw CLI not passing it; worker exclusions without the subtree (worker glob leaked the log); the named read pointed at the wrong field. Bundle row 5,935 to 5,947, exact.
- Diagnostic inventory: one added `run_log.py` call, a constant `logger.warning("run log: base is not the app-private run-log directory; logging disabled")` with no interpolated value; pin regenerated after reading it with `--statements`.

**Delta review (2026-12-13), five items.**
- The custody no longer calls the guarded `config.get_user_data_dir()` on the UI thread (`start_user_command` -> `capture` -> `_UserRawCliCall.__init__`), which took the rebuild and config-file locks on every call. It observes the root lexically again, for storage admission, after warming the config cache with `load_cli_config_and_ensure_existence()`. Off the UI thread, before anything is created, `protected_local_command_log_root` requires the root to hold `config.get_local_command_run_log_dir()`, the one accessor the rule protects; otherwise persistence reports incomplete. Measured on this machine (load ~17): guarded accessor 1.56 ms warm per call; the warm-up 0.05 ms warm, 11.4 ms median when the cache is cold.
- What is true of waiting: with the cache warm the capture takes no config lock, so a write in progress does not hold the UI thread (`test_a_raw_cli_capture_never_waits_on_a_config_write_with_a_warm_cache`, both locks held 2 s in a write's order; with the guarded call put back it waited 2.03 s). In a write's cold window it waits for the rest of the write, as `begin_execution`'s config read in the same capture already did; that wait predates this task and is TASK-46690.
- Second delta review: a first version skipped the warm-up when `config_read_would_wait()` said a read would wait. In a cold window that observed `{}` (the default profile), the capture waited anyway in `begin_execution`, and the custody's selection check then refused the command for a custom profile. The warm-up is now unconditional; `test_a_capture_in_a_config_writes_cold_window_keeps_a_custom_profile` holds both locks with the cache invalidated and is red with the guard back. The cold-cache real-custody test still logs in the protected directory; with the warm step removed it is refused again.
- Item 4 is the same check: a root that does not hold the protected directory gets nothing, not even an empty directory.
- `test_local_command_creates_run_before_execution_and_persists_result` also asserts the absolute log root (lexical and resolved) is in neither the run metadata nor the MANIFEST; red with the root put into the run's budget, and with `log_dir` put into the manifest.
- `Tests/UI/test_console_raw_cli_send.py` names its default root `UNPROTECTED_LOG_ROOT` and says what it does; the snapshot test asserts the persistence-incomplete report after the worker; the containment-unavailable test runs on the stand-in (asserting that report comes first) and on the production root with a live writer (tool_call and tool_result records, MANIFEST). Four more persistence tests that substitute the writer (five nodes) moved to the production root, since the stand-in now stops before the writer.
- Follow-ups filed: TASK-46660 (agent and MCP admission read the cold config cache the same way) and TASK-46690 (the Raw CLI start waits on the UI thread for a config write's cold window).
- The unprotected arm of the containment test also asserts no `.local-command-runs` was created at the stand-in; the anchor test uses the named stand-in and asserts its report. The containment test (both arms) and the snapshot test joined `scripts/ui_pr_gate_census.txt`, so they gate pull requests.
