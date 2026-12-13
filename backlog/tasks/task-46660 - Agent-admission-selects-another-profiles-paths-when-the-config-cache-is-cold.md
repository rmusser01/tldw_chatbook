---
id: TASK-46660
title: Agent admission selects another profile's paths when the config cache is cold
status: To Do
assignee: []
created_date: '2026-12-13 19:27'
labels:
  - agents
  - mcp
  - backup-recovery
priority: low
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Agent and MCP admission choose the storage sources a run holds from a lexical read of the config cache: `_sources` in `Agents/activation.py` and `MCP/activation.py` use `config._CONFIG_CACHE` when it came from the effective config file, and `{}` (every default) otherwise. The cache is cold or from another file before the first load, after `_restore_previous_config_unlocked`, after a settings write whose after-replace step failed (it returns before republishing), while strict decryption of the config fails (the cache stays empty), and after a `TLDW_CONFIG_PATH` change.

With defaults that read gives the right paths. For a user with a non-default `[general] users_name`, `[paths] data_dir`, `[tools] file_sandbox_root` or workspace database path, it names the default profile's sandbox and workspace database instead. When the cache reloads before the run's later selection check, that check sees different sources and refuses the run with a misleading `agent_activation_required`; a retry then works. Since TASK-44940 a Raw CLI capture warms the cache before it observes its own sources, so a Raw CLI command can now turn an agent run captured while the cache was cold into that refusal.

Not yet known: whether a run admitted on the default profile's paths leaves the active profile's paths without an admission lease while a restore runs, which would let a restore and the run touch the same files.

Found in the TASK-44940 review (2026-12-13). The Raw CLI custody had the same read; TASK-44940 fixed its own refusal by warming the cache unconditionally before observing (a warm hit takes no lock, and in a write's cold window the capture waited anyway), so it does not count here. What remains is agent and MCP admission.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Agent and MCP admission select the active profile's sandbox, workspace database and user data directory when the config cache is cold or was loaded from another file, for a non-default users_name, data_dir, file_sandbox_root and workspace database path
- [ ] #2 An agent run admitted while the config cache was cold is not refused because the cache warmed during the run, whatever warmed it (a Raw CLI command included)
- [ ] #3 During a restore, the admission leases of a run started with a cold cache cover the active profile's paths; a test shows it, or the task records a finding that they cannot be missed
- [ ] #4 Tests produce the cold cache by each trigger in the description that a test can reach (before the first load, after a restore of the previous config, after a TLDW_CONFIG_PATH change) and show the outcomes above
<!-- AC:END -->
