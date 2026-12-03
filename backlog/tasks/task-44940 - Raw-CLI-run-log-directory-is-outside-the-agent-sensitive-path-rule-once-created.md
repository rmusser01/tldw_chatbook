---
id: TASK-44940
title: Raw CLI run-log directory is outside the agent sensitive-path rule once created
status: To Do
assignee: []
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
- [ ] #1 Every agent-facing file tool refuses the Raw CLI run-log directory and every file under it, whatever sandbox root or workspace binding is configured
- [ ] #2 Raw CLI commands still write their run logs there on a fresh and on an existing profile
- [ ] #3 Run-log directories and files under the Raw CLI container are owner-only
- [ ] #4 Tests show a configured sandbox root at or above the user data directory cannot read a Raw CLI log
<!-- AC:END -->
