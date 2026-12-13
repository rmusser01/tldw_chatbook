---
id: TASK-46526
title: Run test_console_chat_controller under the storage lease guard in a PR lane
status: To Do
assignee: []
created_date: '2026-12-13 20:07'
labels:
  - ci
  - testing
  - backup-recovery
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-45910, 21 nodes of `Tests/Chat/test_console_chat_controller.py` left 25 storage leases live for the rest of their xdist worker, and every later backup-pause test in that worker then failed its drain. No lane runs the whole file under `--storage-lease-guard` (TASK-38986). One node does: `test_review_hook_gives_a_mutating_builtin_the_mutation_effect`, listed at `.github/workflows/derived-artifacts.yml:2769`, with the guard flag at `:2801`. A new leak in any other node would come back unseen and break mixed lanes far from its source.

Measured at -n 4 for 368 nodes: 114.8 s on macOS at load 21-25 (125 s for the pre-fix copy), and 52.4 s at load 10-11 together with the fleet and helper files (381 nodes); a reviewer measured about 46-49 s. The time follows the machine's load. The lane edit is a workflow change (`.github/workflows/derived-artifacts.yml`), so it belongs in a lanes PR, not a task PR.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A PR lane runs Tests/Chat/test_console_chat_controller.py with --storage-lease-guard
- [ ] #2 Removing one TASK-45910 close turns that lane red on the leaking node
- [ ] #3 The lane contract lists in Tests/CI/test_ci_queue_pressure_contract.py are updated and all of Tests/CI passes
<!-- AC:END -->
