---
id: TASK-47546
title: "Ordinary-tree child-claim tests leave storage leases live, so a later Actor Pack drain test in the same pytest process fails"
status: To Do
assignee: []
created_date: '2026-12-18 07:58'
labels:
- follow-up
- tests
- test-infra
- backup
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev 166adc977e (2026-12-18, scratch-profile runner), `Tests/Architecture/test_backup_owner_inventory.py::test_actor_pack_import_leaves_no_worker_connection_for_a_later_drain` fails when `Tests/Chat/test_console_ordinary_tree.py::test_actual_child_joins_original_claim_before_its_row` (all five parameters) runs first in the same process:

`AssertionError: ChaChaNotes leases still held by threads []` (`test_backup_owner_inventory.py:2003`)

The empty list matters. The drain (`storage._begin_local_pause().drain`) waits on every live lease in the process, but the message lists only leases on the test's own database. So the leases that stop the drain are on other paths, left live by the earlier test.

Evidence:
- Alone, the 12 `-k actor_pack` tests give 12 passed.
- After `test_late_subagent_stop_retains_original_tree_until_physical_return` or `test_owned_mcp_tools.py::test_shared_stdio_deadline_retains_a_custody_without_stopping_b`: 2 passed.
- After `test_actual_child_joins_original_claim_before_its_row`: the actor-pack test fails.
- In a combined serial run of ordinary-tree, owned-MCP and actor-pack nodes, six actor-pack tests failed on dev and on the TASK-47117 branch alike.
- A whole serial `Tests/Architecture` run passes them, because the Architecture job does not share a process with `Tests/Chat`.

TASK-38986 is the same shape, from the dreams-boundary Guardian tests. Unknown: whether the leaked leases are only the test's own, never released in teardown, or whether a product thread exits without releasing a lease. The second would also hold a real backup capture's drain.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The live leases left by `test_actual_child_joins_original_claim_before_its_row` are named: their owner, their path, and the thread or task that took each.
- [ ] #2 If a product path leaves a lease live after its work ends, that path releases it, pinned by a test that fails before the fix. Otherwise the test's own teardown releases it.
- [ ] #3 With that test first in the same process, the actor-pack drain tests pass.
- [ ] #4 The drain assertion's message names every lease that kept the drain from finishing, not only leases on the test's own database.
<!-- AC:END -->
