---
id: TASK-41040
title: "Console worktree-recovery preview tests are red on dev: the previewed tools no longer match the live request"
status: Done
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 11:01
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
- workspaces
priority: medium
references:
- Tests/UI/test_console_worktree_recovery.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev ecad404bd4 (2026-11-15) (bootstrap profile, `-n 4`), `Tests/UI/test_console_worktree_recovery.py` fails about 50 nodes. A plain local run stops earlier at RecoveryRequired: raw_source_selection_changed (TASK-32908); these results come from adding the bootstrap_profile marker that Tests/conftest.py honours (for example via a -p plugin): the file at -n 4, and one previews param run alone, which fails the same way (assert 2 == 3). The probe can also create a red of its own (`Tests/Chat/test_console_skill_script_confirm.py::test_request_skill_script_confirm_parks_for_a_non_active_session` passes plain and fails under it), so check a node that fails only under the probe before treating it as real.
- **`test_controller_previews_match_live_worktree_schemas` (up to all 48 params; 42 in a 2026-11-15 rerun).** Each fails one of two ways:
  - The first-request plan count is 2 where the test expects 3.
  - The previewed tool schemas differ from the live request's. For example, `calculator` appears where `read_agent_messages` is expected.
- **`test_controller_bridge_turn_child_write_visible_confirmation[True|False]`.** Both params fail on a missing file, and one also errors at teardown with a FleetChat scripting fault.
- **`test_reopened_record_manual_action_uses_real_controller_card_and_git`** also failed in the review's rerun.

Architecture-review runs on 2026-11-13 also saw these nodes red on dev.

If the product is wrong, the tool list the Console previews for a recovered worktree turn is not the list it sends. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the preview, the live request or the test is wrong, and name the commit
- [x] #2 Every node of the file passes on dev at `-n 4`; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run the file plainly and with the `bootstrap_profile` marker (RecoveryRequired hides everything without it) at the base, and group the reds by cause.
2. For the preview cases: log the live and the preview plans' inputs for one param of each failure shape, find which input differs, and find the commit that made it differ. Decide from the code and the ADRs whether the preview, the live request or the test is wrong. If it is a product choice they do not settle, stop and report.
3. For the child-write cases and `test_reopened_record_manual_action_uses_real_controller_card_and_git`: same, by cause and commit.
4. Fix the wrong side. A product fix gets a red test first (these nodes are that test) and a live check.
5. Mark the file `bootstrap_profile`, run it at `-n 4`, and run the files that import from it or share its helpers.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Every node of `Tests/UI/test_console_worktree_recovery.py` passes at `-n 4` (62 passed; 61 before the review added a node). The reds had five causes: three are product defects, two are the test's. Without a profile marker the file stops at RecoveryRequired (TASK-32908), so it now carries `bootstrap_profile`. With the marker alone the base was 45 failed, 16 passed.

**Product defects**
1. **An isolated child could not use a file tool** (both `test_controller_bridge_turn_child_write_visible_confirmation` params; the task filed them as a missing file). The live request path is wrong, since 11d71e5db5 (2026-11-02). It checks that the provider's per-alias handler maps are the ones captured at bind time, and counts them. Admitting a child's worktree adds that child's alias, so from then on every path tool on the provider, the child's and the parent's, was refused with "ordinary local handler source changed". The same function already handles child roots two lines later, for a bounded claim only. The check now leaves out the aliases the provider itself admitted for children. A swapped handler on a static alias is still refused, and the workflow check (which admits no child root) is unchanged.
2. **The previews missed `fork_chat`/`new_chat` without view hooks.** The previews are wrong. 3176bebc22 (2026-10-03, ADR-219) made the live send pass both closures always: UI completion is an observer, and a remembered grant works with the view detached. The two previews still gated on the view hooks. With a Console view attached both sides agree, so no user saw this in the viewer.
3. **The previews missed `read_agent_messages` on a saved chat with a fleet of one.** The previews are wrong. 7212692c8b (2026-09-29, ADR-199) binds a saved chat's durable inbox before the run plans. The previews looked only for an inbox that is already bound. They now ask whether the send will bind one (a send saves the chat first), and still bind nothing. A temporary chat's run plans without an inbox unless one is bound, opens it after planning, and then adds the reader to the request. The request preview now does that too, by asking the two predicates the run asks (`_run_opens_fleet`, `takes_late_progress`); the review found it missing. `test_temporary_chat_previews_match_the_send` was red on `request.tools` first, and is red again when the saved-chat condition drops `not ephemeral`.

**Test faults**
4. The 16 `queued` params (`assert 2 == 3`): the fixture filled a live queue on a chat that was never saved. Since 7212692c8b a saved chat's queue is bound from SQLite and never replaced by a live one, so the run was refused ("unavailable") before it planned. Production cannot reach that state: an ordinary send saves the chat first, and a temporary chat's Save copies its reports. The fixture now saves the chat and opens its saved queue.
5. `test_card_plain_text_and_immutable_old_button` (red once, in the base run): one `pilot.pause()` for a card that mounts on first use and fills after its next refresh. It now waits for the card.
The test's own expectation that the chat tools follow the hooks is replaced by ADR-219's rule. `test_reopened_record_manual_action_uses_real_controller_card_and_git` was green in every run.

**Red evidence.** With the test changes in place and the product diff reverted: 40 failed, 21 passed (38 preview params on the schema comparison, both child-write params on the missing file). `test_an_admitted_child_worktree_passes_the_ordinary_handler_check` (new, beside the worktree retire tests) was red with the new branch disabled.

**Also changed:** `test_canvas_inspector_reserves_the_dispatched_request_budget` (7 params) compares the preview with its own hand-made dispatch, which left the two closures out; it now passes them as the controller does. The `complete_agent_chat_create` view-hook note said the hook gates the tools; it now says observer.

`Tests/UI/test_console_worktree_visuals.py` imports this file, so the light tier runs it on the PR. Its three nodes were red on any checkout without a gitignored folder; they now create it, and wait for the card the same way (3 passed).

**Covering runs.** 23 files: 45 failed, 987 passed. The same 45 ids rerun with and without the product diff: 38 red both ways, the other 7 are the canvas params above (27 passed in that file now). `test_console_project_instructions.py` and `test_console_agent_progress_identity.py` under a scratch bootstrap plugin: the same 18 red ids both ways. 59 more preview, snapshot and worktree nodes passed.

**Live check:** the app boots and the Console opens with a scratch profile, with no traceback in the log. A sub-agent's worktree and the send itself need a provider, so they were not driven.

**Files:** `Agents/ordinary_tree.py`, `Chat/console_agent_bridge.py`, `Chat/console_chat_controller.py`, `Chat/console_personal_context.py`, `Chat/console_runtime.py` (note text only), the test files above, `Agents/fleet_message_tools.py`, `Agents/agent_service.py` and `Chat/console_agent_preparation.py` (the shared predicates), and the size rows of the modules that changed size.

**Lane.** The whole file is in the UI census: one entry per test function, and the 48 preview cases by parameter, since they run over 30 s as one entry. With one node laned, the light tier had stopped running the rest. Run serially with the lane's flags: 62 passed in 131 s, the slowest entry 11.1 s. Replayed over one nightly's 42 shard logs with each entry at that time, no shard gains more than 0.23 min. The unit test is on no pull-request lane.
<!-- SECTION:NOTES:END -->
