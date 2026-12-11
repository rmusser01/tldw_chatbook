# Console external folder access implementation plan

> **For agentic workers** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Steps use checkboxes for tracking.

**Goal** Let a named Console workspace search and read selected local folders for one approved turn. Let the assistant separately propose saving a read-only folder binding.

**Architecture** The existing Console decision host owns exact scope review. The originating ordinary turn holds the temporary grant and borrows or extends its activity claim for each finite read. The confined file worker handles file access, and the workspace registry commits reviewed pins through its shared folder-add path.

**Tech stack** Python ≥3.12, Textual 8.x, existing native Console workers and SQLite, pytest.

**Spec** [Reviewed design](../specs/2026-12-10-console-external-file-search-design.md)

```text
ADR required: yes
ADR path: backlog/decisions/382-console-approved-external-folder-access.md
Reason: Adds mid-turn filesystem read authority, a destination-bound approval, and a foreground entry point for a durable workspace binding.
```

[ADR-382](../../../backlog/decisions/382-console-approved-external-folder-access.md)

## Global constraints

- The primary assistant in an interactive named workspace uses **Full agent tools**. Search and pin proposals are available in a named workspace with zero saved folders.
- One **Allow search and read** decision covers the selected local directories and subfolders for **This turn**. More folders require another individually reviewed decision. **Pin folder** is a separate **Read-only** decision for future turns.
- Ordinary workspace roots are captured at send. External reads acquire bounded coverage after approval and retire it through physical worker return and result publication or discard. Tool policy, hooks, protected paths, and the owning workspace's exclusions apply.
- Use the existing decision host, pinned worker, registry and design tokens. Native confinement gates availability per platform. Reuse of local file search means bounded work and supported UTF-8, with an explicit partial result where appropriate.
- Start execution on current dev in an isolated checkout. These paths were checked against the working tree and local `origin/dev` at `91f85e4513`. Use the repository Backlog workflow to file or resume the one-turn search task for milestones 1–3 and the separate pin task for milestone 4. Link ADR-382 and this plan from each task. Keep the mid-turn integration test the first code change. Run targeted verification from the repo root.

## Review focus

| Situation | Required behavior and owning check |
| --- | --- |
| Approved parent contains the same turn's writable project | A finite read succeeds under its original owner. Milestone 1, Console test. |
| A folder picker returns after a scope edit, Stop, or Retry | The proposal applies only to its live reviewed revision. Milestone 2, typed decision tests. |
| A provider fallback changes the API path on the same host | Scoped evidence stays with the approved route. Milestone 3, dispatch test. |
| A large directory yields zero matches | Entries, bytes and time count against a real work limit. Milestone 3, worker test. |
| Settings and Console pin overlapping folders concurrently | The registry commits one consistent binding and reports the actual outcome after commit. Milestone 4, registry test. |

## Task 1 — Console integration test and mid-turn read claim

**Files** Create `Tests/Chat/test_console_external_read_claim.py`. Reuse `ordinary_host` from `Tests/Chat/test_console_ordinary_tree.py`, the held gateway pattern in `test_console_ordinary_tree_widening.py`, and the native-worker lifetime pattern in `test_console_reference_custody.py`. Modify `tldw_chatbook/Workspaces/worktree_activity.py` for admission and `tldw_chatbook/Agents/ordinary_tree.py` for the live turn entry point. Extend `Tests/Workspaces/test_worktree_activity.py` for arbiter coverage.

**Interfaces** `WorktreeActivity.reserve_read_scope(*, claim: WorktreeActivityClaim, owner: ExecutionOwner, footprint: WorktreeFootprint, reads: tuple[WorktreeScope, ...]) -> AbstractContextManager[bool]` admits the complete read scope or yields a busy refusal. `OrdinaryTurn.external_read_scope(reads: tuple[WorktreeScope, ...]) -> AbstractContextManager[None]` validates the live turn, calls the arbiter and raises the existing `CapacityRefused("worktree_activity_busy")` on conflict. The caller owns the existing native tool operation and holds this context through its physical return and host outcome.

- [x] **Write the first Console test.** In `test_mid_turn_read_claim_from_console`, create synthetic `external/project` and `external/incoming` folders. Bind only `project` writable in the first workspace. Enable the existing `[tools] write_file_enabled` fixture gate and leave Canvas and other opaque providers out of the fixture. Start a real `submit_draft` with the test gateway, capture `current_ordinary_tree()` from the first model request, and assert that the original runtime owns a bounded writable footprint for `project`. Pause on an event that stands in for the reviewed folder choice. Release it with `external` and run a held read probe against a synthetic file in `incoming` under the live turn's real execution owner. Fake the model and user selection, keeping real claim acquisition, ownership, and operation retirement. Milestones 2 and 3 connect this same entry point to the product approval and worker.

  The test captures these results from the real runtime.

  ```python
  assert observed.original_claim is turn.claim
  assert observed.original_footprint.opaque is False
  assert observed.original_writable_project == project
  assert observed.external_reader_entered
  assert observed.concurrent_writer_busy
  assert observed.disjoint_turn_accepted
  assert observed.writer_after_drain_accepted
  ```

- [x] Run the parent-overlap case against the current admission path. In the test probe use `WorktreeActivity.prelaunch` with a read footprint for `external` while the original turn is live and the separate writer is idle. Verify the additional reservation returns `None` because the original turn owns the writable child. Record that behavioral failure, owner and footprint before adding the new entry point.

  ```sh
  .venv/bin/python -m pytest -q Tests/Chat/test_console_external_read_claim.py::test_mid_turn_read_claim_from_console
  ```

- [x] Add `test_mid_turn_read_claim_refuses_a_foreign_writer` and `test_stop_holds_external_read_claim_through_drain`. Before the folder choice, a writer confined to `incoming` can start and the read probe is idle. A real writer in that sibling makes the approved read return busy before entering the worker. Stop during a held read suppresses publication after release, and a writer remains busy until the physical return and host discard. Use events rather than timing sleeps.
- [x] Implement the two admission entry points. Under the existing arbiter lock, validate the original live claim and check the complete approved read scope against other live claims, workflow windows, and recovery protections. Reuse original coverage where it already covers the operation. Include finite additions in conflict checks for other owners while preserving the captured base footprint used to validate the original turn. Retire only the exact addition after physical drain and host publication or discard, including across Stop or timeout. Use the same owner and existing native operation accounting. Update the test probe to call the production entry point.
- [x] Run the following gate. Require all three Console cases and targeted arbiter regressions to pass before starting the folder approval UI. Record the pre-change refusal and the final lifecycle evidence. Commit the claim slice independently.

  ```sh
  .venv/bin/python -m pytest -q Tests/Chat/test_console_external_read_claim.py Tests/Workspaces/test_worktree_activity.py Tests/Chat/test_console_ordinary_tree_widening.py
  ```

## Task 2 — Exact folder review and temporary authority

**Files** Create `tldw_chatbook/Chat/console_external_file_access.py` for attempt-owned scope and `tldw_chatbook/Widgets/Console/console_folder_access_review.py` for the common card. Modify `Chat/console_interrupt_rounds.py`, `Chat/approval_presentation.py`, and the existing `UI/Screens/chat_screen.py` approval mounting path under `tldw_chatbook/`. Use the existing `Third_Party/textual_fspicker/select_directory.py` picker and `Chat/console_hook_review_host.py` generation and presentation-token pattern. Create `Tests/Chat/test_console_external_file_approval.py` and `Tests/UI/test_console_folder_access_review.py`.

**Interfaces** `FolderAccessDecision(request_id: str, attempt_id: str, revision: int, action: Literal["allow_search", "deny", "pin", "skip"])` carries review identity. The decision host supplies `request_folder_access(request: FolderAccessRequest) -> FolderAccessDecision | None`, `stage_folder_selection(request_id: str, presentation_token: object, paths: tuple[Path, ...]) -> FolderAccessReview` and `resolve_folder_access(decision: FolderAccessDecision, *, presentation_token: object) -> bool`. Reuse the live runtime attempt's identity for `attempt_id`. The immutable `FolderAccessReview` carries the reviewed folders, owning workspace, operation, revision, and safe destination display. A server-owned `ExternalFolderGrant` contains approved directory chains, route, attempt, and budget.

- [x] Write `test_only_the_current_folder_review_can_authorize_search` and `test_denied_expansion_preserves_approved_folders`. Stage two real temporary folders. Reject a stale revision, a different presentation token, generic approval strings, and a replay into Retry with the same transcript message. Accept the latest explicit choice. A deliberate **Deny** on expansion retains the first folders and prevents another expansion that turn.

  ```python
  assert host.resolve_folder_access(stale_decision, presentation_token=token) is False
  assert host.resolve_folder_access(current_decision, presentation_token=token) is True
  assert scope.approved_paths == (first, second)
  ```

- [x] Write the mounted `test_keyboard_can_review_full_paths_and_confirm_at_80_by_24`. Use a named workspace with zero bindings. Verify initial neutral focus, empty selection, complete path and destination review, keyboard edits and **Allow search and read** followed by a settled receipt. Set the same assertions on a wider viewport. Exercise a picker callback that completes after Stop and confirm it cannot modify a replacement request.
- [x] Run both new test files and record the missing typed review or scope behavior.
- [x] Implement the exact host contract in the existing FIFO. Keep staged paths and directory identities host-owned. Capture the credential-free route at review, including its base path, and require that exact route and binding at resolution. Admit scope only for the foreground primary attempt. An explicit deny closes further expansion. Cancellation, timeout, and Stop retire their pending decisions with their actual outcome. Use token-backed standard folder and action controls. Keep the card on channels able to present and settle the reviewed selection.
- [x] Run the approval tests and the existing approval scope journeys. Commit the reusable scoped review before enabling live search.

  ```sh
  .venv/bin/python -m pytest -q Tests/Chat/test_console_external_file_approval.py Tests/UI/test_console_folder_access_review.py Tests/Chat/test_console_approval_scope_journeys.py
  ```

## Task 3 — Bounded search and reads with scoped evidence

**Files** Create `tldw_chatbook/Tools/external_file_scan.py` for the fixed local-only worker entry point. Reuse native transport and physical cleanup in `Tools/workspace_tool_executor.py` and verified handles in `Tools/project_index_scan_worker.py`. The shared SSH worker is a separate entry point. Wire the two Console-only local specs through `Agents/local_tool_provider.py`, `Chat/console_ordinary_tree.py` and `Chat/console_provider_composition.py`, with the capability gate in `Config_Files/default_config.toml`. At the evidence boundary use `Chat/console_agent_preparation.py`, `Chat/console_agent_bridge.py` and `Agents/agent_runtime.py` for actual provider sends, fallback and hook projection. Create `Tests/Tools/test_external_file_scan.py` and `Tests/Chat/test_console_external_file_search.py`.

**Interfaces** Expose `search_external_files(query: str, mode: Literal["name", "text"] = "text", expand_scope: bool = False)` and `read_external_match(match_id: str, start_line: int = 1, line_count: int = 200)` as LocalToolSpecs. New search approval comes from milestone 2 and finite file I/O runs inside milestone 1. Results carry a folder label, relative path, opaque match reference and optional bounded UTF-8 excerpt. Record the owning grant, attempt and observed file revision behind each match. Keep directory admission and match lookup host-owned.

- [x] Write `test_zero_hit_scan_stops_at_the_work_limit`, `test_excluded_entries_are_filtered_before_discovery`, and `test_followup_read_requires_the_observed_file_revision` against the actual worker transport. Use synthetic directories and small injected budgets. Verify a renamed or changed fixture yields a fresh-search status. Cover unsupported content, nested roots, and platform-native regular-file verification.

  ```python
  assert result.partial_reason == "entry_limit"
  assert result.entries_visited == 3
  assert result.matches == ()
  ```

- [x] Write `test_search_then_read_reuses_the_same_console_approval` and `test_scoped_evidence_stays_with_the_approved_route`. A scripted model searches a phrase in two approved folders, refines it, and reads an exact match. Verify one approval, ordinary root aliases, launch and release of the finite read claim, scope refusal for another attempt or a delegated caller, and a failed content read when live read policy is **Off**. With a fake provider, change just the endpoint base path on fallback, retry at the original route, and inspect the hook payload. The original route receives the approved excerpts, the changed route gets a delivery refusal, and hooks receive status metadata.
- [x] Run the new tests and record the missing scoped operation, limit or delivery behavior.
- [x] Implement root-relative regular-file reads using the existing pinned worker and verified native handles. Filter mandatory protected paths and the owning workspace's intersecting exclusions before enumeration, count or file open. Capture their approval-time floor and apply later additions. Use case-insensitive literal searches over file names or supported UTF-8. Begin with 10,000 visited entries, 32 MiB inspected, 20 seconds of worker time, 32 KiB of returned text and 100 retained match references per turn. Reserve budget against concurrent operations before dispatch, charge misses and expansions, and report partial coverage. Reuse the existing per-file limits.
- [x] Register the primary-only local tools independently of saved workspace roots, including the bindingless case. Add `[tools] external_folder_access_enabled = true` for eligible full-tool turns with mandatory scope approval on first use. Wire its live **Off** check through the existing file-tool policy. Use late bounded read admission only after the actual grant. Apply effective search and read policy before dispatch and before result release, retain deny-only hooks, and reject a per-call mandate with the applicable policy reason. Use host-issued match handles. Guard the live send using provider, model and normalized credential-free endpoint including its path. Halt delivery on a route change and project content-free metadata to hooks and diagnostics for results from the actual scoped provider. Keep approved history evidence in its normal tool-result path. Close the grant on attempt retirement.
- [x] Run the following checks. Qualify the native traversal and read on each supported platform before marking the operation available there. Record any platform with actionable refusal. Commit the complete search slice only after the approval, worker and send checks pass.

  ```sh
  .venv/bin/python -m pytest -q Tests/Tools/test_external_file_scan.py Tests/Tools/test_project_index_scan_worker.py Tests/Tools/test_remote_worker_bundle.py Tests/Chat/test_console_external_file_search.py Tests/Chat/test_console_external_file_approval.py Tests/UI/test_console_folder_access_review.py
  ```

## Task 4 — Durable pin proposals and workspace integration

**Files** Extend `Chat/console_external_file_access.py` and the shared review card. Modify `tldw_chatbook/Workspaces/registry_service.py` and its consumer in `UI/Screens/settings_screen.py` for the shared atomic add. Register the additional Console-only tool in `Agents/local_tool_provider.py` and route its typed decision through the same host. Create `Tests/Chat/test_console_workspace_pin.py` and `Tests/Workspaces/test_local_folder_binding_admission.py`. Extend `Tests/UI/test_console_folder_access_review.py` for the mounted pin card. Update the [Console workspace guide](../../User_Guide/console/sessions-tabs-workspaces.md), [file authority internals](../../Architecture/console-file-authority.md) and ADR-028 on acceptance.

**Interfaces** Expose `propose_workspace_folder(reason: str, path: str | None = None, folder_id: str | None = None, match_id: str | None = None)`. Exactly one target identifies the reviewed path. Add `LocalWorkspaceRegistryService.pin_reviewed_folder(workspace: WorkspaceRecord, directory: DirectoryChain) -> WorkspaceRuntimeBinding`, using the same registry transaction as `add_folder_binding`. Return the committed or existing binding with its actual mode, and use distinct registry errors for invalid or stale proposals.

- [x] Write `test_console_pin_is_separate_and_available_on_a_later_turn`, `test_pin_preserves_the_committed_outcome_after_stop`, and `test_pin_discloses_change_review_when_enabled`. Search approval leaves the binding count unchanged. An exact **Pin folder** decision produces one read-only binding, retired Stop and Skip requests settle before save admission, and an admitted save reports its actual outcome after commit. A new turn can capture the pin. **Skip** suppresses repeat proposals for the same folder in that attempt, and a denied expansion makes out-of-scope pin proposals ineligible. The card gives the owning workspace, exact path, scope and enabled Change Review disclosure.
- [x] Add `test_pin_card_shows_workspace_and_snapshot_scope_at_80_by_24` to the mounted review tests. Confirm the path, **Read-only**, conditional Change Review disclosure, and **Pin folder** and **Skip** actions are readable and keyboard reachable.
- [x] Write `test_console_and_settings_cannot_commit_overlapping_bindings` using two registry callers and a real temporary SQLite database. Synchronize the calls at the write boundary. Include exact duplicates, ancestor overlaps, an archived target and an existing read/write binding. Check `len(bindings) == 1` for the competing adds, the exact existing access mode for duplicates, and one publication for an inserted binding.
- [x] Run the pin and registry tests and establish the old check/save separation as the concurrency gap.
- [x] Use the shared local add transaction to revalidate the workspace and inspect current binding conflicts before inserting. Recheck the reviewed directory identity and original chat/attempt immediately before write admission. Use the typed decision host to arbitrate Stop and acceptance. Publish registry, project index and Change Review notifications on the successful committed path. Return a generic outcome for validation of unapproved paths to the assistant and show the human actual review details. Enable the pin through the same foreground tool surface as search.
- [x] Run the following targeted checks, including Settings recovery. Verify the mounted search and pin flows at 80 × 24 and a wider size.

  ```sh
  .venv/bin/python -m pytest -q Tests/Chat/test_console_workspace_pin.py Tests/Workspaces/test_local_folder_binding_admission.py Tests/UI/test_console_folder_access_review.py Tests/UI/test_settings_workspace_folder_journeys.py Tests/Workspaces/test_change_review_consent.py
  ```

- [x] Update the user and internals docs, record outcomes on the Backlog tasks, and commit the pin slice.

## Completion evidence

Record the commands and actual results per milestone. Include the original Console claim failure and passing owner/drain assertions, platform read qualification, the exact provider retry and hook projection checks, and Settings versus Console commit outcomes. Keep the full test suite opt-in under the repository instructions.

- Task 1 passed 84 tests after the live Console test reproduced contention with the turn's own writable child. The passing cases cover another writer and Stop's physical drain.
- Task 2 passed 29 tests with mounted reviews at 80 × 24 and 120 × 36.
- Task 3 passed 127 tests across native worker limits and confinement, Console approval reuse and live policy, provider endpoint-path refusal, hooks, and activity arbitration. The actual worker ran on macOS. Search availability requires native descriptor-relative traversal.
- Task 4 passed the new Console, registry, and mounted UI cases. The planned combined run had 32 passes and one baseline Settings repaint failure at 80 × 24 in the dark theme. The same assertion failed before the pin change. The queued-gesture and normalized-exclusion regressions passed in follow-up targeted runs.

- The first review pass covered cross-folder exclusion changes, verified-directory exit, metadata-only hooks and run records, and exact HTTP dispatch. The combined Console, provider and hook gate passed 709 tests. Two provider loopback tests were skipped because the test sandbox could not open a listener.
- A Capture On regression reproduced the shipped OpenAI endpoint mismatch. The corrected gateway and local trace verification passed with the mounted approval cards and scoped transport in a 535-pass targeted run. The same two loopback tests were skipped.
- The startup checks reproduced the base commit's import count, boot CSS byte count, and admitted-root consumer census failures. The implementation preserves the base import and CSS totals.
- The final helper and Console gate had 225 passes. Both helpers accepted the reviewed destination and refused a changed one. The live Console run retained the approved route through finalization. Two response-rule native repair cases reproduced the same scratch lease retirement failure on the base. Five HTTP fixtures could not bind in the sandbox. The approved loopback run passed all seven listener cases and covered those five plus the two earlier provider skips. Ruff reported zero added diagnostics against the base, and the diff whitespace check passed.
