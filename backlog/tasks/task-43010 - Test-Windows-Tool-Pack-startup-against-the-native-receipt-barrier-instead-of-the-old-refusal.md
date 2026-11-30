---
id: TASK-43010
title: >-
  Test Windows Tool Pack startup against the native receipt barrier instead of
  the old refusal
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29T06:48:00Z'
labels:
  - dev-red
  - tests
  - windows
  - tool-packs
dependencies: []
references:
  - Tests/Performance/test_app_startup_performance.py
  - tldw_chatbook/Tool_Packs/receipt_store.py
  - tldw_chatbook/app_service_wiring.py
  - .github/workflows/plugin-qualification.yml
  - backlog/decisions/107-portable-tool-use-packs.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Windows job of the Managed plugin qualification workflow (qualify (windows-latest)) has failed on every pull request into dev that triggered it since 2026-11-23, with one test: Tests/Performance/test_app_startup_performance.py::test_tool_pack_implementation_imports_only_in_deferred_worker. Its Windows branch expects Tool Pack composition to fail on every Windows host, and composition now succeeds. The red reaches unrelated pull requests (#3820, #3575 and others) because the workflow's path filter does not cover the Tool Pack code or this test. The refusal the test pins was never a product gate: the receipt store's directory barrier called os.open on a directory, which Windows refuses. This task finds what changed, decides whether the product or the test is wrong, and makes the test check the protection that does exist on Windows: the mandatory receipt directory barrier.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The dev change that made Windows composition succeed is named, and a causal control shows the old expectation passes again with only that change reverted
- [x] #2 Evidence shows whether composing on Windows is intended; if it is not, the product is fixed instead of the test
- [x] #3 On native Windows the startup test asserts that composition succeeds through the real receipt directory barrier, with the guard active and reconciliation complete
- [x] #4 The test asserts that a root or parent barrier failure (OSError, or the native facade's ValueError) refuses composition, leaves the bootstrap guard inactive and unchanged, and runs no reconciliation
- [x] #5 A negative control shows the refusal cases fail when a barrier failure is swallowed
- [x] #6 No production code changes
- [x] #7 The Windows job of Managed plugin qualification passes for the pull request, or the report says exactly why it did not run or pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on Windows on clean dev with the private-profile runner.
2. Compare the last green and first red runs of `plugin-qualification.yml` (runner image, tested merge commits) and name the dev change between them.
3. Causal control: restore only the pre-change `receipt_store.py` and rerun the old test.
4. Read the change's commits, ADR-107 and the other branches that already met this red, and decide product vs test.
5. If the product is right: replace the obsolete Windows-wide expectation with a test of the real barrier (success, and refusal on root/parent barrier failure), with negative controls on both sides.
6. Run the whole startup file on Windows, the lint ratchet and `scripts/preflight.sh`; open a PR into dev and get the Windows job to run on it (its path filter does not include this test, so dispatch it on the branch).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** PR #3711 (owner-approved port of #3684, merged 2026-11-22 22:52 UTC as 734a2dd67f) changed `ToolPackReceiptStore._fsync_directory` to flush the directory through the native Windows facade (c6318cda7f, with fe8206efad, efe8c8824b and the test-only b30e224607). Before it, `os.open` on a directory raised `PermissionError` on Windows, `_ensure_root` turned that into `activation_failed`, and every Windows composition ended `composition_unavailable`. That is the refusal the test's Windows branch pinned (added in fc7a727bf0, 2026-10-18, with the comment "Native Windows receipt durability remains unqualified (ADR-107)"). #3711 never ran "Managed plugin qualification": the workflow's `paths:` filter does not cover `tldw_chatbook/Tool_Packs/**` or the test.

**Evidence.**
- Last green Windows job before the change: run 44936495264 (2026-11-21 18:36 UTC), tested merge 58bcbc45 on dev dc371f0842, which lacks #3711. First red: run 45091069807 (PR #3455, 2026-11-23 00:50 UTC), tested merge 5545b219 on dev 2f7790873a, which has it; same assertion (`test_app_startup_performance.py:306`, `assert payload["attached"] is False`). Both on runner image `windows-2025-vs2026` 20261116.315.1, so the image is ruled out. Between those two dev bases the only changes in `Tool_Packs/`, `app_service_wiring.py` or the test are `importer.py` (#3710, TASK-42225) and `receipt_store.py` (#3711); the causal control below isolates `receipt_store.py`.
- Apart from #3345 and #3771 after their own test fixes, the later red runs on PRs into dev that matched the filter failed this test, and all but three of those failed only this test (#3820 job 141226084949: 1 failed / 326 passed / 511 skipped). #3345 and #3771 stopped failing it because each carries its own fix of the test (d9d5c4527c and 812c1cf5b3); #3345 still had red Windows runs for other tests.
- Local, Windows 10, Python 3.12.10, private-profile runner, dev 6e69d986b7 (2026-11-29): the old test fails with `assert True is False` at line 306. With only `receipt_store.py` restored from dc371f0842 it passes (causal control).

**Decision: the test was wrong, the product is intended.** No product code or ADR ever gated Tool Packs off Windows; ADR-107 only says native Windows publication and picker support need live verification, and the 2026-10-18 QA note (`Docs/QA/managed-plugins-pr3148-ci-2026-10-18.md`) says Darwin runs do not establish Windows receipt durability. fe8206efad calls the old Windows failure a product bug that also broke workspace assistant provisioning; c6318cda7f keeps the barrier mandatory on Windows instead of skipping it. The owner met this exact red on #3345 (run 45403481889, 2026-11-24) and corrected the test there in d9d5c4527c ("Replace the obsolete Windows-wide refusal expectation with supported startup and explicit root/parent OSError and facade ValueError cases"; its task note says existing ADR-107 applies and no broader native Windows Tool Pack support is claimed). That correction was never on dev.

**Change.** `Tests/Performance/test_app_startup_performance.py` only: the test function is d9d5c4527c's version, byte-identical to #3345's head 3ad43d1e2a (so a later merge of #3345 sees the same hunk on both sides). #3771 changes the same function differently (812c1cf5b3), so whichever of this PR and #3771 lands second gets a conflict in this hunk (confirmed with `git merge-tree` against #3771's head c98782614a). Five cases: supported barrier success (guard active, original bootstrap guard kept, reconciliation done), and root or parent barrier failure as `OSError` or as the facade's `ValueError`, each of which must refuse composition with the original six refusal assertions. The fault is installed after the real deferred imports and every non-fault barrier call is delegated to the real one. The test now runs the same assertions on every OS; the `os.name == "nt"` branch is gone. No production code changed.

**Verification (Windows 10, private-profile runner, branch on dev 6e69d986b7, 2026-11-29).**
- New test: 5 passed. Whole startup file: 27 passed.
- Negative control 1: `_ensure_root` changed to swallow the barrier error → the 4 refusal cases fail (`assert True is False`), success passes.
- Negative control 2: pre-#3711 `receipt_store.py` → the success case fails (only the root barrier was attempted), so the test catches a return of the Windows bug.
- Product file restored after each control; `git status` clean apart from the change.
- `ruff check` (0.16.6) clean on the file; `Tests/lint/ruff_gate.py` RATCHET OK.

**CI (AC #7).** The PR's own `pull_request` runs cannot start `plugin-qualification.yml` (path filter), so it was dispatched on the first head 0f6461b897 (dev 6e69d986b7; the test function is unchanged in every later head): run 46236800185, job `qualify (windows-latest)` 141264520710 succeeded with 331 passed, 511 skipped (was 1 failed, 326 passed on #3820).

**Local review (stand-in for Qodo, which is out of credits).** Three passes by one reviewer agent. Pass 1: no code findings; one Important (`importer.py` credited to #3711, it came from #3710) and six Minor wording/history findings, five fixed in e7442c6ff9, the runtime note accepted. Pass 2: a wrong hash (a merge-tree result tree cited as #3771's head) and one wording fix, both fixed in db3b0b019e. Pass 3: clean.

**Not done here.** The workflow's path filter still does not list `tldw_chatbook/Tool_Packs/**` or this test, so a change there can turn the Windows leg red again without the changing PR seeing it. Left as a follow-up: it is a workflow change with its own merge-queue cost.
<!-- SECTION:NOTES:END -->
