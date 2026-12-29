---
id: TASK-50030
title: Stop counting the personal collections dialog in the Library recompose ratchet
status: Done
assignee:
- '@claude'
created_date: 2026-12-27 18:10
updated_date: 2026-12-27 19:00
labels:
- library
- testing
priority: medium
references:
- Tests/UI/test_library_recompose_ratchet.py
- tldw_chatbook/UI/Library_Modules/personal_collections_editor.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The ratchet on whole-screen rebuilds of the Library fails on dev: it finds 65 places and allows 62. Four of the 65 are in the personal collections editor, a dialog that rebuilds only itself. The ratchet should count only rebuilds of the Library screen, so that a red result means the Library got slower.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The rebuilds inside the personal collections dialog are not counted, and every other place still is
- [x] #2 The limit equals the measured count and is lower than before
- [x] #3 The whole ratchet file passes and no application code changes
- [x] #4 The notes say which CI lanes run the ratchet, with a proposal if no PR lane does
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Count the places per class on fresh dev, and compare them with the commit that last set the limit.
2. Add the dialog class to the ratchet's exemption list and lower the limit to the new count.
3. Ask the CI tier policy which changes run the ratchet, and check the nightly jobs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`PersonalCollectionsEditor` is on the ratchet's exemption list, next to the prompt collection dialog, and the limit goes from 62 to the measured 61. Only the test file changed. All six tests in it pass.

**Why it was red.** The count matched the limit of 62 until 2026-12-20. Then `d545cdc255` added the dialog in `UI/Library_Modules/`, where the ratchet scans every file. The dialog is a `ModalScreen`, so its four `await self.recompose()` calls rebuild only the dialog. One counted place has gone since the limit was set, in `_sync_library_media_browse_state`, which leaves 61.

**No PR lane runs this test.** Asked with the CI tier policy's own code on dev `e78891a8fa`, a dev PR runs it only when it edits the test file itself. A change to `library_screen.py`, the media controller or this dialog does not. The nightly run on dev does not run it either. Only `test.yml` runs all of `Tests/UI`: in release qualification and publishing for `main`, or when started by hand.

**Proposal, not done here.** Add the file to `scripts/ui_pr_gate_census.txt` and raise `MINIMUM_FILES` in `scripts/check_ui_pr_gate_census.py` by one. The UI Fast Lane then runs it on dev PRs that change UI code, and nightly. Make the ratchet parse each file once in the same change: it now parses the whole file twice for every place it finds. The six tests took 3 min 22 s on a busy Mac, 169 s of that in the two tests that count everything. Two alternatives are weaker:
- `SUBSYSTEM_TESTS` in `scripts/ci/tier_policy.py`: a UI PR would select 10 files instead of 9 and so need a second smoke runner.
- The step in `derived-artifacts.yml` that runs the size ratchets: it covers nightly and full runs, not ordinary dev PRs.
<!-- SECTION:NOTES:END -->
