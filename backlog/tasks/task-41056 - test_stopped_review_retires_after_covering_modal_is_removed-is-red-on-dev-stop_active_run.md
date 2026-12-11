---
id: TASK-41056
title: "test_stopped_review_retires_after_covering_modal_is_removed is red on dev: stop_active_run returns False"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: '2026-12-10 21:29'
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- console
priority: low
references:
- Tests/UI/test_console_initial_hook_review.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_console_initial_hook_review.py::test_stopped_review_retires_after_covering_modal_is_removed` fails on dev ecad404bd4 (2026-11-15) under the bootstrap profile: `controller.stop_active_run()` returns False where the test expects the stop to be accepted.

TASK-36947.5 recorded it red at its base 5ca7ec6a03 (2026-11-06), and it has stayed red. If the product is wrong, Stop does nothing while an initial hook review sits under a covering modal. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The task notes say whether the product or the test is wrong, and name the commit
- [x] #2 The test passes on dev; a fixed product defect is shown red first
<!-- AC:END -->

## Implementation Plan

1. Show the test red on dev 9fc2b5ae5b. Trace `stop_active_run` to the branch that returns False.
2. Product defect: count the session's pending hook reviews before `cancel_received_intents` settles them. Keep the change out of the native-commit block that PR #3610 rewrites.
3. Show the named test green. Re-run the covering Stop and hook-review test files and `Tests/Architecture`.

## Implementation Notes

**The product was wrong; the test was right.** Stop settled the covered review but reported "nothing stopped".

- **Mechanism:** `stop_active_run` calls `runtime.cancel_received_intents(session_id)`. That call always ends with `cancel_hook_reviews(session_id)`, which settles and retires the session's pending hook reviews at once. It returns True only if it cancelled a live received-intent task. Only after that did `stop_active_run` count pending `hook_review` rounds. So when no received-intent task owned the review, the count was already 0, and Stop returned False even though it had just ended the review. In the app, the click then shows "No active Console run to stop." and skips the post-stop UI sync; the mobile cancel API reports `stopped=False`.
- **Commit:** 3e618d7119 ("wip: checkpoint reviewed Console preparation integration", 2026-10-15) added both the `cancel_hook_reviews` side effect and the count-after ordering, together with this test. It reached dev with #3023 (14e13bb82c, 2026-10-16). The test was red there the day it landed (`run.sh ... pytest <node> -n 0` at 14e13bb82c: `assert False / where False = stop_active_run()`), so it was never green on dev. bfe4594f17 (2026-11-15) later moved the fixture onto the registered custom-review seam; the failure stayed the same.
- **Fix:** `stop_active_run` now counts the session's pending hook reviews before `cancel_received_intents` runs. The later `review_stopped or received_stopped or received_cancelled` line is unchanged. The returned value can differ only in the fixed case. Something can still settle the reviews between the new and old count points: when `received_stopped` is True, `_signal_stop` calls `cancel_hook_reviews`. That same condition puts `received_stopped` into `review_stopped`, so the result is True either way. When Stop skips the cancel (a running Library search), the count is the same at both points.
- **Red, then green:** on dev 9fc2b5ae5b the node failed (`assert controller.stop_active_run()` -> False). A line trace of `stop_active_run` showed `review_stopped` False at the count line while a probe just before the call counted 1 pending review, and the review was settled after the call. With the fix, `Tests/UI/test_console_initial_hook_review.py` passed twice (2 passed, 2 passed).
- **PR #3610 overlap:** #3610 rewrites the native-commit block of `stop_active_run` (from the `request_accepted_pre_stream_stop` call down) and `console_pre_provider_stop.py`. This fix only touches the lines above that call (the review count), so the two hunks do not overlap.
- **Covering run:** 13 Stop, hook-review and received-intent files, `-n 4`: 280 passed, 5 failed, 1 xfailed. The same 5 nodes fail on plain dev 9fc2b5ae5b, and `test_stop_click_acknowledges_synchronously_and_records_stop_row` fails with the same message on both: `test_console_stop_feedback.py::test_stop_click_acknowledges_synchronously_and_records_stop_row` and four `test_console_received_custody.py` nodes.
- **Lane:** the file runs on no PR lane; adding one is not in this task's criteria.
- **Files:** `tldw_chatbook/Chat/console_chat_controller.py`.
