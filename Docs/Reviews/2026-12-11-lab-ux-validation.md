# Lab follow-up · Implementation and agent validation

This companion to the [original review](2026-12-11-lab-ux-review.md) records the changes in the working checkout. The review remains a record of the earlier behavior. See [ADR-403](../../backlog/decisions/403-lab-execution-and-continuity.md) and the [updated guide](../User_Guide/lab.md).

## Method

Three LLM agents worked on separate areas and cross-reviewed one another. The HCI agent challenged Models, pane focus and Evals, the interaction agent traced dictation routing, and the information architecture agent followed Speech editing and replacement. The lead reviewed the integrated changes, ran the real Textual shell in isolated test profiles, and compared rendered text with the initial observations. The checks below combine Pilot, synthetic service tests and implementation inspection. They measure program behavior. They do not establish how frequently people encounter a problem or whether they understand the new labels.

| Finding | Implemented behavior | Validation and corrections |
|---|---|---|
| L01 | Session-only script and selection, undoable sample and clear, replacement decision for unsaved audio | Cross-review traced the draft through view changes. Tests exercise multilingual text and undo. The replacement dialog defaults to cancel. Saving a take does not authorize a new generation. |
| L02 | Guarded setup checks the selected provider, language and policy before capture. Route changes retire old work. | Seven synthetic route cases passed, including a blocked remote route, Spanish with Faster Whisper, stale completion and policy mismatch. Review prompted moving cold checks off the UI thread and rejecting late callbacks. |
| L03 | Prompt variants expose model and steering. Review compares the destination and recorded inputs, including missing and duplicate identities. | A changed route invalidated an open approval without creating a model or task or sending a request. Redaction and duplicate comparison were tested. A model ID is not proof of the server's loaded weights. |
| L04 | Direct Models actions and palette routes separate setup, verification, chat selection and defaults. | Agent review narrowed the shortcut label to llama.cpp. The server field and typed brackets survived pane cycling and five sizes. The real shell navigated Models → Evals → Models. The existing Console recovery link still owns provider-specific return context. |
| L05 | Empty Detail offers sample review before execution, and stopping work does not depend on an open Inspector. | At 80×24 the initial sample action and effects were visible. Escape dismissed review without starting a run. Stopping a fixture retained completed work. |
| L06 | Quick uses the static analyzer. Model selection and preflight remain for deeper checks. | A valid subject with empty model inventory completed Quick while the test forbade constructing a model client. Standard preflight still ran. |
| L07 | Separate live dictation and Library file handoff. | The handoff posts only the ingest context, without a script, recording or automatic import. Library remains responsible for the saved media. |
| L08 | Compact Catalog, Task and Inspector buttons, F6 cycling, visible chip focus and restored editor context. | All three screens cycled Task → Inspector → Catalog → Task at 80×24. A hidden wide-mode switch received focus in an early probe. The fallback now targets the visible mode strip. |
| L09 | Playback-specific wording, availability-based shortcuts, contextual help and a compact Speech form. | The first revised render still pushed the script offscreen. After regrouping, 80×24 showed the complete three-line example below the selections and two rows of actions. Empty-result hints omitted Play and Stop. |
| L10 | Download return, scoped script and take lifetime, explicit stop and partial-run review. | A local fixture resumed after interrupted acquisition with a valid checkpoint. After stopping an evaluation, two of three cells survived, including an in-flight cell. Removing the screen after one cell retained one of three. Both cancelled groups could be read after reopening file-backed SQLite. |

## Repeating the checks

- Use the private-profile test harness. On Windows the temporary ancestor must pass native storage admission. Lab frame tests using collection-time configuration need the same bootstrap profile throughout the run.
- Use `Tests/UI/test_lab_frame_mode_keys.py`, `test_lab_frame.py`, `test_lab_mode_strip.py` and the focused model adoption cases. Resize through 120×40, 80×24, 100×30, 160×50 and 200×60. Inspect the rendered text and focused widget after each resize. Check that a compact choice leaves the saved wide rails intact.
- Run `Tests/UI/test_dictation_capture_route.py`, `test_speech_footer_scope.py` and the relevant Playground lifecycle tests. Use synthetic scripts and services. Never use a real microphone for these tests.
- Exercise sample approval, duplicate targets, route change and interruption in `Tests/UI/test_evals_screen.py` and static launch in `test_evals_skill_eval_screen.py`. Verify the database after closing and reopening it.
- For recovery use the staged-partial test in `Tests/UI/test_model_artifact_widgets.py` and the local fixtures in `Tests/Model_Artifacts/test_provision_crash_recovery.py` and `test_provision_fetch.py`.

## Limits

No paid inference, physical microphone, real model download or personal data was required. Synthetic cancellation and DB reopening do not prove survival of every process crash. Speech text is deliberately not recovered after app exit. The alternative Lab home and split destinations remain research options, not additional navigation layers. Participant studies, assistive technology testing, spend and latency measurement, and a full repository sweep were outside this validation.
