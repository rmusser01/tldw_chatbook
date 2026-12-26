---
id: TASK-49360
title: Ask before a Console reply starts while installed plugins are locked
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 23:55'
updated_date: '2026-12-26 15:03'
labels:
  - console
  - plugins
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plugin authority starts locked in every app run, because its passphrase is never stored. Until it is unlocked, a Console send goes out without the enabled plugins' skills, rules and required hooks, and nothing tells the user. A required hook can be a safety check, so skipping it silently is the serious part.

Reproduced on dev 4588596edd in the real app with a stubbed provider: after a restart, sends 1 to 3 carried no plugin rule and ran no required hook on either send route; send 4, after an unlock, had both.

Owner decision 2026-12-25: hold the first send after a start and ask.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With a trusted plugin enabled for the chat's workspace and plugins locked, the first Console send of an app run waits for an answer on both the ordinary and the received route
- [x] #2 Unlocking from the question sends the message with the plugins available; sending without plugins sends it and does not ask again in that app run
- [x] #3 Not now, Escape or closing the unlock dialog sends nothing and keeps the text, and the next attempt asks again
- [x] #4 Regenerate, Retry, Continue, Resend, Edit & resend, selection feedback, queue Resume, recovery Retry, Buddy replies, and starting or resuming a goal or workflow run ask the same question
- [x] #5 No question appears, and the plugin service is not started, when no trusted plugin is enabled for the workspace
- [x] #6 Waiting for the answer never blocks the app's message pumps, and no plugin work runs on the UI loop
- [x] #7 Resume and Take over on an interrupted tool run ask the same question, and a run that used plugins says to unlock them rather than that it no longer matches
- [x] #8 A phone send is refused, with a reason the phone page shows, while the chat's plugins are locked and unanswered
- [x] #9 Text typed in an edit or feedback box is never lost while the question is being prepared or is open
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests over the real plugin service, reopened as a restarted app reopens it, for both routes and the other reply starters.
2. One shared check (`plugins_answered`) that reads stored enablement off the UI loop, asks plugin authority only when something is enabled, and asks the user once per app run.
3. Call it where each reply starts, before anything is captured.
4. Update the Plugins and Console guides; run the related tests, preflight and a local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`plugins_answered` (`UI/Console_Modules/plugin_lock_hold.py`) is the one check. It reads which trusted plugins are enabled for the chat's workspace on a worker thread, and stops there when none is, without building the plugin service. Otherwise it reads the authority posture and asks. That reading half is `Plugins/availability.py`, which the phone's Send also uses to refuse (`plugins_locked`), since nobody is at the terminal to ask. An answer that lets the reply go covers the rest of the app run; "Not now" does not.

It is called where each reply starts: `_dispatch_console_draft_send` (both send routes), the message actions, selection feedback, the queue's `toggle_pause` and `recover` (shared by the queue strip and the queue manager), recovery Retry, Resume and Take over on an interrupted tool run, the Buddy's submit, and the goal and workflow views' start, approve, revise and resume. A declined Edit & resend reopens its editor with the text; if the user is leaving Console, the text becomes the chat's draft instead. Quitting over the question asks before discarding that text. Before the question opens, the quit and close-tab warnings count the text as an unsent draft. Declining Resume or Take over leaves the card's own text alone, because it warns that another device may still be running the tool.

Decisions:
- The stored intent is unauthenticated. It only decides whether to ask; what may run is still decided by plugin admission.
- When unlocking cannot help (another Chatbook owns the plugins, recovery is required), the question offers Open Plugins instead of Unlock.
- One answer covers every chat, as the question says. Resetting plugin authority makes Chatbook ask again.
- Over a goal or workflow dialog the question never switches to Plugins: that would close the form and lose what was typed. It names the screen instead.
- No answer has focus when the question opens, so a key typed for the composer cannot choose one.
- `plugin_lock_hold.py`, the plugin service's modules and the unlock dialog are all imported off the UI loop.
- Enablement is read again for every reply until plugins are answered, because another running Chatbook can enable one. A plugin still waiting for its alias review is not asked about: it cannot run.
- If the plugin service cannot be built, the question still opens; before, that ended the app. The first-send warm-up list is at its ADR-097 limit (203), and its rule is that a module it cannot list leaves the UI loop another way.
- Diagnostic inventory: 4 new log lines, two in `Plugins/availability.py` and two in `plugin_lock_hold.py`; three carry an exception type name, one is fixed text.

Not covered: chats and wakes that an agent starts by itself. They have no one to ask, and need an earlier reply in the same app run.

Verified on `fix/console-first-send-plugins`, 2026-12-25 local time, macOS (the `dev` comparisons used 03ada2ae09; the branch was then rebased onto 5da1c117f2 with no change to its code, and its own tests rerun):
- Before the change, 5 of the first 9 tests failed: the message went out with no question. All tests in the new file pass now.
- The real app on a scratch profile with a plugin that has a skill, a rule and a required hook, on both send routes: the question opens with nothing sent; Escape keeps the text; Unlock sends once, with the rule and the hook's context in the request. Repeated on 2026-12-26 after the review fixes, on the ordinary route with a skill-only plugin: cancelling the unlock keeps the text, unlocking sends once, quitting over the question warns about the draft, and Send without plugins is not asked again until a restart.
- In the related files, 36 tests fail the same way on plain `dev` (03ada2ae09), and none fails only here. The largest groups are the composer undo (19), hook review (4), typed answer (3) and late canvas refusal (3) tests. The workflow control test failed in some cases under load on both sides, then passed 14 of 14 on both.
- The first CI run failed four UI fast lane tests for three reasons, all from this change: the module loaded on the UI loop during a first send, the dialog's width was class-level CSS (now set in `compose`), and a goal dialog stand-in could not answer the new question. All four pass now.

Found while testing, not changed here: once plugins run in a chat, `dev` can stop its second message: after a command hook ran, or with an always-on plugin rule. Each has its own session.

ADR: none. This adds a question before existing sends; plugin authority and admission are unchanged.

Modified: `Plugins/registry.py` (`enabled_names`), `Chat/{console_chat_controller,console_remote_commands,console_remote_models,console_remote_receipts}.py`, `Web_Server/static/mobile/app.js`, `UI/Console_Modules/{composer_run_controls,loss_inventory,message,prompt_queue,provider_continuation_recovery,sent_draft,wiring,workflows}.py`, `UI/Navigation/buddy_conversation.py`, `Widgets/plugin_review_modal.py`, `Widgets/Console/{console_goal_setup_modal,console_goal_status,console_workflow_setup,console_workflow_status}.py`, the Plugins, Console and agent-run guides, and the size and modal registries. Added: `plugin_lock_hold.py`, `Plugins/availability.py`, `Tests/UI/test_console_plugin_lock_hold.py`.
<!-- SECTION:NOTES:END -->
