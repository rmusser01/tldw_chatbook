---
id: TASK-51749
title: Guardian rules are skipped for messages sent with Enter or the Send button
status: Done
assignee:
  - '@claude'
created_date: '2026-12-27 15:45'
updated_date: '2026-12-28 07:56'
labels:
  - console
  - guardian
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Guardian checks what the user types before it goes to the model: a rule can warn, hide the matched words, or hold the message. Since 2026-10-16 (PR 3023) the check does not run for a message sent from the Console with Enter or the Send button. The message goes out unchanged, nothing is shown, and the match is not counted, so escalation, visit summaries and trends stay empty too. Only people who turned Guardian on are affected; it is off by default.

Those sends try a direct route first, which came with that PR (3e618d7119) a few days after Guardian, and it does not know Guardian. The check lives in the ordinary dispatch, which runs only when the direct route declines. The Guardian tests call that dispatch themselves, so they stayed green.

Seen in the running app on dev e78891a8fa (2026-12-27, scratch profile, Guardian on, a fake model server): a message matching a `block` rule reached the server in full, by Enter and by a click on Send, and so did one matching a `redact` rule. Guardian had counted nothing.

Found by the review of PR 4524.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With Guardian on, a message that matches a `block` rule is held, whether it is sent with Enter or the Send button: the model gets nothing, the rule's notice shows and the draft stays
- [x] #2 With Guardian on, a message that matches a `redact` rule reaches the model and the saved chat only with the matched words hidden
- [x] #3 Each such message counts as exactly one hit
- [x] #4 With Guardian off, a send takes the same route as before, no Guardian store is created, and the added cost is a few microseconds
- [x] #5 The new tests press the real controls of a mounted Console, and the `block`, `redact` and `notify` cases fail on dev e78891a8fa
- [x] #6 With Guardian on, a chat opened while Guardian checks a send, or while the settings for it are captured, neither stops that send nor lends it its staged sources
- [x] #7 If the switch cannot be read because the app refuses the settings file, the ordinary dispatch decides: the reason shows and the draft stays, as before, and the app does not end
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm it on dev, in the running app and with a mounted test.
2. Let the direct route decline while Guardian is on. The ordinary dispatch then takes the send, and it already holds, hides and counts.
3. Ask only where the route already knows that the config is loaded, and without loading Guardian's modules, so the question adds no cold read and no import to a first send.
4. Repair what the review found on the way the sends now take: the staged sources read, and compared, were those of the chat on screen (#6), and a failed read of the switch would end the app (#7).
5. Run the new tests, the Guardian and Console send tests, and the same check in the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`receive_console_visible_intent` (`UI/Console_Modules/wiring.py`) now declines while `[guardian] enabled` is on, right after the point where it knows that the config is loaded. The ordinary dispatch takes the send, and its check was already right, so no rule logic changed.

- **What it asks.** The loaded config, not `_guardian_checker_for_screen`: that getter imports Guardian's modules, which must not happen on a first send (ADR-097, `Tests/UI/test_console_first_send_preimport.py` caught it). With Guardian off the question costs a median of 1.5 µs, loads no module and creates no file.
- **If it cannot read the switch** (the app refuses a settings file replaced by a link), it declines as well. Without that the error would end the app. The ordinary dispatch then shows its "Review hooks" dialog, as before.
- **The way the sends now take** looked at the chat on screen in two places. `_prepare_console_turn_to_runtime` read that chat's staged sources, and the settings capture (`Chat/console_configuration_preparation.py`) compared them, so opening another chat could send the wrong sources or refuse the send. Both now use the sending chat only.
- **What stays.** The ordinary dispatch refuses a send when the chat changes while it reads the hook state. With Guardian on this now also holds for Enter: in the running app, on a busy Mac, a new chat opened 0.1 s after Enter got the send refused with the draft kept; at 0.2 s it went out.

Tests: `Tests/Guardian/test_pressed_send_route.py` presses the real controls of a mounted Console. On `dev` 7 of its 8 cases fail and only the Guardian-off control passes; with the change all 8 pass. With the guard alone, without the two repairs on the way, the three cases for those fail. On the commit, rebased onto `dev` d8a2a5b27f (which has PR 4524's condition for a running save right above this one): `Tests/Guardian` 153 passed; the tests CI picks for the diff, the size limits and the first-send import guards 733 passed, 2 failed. Those two are in `test_code_identity_ratchet.py`, which has been over its limit on `dev` since PR 4488; this change adds nothing to its count. The wider send and settings-capture tests ran before that rebase, with no failure from this change. Preflight and the Ruff gate pass.

Running app (scratch profile, fake model server, final code): `block` held by Enter and by a click with the draft kept, `redact` reached the server masked, `notify` showed its notice, one hit per message; with Guardian off the same text went out and nothing was counted.

Not covered, found by reading only: typed text that reaches the model without the ordinary dispatch is still not checked (the served Console's send, Redirect and `/steer`, editing and resending a message, editing a queued prompt).
<!-- SECTION:NOTES:END -->
