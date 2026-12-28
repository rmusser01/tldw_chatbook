---
id: TASK-49394
title: 'Console: an always-on plugin rule blocks the second message of a chat under trace capture'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 00:23'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default) and a plugin whose rule is always on, the first message of a chat is answered and the second stops at the "Trace capture blocked" card with `unsupported_surface_change`. Measured in the real app on `dev` 03ada2ae09 with plain messages. The rule is sent as its own message each time and is not saved, so the second request no longer holds the first one's copy. Prompt hook context had the same problem until TASK-33620.1.18.1.9 gave it its own trace component.
Found while working on TASK-49393.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With capture on and an always-on plugin rule enabled, several messages in one chat are answered and captured
- [x] #2 A test drives at least two messages with the real plugin service and trace factory, and fails on the old code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Extend the TASK-49393 harness: an always-on rule, several messages, both lanes, asserting on the sent and the captured call.
2. Join the rule to the user's own row after the text transforms, so it is that saved message's text transform, as a skill's text is. No new trace component: the row then has nothing to vanish.
3. Cover image messages, prompt mix-ins and the replay actions.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
An always-on rule is no longer a message of its own. It waits in its own row (`PluginRuleRow`) while dictionaries and world info rewrite the user's text, then `join_plugin_rules` puts it at the front of the user's row. There it is a text transform of a saved message, so nothing vanishes from the next request. Hook context got its own trace component; a rule did not need one, so ADR-337 is unchanged. One admission check is wider: `_is_current_user_text_transform` accepts plugin text inside multipart content, and one new leading text part on a message that had only images.

- Send, Continue, Regenerate, Edit & resend, Resend and Retry all use `transform_user_text` and then join the rule. The helper keeps a waiting rule out of dictionaries and world info, so neither can rewrite it or match a keyword in it.
- A fleet wake and a goal iteration carry the rule in front of their notice. A goal iteration starts without a user row, so with an always-on rule every one was refused with "Plugin instructions are unavailable" after it had been accepted.
- Retry of a failed goal reply is refused with a message. The chat has no user message to retry from, so Retry raised an error and the chat stayed busy, with or without a rule.
- An image message takes the rule in its text part. An image-only message gains one leading text part.
- Found on the way and fixed: in a chat with a project folder, an agent run could send no image at all, because it was given frozen image parts it could not copy (`_flatten_preflight_messages`). Prompt mix-ins dropped the plugin attribution of the text they wrap.
- Found in review and fixed: the agent bridge chooses personal context by the first 32 terms of the user's row, which the rule now leads. `last_user_words` leaves the rules out, also behind a prompt mix-in, reads the text of an image message, and passes over a message with no words of its own. Its first pattern took quadratic time on a hostile paste (seconds for 440 KB); the present one is linear.
- Older problems the review found: TASK-50461 to TASK-50464.
- Tests: `Tests/Plugins/test_native_skill_flow.py` with the real service (macOS only); `Tests/Chat/test_console_project_instruction_traces.py` with a stand-in for it, so Linux CI covers both lanes, the replay actions with an `AGENTS.md`, and images. On the old code both fail at the second message with `unsupported_surface_change`. The wake and goal cases are in `test_console_fleet_wake.py` and `test_console_goal_dispatch.py`.
- Checked in the real app on 2026-12-25 (this branch, before its rebase onto a later `dev`): three messages in one chat with the rule on, all answered.
<!-- SECTION:NOTES:END -->
