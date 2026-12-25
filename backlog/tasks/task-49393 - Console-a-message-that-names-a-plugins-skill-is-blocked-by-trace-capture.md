---
id: TASK-49393
title: 'Console: a message that names a plugin''s skill is blocked by trace capture'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 23:55'
labels:
  - console
  - plugins
  - trace
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
With trace capture on (the default), a Console message that names an installed plugin's skill (`$plugin:skill`) never reaches the provider. The "Trace capture blocked" card shows instead and the reply stays pending, so a plugin's skills cannot be used from a message. The same message with the user's own skill is answered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 With capture on, a message that starts with an installed, trusted and enabled plugin's skill reaches the provider with the skill's text
- [x] #2 The same holds when the skill is named inside the message, and for a second message in the same chat
- [x] #3 The captured call belongs to the user's message and contains the skill's text
- [x] #4 A test drives this with the real plugin service and trace factory, and fails on the old code
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in the real app and log the refusal behind `TraceCallPersistenceError`.
2. Separate the product from the probe: own skill, plugin parts one at a time, no app-creator stub.
3. Write the failing test, fix the cause, and check the app again.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The product was at fault, not the probe. A plugin skill's rendered text is a `PluginContextText`, a `str` subclass that carries the plugin's identity. `_is_current_user_text_transform` (`Chat/console_prepared_request.py`) decides whether the user's changed message still belongs to its saved message, and it accepted only an exact `str`. The message therefore lost its saved owner, no row of the request had one, and the trace reservation refused with `trace_owner_unavailable`. The check now accepts any `str` for the changed text; the saved side stays exact.

**Measured on `dev` 03ada2ae09** (real `TldwCli`, OpenAI fixture key, `chat_api_call` stubbed, capture on):

| Message | Before | After |
|---|---|---|
| own skill, two messages | answered | - |
| plugin skill, only the skill enabled, two messages | blocked | answered |
| the same without `OriginalPrivateAppCreators` | blocked | - |
| plugin skill named inside the message | blocked | answered (controller test) |

The rule and the hook are not needed to reproduce it.

**Test:** `Tests/Plugins/test_native_skill_flow.py::test_plugin_skill_mentions_are_sent_and_captured`, with the real plugin service, controller, agent bridge, gateway and trace factory; only provider HTTP is faked. On the old code it fails on `['trace_owner_unavailable']`. A one-off run with PII redaction on also passed.

**Not fixed here, seen while measuring (capture on):**
- An always-on plugin rule: the first message is answered, the second is refused with `unsupported_surface_change`.
- A manual rule (`@plugin:rule`): refused with `trace_owner_unavailable`, because `_legacy_native_substitution` rebuilds the user's row without its owner id.
- Turning PII redaction off for the message after a skill message: refused with `completed_tool_turn_policy`. The user's own skills do the same.
<!-- SECTION:NOTES:END -->
