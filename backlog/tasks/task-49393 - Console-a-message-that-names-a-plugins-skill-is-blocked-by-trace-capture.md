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
The product was at fault, not the probe. A plugin skill's rendered text is a `PluginContextText`, a `str` subclass that carries the plugin's identity. The check that decides whether a changed user message still belongs to its saved message accepted only an exact `str`. The user's message lost its saved owner, and in a new chat nothing else in the request had one, so the trace reservation refused with `trace_owner_unavailable`.

**Fix**
- `_build_durable_trace_request` (`Chat/console_chat_controller.py`) builds the trace request from plain text. The live messages keep the attribution, and the plugin limits and permission checks read those.
- `_is_current_user_text_transform` (`Chat/console_prepared_request.py`) accepts attributed text, because the archive follow-up compares live messages.

Relaxing that check alone was not enough. The direct lane (no agent run) sends the frozen request itself, and its trace then recorded an omission instead of the skill's text. The code review found this.

**Measured in the real app on `dev` 03ada2ae09** (OpenAI fixture key, `chat_api_call` stubbed, capture on). The "after" run used the final code.

| Message | Before | After |
|---|---|---|
| own skill, two messages | answered | - |
| plugin skill, two messages | blocked | answered |
| plugin skill named inside the message | blocked | - |
| plugin skill without `OriginalPrivateAppCreators` | blocked | - |

Only the skill was enabled in these runs; the plugin's rule and hook are not needed to reproduce it.

**Tests**
- `Tests/Plugins/test_native_skill_flow.py::test_plugin_skill_mentions_are_sent_and_captured`: real plugin service, controller, bridge, gateway and trace factory, only provider HTTP faked. Agent lane, and direct lane with PII redaction on; a skill at the start of one message and inside the next. Red on the old code with `trace_owner_unavailable`.
- `Tests/Chat/test_console_project_instruction_traces.py::test_plugin_attributed_text_keeps_its_saved_owner`: the same two lanes with plugin text put in at the substitution step. The plugin service runs only on macOS, so this is the test Linux CI runs. Red on the old code in both lanes, and in the direct lane with the relaxed check alone.
- `Tests/Chat/test_console_archive_recovery_followup.py::test_archive_rider_composes_existing_transform_without_changing_its_source[True]`: red with the old check.

**Found on the way, not fixed here:** always-on rules, fork skills and manual rules, a PII setting changed after a skill message, and mix-ins with a plugin skill's tool limit. Each has its own task that names this one.
<!-- SECTION:NOTES:END -->
