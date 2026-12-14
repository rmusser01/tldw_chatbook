---
id: TASK-36010
title: >-
  Console: the Send-reason strip keeps a stale setup link when only the setup
  state changes
status: To Do
assignee: []
created_date: '2026-10-21 07:23'
updated_date: '2026-12-11 12:00'
labels:
  - console
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by the review of TASK-33620.15.7 (2026-10-21); it predates that branch. The composer's Send-reason strip turns the whole reason into a link that opens the setup wizard while the composer is setup-blocked, and shows plain text otherwise. Its update is skipped when the new content equals the old, but Textual's `Content` equality compares plain text only, not styles or actions. So when the setup-blocked state flips and the reason text stays the same, the strip keeps the old presentation: a link that should have gone stays clickable, or a needed link to setup never appears.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When the composer becomes setup-blocked with an unchanged reason, the strip's reason opens the setup wizard
- [ ] #2 When the setup block clears with an unchanged reason, the strip's reason is plain text with no action
- [ ] #3 An unchanged reason and setup state still requests no layout (the TASK-33620.15.7 pin stays green)
- [ ] #4 A test covers both flips and fails on the current code
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-11: does not reproduce on dev `647f3e6484`; no code changed. Recommend closing; the owner's call, since AC #4 cannot be met as written.

The setup-blocked copy is `"[@click=app.run_setup_wizard]$reason ›[/]"` and the plain copy is `Content(reason)`. The trailing ` ›` is part of the plain text, so the text-only `Content` comparison at `Widgets/Console/console_composer_bar.py` (`if strip.content != reason_content:`) already sees every setup <-> plain flip. The chevron predates both the comparison (2026-09-07) and this task (2026-10-21): it is in 8ee68cbc6b (2026-08-26).

A probe through the real composer bar on dev, with the same reason text, went blocked -> link, cleared -> plain with no action, re-blocked -> link. All four real flips through `sync_action_state` updated the strip, so the behaviour AC #1 and #2 ask for already holds. The only case the comparison misses is a setup link turning into a limits link with identical text, and that cannot happen: the limits state always carries its own copy ("fix model limits"), which no setup code produces. A test that fails on current code (AC #4) therefore needs that unreachable case. If hardening is still wanted, `strip.content.is_same(...)` would cover it.
<!-- SECTION:NOTES:END -->
