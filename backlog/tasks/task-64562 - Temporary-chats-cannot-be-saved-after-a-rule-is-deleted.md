---
id: TASK-64562
title: Temporary chats cannot be saved after a rule is deleted
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 01:50'
labels:
  - console
  - response-rules
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A temporary chat can exclude, disable or enable a response rule that applies to every chat. When the saved copy of that rule is then deleted, the temporary chat can no longer be saved: each attempt fails with `FOREIGN KEY constraint failed`. The rules manager shows the choice as a missing revision and cannot remove it, so the conversation is lost when the app closes.

Found by the review of PR 4622.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A temporary chat that excluded, disabled or enabled a rule can be saved after the rule was deleted
- [x] #2 Saving the chat does not bring the deleted rule back and leaves no pin for it
- [x] #3 The choice is still saved while the rule exists, and an excluded or disabled rule that was edited meanwhile stays off after saving
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real Console store, rules store and SQLite file.
2. When a temporary chat's rules are saved, fit each pin to the saved definitions, and skip it when its rule is gone.
3. Tests, local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A temporary chat's pins live in memory, where neither the store's garbage collection nor the cleanup trigger on deleted conversations can see them. Both may delete a definition that such a pin uses, and saving the pin then broke the foreign key.

`ResponseRuleStore._pin_to_save` now fits each pin to the definitions that are still saved:

- A pin whose revision is saved is kept as it is.
- An excluded or disabled pin covers its rule at every revision. If its own revision is gone, it moves to the newest one that a saved pin uses, or else to the newest draft. Without this, a rule edited in the meantime would start to apply after saving.
- An enabled pin whose definition another open temporary chat still holds is saved together with that definition, the way a promotion saves it.
- Any other pin belongs to a deleted rule and is dropped. Keeping it without a revision would leave a row in the rules manager that no button can remove.

Known: an enabled pin on a deleted revision applied nothing in the open chat. It is dropped on saving, so a newer global revision of the rule applies from then on.

Tests are in `Tests/Chat/test_response_rules_review_regressions.py`, with the real Console store, rules store and SQLite file. The deleted-rule tests failed first with `FOREIGN KEY constraint failed`.
<!-- SECTION:NOTES:END -->
