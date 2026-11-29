---
id: TASK-41036
title: "Personas visual-identity generation raises NameError ResolvedReferenceImage, and 14 expression-generate tests are red on dev"
status: In Progress
created_date: 2026-11-15 02:03
updated_date: 2026-11-29 08:07
assignee: ['@claude']
labels:
- follow-up
- architecture-review-2026-10-25
- bug
- personas
- tests
priority: medium
references:
- tldw_chatbook/UI/Screens/personas_screen.py
- Tests/UI/test_personas_expression_generate.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`PersonasScreen._visual_identity_reference` (`UI/Screens/personas_screen.py:12003`) builds a `ResolvedReferenceImage`, but the module imports that class only under `TYPE_CHECKING` (`:422`). The import moved there in aaa58f4c9f (2026-08-30, "perf(boot): defer optional Console payloads"). So the call raises NameError at runtime, and any visual-identity generation that resolves a pack reference fails, including "generate all", restoring a missing canonical asset, and the provider-failure path.

`Tests/UI/test_personas_expression_generate.py` fails 14 tests on dev ecad404bd4 (2026-11-15) (`-n 4`, bootstrap profile):
- 5 fail on this NameError;
- 2 fail on fakes that lack a newer `submitted_...` keyword argument;
- 7 fail on cancellation, draining or call-ceiling assertions in the same generation paths.

TASK-36948.3's notes also recorded the NameError as pre-existing. The file runs on no PR lane, so CI does not see it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Generating a visual identity from a pack reference works in the app; a test that drives the real `_visual_identity_reference` was red before the fix
- [ ] #2 Every node of Tests/UI/test_personas_expression_generate.py passes on dev at `-n 4`; each red node first gets a named cause
- [ ] #3 The file runs on a PR lane, or the task notes say why not
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Run `Tests/UI/test_personas_expression_generate.py` at the base at `-n 4` and name a cause for every red node.
2. Import `ResolvedReferenceImage` inside `_visual_identity_reference`, the only runtime use. Not at module level: aaa58f4c9f moved the import off boot and the boot-import ratchets must not move. Check that no other `TYPE_CHECKING` name in the module is used at runtime.
3. Fix the remaining reds where each cause points (the two stale save fakes look like test faults; the rest must be re-read after step 2).
4. Add one test that drives the real `_visual_identity_reference` against a real pack (no `resolve_visual_identity` stub) and is red before step 2, unless an existing red node already does that.
5. Add the file to `scripts/ui_pr_gate_census.txt` at the tail and set `MINIMUM_FILES` to the new count.
6. Run the file at `-n 4`, its sibling importers, the boot-import ratchets and the screen size ratchets; live check that Roleplay opens and a character's reactions list shows (Generate is not pressed, it would contact a provider).
<!-- SECTION:PLAN:END -->
