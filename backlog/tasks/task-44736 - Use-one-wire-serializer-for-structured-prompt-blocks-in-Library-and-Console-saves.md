---
id: TASK-44736
title: >-
  Use one wire serializer for structured prompt blocks in Library and Console
  saves
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:50'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/Library/library_prompts_state.py:1519'
  - 'tldw_chatbook/Library/library_prompts_state.py:1619'
  - 'tldw_chatbook/Widgets/Console/console_prompts_modal.py:125'
  - 'tldw_chatbook/Widgets/Console/console_prompts_modal.py:2582'
  - 'tldw_chatbook/Prompt_Management/prompt_source_capabilities.py:262'
  - 'tldw_chatbook/Prompt_Management/prompt_improvement_models.py:45'
  - Tests/Prompt_Management/test_prompt_artifact_codec.py
  - Tests/UI/test_console_prompts_modal.py
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit prompt-shape (P3).

Library measures a sparse BlockArtifactDefinition mapping, Console writes a second copy, and the capability validator constructs a third. The first two bodies are identical; the third derives the same fields under different names. A probe of actual functions on a freeform block produced four wire fields versus six for the improvement fingerprint, which intentionally includes null xml_tag and mapping_hint. A shape change can therefore affect quota measurement and output differently across save surfaces.

Own the sparse wire projection in Prompt_Management alongside the block type. Keep fingerprint projection explicit and preserve the validator's rejection behavior. UI imports should point into the domain.

Related work and boundaries

ADR-305 defines versioned prompt artifacts. No change to the protocol or digest algorithm is required.

Evidence locations

- tldw_chatbook/Library/library_prompts_state.py:1519
- tldw_chatbook/Library/library_prompts_state.py:1619
- tldw_chatbook/Widgets/Console/console_prompts_modal.py:125
- tldw_chatbook/Widgets/Console/console_prompts_modal.py:2582
- tldw_chatbook/Prompt_Management/prompt_source_capabilities.py:262
- tldw_chatbook/Prompt_Management/prompt_improvement_models.py:45
- Tests/Prompt_Management/test_prompt_artifact_codec.py
- Tests/UI/test_console_prompts_modal.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Library, Console and capability validation produce identical wire content and byte-limit decisions for empty lanes, Markdown, XML, Unicode, ordered blocks and optional mapping hints.
- [x] #2 Null optionals stay omitted on the wire and present where required for existing improvement fingerprints; invalid input fails through the original public contracts.
- [x] #3 A fixture-based test covers each public save route calling the shared projection without importing Console UI from the domain.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/305-versioned-prompt-artifacts-and-safe-improvement-transactions.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Library/library_prompts_state.py and add or run the focused regression before modifying production code.
2. Own the sparse wire projection in Prompt_Management alongside the block type. Keep fingerprint projection explicit and preserve the validator's rejection behavior. UI imports should point into the domain.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A fixture-based test covers each public save route calling the shared projection without importing Console UI from the domain.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
18 prompt regressions passed, including mounted Console save, Library save, explicit-null fingerprints, optional wire fields, empty lanes, Unicode and exact byte limits. [Implementation PR #3950](https://github.com/rmusser01/tldw_chatbook/pull/3950).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Library/test_library_prompts_state.py`, `Tests/UI/test_console_prompts_modal.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
