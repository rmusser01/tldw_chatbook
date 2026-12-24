---
id: TASK-48424
title: Build legacy prompts without a definition in the Console prompts test
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 16:58
updated_date: 2026-12-23 16:58
labels:
- console
- tests
priority: low
references:
- Tests/UI/test_console_prompts_modal.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_console_prompts_modal.py` (detail2) does not find the block editor. Its helper gives every prompt a block definition, also a legacy one. Since 148efd3b32 a legacy prompt that carries a definition opens read-only, so the helper describes a record that the test does not mean. ADR required: no. Reason: tests only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The three cases of the test open the editor
- [x] #2 The helper creates a legacy prompt without a definition
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm the rule of 148efd3b32
2. Correct the helper
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_detail` adds the default definition only for prompts that are not legacy.

**Checked.** 2026-12-23, base dev acb876154a, macOS, scratch profiles, machine load 75-180. Red on dev, green here; the whole file passes.
<!-- SECTION:NOTES:END -->
