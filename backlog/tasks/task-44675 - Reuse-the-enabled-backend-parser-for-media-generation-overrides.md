---
id: TASK-44675
title: Reuse the enabled-backend parser for media generation overrides
status: Done
assignee:
  - '@codex'
created_date: '2026-12-02 23:01'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
  - media-generation
dependencies: []
references:
  - 'tldw_chatbook/Media_Generation/adapter_registry.py:180-194'
  - 'tldw_chatbook/Media_Generation/config_machinery.py:195-217'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Codebase audit AUD-21 (P3) on dev f6f6e6c5a4.

The adapter registry override path reimplements the enabled_backends list decoder even though Media_Generation.config_machinery provides the structurally identical function. Both are active interpretation paths for the same configuration value.

Source evidence

- tldw_chatbook/Media_Generation/adapter_registry.py:180-194
- tldw_chatbook/Media_Generation/config_machinery.py:195-217

Existing work checked

Searched the parser and enabled backend override in Backlog. ADR-176 applies.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Media generation config and override callers share the existing parser for enabled_backends.
- [x] #2 A contract test preserves list, JSON array, comma list, empty and malformed-input behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/176-one-media-generation-core.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/Media_Generation/adapter_registry.py and add or run the focused regression before modifying production code.
2. Media generation config and override callers share the existing parser for enabled_backends.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: A contract test preserves list, JSON array, comma list, empty and malformed-input behavior.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 20 image and video adapter-registry tests passed across native lists, JSON arrays, comma lists, empty values and malformed inputs. [Implementation PR #3933](https://github.com/rmusser01/tldw_chatbook/pull/3933).

On December 12, 2026, verified the fix delivered by [#3999](https://github.com/rmusser01/tldw_chatbook/pull/3999) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Image_Generation/test_adapter_registry.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
