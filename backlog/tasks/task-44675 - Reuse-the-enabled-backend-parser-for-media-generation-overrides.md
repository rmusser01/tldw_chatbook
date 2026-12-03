---
id: TASK-44675
title: Reuse the enabled-backend parser for media generation overrides
status: To Do
assignee: []
created_date: '2026-12-02 23:01'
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
- [ ] #1 Media generation config and override callers share the existing parser for enabled_backends.
- [ ] #2 A contract test preserves list, JSON array, comma list, empty and malformed-input behavior.
<!-- AC:END -->
