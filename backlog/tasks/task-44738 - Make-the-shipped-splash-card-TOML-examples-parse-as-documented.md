---
id: TASK-44738
title: Make the shipped splash-card TOML examples parse as documented
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:51'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'Helper_Scripts/Examples/custom_splash_cards/README.md:7'
  - 'Helper_Scripts/Examples/custom_splash_cards/simple_static.toml:7'
  - 'Helper_Scripts/Examples/custom_splash_cards/msdos_boot_card.toml:16'
  - 'Helper_Scripts/Examples/custom_splash_cards/regex_madness_card.toml:16'
documentation:
  - Docs/Development/codebase-audit.md
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit card-toml (P3).

The documented copyable example simple_static uses null, which is not a TOML value. Two catalog examples use invalid backslash escapes in multiline basic strings. Parsing every shipped example with tomllib isolated these three failures at the cited lines.

Omit the unset effect and encode ASCII art with valid TOML strings. Verify these are consumable examples and keep the setup instructions aligned with the supported loader.

Related work and boundaries

PR #3894/TASK-44564 repairs Python custom effect registration and guide links; its head retains these three TOML files.

Evidence locations

- Helper_Scripts/Examples/custom_splash_cards/README.md:7
- Helper_Scripts/Examples/custom_splash_cards/simple_static.toml:7
- Helper_Scripts/Examples/custom_splash_cards/msdos_boot_card.toml:16
- Helper_Scripts/Examples/custom_splash_cards/regex_madness_card.toml:16
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every advertised splash-card TOML example parses with the supported reader and preserves its intended ASCII art, including backslashes.
- [x] #2 The static card omits an unset effect and the two escaped-art templates decode to the intended literal text and line breaks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through Helper_Scripts/Examples/custom_splash_cards/README.md and add or run the focused regression before modifying production code.
2. Omit the unset effect and encode ASCII art with valid TOML strings. Verify these are consumable examples and keep the setup instructions aligned with the supported loader.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: The static card omits an unset effect and the two escaped-art templates decode to the intended literal text and line breaks.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 64 custom splash and configuration tests passed. Every shipped TOML example parsed, and explicit and random selection both rendered the custom content in a mounted startup widget. [Implementation PR #3947](https://github.com/rmusser01/tldw_chatbook/pull/3947).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Widgets/test_custom_splash_card_files.py`, `Tests/Widgets/test_splash_screen_config_read.py`. The existing plan applies. Closing this record changes no architecture.
<!-- SECTION:NOTES:END -->
