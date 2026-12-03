---
id: TASK-44738
title: Make the shipped splash-card TOML examples parse as documented
status: To Do
assignee: []
created_date: '2026-12-03 01:51'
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
- [ ] #1 Every advertised splash-card TOML example parses with the supported reader and preserves its intended ASCII art, including backslashes.
- [ ] #2 The static card omits an unset effect and the two escaped-art templates decode to the intended literal text and line breaks.
<!-- AC:END -->
