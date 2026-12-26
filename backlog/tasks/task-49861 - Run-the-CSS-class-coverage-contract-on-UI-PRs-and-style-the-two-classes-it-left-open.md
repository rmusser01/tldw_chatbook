---
id: TASK-49861
title: >-
  Run the CSS class coverage contract on UI PRs and style the two classes it left open
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 22:00'
labels: [tests, css, console]
priority: medium
dependencies: [TASK-31860]
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-31860 repaired the CSS class coverage contract and left three questions. The
owner answered yes to all three on 2026-12-26: run the contract on every PR that
changes UI source, mute the help text in the Console settings window, and give the
transcript's Library activity button the look of the cited sources button above it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria

<!-- AC:BEGIN -->
- [x] #1 A PR that changes UI source runs the CSS class coverage contract
- [x] #2 The Connection help lines in the Console settings window are muted and still wrap; a generation test's result keeps the normal text color
- [x] #3 The Library activity button matches the cited sources button, focused and unfocused
- [x] #4 Neither class remains in the contract's list of unstyled classes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add the contract file to the UI PR gate and raise its floor.
2. Add both classes to existing rules, since the boot CSS budget is nearly full.
3. Cover both looks with a test the gate runs, and check them in the app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- **Gate:** `Tests/UI/test_css_class_coverage_contract.py` is in
  `scripts/ui_pr_gate_census.txt`, and the floor is 3475. PR 4010 styles
  `console-redirect-button`, so its UI lane fails until it deletes that registry entry.
- **Help text:** `.console-settings-field-help` joins an existing rule that sets only the
  muted color. The generation test's status line shared the class; it drops it, so a
  result keeps the normal text color.
- **Library activity button:** `.console-transcript-library-activity` joins the cited
  sources rules. It grows from one row to three plus a one-row margin, so a reply that
  shows it is three rows taller.
- Both classes left the contract's registry. The boot CSS grows by 112 bytes.

Two tests cover the looks; both fail with the old styles. The settings one is in
`test_console_settings_disclosures.py`, which the gate runs whole. The button one is in
`test_console_transcript_selection_contract.py` and is gated by its node id, because
three other tests in that file already fail on dev: two with
`raw_source_selection_changed`, and one that looks for a selected-message rule
`_agentic_terminal.tcss` does not have.

Checked in the running app at 211x50: the Connection help line is painted in the same
grey as the existing help text, and the readiness lines keep the normal color. The two
buttons were checked in a rendered transcript, not in a live chat.

The contract, CSS budget, token and focus guards, size ratchets, settings, citation and
Library activity suites pass, as does preflight.
<!-- SECTION:NOTES:END -->
