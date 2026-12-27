---
id: TASK-31860
title: >-
  test_css_class_coverage_contract reads only the pre-split bundle — 157 styled tokens report as unstyled
status: Done
assignee:
  - '@claude'
created_date: '2026-09-05 23:30'
labels: [tests, css, infra]
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during the Inspect-rail critique burn-down (TASK-31662, ledgered close-out
commitment). `test_css_class_coverage_contract`'s `_styled_tokens()` reads only
`tldw_cli_modular.tcss`, but the TASK-25812 bundle split moved whole component
families (all `console-inspector-section-row*` rules among them) into per-screen
sheets like `screen_agentic_console.tcss`. Result: 157 genuinely-styled tokens
fail the contract at baseline, and every new styled class in a split sheet adds
another false red — the contract is unenforceable noise. The documented one-line
fix: point the helper at `APP_STYLESHEETS` (all sheets the app loads); a probe
during 31662 showed the failure list drops to 8 (all real).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria

<!-- AC:BEGIN -->
- [x] #1 The contract's styled-token source covers every stylesheet the app loads for the scoped surfaces (post-split), not just the boot bundle; a sheet only another screen loads does not count
- [x] #2 The residual genuinely-unstyled tokens (~8 at last probe) are fixed or individually allowlisted with reasons
- [x] #3 The contract goes green at baseline and demonstrably reds on a genuinely unstyled new class (negative control)
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on current dev and list every use of each reported token.
2. Count the sheets the scoped surfaces really load: the boot sheets, plus each
   split sheet a scoped file names in its CSS_PATH.
3. For each token still unstyled: register a handle with its real use, remove a
   dead class, or record an open question where the intended style is unclear.
4. Prove the contract still goes red on an unstyled class.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The contract was red on dev with 52 tokens. It now reads every boot-loaded sheet
plus each split sheet a scoped file names in its CSS_PATH, which covers 29 of them.
It does not read all sheets, as the description suggested: a sheet is parsed only
once its own screen is first opened, so a Console class styled only in, say, the
Watchlists sheet would look different before and after a visit there. It stays red.

The other 23 were checked one at a time:

- 17 registered in KNOWN_UNSTYLED with their real use. Most are query, `has_class`
  or `@on` handles. `cancel-button` and `confirm-button` inherit their style from
  ConfirmationDialog, outside the scanned files.
- 5 dead classes removed from their compose calls: `console-terminal-session-label`,
  `console-transcript-canvas-card`, `console-transcript-image`, `workflow-copy`,
  `workflow-receipt-body`. No CSS rule, query or test names any of them as a class.
  The first four never had a rule in the CSS sources; the last had one that
  TASK-45711 trimmed on purpose for the boot budget. Nothing changes on screen.
- 1 removed with its dead code: `console-conversation-appearance`, on an inline
  button nothing has built since PR 2725 moved that action to the row's Actions
  menu. Its builder, click branch, spacing rule, unset ASCII glyph, unused
  width constant and markup-census row are gone.
- `console-redirect-button` stays because open PR 4010 adds a rule for it. That PR
  must delete the registry entry when it lands, or the stale-entry test goes red.

Open questions, registered rather than styled. Unlike the removed labels, each has
a styled sibling it visibly differs from:

- `console-settings-field-help`: should these lines be muted like
  `console-settings-help-line`? That rule also cuts a line to one row, and these wrap.
- `console-transcript-library-activity`: this button has no rule of its own, while the
  citation-sources button beside it is three rows tall, muted and on the panel
  background. Should the two match?

The registry's other stale line-number references now name their tests. PR 4010
deletes one of those entries (`console-send-button`), so it will meet a one-hunk
conflict there: take the deletion.

Negative control: composing an unstyled `zz-unstyled-probe` class in
`console_workflow_setup.py` turned the main test red; it was then reverted.

Why it stayed red unnoticed: a dev PR runs this file only when it edits it, and the
nightly does not run it either. It is not in `scripts/ui_pr_gate_census.txt` or named
in any `derived-artifacts.yml` lane, and the whole-tree `nightly-deep.yml` is
disabled. Only the release checks (a PR into main) run all of Tests/UI.
Recommendation, awaiting the owner: add the file to the census, so every PR that
changes UI source runs it.

Tests: the contract file passes (5), as does preflight. The suites of the edited
widgets pass except `test_reconciled_canvas_card_posts_its_current_render_session`,
which fails the same way on unmodified dev (3 of 3 runs on each side) with
`raw_source_selection_changed`, before it draws a card. It needs the
`bootstrap_profile` marker (see TASK-38111). `test_native_workflow_control_boundaries[capture]`
timed out once on a loaded machine, then passed 3 of 3 on each side.
<!-- SECTION:NOTES:END -->
