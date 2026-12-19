# ADR-240: Retire the MCP destination; Settings hosts the Tools & MCP hub

Status: Accepted; amended 2026-12-17 (TASK-47118)
Date: 2026-10-16
Related Task: task-35150
Spec: Docs/superpowers/specs/2026-10-15-tools-hub-in-settings-design.md
Amends: ADR-015 (destination set 14 -> 13; fold map gains mcp/tools_settings -> Settings)
Supersedes: the `mcp-defaults` Settings domain contract's "server operations stay
in MCP" stance (the contract object is deleted with the category)
Related: ADR-172 (retirement template reused), ADR-148 (workbench IA preserved
unchanged), ADR-299/ADR-152 (shortcut lockstep for removing ctrl+9)

Renumber note (2026-10-18): originally drafted under number 233; renumbered to
237 on 2026-10-16 because 233-236 are claimed on sibling branches (served-web
work: 233 session persistence/device pairing per `ce8f2d6dcd`, 234 mobile
companion, 235 WebAuthn passkey login, 236 canvas relay message types — spec
amendment A5). 237 was then contested by open PR #3157 (the Kanban work also
claims number 237) and dev has since merged 238 and 239 (canvas ADRs:
`238-offline-authenticated-canvas-build-inputs.md`,
`239-canvas-sync-replica-and-lifecycle-contract.md`), so this ADR was
renumbered again to 240 — the next free number. All references in
spec/plan/task/docs/code were swept to 240; re-swept at merge time 2026-10-18
(full reference sweep across Docs/, backlog/, tldw_chatbook/, Tests/ came back
clean).

## Decision

Retire the MCP shell destination. Settings gains one "Tools & MCP" category
(`SettingsCategoryId.TOOLS = "tools"`) that hosts the existing four-mode
`MCPWorkbench` intact inside a new pane module
(`UI/Screens/settings_tools_hub.py`); `UI/Screens/mcp_screen.py` is deleted
after its shell logic (mode chips, per-mode footer hints, exclusive reload
worker, bounded deep-link context) is ported to the pane.

Route and hotkey compatibility follow the ADR-172 template: `mcp` and
`tools_settings` resolve to Settings (screen-registry alias + shell route
map), carry default context `{"category": "tools"}`, and ctrl+9 survives as
`MCP_COMPATIBILITY_SHORTCUT` deep-linking Settings -> Tools & MCP. The
Settings palette command gains "tools"/"mcp" alias terms.

Settings keybindings follow the screen's own per-category dispatch
precedent: `1-4` (mode switch) are new self-guarded bindings; `a`/`r`/`t`
gain a TOOLS branch (add server / force reload / test tool) while every
other category keeps today's behavior.

## Context

The destination is protocol jargon behind a whole top-level slot; its own
copy says most people never need it. Users looking for tools in Settings
found only Tool Profiles (lifecycle) and a read-only MCP Defaults pointer.
The prior in-code contract warned against "flattening tools into Settings" —
that objection was about flattening tool config into form categories; this
decision re-homes the workbench intact and deletes the pointer card instead.

## Alternatives Considered

| Option | Why rejected |
| --- | --- |
| Config/operations split (Settings takes permissions only) | Splits "where do I manage tools?" across two surfaces and dissects the workbench |
| Hub-and-pointer (link better, change nothing) | That is the status quo; judged not easy enough |
| Keep the destination, add a Settings alias | Two homes for one surface; the jargon destination remains |

## Consequences

- `SHELL_DESTINATION_ORDER` drops to 13 (14 pre-retirement — Research and
  Meetings postdate ADR-015's "13"); ctrl+9 leaves
  `SHELL_DESTINATION_SHORTCUTS` in lockstep (ADR-299/152).
- ADR-148's rail IA, recovery review, and audit drill-down are unchanged;
  only the host screen changes.
- The Tool Profiles "edit policy" handoff becomes an internal Settings
  category switch with the same bounded context.
- Startup configs with `default_tab = "mcp"` still land on Settings -> Tools
  & MCP via the alias + default context.
- Follow-up UX direction (per-gate effect-scope labels, a one-line
  gate-vs-permission explainer, a plain-language pass on the four modes) is
  recorded in the spec's Amendments A7 and is deliberately outside this
  decision's scope.

## Amendments

### 2026-12-17: one pane at a time where the split does not fit (owner decision, TASK-47118)

The owner decided that Settings ▸ Tools & MCP shows one pane at a time at the
sizes where its split does not fit, as Settings already does at 70 columns
and below (TASK-38953). The thresholds come from measurements of the real
app (Textual's test pilot, the app's own stylesheets):

- **Settings shows Tools & MCP alone at 100 columns and below**
  (`TOOLS_HUB_SINGLE_PANE_MAX_WIDTH`, `settings_tools_hub.py`). It is the
  same mechanism as TASK-38953: the category or the category list, never
  both, with **‹ Categories** to go back. Only the width that triggers it is
  per category, through `SETTINGS_SINGLE_PANE_MAX_WIDTHS` in
  `settings_screen.py`; other categories keep 70. At 100 columns and below
  the category list leaves the workbench the terminal width minus 42 (38
  cells at 80, 58 at 100), under the 66 its rail, canvas and inspector need
  side by side, so it stacked them into bands of 3 to 9 rows. Alone, the
  category gives the workbench the width minus 5 (75 cells at 80, 95 at
  100). From 101 columns the detail pane holds 64 cells (TASK-39134), so
  up to 148 columns the workbench (59 to 65 cells) would stack beside the
  list; the next bullet says when it shows one pane instead.
- **The workbench shows its rail, canvas and inspector one at a time when it
  has fewer than 12 rows** (`TOOLS_HUB_ONE_PANE_MIN_HEIGHT`, counting the
  pane strip). The three-column inspector needs 12 for the Test form's 8-row
  raw JSON editor, with the pane's border and padding (2 rows each). With
  Settings' one pane, 80x24 leaves 8 rows, and the three columns painted 4
  of the editor's 8 rows and not the Run button; 80x28 and 100x27 leave 12,
  and all 8 rows painted. 100x30 leaves 15 and keeps three columns. In this
  mode the pane fills the workbench's width, the inspector drops its top and
  bottom padding, and the raw editor and the Test result's raw scroll show 5
  rows, which is what the inspector holds at 80x24 (7 rows less its border).
  The raw scroll was 8 rows and painted 5 of them at 80x24.
- **Where the workbench would stack, the limit is 30 rows**
  (`TOOLS_HUB_STACKED_ONE_PANE_MIN_HEIGHT`, review of TASK-47118). Stacked,
  the inspector band is 40% of the rows, so it holds those 12 rows only from
  30. Before this rule the stacked band painted 2 of the editor's 8 rows from
  101x30 to 126x30, 1 of 8 from 127x30 to 148x30, 6 of 8 at 120x40, and 5 of 8
  at 140x40 and 148x40. With it, all of those show one pane with the 5-row
  editor and the Run button whole; 120x50 (35 rows) and 148x50 (33) still
  stack, with all 8 rows painted.
- **Short one-pane workbench.** Under 7 rows (80x23 and shorter), the
  workbench grid also gets `.mcp-one-pane-short`, and the raw editor and raw
  result take 3 rows, so they paint whole down to 80x22. At 80x21 and 80x20
  the inspector holds 2 and 1 rows, under any editor's 3.
- **Moving between panes.** A pane strip under the mode strip (Sources, the
  open mode's name, Inspector) shows each pane, by click or Enter. The shown
  pane follows focus. A mode key or mode chip shows the mode's list, and
  choosing a tool, a History entry or finding opens the inspector, as
  choosing a server on the rail opens the list. While one pane shows, the
  arrow keys move through the Tools, History and Findings lists without
  opening a row (the canvases' `select_on_highlight` is off): **Enter**, or a
  click on the highlighted row, opens it. Before this, every arrow press
  swapped the list for the inspector. Only a selection the workbench shows
  changes the pane: a stale History entry, an out-of-range finding or a tool
  that no longer resolves leaves it alone. Focus is never left on a
  hidden control: entering the mode keeps the pane that holds focus, a pane
  change moves focus into the new pane, and widening past the trigger moves
  focus from a pane chip to the open mode's chip. **‹ Categories** stays one
  press away.

The stacked layout (below 66 columns of workbench) now remains only where
the workbench has 30 rows or more. In Settings that is from 101 to 148
columns, at 45 terminal rows or more up to 126 columns and 47 or more from
127 (the workbench is the height less 15, then less 17: measured at 30, 40
and 50 rows).

## Links

- Spec: Docs/superpowers/specs/2026-10-15-tools-hub-in-settings-design.md
- [ADR-015: shell destination IA](015-shell-destination-ia.md)
- [ADR-172: retirement template](172-library-artifacts-browse-and-navigation.md)
- [ADR-148: workbench rail IA](148-mcp-hub-rail-ia-and-responsive-triad.md)
- [ADR-299: keybinding and footer conventions](299-tui-keybinding-and-footer-hint-conventions.md)
- [ADR-152: nav-layer reservation](152-roleplay-mode-keys-single-letters-nav-layer-reserved.md)
