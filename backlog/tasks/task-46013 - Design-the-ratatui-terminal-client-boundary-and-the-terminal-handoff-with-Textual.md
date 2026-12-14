---
id: TASK-46013
title: Design the ratatui terminal client boundary and the terminal handoff with Textual
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-11 15:43
updated_date: 2026-12-13 12:00
labels:
- architecture
- design
- ratatui
dependencies: []
documentation:
- backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
- qa/ratatui-terminal-handoff-2026-12-11/README.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On 2026-12-11 the owner asked to split the UI from the backend so that the UI can move from Textual to ratatui one destination at a time.

Before any destination moves, the project needs one recorded decision on four things: which process owns the profile and all execution, how two UIs share one terminal while both exist, which protocol the new client speaks, and what must be true before a Textual screen is deleted. Without that record each migrated destination would settle those questions on its own, and the single-owner rule for agent runs (ADR-244) could be broken by a second backend.

This task covers the decision and its evidence only. It builds no part of the client.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A proposed ADR records the single host process, the shell as parent, the terminal handoff rules, the reuse of the existing control framing and of ADR-244's Console commands, the conditions that block deleting a Textual screen, and the alternatives rejected.
- [x] #2 The terminal-handoff spike's code and per-run results are in the repository with local paths removed, and the ADR links them.
- [x] #3 The owner's answers to the ADR's six questions are recorded in the ADR.
- [x] #4 The handoff is verified with the full application across a streaming turn and a pending approval while Textual is hidden, and the result is recorded.
- [ ] #5 The handoff is verified on Linux, and the result is recorded.
- [ ] #6 Mouse input, paste and a kill of each process in the middle of a switch are checked in a hand-driven terminal window, and the terminal is usable afterwards.
- [x] #7 The owner has accepted or rejected the ADR, and its status line and README index row say which.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
Reason: a new client process, a new toolchain and an amendment to ADR-244's client set.

1. Survey the presentation layer and the existing seams for a client that is not Textual (done).
2. Run a terminal-handoff spike on Windows with a stand-in shell, then with a real ratatui shell (done).
3. Draft the ADR from the survey, ADR-244, ADR-250 and the spike (done).
4. Commit the ADR and the spike on a branch and open a draft pull request (criteria 1 and 2).
5. Record the owner's answers to Q1 to Q5 (criterion 3).
6. Run the remaining handoff checks: the full application with a live turn, Linux, and the hand-driven checks (criteria 4 to 6).
7. Put the ADR to the owner for acceptance and re-verify its number at merge time (criterion 7; accepted 2026-12-13, the number is still to be re-verified at merge).
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Branch `docs/ratatui-terminal-client-adr`, draft PR from 2026-12-11, ready for review 2026-12-13. Product code is unchanged.

- **What was done.** ADR-385 was drafted from a survey of `dev` and a terminal-handoff spike (2026-12-11 to 2026-12-13), the owner answered its eight questions, and on 2026-12-13 the owner accepted it after a review: rules 1 and 4 to 9 in full, rules 2 and 3 for Windows only until the Linux and macOS checks pass.
- **Files.** `backlog/decisions/385-...md` (the ADR), its index row in `backlog/decisions/README.md`, an "Amended by" line in ADR-244 and ADR-236, and the spike under `qa/ratatui-terminal-handoff-2026-12-11/`: a ratatui shell (`shell-rs/`), a Python stand-in shell, the Textual mixin and children, a pseudo-terminal harness, the full-application driver with a stand-in provider, measurement probes, `README.md`, `HAND_CHECKS.md` and 592 result summaries with local paths replaced by placeholders. The built binary and raw logs are not committed.
- **What the spike showed** (Windows 10, a pseudo-terminal; details and run names in the spike README and the ADR's "Evidence"): a held `App.suspend()` needs `batch_update()` plus a write-dropping driver or the event loop freezes; switches take about 17 to 25 ms to Textual and 120 ms back (each program's clock); a full-application turn and a pending approval survive a hide (criterion 4); with no terminal UI the same reply costs 2.0 to 2.4 CPU-seconds against 7.6 to 9.3 hidden and 11.7 to 15.2 on screen, most of the hidden cost being the Console screen's 0.2 s poll; a small ratatui client added 0.00 to 0.22 CPU-seconds; the first-word delay sits in the host (the tool-call fence gate and timer-driven reads), not in drawing.
- **Built in the spike on the owner's answers:** late-key forwarding (Q3), the key-form fix at a switch, rule 2's lifetimes with nine kill cases, Ctrl+C kept a key and a signal answered by the application's own rule (Q7), the shell on screen first (Q8), the shell reporting a crash of the host's UI, and the first screen made while hidden (the spike's default since the owner's "Yes, make default").
- **Found on the way:** a host that holds updates while hidden before its first show spins a whole core (a Console section's size check re-queues itself; a product fault), and the application's UI thread stays busy for 2.0 to 2.8 s after its first report. Both were proposed as tasks of their own on 2026-12-13, and the first is one of the ADR's gates.
- **Reviews.** Before acceptance, a fact-check and an independent design review (each finding checked against the code and records): rules 2 and 3 were limited to Windows, rule 2 gained the start-up unlock, `RecoveryApp` and the recovery restart, rule 3 a "hidden" state and the spin gate, rule 8 the amendments to ADR-244 decisions 6 and 9 and ADR-236 decision 2, and about twenty factual slips were corrected. After acceptance, a local code review of the PR standing in for the review bot: rule 3's mode repair contradicted rule 2, rule 1's relaunch rule had no gate (now one of rule 6's gates), and nine smaller slips; all fixed.
- **Corrections to figures stated earlier in this task:** keys per full run were 530 to 600, not 600; the slow first show after a hidden start is the rest of the application's own start, not the first paint (the paint took 116 to 218 ms); `dev`'s highest ADR number was 382 on 2026-12-13.
- **Fixed in passing:** `child_prod.py` put `qa/` on `sys.path` instead of the repository root after the spike moved into `qa/`.
- **Open:** criterion 5 (Linux) and criterion 6 (the by-hand checks in a real window; `HAND_CHECKS.md` is written and not run), so the task stays In Progress. The number 385 is provisional: two open branches also use it, and it is re-verified at merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
