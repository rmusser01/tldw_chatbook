---
id: TASK-41716
title: "A Library landing return leaves keyboard focus on the nav bar's Home button"
status: In Progress
assignee: [codex]
created_date: 2026-11-18 06:57
updated_date: 2026-11-19 19:58
labels:
- follow-up
- ui
- library
- a11y
priority: low
references:
- Docs/User_Guide/library.md
- tldw_chatbook/UI/Screens/library_screen.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by TASK-41500's review (round 16). A fresh Library landing and a reused bare return both leave focus on `NavigationButton#nav-home`; Esc-to-hub instead focuses the hub's first action (`_focus_library_hub_entry`). The landing's accelerators still work, so this is a consistency question, not a defect.

Owner decision, 2026-11-19: "Content (rail list)". A cold landing (booting straight to Library, or arriving from another screen) lands on the rail's content, the way Console lands in its composer, not on the nav bar's Home button. Found again by TASK-41527 (round 17): from a cold landing, Tab walks the other 14 nav buttons before the rail, and a blind Enter leaves Library.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A fresh landing (boot to Library, or arrival from another screen) and a reused bare return focus the rail's first Browse row (Media); on the Get started compact rail of a new profile they focus Import…, as F6 does today; with the rail collapsed for the session, they focus the collapsed rail's **Nav** handle
- [x] #2 A pilot test pins the focused widget id on each landing path in AC#1 (boot, arrival from another screen, reused return, Get started, collapsed rail), each red before the fix
- [x] #3 A landing that already sets its own focus, such as a deep link into a destination or a click on a rail row, keeps it
- [x] #4 Docs/User_Guide/library.md describes the landing
<!-- AC:END -->

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: Follow the existing landing focus decision, ADR-212 and the existing navigation admission path.

1. Correct the landing-only resume fallback for a new, expanded or collapsed rail.
2. Keep explicit entry focus, navigation targets and deep links authoritative.
3. Check a mounted landing and verify the resulting Tab and activation behavior.

## Implementation Notes

A bare Library arrival now lands in the rail. Compose auto-focuses the nav bar's Home button, so `on_mount` (landing only) and `apply_generic_reentry` drop that focus, and the existing resume landing in `library_navigation_controller` puts it on the first visible of the **Nav** handle, **Media** or the Get started rail's **Import…**. Nothing else clears focus: a dialog closing over a nav button the user had tabbed to leaves it there.

`Tests/UI/test_library_landing_focus.py` pins each path in AC#1 (boot, first arrival, reused return, collapsed rail, Get started) plus the dialog and rail-rebuild cases. Evidence that arrives late rebuilds the rail, so `LibraryRail` opts in to `RECOMPOSE_KEEPS_FOCUS`, and a landing that finds the rail mid-rebuild runs after it. A link from another screen into Import (AC#3) had the same symptom on dev: the arm for its path field ran inside `on_mount`, where `is_mounted` is still False, so it now runs on the next refresh. And since the landing sits on the Media row, "came from the rail" now means the chosen row has focus, not any rail row; otherwise a switch to Collections from the landing never entered its page.

On dev 3be33fae3c every case fails with focus on `nav-home`.
