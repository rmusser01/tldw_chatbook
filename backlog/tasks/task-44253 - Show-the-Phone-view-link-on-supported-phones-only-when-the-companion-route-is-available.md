---
id: TASK-44253
title: Show the Phone view link on supported phones only when the companion route
  is available
status: Done
created_date: 2026-12-02 17:18
priority: medium
references:
- tldw_chatbook/Web_Server/serve.py
- tldw_chatbook/Web_Server/static/served_shell.html
assignee:
- '@codex'
updated_date: 2026-12-02 19:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding WEB-08 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Open the login screen in an actual mobile layout, or disable [web_server] mobile_surface and open the narrow terminal shell. On the login page the intended mobile discovery link is hidden by the desktop layout viewport. After login the terminal still offers the link when the operator has disabled it, taking the user to a 404.

Reached through Served login page and signed-in terminal toolbar viewed on a phone. Affected code is handle_login, handle_index, mobile_surface_enabled and served shell phone-view-link.

Evidence (measured). Fetched production handler-rendered pages for both settings with a temporary selected profile. Chromium emulation at a 390 CSS-pixel device width: enabled /m returned 200 but the login page lacked viewport metadata, laid out at 980 px and hid Phone view behind its 720 px media query. With the setting disabled the authenticated /m returned 404 while the 390px terminal toolbar still rendered the link. See web-discovery-results.json.

Smallest improvement. Give the login page mobile viewport metadata. Gate discovery links on the same resolved companion availability as /m and keep the media query for viewport-specific presentation.

Related work. Searched mobile discovery, Phone view/disabled, viewport, and completed TASK-35030. Existing page tests verify the unconditional link and the 404 separately and do not cover the combined state.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a 390px phone the enabled login page visibly offers the working Phone view link.
- [x] #2 With the mobile surface disabled, neither the login page nor the signed-in terminal advertises /m and the route stays disabled.
- [x] #3 Existing supported desktop-width behavior and the working narrow terminal link remain covered.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: backlog/decisions/234-served-mobile-companion-surface.md. Exercise the login and shell on a narrow phone and desktop with the route enabled and disabled; derive discovery from the registered route and correct the login viewport.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Both rendered pages derive Phone view from the registered mobile route. Chromium on a 390px mobile layout and 1024px desktop verified enabled and disabled login, shell and mobile route results. 52 related cases passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
