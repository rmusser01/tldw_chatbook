---
id: TASK-44321
title: Check Watchlists threshold defaults through the surviving owners
status: Done
created_date: 2026-12-02 17:25
priority: low
references:
- Tests/Subscriptions/test_watchlist_noise_not_volume.py
- tldw_chatbook/Subscriptions/site_config_manager.py
- tldw_chatbook/DB/Subscriptions_DB.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:54
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding QA-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the named repository test against the audited dev revision in a disposable checkout. The guard stops at a deleted screen and no longer verifies all remaining threshold owners.

Reached through Watchlists threshold regression → SiteConfig defaults and subscriptions DDL. Affected code is test_every_default_threshold_site_agrees_on_zero.

Evidence (measured). The stock node raises FileNotFoundError reading UI/SiteConfigSettings.py. Its own comment describes that legacy screen as orphaned; completed TASK-16865 records its retirement.

Smallest improvement. Replace the retired widget assertion with checks on the active configuration and DB default.

Related work. TASK-1362 changed threshold behavior; completed TASK-16865 retired the screen. The regression is a stale test dependency.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The threshold default test runs on the current tree and checks the typed/runtime and persisted defaults.
- [x] #2 Changing a surviving default away from its agreed value still trips the test.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Assert the typed subscriptions default and persisted SQL default through their live owners and mutation-check each.

ADR required: no
ADR path: N/A
Reason: Repair regression fixtures while preserving production behavior and the existing ownership contracts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The typed configuration and SQLite PRAGMA return the effective zero defaults. Raising each owner independently failed its expected zero assertion.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
