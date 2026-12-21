---
id: TASK-47871
title: List one local server once in the model switcher
status: Done
created_date: 2026-12-19 21:18
labels:
- console
- providers
- ux
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). One server on 127.0.0.1:8080 appeared as Ready under llama.cpp, PolyStrata, Strata and TabbyAPI, because untouched shipped defaults share :8080 (Config_Files/default_config.toml:1174,1181,1282) and are probed by design (TASK-33005.6 AC#3; Widgets/Console/console_model_popover.py:1587-1630). First-run already merges one server per port (Chat/local_server_discovery.py:784).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Untouched shipped-default providers that resolve to the same probed endpoint collapse into one row showing host:port
- [x] #2 A provider the user configured is never hidden
- [x] #3 Regression tests cover the collapse and the configured exception
<!-- AC:END -->

## Implementation Plan

1. Failing tests in `Tests/UI/test_console_switcher_local_probe.py`: the four shipped :8080 defaults with one running server list one READY provider whose row names the address; configured providers on that port keep their rows.
2. In `console_model_popover.py`, before READY rows are built, group the ready, reachable providers by probed endpoint with `one_server_per_port` (configured or used providers first, so they always survive), fold the untouched shipped defaults it drops, and note `host:port` on the untouched default left standing. Probing is unchanged (TASK-33005.6 AC#3).
3. Console user guide: say one server is listed once.

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- `ConsoleModelPopover._one_row_per_server` (new) reads each ready, reachable provider's probed endpoint from its readiness connection and runs first-run's `one_server_per_port` over the configured providers first, then the untouched ones. A provider folds only while it is at its shipped settings (`provider_left_at_shipped_default`), not this chat's, the default's or a recent one (`_used_provider_keys`), and not named exactly in Find; custom endpoints never fold. So a configured provider is never hidden, and untouched defaults on its server fold into its row.
- An untouched default left standing carries `host:port` as its rows' note (READY and Find matches). Probing and NOT RUNNING are untouched (owner ruling TASK-33005.6 AC#3).
- Tests: `test_untouched_defaults_on_one_server_are_one_row`, `test_a_configured_provider_on_that_server_keeps_its_row` (both red on base: four rows).
- Docs: `Docs/User_Guide/console.md` READY PROVIDERS bullet.
- Review r1: `one_server_per_port` also merges `0.0.0.0` with loopback (never probed; the probe allowlist is unchanged). Test `test_one_server_per_port_merges_the_any_address_with_loopback`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
