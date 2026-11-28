---
id: TASK-41768
title: "Importing tldw_chatbook.app loads 688 modules, at the boot ratchet's limit, since ChaChaNotes_DB imports chachanotes_sql_steps eagerly"
status: Done
assignee:
- '@claude'
created_date: 2026-11-18 16:14
updated_date: '2026-11-28 20:44'
labels:
- follow-up
- architecture-review-2026-10-25
- performance
- architecture
priority: medium
references:
- Tests/Performance/test_app_import_weight.py
- Tests/Performance/boot_budget_snapshots/boot_import_modules.txt
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/DB/chachanotes_sql_steps.py
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/Performance/test_app_import_weight.py::test_app_import_own_module_count_stays_at_the_post_diet_size` fails at dev 908e9840aa (2026-11-18). It failed at 97f8c58c0c and 47a05413cb too: "import tldw_chatbook.app loaded 688 tldw_chatbook modules (ratchet limit 688)" (`assert 688 < 688`).

The pinned snapshot is `boot_budget_snapshots/boot_import_modules.txt`, last refreshed in 592425f087 (2026-11-08). Against it, the test lists four new eager modules and three shed ones. The new ones are:
- `Agents`;
- `Agents.agent_models`;
- `DB.chachanotes_sql_steps`;
- `app_services`.

The test passed at 45b1949ca3 and first failed at 97f8c58c0c. Between them, 3911d7df50 (TASK-41310 part A, 2026-11-17, merged with #3592) added `DB/chachanotes_sql_steps.py`, the newest of the four. `ChaChaNotes_DB.py` imports it at module top (`:150`).

ADR-097 says `MAX_TLDW_MODULE_COUNT` never rises. The cost must be deferred or shed, or the owner records an exception in the ADR's ledger. Related: TASK-21248 questions the count budget itself.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test passes on dev with MAX_TLDW_MODULE_COUNT unchanged, or with an owner exception recorded in ADR-097's ledger
- [x] #2 The boot snapshot is refreshed in the same change to match the resident set
- [x] #3 The UI-ready module census does not rise
<!-- AC:END -->

## Implementation Notes

**Already fixed on dev, closed in the architecture-review follow-up burn-down (2026-11-28).** Evidence is from triage `fu-triage-T2.md` (dev 2df861ec7d), re-checked at dev cf788f548e. No code change.

- **Fix.** `13e7d08740` ("perf(db): keep the ChaChaNotes SQL step helper off the boot import path", #3627, 2026-11-18) made the four `chachanotes_sql_steps` imports function-local (`ChaChaNotes_DB.py:8140/8146/8152/8158`).
- **AC#1.** `MAX_TLDW_MODULE_COUNT = 688` is unchanged. At cf788f548e, `test_app_import_own_module_count_stays_at_the_post_diet_size` passes (serial, run.sh) with "boot-import-weight: 687/688 modules (headroom 1)".
- **AC#2.** The snapshots are refreshed in the change that closes this task, by their only writer: `scripts/update_boot_budget_snapshots.py --only import-weight --only ui-ready` at 2026-11-28. It wrote 685 boot modules and 1039 UI-ready modules. History: `a60478ec65` (#3533, merged 2026-11-19) had already refreshed `boot_import_modules.txt`, one PR after `13e7d08740`.
  - The refresh also takes in this branch's own change (TASK-38728 keeps `Widgets.destination_rail` off the boot path) and dev's later drift (`Backup_Recovery.service_storage` out, and two UI-ready modules in).
  - One module of boot drift remains, as a warning: the guard measures 686 with `Backup_Recovery.effective_roots`, the writer measures 685 without it. The guard's subprocess inherits pytest's environment, and the writer sets its own HOME and config path; which of those loads that module was not traced (removing each `TLDW_*` variable from the guard's subprocess, or all of them, changes nothing). The limit holds either way: 686 and 685, against 688. AC#2 is therefore met for the writer's measurement and not for the guard's; the coordinator accepted that on 2026-11-28.
- **AC#3.** At cf788f548e, `test_ui_ready_module_census_stays_at_the_pinned_size` passes with "ui-ready-census: 1039/1040 modules (headroom 1)". `MAX_TLDW_MODULES_AT_UI_READY = 1040` has not changed since `759d39c35d` (2026-11-12).
