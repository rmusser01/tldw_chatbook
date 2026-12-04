---
id: TASK-43322
title: >-
  Provider-switch atomic tests are refused RecoveryRequired under the plain
  pytest command
status: To Do
assignee: []
created_date: '2026-11-29 15:35'
labels:
  - tests
  - settings
  - dev-red
  - p2
dependencies: []
references:
  - Tests/UI/test_settings_provider_switch_atomic.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Re-filed from TASK-33621.36's provider-setup item on 2026-11-29. That item was recorded on 2026-10-01: 13 failures in `Tests/UI/test_settings_provider_switch_atomic.py` and `Tests/Chat/test_provider_setup_persistence.py`, and 41 in `Tests/Wizards/test_first_run_setup_wizard.py -k provider`.

On dev d7bab8ee25, two of those three are now green:
- `test_provider_setup_persistence.py`: 319 passed;
- `test_first_run_setup_wizard.py -k provider`: passed.

`test_settings_provider_switch_atomic.py`, run alone under the plain command, still fails 8 of its 13 tests. Every one of the 8 raises `RecoveryRequired: raw_source_selection_changed`. The file has no module `bootstrap_profile` marker and is not on `Tests/conftest.py`'s bootstrap-profile list. Only one of its tests is `@private_profile_test` (`:417`).

The failing tests are:
- `test_provider_switch_updates_dependent_fields_with_no_stale_window`
- `test_provider_switch_uses_only_the_new_providers_remembered_model`
- `test_provider_save_partial_failure_keeps_memory_and_draft[before-replace]`
- `test_provider_save_partial_failure_keeps_memory_and_draft[cache-reload]`
- `test_provider_save_writer_exception_fails_closed_and_settles_lease`
- `test_provider_save_uses_one_atomic_writer_for_all_owned_values`
- `test_exact_probe_evidence_survives_returned_model_selection_and_save`
- `test_exact_draft_key_probe_evidence_survives_successful_commit`

Why it matters: these tests pin Settings' atomic provider switch and save, which keeps the provider, model and endpoint consistent. A red that is only a profile refusal hides any real regression behind it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Tests/UI/test_settings_provider_switch_atomic.py passes under the plain pytest command, with no RecoveryRequired; any red left once the profile refusal is gone is fixed or rewritten with a recorded reason
- [ ] #2 The file runs on a PR lane, or this task records why it should not
<!-- AC:END -->
