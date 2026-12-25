---
id: TASK-48560
title: Let the keyring census read the feature map child environment
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 17:45
updated_date: 2026-12-24 17:45
labels:
- testing
- keyring
- bug
priority: high
references:
- scripts/feature_map.py
- scripts/feature_map_runtime.py
- Tests/test_keyring_isolation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The keyring isolation census has been red on `dev` since the feature map runner (TASK-45708) landed. The census reads the environment of every Python child that the repository starts, and it cannot read this one. The test is on the CI list, so it can turn unrelated PRs red, and nobody can tell from the failure whether the child is safe.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The keyring isolation census passes without a new exemption
- [x] #2 It is established whether a feature map child can reach the real keyring or profile before it isolates itself
- [x] #3 The feature map's own tests behave as they did before
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace what the child imports and opens before `isolate_profile`.
2. If that reaches the app or the keyring, pin both at the spawn; otherwise give the census a mapping it can read.
3. Run the census, the feature map tests, Ruff and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `run_journeys_cli` in `scripts/feature_map.py` passed `env=child_env | {...}`. The census reads names, dict displays and `dict(...)` calls, not the `|` operator, so it counted the spawn as new and unchecked.

**Is the child safe?** Yes. A probe stopped the child at `isolate_profile`. By then it had imported only the standard library, `scripts` and `Tests`, had opened nothing under `HOME`, and had not imported `tldw_chatbook`, `keyring` or `textual`. `isolate_profile` then moves `HOME` and pins the null keyring before the app is imported.

**Change.** The same mapping, written as a dict display. It is a copy of the running environment, which the census accepts, so no row in `_UNJUDGED_SPAWNS` is needed, and the census fails again if someone later drops `HOME` or the pin from it. It checks the mapping only: when the runner is started from a terminal, the child's safety rests on `isolate_profile`.

**Verification (2026-12-24, on dev `6d349024f3`; scratch profile, null keyring).** `Tests/test_keyring_isolation.py`: 96 passed (1 failed before the change). `Tests/UI/test_feature_map_proof.py`: 8 passed; the 8 real journeys ran past their 90 s limit at a load above 110, then passed with ten times the limit. Ruff, the Ruff gate and preflight pass.
<!-- SECTION:NOTES:END -->
