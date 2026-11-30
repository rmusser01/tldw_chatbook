---
id: TASK-43740
title: "The Console P0 sandboxed and restore profiles hold two bootstrap files that leave them under 8 minutes of margin"
status: To Do
assignee: []
created_date: '2026-11-30 21:56'
updated_date: '2026-11-30 21:56'
labels:
- follow-up
- ci
- console
priority: medium
references:
- .github/workflows/derived-artifacts.yml
- Tests/CI/test_response_rules_critical_gate.py
- Tests/UI/test_console_trace_recovery_after_provider_error.py
- Tests/Chat/test_console_trace_action_calls.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in round 30 (2026-11-30) while rebalancing the Console P0 gate on nightly data (TASK-42652, owner decision 4: move files by measured times, nothing new into the admission-sensitive profiles, every P0 profile at least 8 minutes under its 35-minute cap).

#3717 put the mounted trace-recovery file last in the sandboxed profile, and #3844 grew it (38 to 109 tests) and the traced-actions file in the restore profile (about 182 to 300 tests, the new Retry tests). Both files are bootstrap_profile, so each must run last in its invocation. Measured from the CI logs (progress-line timestamps) since those merged, on the 2026-11-30 nightly and the seven full PR runs of 2026-11-30:

| Profile | Job time | Its big file |
|---|---|---|
| sandboxed | 19.7-28.3 min (8 runs) | trace-recovery file 747-1135 s |
| restore | 20.0-31.9 min (8 runs) | traced-actions file 1057-1671 s |

Before #3717 the sandboxed profile took 5.9-8.1 min; before #3844 restore took 12.8-16.9.

Rebalancing inside the gate cannot fix it:
- The two profiles hold about 49.8 test-minutes at a median runner (each profile's runs scaled by their speed on shared files), about 25 each, with 1-1.6 min of setup a job. Moving files between them changes nothing at the median.
- The admission-sensitive profiles may take nothing new (owner decision 4), and after TASK-42652's move they replay at 16.4-24.6 min.
- The traced-actions file alone took 27.9 min on the slowest run, so no profile holding it whole can keep 8 minutes of margin.

Options (an owner question; not decided here):
1. **Split the traced-actions file by node ids into a fifth profile (Recommended).** The Retry tests (#3844, about 10 median minutes) run in a new "restore 2" profile. A pin requires every test function of the file to run in exactly one of the two profiles. Cost: one more runner on each nightly and each PR into main. Projected: restore about 15 and restore 2 about 12 at a median runner, both under 20 at the slowest runner seen.
2. **Split the file itself.** Move the Retry tests into a new test file run by that fifth profile. Cleaner pins, but other round-30 streams edit the file now.
3. **Accept** about 3-8 minutes of margin for these two profiles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The owner's choice among the options is recorded
- [ ] #2 Over the next 10 nightly runs after the change, the sandboxed and restore profiles (and any new one) each end at least 8 minutes under the cap, or the accepted margin is recorded
- [ ] #3 The lane pins match the new lists, and every test of a file split by node ids runs in exactly one profile
<!-- AC:END -->
