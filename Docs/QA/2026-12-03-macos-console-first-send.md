# Console first-send efficiency on macOS

The performance target is the time from pressing Enter in a fresh Console chat to the first HTTP request. The last merged change shared bounded frame reads between private SQLite helpers ([PR #3866](https://github.com/rmusser01/tldw_chatbook/pull/3866)), and [PR #3846](https://github.com/rmusser01/tldw_chatbook/pull/3846) separately targets per-connection SQLite helper process reuse.

## Current candidate (PR #3972)

An unpatched (`sys.monitoring`) profile of the full fresh-profile Enter-to-HTTP path showed that the original `count_subagents_by_conversation` lead was a secondary 2.0 s TTL instrumentation artifact overlapping PR #3846, while the largest orthogonal CPU/syscall cost sat in repeated same-call `Backup_Recovery` control/registry reads and per-path visual storage probes, plus a redundant read connection during `Personal_Context` startup checks:

- **Same-call `Backup_Recovery` control/registry deduplication** (`bootstrap.py`, `activation.py`, `admission_runtime.py`): extracted `_startup_permission_from_records(...)`, `_activation_permission_with_records(...)`, `_source_scope_admitted_with_records(...)`, and `_check_execution_scopes(...)`. Within a single `activation_permission()` or `RecoveryAdmissionGuard.execution()` call, stock control readers perform one fresh `_control_records` and `_registry` read per distinct bootstrap root instead of re-reading once per owner/source check. No cross-call caching or POSIX observation window is introduced; any monkeypatched reader falls back to the original path. In the guard, retained-scope checks run in source order after every lease is held, so the one read per root is never earlier than the old per-source read. Accepted deviation on the refusal path only: later sources' `acquire_storage`/`admit_source` now run before an earlier source is refused (leases are still closed and the outcome is still the guard's error).
- **Batched visual storage admission and stock hold-probe deduplication** (`storage_admission.py`, `raw_participants.py`, `persona_visual_participants.py`, `visual_identity_participants.py`): moved the stock-checked `_holds_pause_requested(holds)` helper into `storage_admission.py` and switched persona/visual-identity `files()` preflight to acquire one storage lease across `related_paths` (matching `raw_participants.py`).
- **`Personal_Context` startup read-connection reuse** (`Personal_Context/bootstrap.py`): wrapped `repository.is_destroyed()` and `repository.read_compatibility()` in `with repository.operation():`, eliminating one serial private SQLite helper spawn while preserving live storage-identity verification and read-connection teardown on exit.

Zero-monkeypatch `sys.monitoring` first-send call-count reduction on the same fresh-profile send:

- `bootstrap._control_records`: 822 → 32 (−96.1%)
- `bootstrap._registry`: 655 → 31 (−95.3%)
- `private_paths._open_directory_component`: 12,973 → 941 (−92.7%)
- `Admission.pause_requested`: 337 → 134 (−60.2%)
- `storage.acquire_storage`: 674 → 441 (−34.6%)
- `PersonalContextRepository._connect` during `bootstrap_personal_context_service`: 3 → 2

Regression coverage lives in [test_same_call_admission_dedup.py](../../Tests/Backup_Recovery/test_same_call_admission_dedup.py): freshness after state change, restored-owner refusal, monkeypatch fallback, out-of-scope and live-pause refusal, `Personal_Context` bootstrap connection reuse, and differential tests asserting the fast path and the original route return identical outcomes for unbound, bound, overlapping-pending, and restored (unapproved/partial/approved) profiles and for damaged control evidence (unknown record, activation-update intent, pending registry intent).

```text
ADR required: no
ADR path: N/A
Reason: Mechanical same-call read deduplication and existing repository.operation() reuse; preserves ADR-126 freshness, fail-closed semantics, and storage boundaries without introducing cross-call caching or observation windows.
```

## Hosted eight-send comparisons

All planned packets are recorded below, including non-qualifying and pre-run failures. The table gives candidate time minus baseline time in milliseconds, in matched-pair order. Positive values mean the candidate took longer.

### Current PR #3972 packets (baseline `492842b8`, zero Python diff from `dev` `bacc7da3`)

| Candidate and hosted comparison | Status | Enter-to-HTTP by pair (ms) | Median baseline → candidate (s) | Post-save by pair (ms) | Median baseline → candidate (ms) |
| --- | --- | --- | --- | --- | --- |
| [`47210851408`](https://github.com/rmusser01/tldw_chatbook/actions/runs/47210851408) · `4302dd33` (`Backup_Recovery` dedup only) | All 8 qualified; 3/4 pairs (`release_gate_met: false`; Pair 1 baseline was a 3.512 s outlier vs 6.667–6.896 s on B4/B5/B8) | +1,557 / −948 / −3,393 / −1,783 | 6.770 → 5.079 | +592 / +60 / −1,468 / −1,057 | 2,602.5 → 1,851.0 |
| [`47222186556`](https://github.com/rmusser01/tldw_chatbook/actions/runs/47222186556) · `83cead55` | Failed in `Stage harness and exact source pair` before any send ran (multi-commit ancestry check `CANDIDATE_HEAD^ == BASE_HEAD`) | n/a | n/a | n/a | n/a |
| [`47228432203`](https://github.com/rmusser01/tldw_chatbook/actions/runs/47228432203) · `82c276e3` (`Backup_Recovery` dedup + `Personal_Context` bootstrap) | **All 8 qualified; 4/4 pairs (`release_gate_met: true`)** | **−1,259 / −1,737 / −726 / −893** | **5.091 → 3.859** | **−564 / −789 / −280 / −112** | **1,885.0 → 1,403.5** |

### Earlier eight-send comparisons (unmerged, baseline `aeffa25a` on `dev` `b2ecb269`)

Both earlier experiments qualified all eight sends and remain unmerged. Independent review found no maintenance savings sufficient to release either change.

| Candidate and hosted comparison | Enter-to-HTTP by pair (ms) | Median baseline → candidate (s) | Post-save by pair (ms) | Median baseline → candidate (ms) |
| --- | --- | --- | --- | --- |
| [SQLite pipe selector](https://github.com/rmusser01/tldw_chatbook/actions/runs/46933890284) · `31a76c4e` | −1,084 / −772 / −337 / +244 | 5.423 → 4.721 | −378 / +316 / +553 / +84 | 2,030.5 → 2,134.5 |
| [Historical primary-agent query](https://github.com/rmusser01/tldw_chatbook/actions/runs/46940607791) · `5b45faa8` | +1,323 / −1,272 / −382 / +178 | 4.422 → 4.390 | +855 / −238 / −304 / +83 | 1,890.5 → 1,784.5 |

## Earlier first-send diagnostic traces

Two qualified diagnostic sends on hosted macOS 26 used frozen `dev` commit `b2ecb269f0b01355e40ff65c99afedf8fa561491` and the loopback HTTP stub. The table counts physical helper starts between the durable save and trace reservation (milliseconds after save).

| Hosted diagnostic | All helper starts | Starts for `count_subagents_by_conversation` | Times those helpers were reaped |
| --- | ---: | --- | --- |
| [28-launch trace](https://github.com/rmusser01/tldw_chatbook/actions/runs/46935241513) | 28 | #2 at 137 ms and #24 at 2,711 ms | 311 ms and 2,794 ms |
| [23-launch trace](https://github.com/rmusser01/tldw_chatbook/actions/runs/46976103681) | 23 | #7 at 442 ms | 504 ms |

## Release criteria for a runtime fix

Run four baseline and four candidate first sends in one hosted macOS job with the local HTTP stub, in baseline/candidate/candidate/baseline/baseline/candidate/candidate/baseline order. Use a fresh app and private profile per send. Preserve the frozen source and helper checks, quiet host, readiness window, exact CEDAR exchange, ordered tool schemas, settings, headers, HTTP and trace checks, zero pending checkpoints, strict logs, normal Quit and unmount, process exits, PID retirement and closed ports. Keep every planned packet, including failures. Evaluate timing only after all eight qualify.

A latency release requires a lower candidate Enter-to-HTTP median **and** a strictly faster candidate in each of the four matched pairs. A maintenance release requires independent evidence of a concrete simplification or long-term maintenance saving. Report post-save results separately in either case. Any release also requires current-head CI, Perf Guard, independent review, resolved review threads and the normal protected merge process.
