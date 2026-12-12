# llama.cpp Lab profile comparison verification

December 11, 2026 · TASK-32740 · [ADR-390](../../../backlog/decisions/390-llamacpp-launch-fit-and-profile-comparison.md)

## Mounted CPU gate

The Lab used the reviewed b13144 (279ba5e94) bundle on macOS 26.5.2
(25F84) arm64 and the pinned `stories260K-f32.gguf`. The test verifies
the archive digest against the release catalog before installation
and imports the model into a private scratch profile. The runtime
bundle fingerprint is
`f77e1f80e91d8d6935f21a3473a582040312ea6ab67f68bc508b67948d4dddd0`.
The verified model SHA-256 is
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`.
The test supplies the verified local archive to the installer and uses
the production check, Lab run, process owner, HTTP transport, stream
parser and catalog. [Original release pins](2026-12-11-llamacpp-native-release-gate.md)

Arm A used a saved profile with two generation and batch threads. Arm B
captured a draft with four. Both used context 512, batch and microbatch
64, one slot, CPU device `none`, zero GPU offload, Flash Attention off,
f16 K/V, Fit off and an unset projector. The confirmation presented
the shared sources and the thread difference before launch.

The production run verified eight distinct children in AB, BA, BA, AB
order. Each child had a fresh numeric loopback endpoint and credential
and was reaped before the next child. The 16 warmup and timed requests
each evaluated 79 prompt tokens, generated 64 tokens, stopped at the
limit and reported zero prompt cache reuse. The private catalog retains
counts for warmups, counts and measured durations for timed requests,
and verified effective tuning for both arms.

| Metric | A median [min–max] | B median [min–max] | B − A |
| --- | ---: | ---: | ---: |
| First-token latency (ms) | 21.00 [18.58–26.19] | 23.31 [14.56–29.28] | +2.31 |
| Prompt throughput (tok/s) | 8,087 [7,977–10,897] | 6,346 [4,990–10,931] | −1,741 |
| Decode throughput (tok/s) | 864.69 [275.83–972.66] | 327.16 [168.38–695.30] | −537.54 |

The numbers describe one run on this host. OS cache, system load,
temperature and power can vary. First-token latency includes the local
request path. Throughput is calculated from the final per-request prompt
and decode counters and timings. Each range contains four observations.

A separate comparison was cancelled with a verified child still live.
The Lab withheld results for that attempt, reaped the child, and released
the process claims and profile lock. An ordinary Lab Start served the
same pinned model and runtime after cancellation. Stop reaped that
serving child. Comparison ownership kept the comparison child
out of serving readiness, Console adoption and qualification. The
completed result survived a new app mount. **Delete result** removed
that exact record and the empty catalog reloaded. The test checked that
serving inputs, endpoints, bearer credentials, prompt text and private
paths stayed out of the stored result. Both mounted tests passed.

## Reproduce

Use a macOS arm64 host with at least four logical CPUs and the verified
archive and model. The test fixture uses its own settings and data root,
including when it reopens the Lab. Enable local loopback in the test
environment.

```sh
CHATBOOK_TEST_LLAMA_COMPARISON_LIVE=1 \
  CHATBOOK_TEST_LLAMA_RELEASE_ARCHIVE=/path/to/llama-b13144-bin-macos-arm64.tar.gz \
  CHATBOOK_TEST_LLAMA_MODEL=/path/to/stories260K-f32.gguf \
  .venv/bin/python -m pytest -q -rs --capture=tee-sys \
  Tests/UI/test_llamacpp_profile_comparison.py
```

## Regression evidence

The final focused runtime and setup run passed 290 cases. The optional
upstream-download check skipped. The local archive was verified separately
in the mounted native run. Four rollback and listener regressions and 20
comparison-related Backup & Recovery cases passed. The regression slice
passed 285 cases, including the design-token and generated CSS tests.
Its optional native observation test passed separately with the pinned
b13144 runtime.

- Protocol fixtures exercise the fixed request, response bounds, matched
  workload, startup evidence, timeouts, cancellation and publication races.
  Store fixtures cover the record and catalog bounds, 20-result retention,
  exact replay, revisioned deletion, filesystem admission and concurrent
  writers.
- Lifecycle tests cover serving and comparison admission in both orders,
  retained pins, verifying model bytes, fresh child ownership, and retry
  after uncertain exit. The mounted tests cover stale confirmation,
  navigation cancellation, unavailable measurements and private history.
- Backup inventory and restore checks verify that direct and overlapping
  path selections exclude the catalog. The original run reproduced two
  inventory failures on the pre-task files. The resolver test now uses an
  admitted private selector. The fresh-process test allows metadata helpers
  and rejects runtime imports and SQLite connections. The full inventory
  module passed all 52 tests with four workers, and both repaired cases
  run in the upstream owner suite under TASK-41116. The PR retains
  dev's inventory guards and CI scheduling.
- The Ruff rule gate, changed-file lint and formatting comparison, and
  design-token and CSS bundle checks passed. The formatting comparison
  preserves pre-existing regions in the artifact service and GGUF launch
  tests. The task adds no dependencies.
