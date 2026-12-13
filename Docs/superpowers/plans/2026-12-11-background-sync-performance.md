# TASK-1602.24 — Background sync performance

ADR required: yes
ADR path: backlog/decisions/397-scoped-sync-profile-reads.md
Reason: Profiling identified repeated private SQLite opens across the seven families. Bound the lifetime of a read-only connection to one automatic callback under ADRs 125, 126, 353, 387, 388 and 392 through 396. Preserve fresh authorization reads, ordering, recovery, writes and transport contracts.

1. Measure elapsed time and sample active call stacks separately for each family on the combined live test, excluding server startup, enrollment and timer delays.
2. Identify a repeated cost, reproduce it with a focused regression, and remove redundant work without weakening revalidation or changing dependency order.
3. Compare the same live phases and recurring work before and after. Verify both directions, offline recovery and review isolation on the paired server, run focused tests and static checks, and document results and limitations.

[ADR-397](../../../backlog/decisions/397-scoped-sync-profile-reads.md)

## Paired measurements

The December 11 run used the same combined timer test, macOS, a disposable authenticated loopback home at tldw_server revision `6150f4bc86`, and Chatbook’s POSIX shared preparation helper before and after. A temporary sampler wrapped each async callback, timed it with `perf_counter`, sampled stacks every 25 ms and counted private SQLite preparations reached through `get_sync_v2_profile_state`. Each callback completed before the next started. Times exclude setup, Settings confirmation, waiting between passes and test assertions outside the callbacks.

| Pass | Before (s) | After (s) | Profile opens before | Profile opens after |
| --- | ---: | ---: | ---: | ---: |
| First exchange | 27.298 | 12.096 | 1,014 | 56 |
| Disconnected | 5.145 | 3.660 | 124 | 16 |
| Reopen and recover | 21.176 | 11.622 | 833 | 25 |
| Next scheduled server edit | 15.398 | 8.049 | 760 | 25 |
| Total | 69.017 | 35.427 | 2,731 | 122 |

| Callback across the four passes | Before (s) | After (s) | Profile opens before | Profile opens after |
| --- | ---: | ---: | ---: | ---: |
| Confirmed deletion check | 5.382 | 3.500 | 213 | 8 |
| Notes | 12.602 | 6.921 | 504 | 24 |
| Chat | 6.299 | 3.667 | 195 | 49 |
| Media | 2.359 | 1.320 | 83 | 25 |
| Reading List | 5.181 | 3.375 | 229 | 4 |
| Personal collections | 4.251 | 2.344 | 131 | 4 |
| Prompt Library | 4.127 | 2.057 | 136 | 4 |
| Research | 28.816 | 12.243 | 1,240 | 4 |

This is one before-and-after pair with a small library under variable system load. The elapsed times include instrumentation. Connection counts are a more stable indicator of repeated work. The [reproduction command](../../Development/Sync-portable-content.md#profiling-the-background-pass) uses a lighter counter and timer without stack sampling. Compare like modes, and expect independent worker calls and file transfer checks to need additional connections.
