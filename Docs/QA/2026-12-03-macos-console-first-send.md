# Console first-send efficiency on macOS

The performance target is the time from pressing Enter in a fresh Console chat to the first HTTP request. The current investigation asks whether the conversation browser can serve its subagent badges with one fewer private SQLite helper while preserving the displayed counts and their freshness. The last merged change shared bounded frame reads between private SQLite helpers. [PR #3866](https://github.com/rmusser01/tldw_chatbook/pull/3866)

## What the first-send traces show

Two qualified sends on hosted macOS 26 used the same frozen `dev` commit, `b2ecb269f0b01355e40ff65c99afedf8fa561491`, and the loopback HTTP stub. The table counts physical helper starts between the durable save and trace reservation. Times are milliseconds after the save in these instrumented runs.

| Hosted diagnostic | All helper starts | Starts for `count_subagents_by_conversation` | Times those helpers were reaped |
| --- | ---: | --- | --- |
| [28-launch trace](https://github.com/rmusser01/tldw_chatbook/actions/runs/46935241513) | 28 | #2 at 137 ms and #24 at 2,711 ms | 311 ms and 2,794 ms |
| [23-launch trace](https://github.com/rmusser01/tldw_chatbook/actions/runs/46976103681) | 23 | #7 at 442 ms | 504 ms |

The first query's worker callback returned at 331 ms in the 28-launch trace. The second callback began at 2,681 ms. Each query batches the visible conversation IDs into one count. The controller coalesces a matching pending read and normally refreshes a settled count after two seconds. A changed row set, owner or live subagent state can also require a new read. The trace captured the database operations but omitted the badge refresh decisions and the input row sets. The interval alone cannot establish why the second read ran. [Badge refresh code at the measured commit](https://github.com/rmusser01/tldw_chatbook/blob/b2ecb269f0b01355e40ff65c99afedf8fa561491/tldw_chatbook/UI/Console_Modules/agent.py#L2926-L2988)

The next diagnostic needs to distinguish a changed input, an expired count and a repeat request already covered by the first read. Record which decision branch ran and whether the worker published. Preserve the privacy of conversation IDs and count values. A candidate needs a test that removes a physical launch while an external subagent write, a changed selection, cancellation, and Quit still behave correctly.

## Earlier eight-send comparisons

Both experiments qualified all eight sends and remain unmerged. The table gives candidate time minus baseline time in milliseconds, in matched-pair order. Positive values mean the candidate took longer. Independent review found no maintenance savings sufficient to release either change.

| Candidate and hosted comparison | Enter-to-HTTP by pair (ms) | Median baseline → candidate (s) | Post-save by pair (ms) | Median baseline → candidate (ms) |
| --- | --- | --- | --- | --- |
| [SQLite pipe selector](https://github.com/rmusser01/tldw_chatbook/actions/runs/46933890284) · `31a76c4e` | −1,084 / −772 / −337 / +244 | 5.423 → 4.721 | −378 / +316 / +553 / +84 | 2,030.5 → 2,134.5 |
| [Historical primary-agent query](https://github.com/rmusser01/tldw_chatbook/actions/runs/46940607791) · `5b45faa8` | +1,323 / −1,272 / −382 / +178 | 4.422 → 4.390 | +855 / −238 / −304 / +83 | 1,890.5 → 1,784.5 |

## Release criteria for a runtime fix

Run four baseline and four candidate first sends in one hosted macOS job with the local HTTP stub, in baseline/candidate/candidate/baseline/baseline/candidate/candidate/baseline order. Use a fresh app and private profile per send. Preserve the frozen source and helper checks, quiet host, readiness window, exact CEDAR exchange, ordered tool schemas, settings, headers, HTTP and trace checks, zero pending checkpoints, strict logs, normal Quit and unmount, process exits, PID retirement and closed ports. Keep every planned packet, including failures. Evaluate timing only after all eight qualify.

A latency release requires a lower candidate Enter-to-HTTP median **and** a strictly faster candidate in each of the four matched pairs. A maintenance release requires independent evidence of a concrete simplification or long-term maintenance saving. Report post-save results separately in either case. Any release also requires current-head CI, Perf Guard, independent review, resolved review threads and the normal protected merge process.
