# Lessons: What Counts as Evidence a Change Works

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-testing-evidence-archive.md](lessons-archive/lessons-testing-evidence-archive.md)
- See also: [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md), [lessons-live-verification.md](lessons-live-verification.md)

> Rules for `run_test` eager task factories and stale `config` module bindings after `select_config_source` are now enforced mechanically — see [lessons-index.md](lessons-index.md).

## Event Loop, GIL & Async Settlement

- **Never poll or observe an event loop with `await asyncio.sleep(0)` (TASK-40334, TASK-36530).** A zero-sleep spin starves worker threads of the GIL on Linux (where `epoll` returns immediately) while passing on macOS (`kqueue` parks). Observe loop turns without generating ready work; verify spin freedom via `time.thread_time()` or turn counts on Linux.
- **Settle waiters in a task done-callback, not only in the coroutine's `finally` (TASK-40324).** A worker cancelled before its first step never enters the coroutine body, so its `finally` never runs and any `_settled.wait()` hangs until timeout. Test pre-step cancellation explicitly.
- **Cancelling a Textual worker does not cancel its underlying thread.** `asyncio.wait_for` around un-cancellable blocking work is not a real bound (TASK-19561). Trigger cancellation from the exact state the test claims to cancel, and join or bound thread completion.
- **To reproduce a load-dependent race, delay the one message, reload or lock you suspect (TASK-48721).** Slowing the whole test, or running it on a machine at load 140, kept the original order and passed. Delaying only the dialog's layout, one folder reload, or one display check reproduced each failure on demand.
- **Waiting for the worker an action queued misses follow-up work that worker schedules (TASK-39058).** Join the actual terminal publication or save barrier, not an intermediate worker or replaceable display read (TASK-40788, TASK-40818).
- **Check `app.workers` on the running app, not the factory object (TASK-40328).** Polling `workers` on an unmounted factory app is vacuously empty.

## Real Paths vs Fakes & Harness Fidelity

- **Open databases and artifacts like a stranger (TASK-21441, TASK-33621.80).** A test that shares one connection or has no second writer misses real WAL/lock contention and stale-instance bugs. Test encrypted deletion and recovery with stale open instances (TASK-24400) and real writer concurrency where production has it.
- **Never substitute a synchronous stub for a thread-worker method when testing sequencing (TASK-38954).** Synchronous stand-ins collapse everything that runs before the worker lands and hide UI-loop interleavings.
- **Do not swap an `app` alias when consumers read `app.services` (TASK-36947.3), and pin globals via `fn.__globals__` rather than `vars(reexport_module)` (TASK-40323).** Re-exports break module-namespace pins.
- **A test that accepts `"succeeds OR refuses with a reason"` passes its own negative control (TASK-40305).** Assert the exact expected outcome per test case; never accept both branches in one test.
- **Guard against vacuous loops over import-populated registries (TASK-36948.1).** In a fresh process, a table populated only when modules import starts empty — assert the table is non-empty before looping.
- **Beware a wrapper that fails silently and makes the file look untouched (TASK-36385).** Positive assertions ("new value persisted") must accompany negative assertions ("file unchanged on refusal").
- **Exercise production surfaces, not just internal helpers.** A harness `Ctrl+Q` proves the pump, not app quit (TASK-33621.28); a preset unit test never touches the user setup screen; a fake adapter can swallow kwargs production rejects.

- **Test read snapshots with a second SQLite connection (TASK-48083).** `SubscriptionsDB.transaction()` does not start a SQLite read transaction. Remove the row from another connection between the two reads, and assert the permission check still holds.
- **Drive restored work through the real dispatcher (TASK-48023).** Restore a generation with pending work, run the timer and handler against recording providers, and check that nothing is sent before approval.
- **Give each first-page comparison a fresh watch or database (TASK-48089).** A stored watch may be retrying only one provider's gap, so a preview and a saved check are not comparable.
- **Upgrade a populated backup, not only an empty one (TASK-48216).** Migration checks that scan the whole file passed on two-row fixtures and refused a real backup with 5,000 articles. Restore thousands of rows on `dev` and on the branch, and compare the SQLite steps.

## UI, Layout & State Evidence

- **Load `CSS_PATH = BUNDLED_STYLESHEET` before asserting geometry or `.display`.** Without real CSS, dimensions and visibility measure nothing.
- **Re-query controls after waiting through a redraw (PR3496).** Stale widget references from before a recompose or refresh silently target detached nodes.
- **State a test pushes into a live Console widget lasts only until the next Console sync (TASK-42148, TASK-42474, TASK-48909).** The sync publishes the screen builder's own state over it, and under CI load that failed unrelated PRs. Make the builder return the test's state (`_hold_workspace_state`); a longer settle, or a wait for a quiet Console alone, does not close it. To find such tests, run the file with a real sync at every `pilot.pause()`, and check that each test asserts its pushed rows are still there: one of the three passed that run with its row gone.
- **A mount-time assertion expires before deferred regressions act (TASK-37143).** Verify state after background warm-up, timers, and resume hooks have actually settled (TASK-40908).
- **`pilot.click` aims before it settles, and `workers.wait_for_complete()` leaves layout pending (TASK-48721).** The click takes the target's top row first and pauses second, so a loaded page whose status text had just wrapped moved the buttons one row and the click hit the row above (`42 == 47` in CI). Wait for the loaded state and for no `_layout_required`, pause once, then click, and assert that `click` returned True.
- **Do not let temp-path length leak into UI geometry tests (TASK-40318).** Short fixed labels or controlled temp dirs prevent `basetemp` length from flipping wrapping or truncation between local runs and CI.
- **Hidden placeholders, teardown exception chains, and region widths are not visual proof (PR3496, TASK-7867).** Verify rendered text/paint and check whether a button's label actually fits its box.

- **Hold a periodic refresh open across the keypress (TASK-48214).** Gate the background read with an event, press the key while it is pending, and assert the action still runs exactly once. Waiting for workers afterwards cannot recover a dropped press.
- **Open stacked modals from their real launcher (TASK-47574).** Pushing the child dialog directly hid a `DuplicateIds` crash. Close it too, and check the parent's controls come back.
- **Watchlists mounts Read before any section switch (TASK-47567).** When a section fails to mount, check the first worker exception; the test's services need a typed Read page and an arrival count.

## Isolation, Teardown & Diagnostics

- **Close backing app stores and retire captured owners before tearing down a prepared profile (TASK-32108.6, TASK-33664.2).** Warning-free tests can still leak open SQLite descriptors into later shards.
- **Watch for workflow/package imports that initialize the real user profile (TASK-32691).** UI lifecycle tests must stop before optional native backends (TASK-21201) and never touch real user dirs.
- **Understand pytest runner quirks:**
  - `pytest node node -n 4` runs a duplicated node ID once under xdist — repeat in separate processes (TASK-40324).
  - An interrupted pytest run leaves stale later-suite nodes in `lastfailed` (TASK-19520).
  - A repeat plugin cannot reach `@private_profile_test` subprocess children (TASK-39052).
  - A spawn crash target must not import the full app before crashing (TASK-40725).
- **Debug hangs directly instead of guessing (TASK-40324, TASK-7045):**
  - Inside `run_test`, Textual redirects `sys.stdout`; write emergency diagnostics to fd 1 (`os.write(1, ...)`).
  - A timeout stack dump on an awaited `Event` hides the hung owner; dump every non-idle task's await chain (following `asend` via `frame.f_locals['self'].gen`).
  - Record failing line numbers (`traceback.extract_tb`) when `sys.monitoring` swallows bare `AssertionError`.

## Static Censuses, Benchmarks & Assertions

- **A static census that matches only literal names misses dynamic lookups and scheduled references (TASK-36953.1, TASK-1378.2, TASK-39053).** When a census row "disappears", verify the code path actually retired rather than becoming invisible to the scanner.
- **Keep predictive checks coupled to the real oracle's ceiling and inputs (TASK-34100.5.3, PR3496).** A matching manifest hash cannot reconcile an obsolete semantic oracle, and an operation counter cannot see inside regex backtracking (TASK-38226).
- **Count calls at the boundary a fixture actually reaches (TASK-48133).** An earlier adapter rejected the malformed row, so the spy recorded zero calls while the visible failure looked right. Pair the call count with the outcome at each boundary.
- **Do not trust idle single-shard timings as universal lane budgets (TASK-40724, TASK-36532).** Check current CI job durations and time reclaim/cleanup cost as well as steady-state leaks (TASK-33620.15.3).
- **Never batch fixture DDL via `with conn:` alone (TASK-40726).** Python's `sqlite3` connection context commits/rolls back DML; it does not batch implicit DDL commits.
- **A sleeping loopback server handler is paid in full on `async with server` exit (TASK-38965).** Abort or unblock sleeping handlers before closing the test server.
