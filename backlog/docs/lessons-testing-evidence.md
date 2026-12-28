# Lessons: What Counts as Evidence a Change Works

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-testing-evidence-archive.md](lessons-archive/lessons-testing-evidence-archive.md)
- See also: [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md), [lessons-live-verification.md](lessons-live-verification.md)

> Rules for `run_test` eager task factories and stale `config` module bindings after `select_config_source` are now enforced mechanically — see [lessons-index.md](lessons-index.md).

## Event Loop, GIL & Async Settlement

- **Never poll or observe an event loop with `await asyncio.sleep(0)` (TASK-40334, TASK-36530).** A zero-sleep spin starves worker threads of the GIL on Linux (where `epoll` returns immediately) while passing on macOS (`kqueue` parks). Observe loop turns without generating ready work; verify spin freedom via `time.thread_time()` or turn counts on Linux.
- **Settle waiters in a task done-callback, not only in the coroutine's `finally` (TASK-40324).** A worker cancelled before its first step never enters the coroutine body, so its `finally` never runs and any `_settled.wait()` hangs until timeout. Test pre-step cancellation explicitly.
- **Cancelling a Textual worker does not cancel its underlying thread.** `asyncio.wait_for` around un-cancellable blocking work is not a real bound (TASK-19561). Trigger cancellation from the exact state the test claims to cancel, and join or bound thread completion.
- **To reproduce a load-dependent race, delay the one message, reload or lock you suspect (TASK-48721).** Slowing the whole test, or running it on a machine at load 140, kept the original order and passed. Delaying only the dialog's layout, one folder reload, or one display check reproduced each failure on demand. Delay a worker thread on both sides of its hand-off: before it starts the work, and after that but before it reports back (TASK-49543). A fix proven with only the first delay still failed with the second. Make the delay longer than the test's own steps, and log the order: with a delay of 1 s a broken test sometimes passed, because the key press before its read took 0.9 s.
- **Waiting for the worker an action queued misses follow-up work that worker schedules (TASK-39058).** Join the actual terminal publication or save barrier, not an intermediate worker or replaceable display read (TASK-40788, TASK-40818).
- **Before you wait for a state, check it is not already true (TASK-33621.143, TASK-37813).** A test pressed Cancel and waited for the message to be "back" in the composer, but it had never left, so the wait returned at once and the next assertion ran before Cancel did. It looked like a slow refill for two months and hid a real bug. Wait on what only the action changes, or assert the opposite state first.
- **Check `app.workers` on the running app, not the factory object (TASK-40328).** Polling `workers` on an unmounted factory app is vacuously empty.

## Real Paths vs Fakes & Harness Fidelity

- **Run a "slow CI" failure on unmodified code at normal speed before calling it timing (TASK-49035).** Three of five tests filed as slow-runner flakes were red on dev at any speed: a stub missing a service method, a route that now opens another screen, a helper that swapped the app's store. A longer wait would have fixed none of them.
- **Open databases and artifacts like a stranger (TASK-21441, TASK-33621.80).** A test that shares one connection or has no second writer misses real WAL/lock contention and stale-instance bugs. Test encrypted deletion and recovery with stale open instances (TASK-24400) and real writer concurrency where production has it.
- **"The first statement is the write" does not make a deferred transaction safe (PR #4403).** On a connection that has not used an FTS5 table yet, preparing an INSERT whose triggers write to it reads that table's settings inside the open `BEGIN`. Another connection's commit in between then refuses the write at once with `database is locked`, without the busy timeout. TASK-34000.84's trace showed that read, but the audit classed it as FTS5's own and `add_character_card` as safe; CI hit it. Use `transaction(immediate=True)`, and test on a freshly opened connection.
- **Never substitute a synchronous stub for a thread-worker method when testing sequencing (TASK-38954).** Synchronous stand-ins collapse everything that runs before the worker lands and hide UI-loop interleavings.
- **Do not swap an `app` alias when consumers read `app.services` (TASK-36947.3), and pin globals via `fn.__globals__` rather than `vars(reexport_module)` (TASK-40323).** Re-exports break module-namespace pins.
- **A test that accepts `"succeeds OR refuses with a reason"` passes its own negative control (TASK-40305).** Assert the exact expected outcome per test case; never accept both branches in one test.
- **Guard against vacuous loops over import-populated registries (TASK-36948.1).** In a fresh process, a table populated only when modules import starts empty — assert the table is non-empty before looping.
- **Beware a wrapper that fails silently and makes the file look untouched (TASK-36385).** Positive assertions ("new value persisted") must accompany negative assertions ("file unchanged on refusal").
- **A send helper whose callers all need the send accepted must check that it was, and say why not (TASK-49013).** `_send` ignored a refused Console send, so two CI runs waited 30 s and reported `turn 1 did not reply`. The refusal took 0.4 s and its reason was in neither log, so the cause could not be found afterwards. Fail in the helper, with the refusal's traceback or notice.
- **A red run is evidence only if the input arrived (TASK-49587).** An F6 case failed on dev and looked like proof of the bug, but `LibraryProductionCSSHarness` does not bind F6: the key did nothing, and no fix could have turned the case green. Trace that the input had its effect before it was undone, and use the harness with the app's real binding (`LibraryGlobalKeyProductionCSSHarness`).
- **A test at one moment pins that moment only (TASK-49587).** The test that leaves Add from files while the Notes list reloads pressed Escape at once, and passed. 50 ms later the same Escape ended on a rail button, on dev too, and nobody knew. A change that makes keys wait for a repaint moved the tested Escape into that gap, and the pull request was already open. Where input meets a repaint, try it at several delays (0, 50, 100, 300 ms).
- **A fake set by plain assignment goes stale without an error (TASK-49543).** The radio portraits test put its sound device in place with `tts_events.StreamingPcmSink = sink`. When the app began to create that class in `audio_output_runs` instead, the assignment still worked, on a name nobody used any more. The fake received nothing, and no error pointed to the cause. No regular CI job runs that test, so nobody noticed for two weeks. Use `monkeypatch.setattr`, which raises for a missing name, or first assert that the module still holds the real object.
- **Exercise production surfaces, not just internal helpers.** A harness `Ctrl+Q` proves the pump, not app quit (TASK-33621.28); a preset unit test never touches the user setup screen; a fake adapter can swallow kwargs production rejects; a `SimpleNamespace` runtime with a made-up `alive=True` kept Buddy speech's tests green while the feature had never spoken (TASK-48591).
- **Check a Console send in both lanes, and read the captured call, not only the reply (TASK-49393).** The agent lane sends the live messages, and the direct lane sends the frozen trace request. A fix for plugin skill text passed in the real app and in a test, both on the agent lane; the direct lane also answered, but its trace recorded an omission instead of the text.
- **A read between Review and Confirm must not open live SQLite (TASK-34100.16.1.3).** It touches `-shm`/`-wal` files, and the reviewed restore plan then fails as `target_changed`. Pass `private_sqlite=True`, and compare `restore_plan._observed` before and after the new step.
- **When one stage predicts a later one, call the later stage's own selection code (TASK-34100.16.1.3).** A hand-made copy missed an input that fresh-profile fixtures never have. Prove it end to end: acknowledge exactly what was predicted and require the later stage to pass, on a profile that holds every kind of input.

## UI, Layout & State Evidence

- **Load `CSS_PATH = BUNDLED_STYLESHEET` before asserting geometry or `.display`.** Without real CSS, dimensions and visibility measure nothing.
- **Re-query controls after waiting through a redraw (PR3496).** Stale widget references from before a recompose or refresh silently target detached nodes.
- **State a test pushes into a live Console widget lasts only until the next Console sync (TASK-42148, TASK-42474, TASK-48909).** The sync publishes the screen builder's own state over it, and under CI load that failed unrelated PRs. Make the builder return the test's state (`_hold_workspace_state`); a longer settle, or a wait for a quiet Console alone, does not close it. To find such tests, run the file with a real sync at every `pilot.pause()`, and check that each test asserts its pushed rows are still there: one of the three passed that run with its row gone.
- **A mount-time assertion expires before deferred regressions act (TASK-37143).** Verify state after background warm-up, timers, and resume hooks have actually settled (TASK-40908).
- **`pilot.click` aims before it settles, and `workers.wait_for_complete()` leaves layout pending (TASK-48721).** The click takes the target's top row first and pauses second, so a loaded page whose status text had just wrapped moved the buttons one row and the click hit the row above (`42 == 47` in CI). Wait for the loaded state and for no `_layout_required`, pause once, then click, and assert that `click` returned True.
- **`pilot.press` and `pilot.pause` can both return before a scroll key's animation starts (TASK-50671).** Textual starts the scroll after the next refresh; under load that is later than `press`'s animation check, and `pause` never waits for animations. A keyboard scroll test read 6 and 29.58 instead of 35. Poll with a deadline for the exact resting position; a "moved at all" check can pass mid-scroll.
- **Do not let temp-path length leak into UI geometry tests (TASK-40318).** Short fixed labels or controlled temp dirs prevent `basetemp` length from flipping wrapping or truncation between local runs and CI.
- **Hidden placeholders, teardown exception chains, and region widths are not visual proof (PR3496, TASK-7867).** Verify rendered text/paint and check whether a button's label actually fits its box.

## Isolation, Teardown & Diagnostics

- **Close backing app stores and retire captured owners before tearing down a prepared profile (TASK-32108.6, TASK-33664.2).** Warning-free tests can still leak open SQLite descriptors into later shards.
- **Watch for workflow/package imports that initialize the real user profile (TASK-32691).** UI lifecycle tests must stop before optional native backends (TASK-21201) and never touch real user dirs.
- **Understand pytest runner quirks:**
  - `pytest node node -n 4` runs a duplicated node ID once under xdist — repeat in separate processes (TASK-40324).
  - An interrupted pytest run leaves stale later-suite nodes in `lastfailed` (TASK-19520).
  - A repeat plugin cannot reach `@private_profile_test` subprocess children (TASK-39052).
  - A spawn crash target must not import the full app before crashing (TASK-40725).
- **A new test runs in its own PR, and after that in no PR or nightly job unless one names it (TASK-51637).** TASK-34700 added a test that Console opens while `config.toml` is saved broken. PR 3345 broke that five days later, and nobody saw it until someone ran the file by hand. For a promise that other code can break, add the test to `SUBSYSTEM_TESTS` in `scripts/ci/tier_policy.py` under the file or folder that can break it; nightly runs those too.
- **Match a CI failure by its line number, not its message (TASK-48940).** One test made the same focus assertion at lines 120 and 146. A forced repro gave CI's exact message at 120, so 120 was fixed; CI had failed at 146. Check that the repro's traceback names CI's line before calling it reproduced.
- **Debug hangs directly instead of guessing (TASK-40324, TASK-7045):**
  - Inside `run_test`, Textual redirects `sys.stdout`; write emergency diagnostics to fd 1 (`os.write(1, ...)`).
  - A timeout stack dump on an awaited `Event` hides the hung owner; dump every non-idle task's await chain (following `asend` via `frame.f_locals['self'].gen`).
  - Record failing line numbers (`traceback.extract_tb`) when `sys.monitoring` swallows bare `AssertionError`.
- **An assertion you change behind an inherited red never runs (TASK-34100.16.1.3).** Disable only the earlier red for one local run, check that your block executed, and record the run as such.
- **Run big directories with `-o tmp_path_retention_policy=failed` (TASK-34100.16.1.3).** Passing tests' temp folders filled the shared disk. Read a wall of `E` on one xdist worker as one cascade, not as many failures.

## Static Censuses, Benchmarks & Assertions

- **A static census that matches only literal names misses dynamic lookups and scheduled references (TASK-36953.1, TASK-1378.2, TASK-39053).** When a census row "disappears", verify the code path actually retired rather than becoming invisible to the scanner.
- **Keep predictive checks coupled to the real oracle's ceiling and inputs (TASK-34100.5.3, PR3496).** A matching manifest hash cannot reconcile an obsolete semantic oracle, and an operation counter cannot see inside regex backtracking (TASK-38226).
- **Do not trust idle single-shard timings as universal lane budgets (TASK-40724, TASK-36532).** Check current CI job durations and time reclaim/cleanup cost as well as steady-state leaks (TASK-33620.15.3).
- **Never batch fixture DDL via `with conn:` alone (TASK-40726).** Python's `sqlite3` connection context commits/rolls back DML; it does not batch implicit DDL commits.
- **A sleeping loopback server handler is paid in full on `async with server` exit (TASK-38965).** Abort or unblock sleeping handlers before closing the test server.
- **Compare a late result with the code's own retry steps before blaming a slow runner (TASK-49012).** A render came 3.26 s after its trigger with a 1.6 s backoff pending, which looked like slowness. The next backoff step is 3.2 s, so a lock held for an instant had probably sent the sync to it (inferred: the CI log records no refusal). A forced 2 s delay failed the same line, but only a forced lock landed on 3.25 s.
