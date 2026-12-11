# ADR-225: App-scoped SQLite retirement

Status: Accepted
Date: 2026-10-07
Related Task: TASK-34661

## Context

Actual private-profile app shutdown leaves the constructor Chat/config,
Evaluations, Library Collections, Subscriptions and Workspace native handles
queryable. Test-owned cleanup subsequently closes them, but is not production
retirement evidence. Four stores are app-composed; Chat selects a reusable
shared config/Notes owner. Blanket closure would revoke an existing borrower's
handle and contradict existing native ownership and failed-close contracts.

## Decision

After existing producer owners settle, explicitly retire eligible current-thread
handles of the four app-composed stores through their existing close boundaries.
Drain Evaluations through its existing async close. Track Chat's pre-existing
current-thread handle without opening one; preserve an unchanged live borrower,
and retire only a new app-opened handle or eligible app-opened replacement.
Keep the shared owner reusable.

Preserve active borrowers, foreign-thread ownership, uncertain settlement and
failed-close cache/lease evidence. A cancelled Worker wrapper, an unlinked file,
GC or a cleared Python attribute does not establish native retirement. Keep
primary shutdown failures and expose cleanup failures without sensitive bodies
or paths. Do not introduce a generic lifecycle manager or global quiescence.

## Alternatives

- Process-wide/global close: rejected because this app does not own every
  borrowed handle or worker in the process.
- Keep all five caches until process death: rejected for app-owned handles;
  it leaves repeated app sessions retaining resources without an owner boundary.
- GC or increased FD limits: rejected; neither establishes native retirement.

## Consequences

Retirement and eligibility remain explicit at the one composition/shutdown root.
Uncertain or busy handles remain visible and must not be counted as closed.
Tests must measure real native state before their own cleanup and distinguish
app shutdown from physical executor join. This decision does not qualify the
whole application, native/Windows viewport matrix or aggregate FD budget.

## Links

- [Written implementation contract](../../Docs/superpowers/specs/2026-10-07-task34661-sqlite-app-retirement-design.md)
- [Current RED and native inventory](../../Docs/QA/task-34661/README.md)
- [ADR036](036-application-service-composition-lifecycle.md)
- [ADR094](094-console-turn-lifetime-and-navigation-boundary.md)
- [ADR126](126-complete-local-backup-and-recovery.md)

## Approved scope extension — 2026-10-07

The user approved applying this same contract to app-created AgentRuns receipt
and worker handles after the five-store controls exposed remaining descriptor
growth. Use the existing Console lifetime and operation-owned source boundaries;
preserve shared borrowers, owning-thread closure and active/failed-close evidence.
The earlier five-store implementation is not a whole-app retirement certificate.
No process-wide registry, sweep or quiescence policy is added by this extension.

Retain the disposed Console runtime on its app: dropping this existing lifetime
fence admits a second owner through late access. Keep AgentRuns' existing Console
close ordering, but verify eligible settled-source retirement and expose failure.
Late single/batched badge reads use the existing operation-owned guard rather
than retaining a replacement handle beyond that finite read. Warm borrowed
native handles and their live transactions remain unchanged.

Reply workers own newly opened handles through their existing attempt wrapper;
the shared roster read gives both preview callers the same finite ownership.
At exit, include the controller's existing physical-worker task census in the
unchanged bounded drain. Budget expiry does not cancel that physical owner's
task or certify retirement: active native ownership still reports incomplete.
The stricter incomplete result applies only to exact file-backed AgentRuns;
in-memory/custom owners retain their original close-error compatibility.

## Amendment — 2026-11-16 (PR #3536 review)

- **Chat has no borrower any more.** TASK-36947.6 removed the shared config
  Chat owner, so the app always opens its own Chat database and the borrower
  capture never held anything in production. It is removed. Quit closes every
  idle registered handle on the Chat file, a sibling `CharactersRAGDB`
  instance's (e.g. Notes' per-user one) included, as TASK-38955 requires
  (owner decision, 2026-11-16).
- **Incomplete retirement is exposed, not fatal.** `SqliteRetirementIncomplete`
  is logged with owner categories only; it never fails quit, loses a pending
  recovery restart, or skips later app-owned teardown.
- **No loop-blocking checkpoint.** The Chat retirement close skips the
  `TRUNCATE` checkpoint, which could wait out the 15 s `busy_timeout` on
  another writer's lock.
- The disposed Console runtime is retained on `app.retired_console_runtime`.

## Amendment — 2026-12-09 (TASK-45340)

This records how fleet-wake AgentRuns work behaves at quit. It does not
change the logging rule above: the refusal still names owner categories only.

- **Bounded grace.** A wake delivery, settlement, progress intake or review
  admission still inside an AgentRuns call when Console disposal's grace
  (`CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS`) runs out is abandoned, not
  awaited.
- **Named by category.** The AgentRuns refusal names each abandoned call's
  owner category, once per category:
  `sqlite_retirement_incomplete:AgentRuns (fleet-wake settlement)`. The
  categories are `fleet-wake delivery`, `fleet-wake settlement`,
  `fleet-wake intake`, `fleet-wake review admission` and
  `fleet-wake mount seed`. No conversation or attempt id, path, SQL body or
  content. With nothing abandoned the message is unchanged.
- **Retirement fence.** Just before AgentRuns retires, disposal closes the
  fleet-wake coordinator for AgentRuns work: no new call starts there.
- **Recovery.** An attempt the fence leaves unsettled is the next start's
  `recover()`'s: the attempt becomes `review_required`, and its chain
  `review_required` with pause reason `interrupted_work`. The child result
  stays undelivered.
- **Not retired while a call is registered.** After the fence, if any
  coordinator call is still registered (running, or still queued for a
  worker thread), disposal does not retire AgentRuns at all: no handle is
  closed, and retirement is reported incomplete with that call's category,
  as when a handle is in use. With none registered, retirement runs as
  before. A child settlement's attention read (TASK-45640) is one such call:
  it runs on the settlement thread, before the bridge's `FleetDrained`
  fan-out, and disposal never waits for it. If it is still registered at
  the fence, AgentRuns is not retired and the refusal names
  `fleet-wake intake`; once the fence is closed it does not start.
- **The fence stays closed when retirement is skipped.** Reopening it would
  let a settlement write AgentRuns after disposal has reported its outcome,
  during app teardown, which TASK-45340's criterion #3 forbids. So a settlement still running at the fence loses its remaining
  writes even though AgentRuns was not retired, and the next start's
  `recover()` decides the outcome:
  - A wake turn that returned normally leaves its attempt `accepted`, because
    `complete_wake` was refused. Recovery takes it to review: attempt
    `review_required`, chain `review_required` / `interrupted_work`. The user
    sees an interrupted-work review for a turn that finished.
  - A never-accepted attempt (a preflight refusal whose `abort_wake` was
    refused) stays `prepared`. Recovery takes it to review the same way,
    instead of aborting it for a retry.
  - In both cases the child results stay undelivered, and no automatic wake
    takes them again:
    - `claim_wake` refuses every claim on a `review_required` chain
      (`_check_admission`).
    - The restarted coordinator keeps the chain paused.
    - The attempt keeps its claims on those results, because the ledger
      releases claims only when it aborts a `prepared` attempt. A fresh
      claim of the same results is therefore also refused, as
      `result_already_claimed`.
