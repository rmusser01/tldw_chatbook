# ADR-125: Isolate private SQLite file checks from live lock ownership

Status: Accepted
Amendment status: Native-close integration and Python >=3.12 baseline approved
Date: 2026-09-07
Related Task: TASK-32160
Extends: ADR-029
Preserves: ADR-294, ADR-051, ADR-121, ADR-124

## Context

Canvas qualification exposed owned child SIGBUS failures in SQLite WAL code.
A deterministic real-SQLite multiprocess regression established that private
`-shm` inspection cancels a live connection's writer exclusion: another writer
can begin while the first remains in a transaction. Ordinary SQLite connection
creation preserves exclusion. This proves a lock-ownership defect, not every
historical crash's precise interleaving.

POSIX closes affect the process's other locks on the same inode, including when
the descriptor was opened only for privacy validation. SQLite documents the
[close-related locking hazard](https://sqlite.org/howtocorrupt.html#posix_advisory_locks_canceled_by_a_separate_thread_doing_close_).
ADR-029's security checks cannot be removed to avoid it.

## Decision

Perform live SQLite file/sidecar descriptor validation, hardening and retained
source proof in bounded operation-owned helper processes, not in the process
holding the live SQL connections. Keep connection factories, SQL transactions,
WAL behavior and repository ownership unchanged.

Batch each database with its fixed sidecar inventory. Retained backup pins use
helper leases and exact identity rechecks, not a one-time permission stamp.
No original-inode descriptors return to the parent. Use bounded private IPC,
closed operations, explicit timeout/error refusal, captured child ownership and
guaranteed cleanup reporting. No listener, daemon, generic SQL/callable RPC,
unbounded retention or global SQLite connection registry is introduced.

The live TTS exact-current proof requires one fixed metadata-only validator
operation in its helper. It retains original proof descriptors, invokes the
existing immutable current-schema/domain/metadata checks, and returns only
bounded proof status/identity. It never loads reference BLOBs, copies the whole
database or moves live transactions out of the repository. This preserves
ADR-051's metadata-focused startup while avoiding parent-side live proof closes.
The approved written design includes this fixed supporting operation.

An ordinary filesystem authority refusal after successful initialization keeps
the healthy helper and its original pins. The user approved bounded staged
sidecar capture on 2026-09-07: a retry may bind a previously unbound sidecar once,
only after revalidating the exact acquired sidecar, main and directory pins.
Already acquired pins are never replaced or reminted. Incomplete cohorts cannot
authorize live use or restore export; transport/internal failures remain fatal.
Exact authority restoration may recover a refused capture, not select a new
generation.

Repository restore receives an explicit revalidated parent/sidecar identity
handoff before closing the live proof. Tombstone settlement retains a verified
parent-directory handle, not original database/sidecar FDs. Both existing
repository consumers must migrate with the wrapper; absent fields must not
silently bypass cleanup.

Lost live TTS proof is terminal: retain the SQLite handle, SHARED store lease and
owning worker, report restart required, and do not force-close or mint replacement
proof. Close retry fails promptly; process exit releases retained authority.
New TTS admission is latched off after such a failure while healthy siblings
remain usable. The user approved this availability tradeoff on 2026-09-07; it is not a claim of
successful or bounded-time in-process SQLite cleanup. Early failures before a
live connection exists use ordinary resource cleanup.

Bound eight live helpers as four retained TTS owner permits plus four transient
slots. Quarantined owners retain their permits. Reserve each transient operation's
whole helper envelope before launch; nested calls use that reservation. TTS
initialization reserves its retained and transient capacity atomically. Existing
absolute operation deadlines govern admission and IPC together; SQLite lock-wait
timeouts remain separate. Canceled async waiters do not abandon shielded workers.

Local raw artifact descriptors remain permissible only for genuinely closed,
exclusively owned migration/publication/recovery artifacts. Their actual owner
must close all SQLite views before raw descriptors and retain authority on close
failure. A shared lease or `immutable=1` does not establish that precondition.
Existing publication/recovery finalizers require correction and close-failure
tests; this ordering is a requirement, not an assertion about current code.

All ADR-029 no-follow/type/owner/link/identity/mode checks and read-only exceptions
remain binding. Windows ACL verification remains unclaimed. No schema, journal,
native dependency, Canvas permission or release policy changes are implied.

## Alternatives

- Retaining all local descriptors requires a complete cross-owner connection
  registry; partial tracking is unsafe and indefinite retention is unbounded.
- Metadata-only checks alone miss wrong-mode hardening and proof-descriptor
  lifetime. They are not a complete correction.
- Copying TTS evidence can read/persist up to 576 MiB at ordinary startup and
  conflicts with the existing metadata-focused contract.
- Disabling WAL or background maintenance removes expected behavior without
  correcting lock ownership.

## Consequences and qualification

Connection acquisition gains process/IPC cost. Batch validation, explicit
resource bounds and measured startup/TTS/Canvas qualification are required;
existing performance ceilings are not raised. Unavailable helpers refuse the
affected operation rather than falling back to unsafe local checks.

Real lock-preservation regressions cover WAL/rollback modes, sibling handles,
backup release, partial failures and TTS shared-reader cleanup. Privacy, package,
import-isolation and helper lifetime gates accompany targeted integration tests.
Restore authority handoff, tombstone settlement, capacity saturation, shared
deadlines and explicit terminal-retention/process-exit behavior are required
regressions. Normal leak-free cycles and terminal quarantine are reported
separately.
Canvas Mermaid stays disabled until its independent release gate passes.

## Implementation qualification stop (2026-09-07)

Task5's required orderly-exit gate failed in an owned actual-repository experiment,
including a helper-shaped retained-owner control: foreign WAL/SHM names survived
an atexit observation but were unlinked before ordinary interpreter exit completed.
Abrupt owned exit preserved them. The live SQLite retention/shutdown contract
therefore requires reconsideration before Task5 implementation; this is not an
authorization to force application exit or weaken foreign-cohort preservation.
Tasks1–4 remain reviewed. See the preserved
[gate evidence](../../Docs/superpowers/reviews/2026-09-07-sqlite-orderly-exit-gate.md)
for precise scope, limitations and independent review status.

## Approved native-close amendment after qualification spike

The user approved Python >=3.12 on 2026-09-07 after an isolated native-policy
spike passed all 25 configured cases; eight default ordinary-exit controls
reproduced foreign-file deletion. This is a compatibility decision, not an
assertion that package metadata or production behavior has already changed.
See the [archived probe](../../Docs/superpowers/reviews/2026-09-07-sqlite-native-close-policy-spike.md).

The approved refinement keeps live SQLite in Chatbook and raw proof in helpers.
Every live exact-current TTS handle sets and verifies the public
SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE option before first SQL and keeps it enabled.
TTS admission checks runtime capability before initializing a store and refuses
unsupported builds without a private ABI shim. A runtime capability refusal is
distinct from terminal loss of an existing live proof owner.

Healthy cleanup explicitly attempts a guarded PASSIVE checkpoint without waiting
for siblings to finish; valid partial/BUSY results leave recoverable WAL intact.
Actual cleanup failures retain ownership for guarded retry. Restore retains its
stricter checkpoint/authority rules. Initialization, migrations, exclusive
artifacts, immutable evidence and unrelated SQLite owners do not inherit the
live flag through a global factory change. A coarse spike injection affected
initialization and failed before ready, so this boundary requires real regression
coverage rather than a blanket toggle.

Amendment, approved by the owner on 2026-12-16 (TASK-47519): valid
partial/BUSY/LOCKED (open BLOB) results leave recoverable WAL intact. An open
reference BLOB fails the cleanup's PASSIVE checkpoint with SQLITE_LOCKED; skipping
that pass lets the parent close retire the BLOB, as ADR-126 ruling98 (:753-755)
requires, and the next open reads the committed frames from the WAL. Limit: a
statement still stepping on the connection also gives SQLITE_LOCKED, and the close
that follows is then only deferred (`sqlite3_close_v2`), so cleanup would report
retirement while the files stay open. No module that reads the live connection
(`TTS/profile_repository.py`, `TTS/profile_reference_storage.py`,
`TTS/profile_validation.py`, `TTS/profile_schema.py`, and `DB/private_sqlite.py`
through online backup) leaves a statement stepping past the expression or loop that
made it: each cursor is discarded, fetched with `fetchone`/`fetchall`, drained by
`list`/`tuple` or by a list, set or dict comprehension that cannot suspend (no
`await` or `async for`), iterated by a `for` loop in a function that cannot suspend
(no generator or coroutine; the loop releases its cursor when it ends or unwinds),
bound only for `rowcount` after a DML statement without RETURNING whose whole text
is literal (an f-string only when it interpolates the module's string constants),
which completes in `execute`, or returned by a wrapper's own `execute`. A generator
expression never qualifies: when its body raises, the traceback keeps its frame, and
so its cursor, alive.
`Tests/TTS/test_profile_sqlite_helper_lifecycle.py::test_repository_reads_never_leave_a_statement_stepping`
keeps those five modules so; a new module that reads the live connection joins
its list.

Terminal helper loss still forbids SQL, rollback, checkpoint or explicit native
close. Retained owner bounds and admission latching remain; the preconfigured
native policy addresses eventual finalization without forced app exit. All
supported shutdown paths and actual wrapper integration remain unqualified until
the original gates pass. No general database service is selected.

The user approved this written amendment in the linked detailed design after
approving the runtime baseline. It narrowly supersedes the earlier unchanged-WAL-behavior statement
for live TTS close/checkpoint policy only. The core helper decision, reviewed
Tasks1–4, no-follow/privacy guarantees and Canvas release gates are unchanged.
The updated implementation plan resumes at Task5a (runtime admission), then
Task5b (live ownership and close-policy integration). The probe is not production
qualification or merge authorization; the original safety gates remain required.

Implementation checkpoint: Task5a runtime floor and capability admission passed
independent spec and quality review at c007b696d. Task5b live-handle integration
and fix round passed independent ownership/spec/quality review through c98ebfa61;
the actual-app 14-case ordinary/abrupt exit gate passed on the local macOS runtime.
First-close restart-required projection and retained late-owner worker retry are
covered by behavioral regressions. Exclusive finalizer/census and installed-wheel/
platform qualification remain; 11 SemLock-blocked spawned cases are unqualified.
This checkpoint is not whole-correction completion or Canvas admission.

## Owner-approved static qualification scope (2026-09-08)

For TASK-32160 only, the user approved a no-new-static-debt acceptance gate.
Whole-file lint/format results may retain documented baseline debt; they must
remain reported as nonzero, not described as clean. Fix findings introduced by
the correction, including unresolved ordering in its ten changed import blocks.
Use the same Ruff version/configuration and explicit Python3.12 target for
baseline/current comparisons, with source-span or exact-edit attribution rather
than net diagnostic counts. New files require clean scoped results.

The two existing explicit unsupported-interpreter guards, retargeted to the
approved floor, and the exact relocated RowLike alias retain individually
documented baseline findings. They are not grounds for removing runtime checks,
rewriting annotations, adding suppressions, or exempting other changed code.
Recheck unmatched findings after the import correction; unexplained findings
block this scoped gate. This is not a repository-wide lint policy change.

Existing private-storage behavior, runtime/import budgets, behavioral and
platform evidence requirements, independent review, and Canvas admission gates
are unchanged. No CI workflow, dependency installation, host repair or merge
is authorized by this static-scope decision. The alternative of wholesale
legacy lint/format cleanup is deferred to avoid unrelated churn in this
security-sensitive correction.

## TASK-33620.15.55 — launch helpers through posix_spawn (2026-11-20, owner-approved 2026-11-20)

Helpers were launched with `subprocess.Popen(..., close_fds=True)`. On macOS that
child is forked, and CPython holds the GIL for the whole `fork()` of the parent;
it releases it only around `vfork()`, which is Linux-only. A Console send opens
25-55 worker-thread connections between Enter and the provider call, each with a
fresh helper, so every other Python thread, the UI loop included, stalled for
each fork. Live at load1 109-122, 8 of 8 UI-loop transaction entries of 10 ms or
more overlapped a helper launch on another thread, against 11% of random 10 ms
intervals. In a 600 MB process at low load, a forked launch took 6.5 ms (median)
and stalled the main thread for 5 ms or more 285 times in 286 launches; a
`posix_spawn` launch took 0.38 ms and stalled it for 1 ms or more 0 times in 336.

On macOS the launcher now passes `close_fds=False`, which is what selects
`subprocess`'s `posix_spawn` path (`os.posix_spawn` also holds the GIL, but for
the spawn syscall only, not a copy of the parent). Every other platform keeps
`close_fds=True` and lets `subprocess` pick its launch; on Linux that is a
vfork-based `fork_exec`, which already releases the GIL. The helper's descriptor
set is unchanged:

- Python creates every descriptor non-inheritable (PEP 446) and SQLite opens its
  database, WAL and shared-memory files close-on-exec (checked on the shipped
  runtime), so the parent's database, pipe and lock descriptors close at exec as
  before.
- The spawn maps the helper's own pipes onto 0-2 exactly as the fork did.
- `private_sqlite_helper_entry` closes every descriptor above 2 that it
  inherited, as its first action, before it reads its request or opens anything.
  It closes only inheritable descriptors: only those cross exec, so it can never
  close one its own startup opened. On macOS it must list the descriptors
  and verify cleanup before accepting a request. An already closed descriptor
  is safe, and an inspection or close error that leaves cleanup uncertain
  makes the helper exit. On other POSIX platforms the launcher already uses
  `close_fds=True`. Those platforms retain the existing bounded fallback when
  a listing is unavailable. The helper therefore works with exactly three
  pipes.
- Two kinds of descriptor can reach a helper during its startup:
  - one a native library left inheritable;
  - any non-close-on-exec descriptor the app itself inherited from its own
    launcher (terminal, tmux, IDE).

  The second kind is harmless, because the app holds those descriptors for its
  whole life anyway.
- The remaining risks are bounded by one helper startup:
  - If an inheritable descriptor carried a `flock` lock, that lock would outlive
    the parent's close of its copy until the helper's first statement. An explicit
    `LOCK_UN` still releases it at once, and every `flock` site in the app opens
    its descriptor close-on-exec.
  - A pipe's EOF or a PTY's hangup can be delayed by at most one helper startup.
- A helper that closes an inherited descriptor of a database cannot drop this
  process's POSIX locks: those locks belong to the parent's pid.

Measured live and paired against origin/dev, helper launches went from a median
10.5-12 ms to 1.4 ms at load1 105-150. Enter to the provider call on later sends
fell by a median of 881 ms at load1 70 or higher (95% CI -1314 to -469 ms) and
by 93 ms at low load (95% CI -187 to -66 ms).

Nothing else changes: the fixed entry, `-I -S`, the parent-pid check, IPC,
deadlines, capacity, reaping and every refusal. Windows prepares in-process and
launches no helper. `Tests/DB/test_private_sqlite_helper_launch.py` pins the macOS
launch path (no `fork_exec`), the platform choice and the launcher's use of it
on every platform, and the entry's close: low and high inherited descriptors
closed, close-on-exec ones spared, and refusal when macOS descriptor cleanup
cannot be verified. The
launch and close tests fail on the earlier code.

Owner decision, 2026-11-20: the inherit-then-close-first posture is accepted. It
relies on PEP 446 plus the helper's own first-statement close, instead of the
fork's close.

## 2026-11-29 amendment (TASK-43480, owner-approved): one helper answers every ordinary preparation

Status: **approved by the owner on 2026-11-29** ("Build 1A"), chosen from a
written design note that set out three options. It revises two sentences of
this decision and of its design: "bounded operation-owned helper processes"
and "use a fresh exec'd helper for one private-file preparation batch". The
design itself said how such a change must be made: "If end-to-end performance
fails them, revise this design rather than add a persistent pool, skip privacy
checks or increase budgets unilaterally." This is that revision.

**Why.** Measured on the owner's Linux box (Debian 13, Python 3.13.5) on `dev`
`9c3f984b30`: one Console turn opens 77 to 80 private SQLite connections, each
started its own helper, and each helper cost about 27 ms of waiting, nearly all
of it the child's interpreter start (starting the process costs the app
0.45 ms). That is 0.6 to 0.9 s of the README turn and 0.8 to 1.1 s of the edit
turn (3.3 to 3.7 s and 4.0 to 4.4 s; Windows, which prepares in-process, 2.3 to
2.5 s and 2.7 to 3.0 s). A switch that answered repeat preparations from
memory showed the size of it and was never a candidate: it skips the checks.

**The rule.** One helper per app process, started at the first ordinary
connect, answers each `prepare` request over its private pipes, one request at
a time (`private_sqlite_process.SharedPrepareHelper`).

- **Every check, every connection.** Each request runs the same
  `prepare_batch` as before against the files as they then are: the walk from
  the root with the owner and permission check on every folder, the no-follow
  open of the database and of each sidecar name, type, link count, owner,
  identity, mode repair, postcondition and sidecar generation recheck. The
  helper keeps nothing from one request to the next; the POSIX check code has
  no cache. The parent's own checks around the call are unchanged.
- **No descriptor in the parent.** Unchanged: only private pipes cross the
  boundary.
- **The same launch.** The shared helper is started exactly as a one-shot
  helper is: the fixed entry, the launch-only parent pid, and the platform's
  launch of TASK-33620.15.55 (`posix_spawn` on macOS, where the entry first
  closes what it inherited). On macOS that note counted 25 to 55 launches
  per Console send; with this amendment an ordinary send launches one.
- **Nothing but `prepare`.** The helper is marked shared by a new closed first
  frame, `serve_prepare` (no path, no result). After it the helper accepts
  `prepare` and `close` only. It refuses `pin_source`, `recheck_source` and
  every TTS operation, so it never holds a descriptor between requests, and a
  helper started for one operation cannot be turned into the shared one.
  Source pins and TTS proofs keep the fresh, operation-owned helpers this
  decision gave them.
- **Each reply names its request.** The pipes are reused, so every `prepare`
  sent to the shared helper carries a number (`sequence`, allowed on `prepare`
  and its reply only) and the helper repeats it in whatever it answers. The
  parent refuses a reply with another number or none, bytes that were waiting
  before a request, and bytes that follow a reply; each ends the helper. The
  shared helper itself refuses a `prepare` without a number.
- **What ends it.** Thirty seconds without a request, enforced in the helper
  itself; end-of-file or its parent's death (the existing check, at least once
  a second); any reply that is not "ok", any error or timeout; a descriptor it
  finds itself holding after a reply (it compares its open descriptors with
  those it held before its first request; that reply stands, the process
  ends); the beginning of a local pause (`storage_admission._pause_listeners`);
  interpreter exit; a `subprocess.Popen` a test has replaced. A helper that
  cannot list its own descriptors (no `/proc/self/fd` and no `/dev/fd`)
  refuses the opening frame, so on such a system there is no shared helper at
  all and every preparation starts its own, as before.
- **What falls back, and to what.** A paused profile, a helper that ended
  without answering, one that could not be started and a predecessor that is
  not reaped yet all start a one-shot helper for the call, exactly as before
  this amendment, inside the same five-second phase (the attempt and its
  fallback share one budget). A timeout or a malformed reply refuses the
  preparation, as it does for a one-shot helper. A forked child is refused
  every helper, as it was before (`HelperAdmission._check_process`). No state
  falls back to checks inside the app.
- **Ownership.** The helper belongs to the process, not to an operation. One
  lock serialises its requests and owns every wait on the child, so one owner
  reaps it. A child whose exit is not confirmed stays owned, and no second
  shared helper is started while one is unreaped. A forked child drops its
  copies of the pipes and cannot use the helper (the defect and the fix of
  ADR-101's 2026-11-21 note).
- **Admission.** An ordinary connect still reserves its transient slot, and
  the re-entry refusal and the operation deadline apply; requests queue at the
  helper within each caller's own budget. A preparation answered by the shared
  helper claims no child of its envelope, so the per-envelope child count no
  longer limits preparations (no caller on `dev` relied on that). The shared
  helper is one process outside the four-plus-four accounting. Every envelope
  on `dev` launches at most one child of its own besides preparations (one
  source pin per two-slot envelope, one proof per retained permit), so in
  ordinary running at most seven helpers are alive with the shared helper in
  use, and eight with it closed, as before. The exception: a shared helper
  that survives a kill signal stays owned while one-shot helpers take over,
  which makes nine until it exits.
- **Tests.** Off under pytest unless a test pins it on
  (`private_sqlite_process._SHARE_PREPARE_HELPER`), on the signal
  `held_connections._holding` uses, so the suite's helper tests keep running
  the one-shot path, which stays the rule for every case above.

**What the owner accepted.**

- A helper process is no longer fresh for each request. A fault that leaves
  state in it can reach later requests until one of the endings above. The
  endings reduce that; they do not make it impossible.
- One stuck check holds up other threads' connects for up to five seconds,
  where four could run side by side before, and a connect whose own budget
  runs out while it waits is refused with a timeout without its check having
  run. All profile databases share one folder chain, so they would mostly have
  hung together.
- The helper keeps the environment, working directory and umask it started
  with. The checks read none of them (the launch-only parent pid aside).
- While the app is in use one idle interpreter stays alive. After its idle
  limit its exit status waits to be collected at the next connect, pause or
  quit.
- "No daemon" now reads: no listener, no SQL, no callable, no descriptor kept,
  one fixed operation, parent-bound and idle-bounded.

**Not changed.** Handles are not held open on POSIX (an open handle pins
nothing there; ADR-126, 2026-11-21 note), control-record reads are not reused
on POSIX, and Windows is untouched.

**Evidence.** `Tests/DB/test_private_sqlite_shared_helper.py`, with real helper
processes: the lock-preservation regression of this decision with the helper
reused, a refusal of a path that was fine one request earlier, sidecar repair
by a later request, the refused operations, the idle limit, a killed helper, a
helper that ends without answering, faulty replies, several threads, a pause,
quit, the parent's death and a fork. None of it can run on the Windows machine
the work was done on; CI's Linux and macOS jobs and the owner's Linux box are
the evidence, recorded in TASK-43480.

**Measured** (owner's Linux box, 2026-11-29, three alternating runs each,
seconds less human waits): README question 3.55, 3.31, 3.60 before and 2.84,
2.96, 2.78 after; approved edit 4.13, 3.61, 4.29 before and 3.20, 3.40, 3.17
after. Each run after started one shared helper and no one-shot helper; the
same branch with sharing pinned off started 262 to 269 by the edit reply and
timed like the code before. All 45 cases the test file then had passed there.
Not measured: macOS, Python 3.12 on Linux. A review before the pull request
was marked ready added the request numbers, the refusal without a descriptor
listing and the single budget; those were not run on the box, only by CI.

## 2026-12-12 amendment (TASK-46140, proposed; merging its pull request approves it): a helper whose script could not be opened is started again

**Why.** macOS now and then refuses reads under a protected folder such as
`~/Documents` for some milliseconds. When that hits the interpreter's read of
the fixed entry, Python exits 2 before any helper code runs, and the
preparation was refused. The entry cannot wait out a refusal of itself
(TASK-45990 made it wait out one of its imports).

**The rule.** `HelperLease.start` starts the helper again when, and only when,
the settled child exited with status 2, after 0.05, 0.1, 0.2 and 0.4 s. The
entry ends with 0 or 1 only, so status 2 is the interpreter's own: no helper
code ran, and the request was never read. All attempts share the phase's one
budget, each failed child is reaped before the next starts, and a script that
never opens still refuses. Every other ending of a one-shot helper refuses the
preparation as before. The launch, the protocol and the checks are unchanged.

**The cost.** If the entry can never be opened (a broken or half-replaced
install, or lasting loss of access to the folder), each connect is refused
after five launches and 0.75 s of pauses, about 0.9 s instead of one launch,
and holds its helper slot meanwhile. A caller whose own budget is shorter than
that sees `private_sqlite_helper_timeout` instead of
`private_sqlite_helper_unavailable`.

## Links

- [Task15 static qualification evidence](../../Docs/superpowers/reviews/2026-09-08-sqlite-no-new-static-debt.md)
- [Detailed design](../../Docs/superpowers/specs/2026-09-07-sqlite-lock-safe-private-validation-design.md)
- [TASK-32160](<../tasks/task-32160 - Resolve-native-SQLite-crash-blocking-Canvas-qualification.md>)
- [ADR-029](029-local-private-data-boundary.md)
- [ADR-294](294-character-tts-generation-profile-ownership.md)
- [ADR-051](051-private-tts-clone-reference-assets.md)
