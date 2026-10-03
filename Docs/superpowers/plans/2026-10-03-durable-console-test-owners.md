# Durable Console Test Owner Retirement

**Tracking:** TASK-33000.28; parent TASK-33000; prerequisite to TASK-33000.27 qualification.
**ADR check:** No new ADR. Test resource ownership only; ADR-079 behavior and the existing native borrowing contract remain unchanged.

## Stage 1: Native Census
**Goal:** Attribute retained resources before cleanup edits.
**Success Criteria:** Original constructors/callbacks and native registry evidence distinguish creator, shared and worker handles.
**Tests:** Seven unchanged durable Console modules; read-only per-test census with no GC, native close, registry mutation or threshold changes.
**Status:** Complete

The original 170-test scope passed in 104.62s but repeated FD growth285. Census retained each exact owner only for that test, which can affect implicit collection; the previous uninstrumented frozen run independently had the same growth. There were 137 original Notes owners, 76 cached MainThread creators, nine foreign worker handles, and no live controller tasks at teardown. Two shared-path observations belong to separately reopened MainThread owners, not worker-close authority. Six worker handles come from three production serialized settings/roleplay write sites; handle them in a separate production task, not a fixture patch. Three arise from explicit test Thread/executor targets and need worker-local ownership boundaries.

## Stage 2: Finite Test Ownership
**Goal:** Retire only exact newly constructed file-backed test resources.
**Success Criteria:** Original controller shutdown precedes creator close; failed drains preserve affected owners; shared/preexisting/memory/custom handles are not force-closed.
**Tests:** Real native closed checks, body-failure cleanup, foreign-worker refusal, unrelated safe cleanup, shared/preexisting borrower preservation and original selected behavior assertions.
**Status:** Complete

- Use an opt-in resource fixture imported only by the selected modules. Observe original exact-class constructors; retain creator Thread identity, initial exact cached connection and preexisting shared-registry census. Never infer native ownership from a pathname.
- Await original controller shutdown on the actual owner loop. Refuse unfinished foreign-loop tasks before any close. Continue cleanup for unrelated safe owners if a controller drain fails.
- Close only the creator's current exact cached handle on its creator Thread, using its original close method; prove native retirement without opening a new connection. Refuse newly retained foreign handles rather than quiescing or closing them from teardown.
- Wrap each explicit test Thread/executor's entire original database operation in existing `operation_owned_connection`, inside that worker. Preserve preexisting worker borrowers; retain exact future/thread joins and test behavior.
- The newly included queue-recovery module has an independently reproduced inherited BASE51 failure: its scripted submit callback records a `QueuedPrompt` as though it were a string. Match the existing admitted-value contract and keep exactly-once/text assertions unchanged; do not change production queue dispatch.

## Stage 3: Qualification And Closeout
**Goal:** Verify and commit the reviewed test-lifetime unit.
**Success Criteria:** Scoped native controls and unchanged behavior pass; original FD sentinel passes without mitigation; static/security and independent review complete; normal local commits and Backlog evidence recorded.
**Tests:** Native ownership controls, selected durable modules, expanded cancellation/native regression scope, AST/Ruff/format/whitespace/Bandit baseline comparison.
**Status:** Complete

No production leak fixed claim is permitted by this task. The separate serialized-writer task must resolve the remaining worker roots before final owned-native qualification. No force GC, increased limits, warning filtering, quiescence, registry clearing, foreign close, push, merge or broad sweep.

Review caught a first hydration join timeout that skipped the publisher join. A
control holding the original two workers and native retirement failed genuinely
on the missing second join (1 RED in 2.03s). Cleanup now attempts every started
join before reporting or aggregating failures. All seven native controls plus
the original reconcile case pass (8 in 6.70s); final source review is clear.
The superseded interrupted qualification is excluded. Fresh expanded
qualification, post-commit checks and normal local commits remain pending.

Final split qualification is now complete: structural116 passed/777.23s and
runtime/native1,116 passed/765.11s, both exit0. Three structural and one runtime
syntax warnings are inherited. All seventeen changed Python hashes match static
and both frozen reports. Native teardown errors0; original FD sentinel14 to23,
growth9 versus285. Every newly added cancellation/writer/native-owner module and
the repaired durable modules has net growth0 except prompt-queue coordinator3;
the remaining aggregate growth is not a global leak-free guarantee. Original
default cleanup/sentinel settings remain unchanged, with no forced-GC or foreign
close workaround. Ruff374/374, runtime Bandit29/29 and tests8/8 (B101 tests only),
new0/errors0; AST/compile, scoped formatting and whitespace clean. Final source
review is clear; normal commits and post-commit closeout remain pending.

Source committed as `862030aba78a13debc1cb63c088460e3e8119a60`, after29's
production repair so strict ownership adoption does not knowingly introduce its
reproduced foreign-handle failures. Normal hooks/no bypass; seventeen Python
hashes and pre/post-commit static reports unchanged. Tracked worktree and
BASE-to-HEAD whitespace clean before tracking closeout. Inherited Git GC
warnings are untouched; parent remains open, no push/merge/full sweep.
