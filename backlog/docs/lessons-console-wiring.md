# Lessons: Console & Chat Wiring

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-console-wiring-archive.md](lessons-archive/lessons-console-wiring-archive.md)
- See also: [lessons-textual.md](lessons-textual.md), [lessons-testing-evidence.md](lessons-testing-evidence.md)

## Scope, Readiness Caches & Stale Activations

- **Keep the last valid value while a config-identity cache re-reads (TASK-39044).** Clearing the cache before the fresh read completes exposes a transient empty/unready window to concurrent callers.
- **A stale-scope check on the worker still leaves the hop back to the UI loop open (TASK-33620.15.1.6).** Re-verify the active conversation/workspace generation on the UI loop right before applying worker results; a stale workspace activation can hide a valid model Apply (TASK-37620).
- **Do not let a switch-progress guard compare target binding to active state mid-resume (TASK-35310).** During resume, the binding can already match active state while restore work is still incomplete; track an explicit switch token/phase.
- **Committed saved titles are not owned by older send snapshots.** Re-check title ownership/revision before writing back from an older turn.
- **Guard observer entry before fresh configuration reads, and check empty authority before admitting a registry owner.** Installed runtime identity survives a refresh; controller-only fakes do not.
- **Never park the Console event loop on a busy configuration lock.** Offload blocking config reads/locks or use non-blocking snapshots on the UI thread.
- **Do not delete a lock just because it looks redundant.** Verify whether another subsystem uses it as a visibility/ordering barrier first.

## Send Lifecycle, Refusals, Retry & Polling

- **Clean up send-start marks on EVERY exit, not just the happy path (TASK-33620.15.26).** A mark set when a send begins outlives any refusal or early return unless cleared in one unified `finally` or refusal path.
- **Send through `runtime.accept_turn()` when testing what happens after a reply (TASK-49431).** A bare `controller.submit_draft()` has no prompt-queue chain, so hook settlement and the Stop event silently do not run. A three-send test over a plugin hook passed on broken code that way, while the app refused the second send.
- **A check in `prompt_queue.dispatch` does not see a message sent with Enter or the Send button (TASK-51749).** Those sends first try `receive_console_visible_intent`, which hands the turn to the runtime and skips that dispatch. Guardian's check stopped seeing typed messages for ten weeks that way, while its tests called `dispatch` themselves and stayed green. A new check there needs that route to decline or to run it too, and a test that presses the real key.
- **Classify provider failures on both Console exit paths.** Streaming and non-streaming/dispatch-failure exits must share one classification contract.
- **Separate local not-sent / refusal copy from transcript publication and agent diagnostic custody.** Refusal text painted in controls is not transcript publication, and recovery copy must reflect the actual rollback outcome across every input path.
- **Dispatch-recovery `Retry` replays the accepted turn snapshot.** Changing a setting afterward does not retroactively mutate the captured turn; make that contract explicit, and ensure unchanged recovery projections still release their click latch.
- **Start the transcript sync timer only after an active run status is set.** Otherwise early ticks see an idle run and stop or no-op permanently.
- **Commit poll/dedup gates BEFORE any `"changed?"` early return (TASK-36511.4).** Committing the gate after an early return keeps the poll hot on every tick; credential polling must always compare against the last rendered state.
- **Do not carry a machine code inside a `str` subclass (TASK-33621.11).** `.strip()` drops the subclass, and if kept it leaks internal codes into user-facing text. Return an explicit structured result instead.
- **A suspended Chat settings draft restores edits along two paths.** Test both direct resume and settings-rebaser replay (including queued adapters when testing endpoint creation).

## Focus, Navigation, Modals & Queued Input

- **Register every new Console row in `CONSOLE_TAB_REGIONS` (TASK-33620.2).** A row left outside `CONSOLE_TAB_REGIONS` sits in the DOM focus chain but is unreachable via Console Tab cycling.
- **Modal focus restore is deferred — disable what you hide (TASK-33620.2).** A same-tick hand-back loses to Textual's deferred modal focus restore; disabling hidden controls prevents focus from snapping back into hidden UI.
- **Console typing queues behind a busy screen (TASK-35640).** A click-time composer snapshot cannot order keys that were already queued behind an in-flight handler.
- **Verify every `console_view_hooks()` entry matches a declared slot.** An entry with no declared slot is silently inert.
- **Keep pending registration and Inspector rows on their distinct publication boundaries.** Pending items are not yet registered inspector rows.

## Async Coalescing, Teardown & Ownership Boundaries

- **Do not confuse intermediate signals with terminal publication:**
  - Awaiting a coalesced UI sync does not prove exact transcript publication.
  - A drained callback is not a completed coalesced refresh.
  - A completed one-shot timer need not remain discoverable.
  - An empty selected-worker wait is not an empty Textual worker wait.
- **Respect shutdown and executor checkpoints:**
  - Textual shutdown and thread-executor join are distinct ownership checkpoints; closed-loop submit retirement must also gate maintenance admission.
  - A fence held across an `await` is visible to app exit — avoid indefinite awaits while holding exit-blocking fences.
  - Abandoned test `asyncio.Task`s still own their `ContextVar` reset context.
  - Zero registered handles or warning-free batches do not prove worker-owned DB files or native allocations have retired; check child descriptors directly, not only the parent process.
- **Pilot's whole-screen barrier distorts measured Console activations.** Account for full-screen Pilot barriers when measuring activation latency.
- **A full Console sync asked for under a modal does not run until the modal closes (TASK-49889).** Since 40dc6c053a `on_screen_suspend` holds it. The archive receipt opened first and then started the sync, so the rail named the archived workspace for as long as the receipt stayed open. Update what must be right behind a modal directly, and do not make a test wait for `sync requested` to clear while one is open.
