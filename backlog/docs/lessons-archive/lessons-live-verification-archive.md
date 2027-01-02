# Lessons: verifying against the real thing

## A start-up gain larger than the work you moved is noise until more runs say otherwise (TASK-47434, 2026-12-14)

**Incident.** TASK-47434 ran the start-up speech-stack diagnostic after the start-up imports instead of 0.1 s past readiness, which on a normal start is before the first frame.
- **First estimate.** After 7 quiet runs a side, mount -> first frame was 97 ms sooner, and the 90% bootstrap interval [-322, -21] excluded zero.
- **Too big.** The diagnostic time actually taken out of that window was about 48 ms (53 -> 5 ms, quiet runs). The 92 ms UI-loop callback that ran it also held about 40 ms of other queued start-up work, which did not move.
- **After more runs.** The gain was 38 ms at 9 quiet runs a side, interval [-184, -2]. Over all 13 runs a side it was 73 ms, interval [-250, +16], which spans zero.
- **What made it look bigger.** The first batches' base runs were simply slow (mount -> first frame up to 926 ms). The third batch's two quiet base runs came in at 529 and 544 ms (its third, at 83% CPU, took 2552), and its two quiet A runs at 529 and 581 ms.

The other variant, B, served as a control: it changed one ~10 ms lookup and still ran before the frame. In the first batch alone (5 runs a side, 35% gate, loaded runs included) it showed a 167 ms "gain", next to A's 183 ms. At A's first-estimate selection (6 quiet B runs against 7 base) B's difference was +4 ms with an interval of [-221, +954]: its spread showed how noisy those runs were. More runs settled A's size.

**What to do.**
- Before trusting a first-frame or key gain, account for it. Sum the UI-thread callback time inside the window on both sides. Here, time outside 30 ms+ callbacks was 200 vs 195 ms, and the moved diagnostic (53 -> 5 ms inside the window) covers the 37 ms the window shrank. A gain much larger than the moved work needs more runs, not a write-up.
- Keep a do-almost-nothing variant in the rotation. Its interval at a given run count is your noise floor; at a handful of runs its point "gain" can be as large as a real change's.

## Test each direction with existing records and their side effects (TASK-1602.27, 2026-12-12)

**Incident.** A Chatbook recipe sent to Trash with keywords hit a duplicate dirty marker on the server. Clearing the keyword links and applying the prompt UPSERT each fired a trigger. SQLite forced the UPSERT update to abort even though the trigger used INSERT OR IGNORE. A separate inbound Media rename failed with HTTP 422 because only that branch passed obsolete arguments to the search index.

**What to do.** Exercise inbound updates to records created through the opposite product. Retry the same mutation, restore the original identity, and check derived state such as keyword links and search results alongside file bytes. Creating new records or testing a rename in only one direction misses these paths.

## OpenAI's HTTP timeout is the legacy `[API] openai_api_timeout`, and a reasoning model holds even the response headers (TASK-34100.3.2 review r1, 2026-12-10)

**Incident.** Review round r1 needed a real provider whose own read timeout fires a few seconds after Console's first-token window. A first live run set `[openai_api] api_timeout = 8` and the timeout never fired: the stall came at window + grace and the real-provider send was wasted. `chat_with_openai` reads `openai_config["api_timeout"]`, which the loader builds only from `[API] openai_api_timeout` (default 90, `config.py`); `[api_settings.openai] timeout` (the 60 the wizard writes) is not it, and a hand-added `[openai_api]` table is ignored. A read-only `load_settings()` under the profile's HOME showed the value before the second send. Separately, a direct streamed request for a reasoning-heavy question to gpt-5-mini got no response HEADERS for over 60 s (`ReadTimeout` inside `adapter.send`), so a short `openai_api_timeout` gives a real read timeout before the first byte. Copying a scratch profile's HOME to run another tree against it fails at start with `Recovery required: recovery_scope_uncertain`; relaunch the same HOME on the other worktree instead (same schema).

**What to do.** Before a live send that depends on a provider setting, confirm the loader's value under the profile's HOME (`HOME=<profile> python -c 'from tldw_chatbook.config import load_settings; ...'`), because the key the handler reads may not be the table the wizard writes.

## A cold first load of a large local model took 18 s here until the server was slowed on purpose; and zsh rewrote a model URL (TASK-34100.5 g06, 2026-12-10)

**Incident.** TASK-34100.5 AC#12 needed a real llama.cpp cold first load whose first token lands between 90 s and 300 s. Qwen2.5-14B-Instruct Q4_K_M behind llama-server's router mode (`--models-dir`, so the load starts on the Console's first request) answered a "hi" in 18.3 s even CPU-only (`-ngl 0 -t 1 -tb 1 --load-mode none`): 10.2 s to load, 8 s of prompt at 3 tok/s, on a machine at load 55. Adding background QoS (`taskpolicy -b llama-server ...`) made it 46 s, and `-ub 1` as well made the app's 95-token first request take 184 s (load 22.8 s, prompt 160 s): the router log shows `ensure_model ... loading queued model` at the send's second. Router mode also unloads on request (`POST /models/unload`), so a second cold run needs no restart; reloads are faster once the file is in the page cache. Separately, a probe written in zsh as `".../models/$m:generateContent"` returned 404 with an empty body for every Gemini model: zsh read `:g...` as a parameter modifier on `$m`, so the URL was wrong. `${m}:generateContent` gave the real answers (a 429 for a quota-0 model, a 404 naming the retired one).

**What to do.** For a cold-load leg, measure a direct request against the same router first and slow the server (QoS, threads, ubatch) until the window is right, then check the server log that the load started on the app's request. In zsh, brace every variable followed by a colon (`${var}:suffix`).

## A compact Textual Checkbox draws `▐X▌` whether it is on or off: read its colour before you click it (TASK-34100.2.6, 2026-11-28)

**Incident.** Driving the first-run Summary step in tmux to send one deliberate first message, the capture showed `▐X▌ Get to know you after setup`, which reads as ticked. That option starts its own conversation after setup, so it looked like a second, unplanned model call on the owner's key. Two SGR clicks (on the `X`, then on the label) left the glyph unchanged. The source (`first_run_summary_step.py`) creates it as `Checkbox(..., False, compact=True)`, and Textual's toggle button draws the same `X` in both states: off is a near-black `X` (fg `0;15;24` on `36;47;56` here), on is the success green. So it had been off all along, and if either click had registered alone it would have turned the option on. The repo's own `SetupCheckbox` draws `▐ ▌` when off, which is why the plain one misleads next to it.

**What to do.** Before toggling any checkbox in a live run, read its state from `capture-pane -e` (the `X`'s foreground colour) or from the source's default, never from the glyph in a plain capture. After a click, read the colour again; an unchanged glyph says nothing about whether the click landed.

## A real pre-provider trace pause is one model switch away in a saved Kimi chat (TASK-34100.3.1, 2026-11-28)

**Incident.** The residue ACs of TASK-34100.3.1 (where a blocked attempt's error row lands after a relaunch, what a relaunch shows during the pause) needed a send that trace capture really refuses before the provider. The original repro, the third turn of a saved Kimi chat, sends normally since the ADR-337 per-domain append (#3753), and the tests produce the refusal by patching the replay, which a live check cannot do. On dev 2df861ec7d a fresh launcher profile (Moonshot key, kimi-k3, Capture On) reached it with no patch: two saved turns, then Alt+M to `kimi-k2.6` (the switcher lists it only as a typed id), then a third send. The log reads `phase=trace_reservation status=failed error_category=unsupported_surface_change` (the old model's replay checkpoints are dropped for the new target, which removes active continuations the trace recorded), the card shows "Trace capture blocked", and no call reaches Moonshot. After Send without capture, the next captured send pauses the same way (`setup-wizard-ux-qa/evidence/g04v6-k3/05-09`). A user who switches models mid-chat under the default Capture On meets this card too, which is a defect of its own (TASK-34100.3.1.2).

**What to do.** To get a real pre-provider trace pause live, switch the model (or provider) of a saved Kimi chat after two turns and send. SIGKILL the app by its pid while the card shows to see what a relaunch makes of the pause. Read `agent_runs.db` (read-only) for the blocked run: its `assistant_message_id` stays NULL.

## Re-mark a perf finding's route on current dev before designing: other merges fix findings and revive dead paths (TASK-33620.15.52, 2026-11-19)

**Incident.** TASK-33620.15.52 was filed on 2026-11-05 from origin/dev 29592ecc9b: during run start the tool-surface preview and the Inspector counts each read the MCP kill switch on the UI loop. One marked launch of origin/dev a6df4d8d48 two weeks later (zero-wrap `sys.monitoring` markers on `MCPPermissionStore.get_kill_switch` with its thread and callers) saw no read on the loop in 3 sends at load1 28-54, nor in 9 more at load1 94-101. Two merges from other programmes had moved both reads: de8880504c (TASK-34601.1) put the preview's read on the preparation worker, and 6125fbc5b8 lets the Inspector reuse the run's own read. The same launches also revived a path called dead. #3442's review (2026-11-06) found no live send reaching the catalog fingerprint's worker read or the pending-catalog proof, and the owner ordered both removed once a test pinned that. On a6df4d8d48, every second and later send reached both, in a new chat and in a temporary chat: the ordinary-tree integration (064d5cb014, 2026-11-09) captures the turn's MCP definitions before run start, so an ordinary send can reuse again. A pinning test written from the review's finding would have been red, and a removal written without one would have dropped a live reuse path.

**What to do.** Before you design a fix for a filed finding, or remove a path a review called dead, mark its route live on current dev: one launch, zero-wrap markers on the functions in question, plus the thread each runs on. Do it whenever the finding is older than the last few merges to the code around it (`git log --since=<filed> -- <paths>`). Report what moved, and which commit moved it, before you report a fix.

## A test that pins the right message on the wrong path passes while the user sees nothing (TASK-42101, 2026-11-19)

**Incident.** TASK-42101's AC #3 said a user refused because of a selected Git filter must see the cause and the remedy. A test pinned that text in the capture path's `tracking_error`, and I proposed ticking the AC from it. The owner asked for a live check instead. It ran on a scratch profile under `sandbox-exec`, with a stdlib fake llama.cpp server and a global LFS-style filter whose program was a sentinel. The check failed:
- Enabling Change Review refuses at *preparation*, before any capture.
- `ChangeReviewConsentService` replaced every preparation error with "Change history preparation failed", so Settings and the turn's "change review skipped" row named no cause.
- The pinned capture path is reached only after preparation has succeeded.

A review of the first fix then found its remedy ("remove the filter= attribute") harmful for the very users who see it, Git LFS repositories.

**What to do.** Before ticking a user-visible AC from a test, trace which code path the user's first action actually reaches, and pin the text there. Then look at it live once. Read user-facing remedy text as the person who will hit it: here, someone whose repository depends on the thing the advice removes.

## A UI-loop wait inside a syscall is usually another thread's GIL hold; on macOS a `close_fds=True` subprocess forks with the GIL held (TASK-33620.15.55, 2026-11-20)

**Incident.** TASK-33620.15.55 was filed to cut storage admission's own entry cost: run start's UI-loop ChaChaNotes transaction entries waited 10-40 ms at load1 70+ in resolution, evidence re-observation and BEGIN. A probe that timed every `os.*` call inside each entry, and took a stack snapshot of every other thread after any wait of 2 ms or more, showed the waits were single syscalls (one `os.open` of 20.4 ms on 0.8 ms of entry CPU) at whatever point the main thread happened to release the GIL. Every UI-loop entry of 10 ms or more in the dev calibration (8 of 8, load1 109-122) overlapped a private-SQLite helper launch on a worker thread, against 11% of random 10 ms intervals. A send launches 25-55 such helpers, one per worker-thread connection. `subprocess` launches a `close_fds=True` child with `fork()` on macOS, and CPython holds the GIL for the whole fork (it releases it only around `vfork()`, which is Linux-only). Off the app, in a 600 MB process, a forked launch took 6.5 ms and stalled the main thread for 5 ms or more 285 times in 286 launches; a `posix_spawn` launch took 0.38 ms and stalled it 0 times in 336. Admission's own code could only have moved those waits to the next GIL release in the same callback.

Launching the helper through `posix_spawn` took helper launches from a median 10.5-12 ms to 1.4 ms at load1 105-150. Those figures come from the paired probed rounds p1 and p2: 36 dev and 40 branch sends. In the light-probe round p3, Enter to provider POST on later sends fell by a median of 881 ms at load1 70 or higher (95% CI -1314 to -469 ms) and by 93 ms at low load (95% CI -187 to -66 ms). The count of UI-loop entries of 10 ms or more fell only from 19 of 430 to 14 of 484 (p1+p2), and only 2 of the branch's 14 overlapped a helper launch. The rest are waits for a CPU at load1 125-150, which no code change on the loop removes.

**What to do.** Before optimizing the code a slow UI-loop wait landed in, record what the other threads were doing at that moment. Time each syscall, and take a frame snapshot of the other threads after any slow one. Then count subprocess launches (`Popen._execute_child`) in the same window and compare their overlap with a random-interval baseline. A wait that keeps landing on the first syscall after a CPU stretch is a GIL handoff, not that syscall's cost. On macOS, check every hot `subprocess` launch for `close_fds=True`, the default.

## Verify that a reused RAG fixture still has searchable vectors (TASK-40290, 2026-11-11)

**Incident.** The reopened UAT profile listed the Juniper media fixture after a Library source refresh. RAG Answer still reported an empty index. Backfill returned zero indexed and one skipped because the tracking DB already had the fixture's timestamp. Reindexing that one disposable media entry restored the paraphrase match, and the Library Run action produced a live DeepSeek answer with a validated citation. [Walkthrough evidence](../../qa/uat-core-workflows-2026-11-11/deepseek-rag-fixed.txt)

**What to do.** For an answer walkthrough with a reused fixture, confirm a paraphrase query returns the source with a vector score. If Backfill skips a fixture whose vector is missing, rebuild the fixture's index before interpreting the provider result.

## A successful ffplay exit can precede the last observed content (TASK-41176, 2026-11-15)

**Incident.** Article-listening qualification used low-volume seeded PCM WAVs and
independent default-render WASAPI loopback correlation. Six matched natural runs
returned exit 0 but lacked 30-73 ms of final content; a later unpadded run varied.
The same 2.5 s content with 250 ms trailing silence recovered its content end to
about 2 ms in paired controls. Pure full/truncated-WAV controls ruled out a
deliberate generator fade or basic detector cutoff. No physical/listener evidence
was claimed. The initial Windows Python 3.12 monotonic clock also reported zero
stop latency because GetTickCount64 had 15.625 ms resolution; a QPC follow-up
measured roughly 5 ms process return.

**What to do.** Qualify final content independently of return code and last stats
sample, retain failing and unmatched cases, and separate endpoint loopback from
acoustic evidence. Check the actual stopwatch implementation/resolution before
interpreting small lifecycle durations. A padded control supports drain research;
it does not qualify a production workaround or another OS. Evidence:
`Docs/Testing/watchlist-article-audio-qualification.md`.

**Windows fixed-tail follow-up.** Repeated qualification later exposed two harness
traps. Eight-second helper preparation deadlines censored playback, and a Stop
clock measured from launch could fire before audio began. Separate bounded
preparation from independently observed playing. Synchronous live matching took
up to 62.5 ms; a requested 10 ms recorder buffer was actually 22 ms and reported
discontinuity. A 100 ms buffer with unchanged 10 ms emitted reads improved the
focused control but the repeated run still contained unmatched/drifting captures
and a noisy/discontinuous case. Record actual buffer size, warnings, backlog,
matcher rejection and partial receipts. Passing edge correlations alone do not
certify a capture with gaps. Two same-file bookmark resumes passed, but the
three-round workaround remained unqualified; do not relax the oracle or discard
the other rows to claim success.

**Packet timeline control, 2026-11-16.** The native 500 ms control delayed a
ready packet and recorded 3,871 SoundCard idle-estimate frames inside the
matched excerpt. The source and WASAPI device positions agreed exactly while
the reconstructed wrapper stream was 80.646 ms longer. An undelayed control
showed the opposite failure with 10,560 missing frames and a native
discontinuity. Keep native packet positions, timestamps, and flags in
measurement tooling. An empty poll contributes no waveform samples. Validate
capture continuity separately from waveform edge correlation.

**Quiet-baseline follow-up, 2026-11-23.** Two corrected packet matrices rejected
all 18 base runs because background audio remained above the original quiet
limit, including after an initial pause. Read-only session metering identified
continuing output. After the user muted that session, all 21 cases passed with
zero baseline RMS and unchanged thresholds. Verify the captured endpoint's
baseline rather than treating a pause action as proof of silence.

**Linux continuation, 2026-11-23.** The Windows sink/monitor-ID equality check
rejected a valid Pulse monitor. Native sink/source relationships and stream
read indexes established frame custody. Later player-route controls exposed
another trap: PipeWire reported a new input with `PA_INVALID_INDEX`, then
assigned the expected sink. The watcher mislabeled that unassigned creation
state as a move. Parallel native event and sink-input traces identified the
transition. Coalesced changes still do not certify the full initial route;
retain unknown transport grades and explicitly unattributed waveform
observations. A consumer read index includes buffered PCM and cannot serve
as proof that its samples were produced after a route notification. The
21-row Linux run retained all unknowns and skipped dependent resumes.

## On Windows, bind the interpreter rather than the venv launcher; separate startup from fixture work (TASK-34569, 2026-11-08)

**Incident.** A private Console approval probe treated the PID returned by the venv launcher as the Python interpreter PID. The interpreter was an actual child of that launcher. A guarded bootstrap with a held, authenticated interpreter handle and a nonce/PID acknowledgment reached normal closure. In the first App attempt with that ownership, workspace binding began with about 16 seconds left on a shared startup deadline and was censored there. Under a separate fixture phase, a later binding completed in about 27 seconds and exposed a real config identity refusal. Another launch hit its original startup deadline before the mounted-context marker, even though it had logged "on_mount completed in". That log is emitted before the end of the App's mount body.

**What to do.** Authenticate the actual interpreter's image, creation time, ancestry and argv against the owned launcher, retain its handle, and acknowledge ownership before product imports. Start the fixture clock at the mounted-context boundary. Keep explicit phase deadlines and a single cleanup bound; report the last observed marker as censored evidence, without diagnosing the next call from its absence.

## A live sub-agent needs Full agent tools and, on a fresh profile, capture off (TASK-33621.80, 2026-11-06)

**Incident.** Verifying an agent wake live needs a background sub-agent that outlives
its supervisor's turn. On a fresh launcher profile (claude-haiku-4-5), the model first
answered "I don't have access to a spawn_subagent tool": plain Console chat gets the
light tool surface ("Tools: 3 offered") until `[tools] full_agent_tools_enabled =
true`. With 52 tools offered, every sub-agent then failed in under a second ("sub-agent
error"), on dev 8ae979d81b as well and with OpenAI too; its run steps read "trace capture
could not be saved, so this request was not sent" (TASK-34100.5.1). With `[console]
exchange_capture = false` the same request returned "hello". To keep the child alive
past the turn, the review proxy's `slow` mode (12 s per call) plus a three-step child
task left it "1 working" after the supervisor replied.

**Update, 2026-11-28 (TASK-34100.5.1).** Capture off is no longer needed on dev 2df861ec7d: TASK-41310 gives a spawned child its own trace segment. A fresh launcher profile with only `full_agent_tools_enabled = true` (Capture On) spawned a child that answered "hi"; its `agent_first` trace call and the parent's next `tool_loop` call were both `complete` (`setup-wizard-ux-qa/evidence/g04v6-oai/06-07`). Two traps on the way: the repo OpenAI key now gets HTTP 404 for `gpt-4.1-nano` (`gpt-5.4-nano-2026-03-17` works), and that model first passed `isolation: "worktree"` (refused, `no_local_provider`) and then `"none"` (`invalid_isolation`) before a prompt naming only the `task` argument worked.

**What to do.** For a live sub-agent or wake check on a launcher profile, add both keys
before launching (relaunch with `REUSE=1` after editing `config.toml`), and read the
child's run steps in `agent_runs.db` (read-only `sqlite3`) when a child fails at once:
the transcript's "sub-agent error" names no cause.

**Update, review r1 (2026-11-28).** Three more traps from one session. (1) An SGR click column computed with `awk index()` is a byte offset, so on a line with box-drawing characters it lands to the right: a click meant for **New tab** hit **Temporary**, and that tab's spawn ran with "traces off", so it proved nothing about capture. Count display columns per character instead. (2) After the Alt+M switch to kimi-k2.6 and Send without capture, Alt+M back to kimi-k3 let a captured Regenerate of reply 2 through, which is a live way to put a blocked attempt's turn off the active path (`g04v6-r1k/07-08`). (3) The shared venv's editable `tldw_profile_core` points into another worktree; when that worktree was removed mid-session, every import failed, the relaunched app included ("No module named 'tldw_profile_core'"). Put the worktree's own `packages/tldw_profile_core/src` on PYTHONPATH (the launcher's tmux server inherits it) rather than installing.

## A mounted send harness runs whole syncs that a live send never does: only live showed a stale "Running" header (TASK-33621.59, 2026-11-06)

**Incident.** The fix made a send stopped during a durable commit that then failed end
exactly where it began: draft back, no echo, no card. The mounted test (real ChatScreen,
runtime, controller and store over a file-backed DB) passed, and its screen read "Ready".
Live (Anthropic haiku through the review proxy, a stdlib `BEGIN EXCLUSIVE` holder on the
profile's ChaChaNotes DB, Stop from the command palette), the header read "Running" on
an idle Console until the next send. Temporary `F59PROBE` log lines in the worktree
showed why: live, no whole sync built the Workbench state between Enter and the failure
(16 s), while the harness built it three times. The send acknowledgement paints
"running" straight to the header, past the `_push_console_control_state_if_changed`
cache. The release's sync then derived exactly the state cached before Enter and skipped
the push. `send_acknowledgement._resync` now forgets that cache, as it already forgot the
transcript gate's token (TASK-38994).

Two driving traps from the same rounds:
- While the commit runs the run state is VALIDATING. The composer's Stop and Ctrl+G are
  not offered, so a Ctrl+G does nothing. The palette's "Console: Stop this tab's run"
  works, but tmux must send `Down` before `Enter`, because Enter alone leaves the palette
  open.
- The lock isolates the commit only on a chat's first send. A second send in the same
  chat waited on the lock before `controller_submit`, until the holder timed out.

**What to do.** When a fix changes what the screen settles to, check it live, not only in
the mounted harness. A harness's extra syncs can repair a cache that live never repairs.
To see which syncs ran, log the build and push sites temporarily in the worktree, and
remove the lines before you commit.

## A race against a fixed timer moves with the host's load: record the race variable, not just the outcome (TASK-33620.15.57, 2026-11-06)

**Incident.** On dev 29592ecc9b, TASK-33620.15.51 saw the first reply compact in 4 of
36 launches, at a median load1 of 8-11 per round. The cause is a race. The Console's paint
request re-freezes on a fixed 2 s timer, and the warm-up's growth tips a compaction
only when that re-freeze lands inside the screen-route pass, 0-0.35 s before it ends.
TASK-33620.15.57's 36-block round on 2684e5453f reproduced 0 of 36. On a quiet host
the pass took 1.5-2.3 s and finished before the timer. At 0% idle it took about 3 s
and the timer landed 1-3 s before the end. No dev launch landed in the band. The
outcome alone said dev was fine. The probe's records still attributed it: when the
re-freeze ran inside the pass (16 of 36 dev launches), the booked growth rose as the
lead shrank, up to 110K against a 144K budget. Two launches of another arm, at
0.15-0.16 s, came within 21-26K of the budget.

**What to do.** When a live failure is a race against a timer, record the race
variable per launch (here, how long before the pass's end the timer fired) and how
close each launch came to the threshold. Then a round whose host load misses the
band can still confirm or refute the mechanism. Do not report "0 of N" as "fixed"
or "not reproducible" without that distribution, and say how the host's load
differed from the round that found it.

## A full collection that keeps almost nothing brings CPython's next generation-2 passes forward: compare the next send window, not just the new collection (TASK-33620.15.57, 2026-11-06)

**Incident.** TASK-33620.15.57's first fix re-froze the heap at the first-send
warm-up's end (a full collection, then a freeze) and, like dev, still asked the
Console for idle maintenance. That maintenance ran 2 s later and re-froze again,
over a heap with almost nothing unfrozen (a 0.2-0.9 ms collection). Its unit tests
were green, and the new re-freeze itself cost only 4.9-5.2 ms. But in the first two
live launches, the first send ran two generation-2 passes on the UI loop between
Enter and the provider POST (18.7 + 17.9 ms and 38.0 + 63.4 ms; main-thread GC 94
and 168 ms). Dev, in the same blocks, ran none or one (0 and 15.3 ms; 42 and 63
ms). CPython starts an automatic full collection only once the objects promoted
since the last one exceed a quarter of what that one kept (`long_lived_pending >
long_lived_total / 4`). So a full collection that keeps almost nothing lifts that
gate until the next one. ADR-198 had said each re-freeze "resets" CPython's habit
of frequent full collections. That holds only when the re-freeze's collection keeps
a sizeable heap. The fake collector in the unit tests cannot show any of this. The
probe's per-pass `gc` records (generation, thread, duration) showed it. Two launches
on a loaded host are thin evidence. In the later 36-block round, dev itself ran two
such passes in 14 launches and the final fix in 12. The second request was dropped
because of the mechanism, not the count.

**What to do.** When a change adds, moves or repeats a full collection (a
re-freeze, a compaction, an explicit `gc.collect()`), compare the main-thread
generation-2 passes in the next send window between the arms. Do not stop at the
new collection's own cost. Do not run a full collection just after another one
"to be safe". The fix dropped the second request unless the first re-freeze could
not run or a compaction was owed.

## A regression filed against a reviewed head can be gone from the merge: measure the merged code (TASK-33620.15.51, 2026-11-05)

**Incident.** TASK-33620.15.51 was filed from TASK-33620.15.18's review. A first send's
Enter to provider POST was a paired median +21 ms later on that branch's head
f1b164cc2f than on origin/dev (16 pairs, slower in 10). That head froze the heap after
every warm-up step, 54 freezes per launch. PR #3336 merged with one more commit
(5a70ec1977), which removed those freezes and instead requested idle maintenance at the
pass's end. The task's text, its suspects and its three-change list all described the
reviewed head. On dev 29592ecc9b, paired against the same commit with #3336's runtime
changes reverted by hand (16 pairs over two rounds, profiles swapped), dev was a paired
median -60 ms (bootstrap 95% CI -176 to +18 ms) and slower in only 5 of 16 pairs.
Without two pairs that ran on a loaded host, and balanced across the two profiles, it
was -4 ms (CI -119 to +45): no later within noise, which is all that design can say.

**What to do.** Before reproducing a regression filed during a review, diff the merged
code against the head it was measured on (`git diff <head> <merge> -- <runtime paths>`).
Then measure the merged code against a local revert of the PR's runtime changes. A
PR's commit list can end with an integration commit the review never measured.

## A wall-clock step during a launch moves every driver timestamp against the app's clock (TASK-33620.15.51, 2026-11-05)

**Incident.** The p51 probe maps the driver's `time.time()` stamps into the app's
`perf_counter()` through one (wall, perf) pair it records at startup. In 33 of 34
launches, the first typed key reached Textual's driver thread 4-9 ms after its
injection. In one launch (r1 s8-d) it arrived 199 ms *before* its injection, and the
Enter 200 ms before its own. Enter to POST read 1,218 ms instead of 1,428 ms, and four
of the send's UI-thread imports appeared to run before Enter. The wall clock had stepped
during the launch, and every driver stamp moved with it.

**What to do.** For each launch, check key arrival minus injection on an input whose
arrival cannot be late, such as a typed burst on an idle loop. If it falls outside a
few ms, re-anchor the mapping on that input instead of trusting or dropping the launch,
and record the correction.

## On a host other agents load in blocks, gate each live pair on the generator's processes, not on load1 (TASK-33620.15.51, 2026-11-05)

**Incident.** From 13:24 to 15:20, sibling agents ran 88-process load generators (the
`signal.alarm` busy loops described below) in 20-30 minute blocks. They held load1 at
110-125, with gaps of a few minutes between blocks. A gate of load1 < 14 opened 2-3
minutes into each gap, because load1 decays over minutes, and so missed most of it. A
fallback that ran anyway after an hour of waiting started one pair at load 117, which
was discarded. A second gate opened at once: the generator's processes absent for 15 s
plus a 1 s `top` idle sample. Re-running any pair during which a generator appeared
(checked before typing and 3 s after Enter) kept all 16 dev-against-revert pairs (32
launches) off generator load. Other agents' pytest and xdist runs alone held idle CPU at
20-60% that afternoon, so an idle threshold above about 40% would never have opened.

Keeping the generator out did not keep the load out. The gate also sampled idle CPU
(at least 15%), but only before each pair. Inside two pairs, other agents' pytest runs
took the host to 1-13% idle at the measured send. Those two pairs hold the round's two
largest differences (-1,415 and -737 ms). Leaving them out moved that round's median
from -25 ms to +67 ms, and the profile-balanced estimate (the mean of the two rounds'
medians) from -50 ms to -4 ms.

A design mistake in the same task cost a round. Its first four-arm blocks gave dev the
two oldest profiles (20+ launches each) and two other arms the two seeded that
afternoon (3 launches each). Those two arms used 80-86 ms less UI-loop CPU between
Enter and the POST than dev: the profiles' history, not their code.

**What to do.**
- Count the generator with `pgrep -f "signal[.]alarm"`; the brackets keep your own
  shell's command line from matching. Check before each pair and just before each
  measured input.
- Record idle CPU per send, gate each launch (not each pair) on it, and report the
  result both with and without launches whose idle CPU at the measured input fell
  below the gate.
- Never fall back to running under a generator.
- With more than two arms, rotate profiles across arms (a Latin square over blocks),
  so that each arm meets each profile equally often. Swapping pairs of profiles
  between halves is not enough.

## Before you speed up a cache's check, count live whether the cache ever hits (TASK-33620.15.38, 2026-11-05)

**Incident.** TASK-33620.15.1 made each Console run start check a kept MCP catalog with `run_catalog_fingerprint` and reuse it while nothing changed; `Tests/UI/test_console_mcp_catalog_reuse.py` pins that reuse and stays green. TASK-33620.15.38's first round then moved that check onto a worker: -1.1 s on high-load first sends, +55 ms on low-load ones, and the owner held it. The continuation put zero-wrap markers on one live launch of origin/dev (`sys.monitoring` PY_START on `run_catalog_fingerprint`, on the cold composition `prepare_console_tools`, on the reuse `install_composition` and on `_keep`). On all three sends the fingerprint ran, then the cold composition; there was no reuse and no keep. A live, non-temporary send freezes its MCP definition ceiling at composition (`mcp_definition_capture == "composition"`). Such a run never reuses (`entry = None`), and its key changes when the ceiling freezes, so it keeps nothing (unless the kill switch is on and nothing is composed). The reuse harness calls `_compose_agent_request_providers(turn_context=None)`, which never has that configuration. So the check that two rounds had measured and optimized decided nothing on any live send.

**Again (2026-11-06).** The pre-merge review named a temporary chat as the one live path left to the fingerprint and its proof, and asked for a paired round there. One marked launch per arm, before any pairing, showed every temporary-chat send running `compose_run_mcp_provider` and its kill-switch read and nothing else: a stock temporary chat's MCP capture is explicitly empty by design (`test_excluded_capture_is_explicitly_empty[ephemeral]`), so it composes no MCP catalog. There was no path to pair; the markers cost two launches instead of a round.

**What to do.** Before you speed up a cache's check, count on the live app how often the cache hits and how often it is kept. Mark the check, the miss path and the hit path with `sys.monitoring` PY_START callbacks (`sys.monitoring.set_local_events` on each function's code object). They wrap nothing, so identity-checked methods stay stock, and they cost a callback per call. `tools/evidence/bd5/R38/kit3/r38timing_impl.py` and `r38markers.py` (session-local scripts) do this. A harness that builds no turn configuration says nothing about which path a live send takes.

## Another session's load generator can start or stop in the middle of your round: count its children and bound each send by its own load1 (TASK-33620.15.38, 2026-11-05)

**Incident.** TASK-33620.15.38's first baseline started its low-load block at load1 5. Within a minute another session's bounded generator (88 busy children) started, and that block's first launch ran at load1 39-81. Had the round gone on, its own generator would have started on top of the other one for the high-load block (about 176 busy children). Later, the paired probe round's low block waited for load1 under 12 while the other session restarted its generator for 25 minutes. Inside one high-load launch, load1 also fell from 106 to 68 between its first and third sends: the other session's generator stopped during that launch, and the round's own generator started only at the next launch's check.

**What to do.**
- Before each launch, count the busy children by the generator's own snippet in `ps` (here `signal.alarm(int(T)+5)`), split into yours and others'.
- When another session already loads the host, stop yours rather than double the load.
- When a low block cannot reach its bound, run the blocks you can (high first) instead of waiting.
- Report each send by load1 at its Enter, not at the launch, and drop sends outside the band's bound, saying how many you dropped. The R38 kit2 orchestrator (`tools/evidence/bd5/R38/kit2/r38orch.py`, a session-local script) does all four.

## Time the changed segment beside Enter-to-POST; running both arms at once evens their load but not the launch-to-launch spread (TASK-33620.15.38, 2026-11-06)

**Incident.** The owner asked that TASK-33620.15.38's first sends reach the provider no later than origin/dev at low load. Its sequential ABBA pairs said different things as the host changed. At load1 10-14 with 20-43 % idle CPU (other sessions' pytest runs), two pairs read +237 and +355 ms. The next block waited 40 minutes at load1 ~30 and 0 % idle, and was aborted. On a quiet host (load1 4-9, idle 54-83 %), five pairs read a median of -60 ms, with the branch lower in 4 of 5. Zero-wrap `sys.monitoring` markers on the segment the change touched (run start's catalog step, from `compose_run_mcp_provider`'s entry to `prepare_console_tools`'s) read 16-28 ms shorter on the branch in every first-send pair of both measured blocks. So the +237 and +355 came from the host, not from the change. A simultaneous driver (`tools/evidence/bd5/R38/kit5/r38simul.py`, session-local) then launched both arms together, typed each prompt into both and pressed Enter in both within milliseconds, alternating the order. It ran six low-load first-send pairs in 9 minutes; the sequential block took 15 minutes for five. Their median was -35 ms (5 of 6 lower). The spread of the paired differences was no smaller: SD 68 ms against 59 ms sequential at low load, and 1,031 ms against 841 ms at load1 ~100. On a quiet host most of the spread is the app's own variance from one launch to the next, and running the arms together does not remove it. The same round's analysis also printed no pairs at all at first: it numbered ABBA units from the first launch that survived banding, and the block's first launch had been dropped.

**What to do.**
- Gate a low-load block on idle CPU at each Enter, as TASK-33620.15.51's entry says, not on load1 alone. Report the idle CPU with the result.
- Time the changed segment with zero-wrap markers (PY_START and PY_RETURN) beside Enter-to-POST. It tells you whether a paired difference can come from the change at all.
- Run the arms simultaneously to halve a round's time or to give both the same load while it drifts. Do not expect it to narrow the interval.
- Number ABBA units from each launch's index in its block (launches 1-2, 3-4, ...), not from the first launch that survived banding.

## Another session's load generator can start the moment yours stops: count busy children before each block (TASK-33620.15.47, 2026-11-05)

**Incident.** TASK-33620.15.47's dev calibration stopped its 88-child generator at 13:31:10, then waited for load1 to fall below 12. After 420 s it was still at 127 and the wait timed out. Another session (TASK-33620.15.38) had started its own 1500 s generator at 13:30:40. Later, the paired round's low-load block waited 7 minutes for quiet for the same reason: that session started a generator a minute after this one stopped. Meanwhile this round's high-load launches had already finished. Running both generators at once would have pushed load1 past 200 and spoiled both sessions' low-load sends.

**What to do.**
- Before a high-load launch, count the busy children (`signal.alarm(int(T)+5)` in the command line) by parent pid. Start your own generator only if fewer than 60 belong to someone else.
- Before a low-load launch, stop yours and open the low-load gate on the generator's processes, as the entry above says: load1 trails a generator's start and stop by minutes.
- When another session already holds the host loaded, run your high-load block on its load and move your low-load block to later. Do not sit waiting for quiet.
- Record load1 and idle CPU at every Enter, and bin each send by those readings, not by the block it ran in.

## A probe that wraps `importlib._bootstrap._find_and_load` cannot call `sys._getframe(1)`: the app dies at startup and the driver waits out its render timeout (TASK-33620.15.53, 2026-11-05)

**Incident.** TASK-33620.15.53's import probe wrapped `_find_and_load` to record each cold module load with its thread, then gained a caller stack (`sys._getframe(1)`) for loads on the main thread. The next launch died at once: an import made from C has no Python frame above the wrapper, and `ValueError: call stack is not deep enough` escaped into the app's own imports. The tmux pane closed with the app, the probe's output file stayed empty, and the orchestrator's driver waited its full 300 s for a first render before moving on. Relaunching with `remain-on-exit` on showed the traceback. An earlier launch of the same kit lost its whole record differently: the evidence directory was relative, and the app runs with its cwd in the profile directory, so the probe's writer thread could not open its file.

**What to do.** In an import hook, walk frames from `sys._getframe(0).f_back` and stop at `None`. Pass the driver an absolute evidence path. When a probed launch never renders, relaunch it once by hand with `tmux -L <name> set-option -g remain-on-exit on` before rerunning the round.

## A start measured without a bytecode cache has second-long interpreter holds an ordinary start does not (TASK-47318, 2026-12-13)

**Incident.** The ADR-408 spike's start profile showed the screen pre-import thread holding the interpreter for 0.86-0.93 s at a stretch, in 4 of 4 runs, and TASK-47318 was filed to shorten it. The spike's worktree had no `__pycache__`, and the agent shells on this machine set `PYTHONDONTWRITEBYTECODE=1`, so every launch compiled every module from source. Compiling `UI/Screens/settings_screen.py` (35,040 lines) is one 994 ms `compile` call, and no yield between imports can split it. Ordinary starts with a bytecode cache, measured in a private profile (15 runs, three conditions), had no hold longer than 58-185 ms after `_ui_ready`. The one start measured without a cache held it 1147.8 ms during the Settings route, and keys typed then waited 1135 and 634 ms.

**What to do.** Before timing a start, check the bytecode cache: remove `PYTHONDONTWRITEBYTECODE` from the launched app's environment, launch once to warm up, and say in the report whether the measured run had a cache. A long hold on a thread that is importing is a compile until shown otherwise: compare it with `compile(source, path, "exec")` timed on the module named in the hold's stack.

## A served-companion send always goes to openai/gpt-4o-mini, whatever the profile's provider (TASK-34100.5.3.2, 2026-11-05)

**Incident.** To check what a phone send through the served mobile companion carries, the live run used a profile whose only provider was a local llama.cpp server started with `--log-prompts-dir`. `POST /api/v1/mobile/conversations/<sid>/messages` answered `202 {"ok": true}`, but the transcript held a system row, "openai is not ready: Missing API key", and llama-server logged nothing. `MobileChatService._build_engine` builds its `ConsoleChatController` with `provider="openai", model="gpt-4o-mini"`; the profile's `[chat_defaults]` provider is never read. A cloud send would have worked, but the request would not have been visible.

**What to do.** Fixed by TASK-34100.5.3.2.2 (2026-11-28): a phone session now starts from the profile's new-Console-session defaults, the same ones a desktop session uses. Since its review round r1, a provider, model or key saved by another process (the desktop app's wizard or Settings) also reaches the next new phone session without restarting `tldw-serve`. To see the exact request a companion send makes, make the real local server the profile's provider: `[chat_defaults] provider = "llama_cpp"` and `[api_settings.llama_cpp] api_url = "http://127.0.0.1:<port>"`, with llama-server's `--log-prompts-dir` on (its jinja template renders the native `tools` into the logged prompt). The old `[api_settings.openai] api_base_url` redirect is now used only when OpenAI is the profile's provider. Drive the API with curl, or with an aiohttp client (`CookieJar(unsafe=True)` for an IP host): `GET /` from loopback logs in and returns the CSRF token in the `chatbook-csrf` meta tag. Send it as `X-Chatbook-CSRF`, with the cookie jar and an `Origin` header, on every POST; the event stream takes subprotocols `csrf.<token>` and `chatbook-v1`. The serve process's httpx `HTTP Request:` lines and its `chat_api_call` "Routing to endpoint" lines list every provider it contacted. At high host load an `lsof` sampler can miss a short HTTPS connection.

## Another session's load bursts last 25 minutes each: check for quiet before every launch, not every batch (TASK-33620.15.41, 2026-11-05)

**Incident.** TASK-33620.15.41's paired first-send rounds (dev 29592ecc9b against the fix, BM25 Only and Hybrid Basic, one launch at a time) began at host load 4. Within minutes another session started 88 `python -I -S -c "...while time.monotonic()<e: x+=1" 1500.0` busy loops, which held the 1-minute load at 105-117 on 14 cores. The batches ran back to back with gaps of a few minutes, three in the first hour. The same dev build's first Automatic BM25 Only send took 10.1 s Enter-to-POST at load 11 and 33.6-36.4 s at load 98-110. The seeded template from the last attempt, kept under `/private/tmp`, had been emptied by the macOS cleaner and had to be rebuilt through the app.

**What to do.** Gate each launch on its own check: no such generator in `ps`, and a 1-minute load below about 8. A check at the start of a batch is not enough, because a burst can start between launches. Record the load at Enter for every launch, and report loaded rounds apart from quiet ones rather than taking a median across them. Keep seeded profile templates outside `/private/tmp`.

## A tick-shared build is paid by its first reader, and a changed fingerprint does not mean a changed build (TASK-36571.1, 2026-11-05)

**Incident.** TASK-36571.1 was filed from component timers that put the
workspace-context build in the projection (about 9 ms of CPU per send
window) and said the Conversations tray push "needs the whole build". On dev
29592ecc9b, per root, the projection paid 27.4 of the 31.6 ms of build wall
per window: it is the first reader in most ticks, and the tick cache
(TASK-22201) charges the build to whoever reads first. Once the projection
read only the label, the tray push paid every tick instead (one launch: 0 in
the projection, all of it in the tray). A census that recorded, per build,
which fingerprint components had changed and which state fields differed
from the previous build showed what the tray push was rebuilding: in a send
window most fingerprint changes were run-status flips (VALIDATING to
STREAMING and on) whose build equalled the one before, and a once-a-second
folder-availability re-read pushed a full rebuild with identical values.

**What to do.** Attribute a shared per-tick cache by tick, not by reader,
and expect its cost to move to the next reader when you remove one. Before
deciding that a fingerprint is too volatile to reuse a build across ticks,
record what the build's output actually does when the fingerprint moves: a
field-level diff of consecutive builds names the inputs worth keying on (the
probe was session-local, a `sys.monitoring` PY_RETURN hook on the fingerprint
and the build).

## A harness's idle cadence is not the app's: count a live idle window before sizing an idle gap (TASK-36571.1, 2026-11-06)

**Incident.** TASK-36571.1's review blocked the branch on the idle Console. The
label and open-flag reads had stopped the folder-availability and saved-rows
re-reads that the base's settings-summary, control-bar and Agent section builds
asked for. The review sized the gap by "the idle summary-sync cadence the
implementer measured live (12-14 per 20 s)". That figure came from the branch's
diagnosis of a test race, in mounted harness runs. In the real app, launched
through the session launcher, a `sys.monitoring` entry counter (no method
replaced) watched 60 s of a truly idle Console after mount. It counted 0 of
those syncs, 0 builds and 0 re-reads, on dev, on the pre-fix head and on the
fix alike. The credential poll's pre-gate skips its sync when nothing changed,
and no other idle timer runs one. The gap was real, but it shows only where an
event-driven sync runs without a build. Over a launch and 3 sends, dev started
21 folder re-reads, the pre-fix head 15 and the fix 20.

**What to do.** Before sizing a gap by an idle cadence, count that cadence in
the live app over a fixed idle window with an entry counter, and say which
harness any cadence you quote came from. Pin the fix in a mounted harness that
calls the sync explicitly, rather than relying on how often the harness happens
to run it.

## A live harness that builds the controller itself misses UI-layer attach steps; keep its evidence out of /tmp (TASK-37653, 2026-11-02)

**Incident.** TASK-37653's first owner-approved live run spent 40 requests and 2 children, and its verifier never started. Every spawn returned `original_reports_not_presented`. The gated harness built its own `ConsoleChatController` and set `controller.app = app`. That was the attach step before PR #3286 moved review presentation into the UI wiring. The Console screen now attaches through `wiring.attach_review_presenter`, which is what installs the original-report presenter. With that one-line change, the second run (50 requests) sealed the verifier and expanded every finding. The run also failed twice before it started:
- macOS's periodic `/tmp` cleanup had deleted the raw history packets the harness re-hashes (23 of 24 history files, 194 of 278 spend-history files);
- a test-fixture signature had changed on dev.

Neither cost spend, because both refusals came before the claim.

**What to do.**
- When a harness constructs product owners directly instead of going through the screen, diff its setup against the screen's attach path at the head under test. Re-run its offline composition there with the same flags the live launch will use, including `--capacity-evidence`; one omitted flag made the offline check look broken.
- Keep run evidence and archives outside `/tmp`. Files left unread for about three days are removed.

## The run projection's cost grows with the chat: pair launch by launch and record the chat length (TASK-36571, 2026-10-30)

**Incident.** TASK-36571's bound (32.6 ms of projection per send window) was
set from an earlier round's figure. Re-measured on dev 7536ac3b87 with
roots-only timers (`sys.monitoring` events on the projection's three entry
points; Anthropic haiku, 160x45, load 2-12), one growing chat per arm, four
sends per launch: the same build's projection rose from 45.5 ms of thread
CPU per window at launch 4 (about 30 messages) to 63.3 ms at launch 13
(about 100), with nothing else changed; the first launch of an earlier
round, in a new chat, had put dev at 40 ms of wall. Launches that also
timed about 70 inner code objects (to rank components) sat 2-20% above their
roots-only neighbours, which is small next to the chat-length drift.

**What to do.** Compare arms launch by launch (interleaved, same message
count in each arm's chat), and report the chat length beside any absolute
per-window figure; an absolute bound measured on a different chat length is
not comparable. Rank components with inner timers, but quote totals from
roots-only launches. `sys.monitoring` local events time identity-checked
methods without replacing them; register PY_UNWIND globally so a raise
does not leave a frame open.
## A live trigger hooked to a function fires at its first call: re-check it after the code under test calls that function more often (TASK-33620.15.18, 2026-10-31)

**Incident.** A probe wrote a trigger file each time the first-send warm-up called
`freeze_long_lived_heap`, and the driver sent a key or click the moment that file
appeared, to land the input in the warm-up's closing freeze. That worked while the
warm-up froze once. A later commit on the same branch made it freeze after every step
(54 calls per launch), and the cell was re-run unchanged on the final head: the file
now appeared at the first step's freeze, 1-8 ms after the window opened and 0.5-1.2 s
before the closing freeze. The control arm's offset was read from the same file after
the launch, so it held the last write, and the control got its input at the closing
freeze's moment instead. The notes reported "key during the closing freeze: -3.4 ms"
for a pair in which neither arm was at the closing freeze and the two were not at the
same moment. A review caught it from the recorded timestamps; re-run with the trigger
keyed to the freeze's label, the cell read -0.2 ms (key) and +3.5 ms (click).

**What to do.** Key a trigger to the event's identity (a label or argument), not to
the function that happens to carry it, and write it once. After every change to the
code under test, check in the probe's own records that each cell's inputs went in
where the cell's name says, before reading its latency.

## An input's arrival on Textual's driver thread comes after the GIL: time it from the injection (TASK-33620.15.18, 2026-10-30)

**Incident.** A probe stamped each key when Textual's driver thread passed it
to `process_message`, and timed latency from there to the next frame. For a key
sent while the first-send warm-up froze the heap, that read 8.3 ms against 7.7 ms
without the warm-up: no effect. Timed from the moment the driver ran
`tmux send-keys` (wall clock, mapped through the probe's start record), the same
pair took 35.3 ms against 12.2 ms. The freeze held the GIL for about 25 ms, and
the driver thread needs the GIL to parse the bytes, so the stamp itself was late.
In 2 of 8 launches the late stamp also fell after the window had closed, so the
key was filed as "outside the window" although it was sent inside it.

**What to do.** Record the injection time in the driver and report injection to
frame as the latency, with injection to driver-thread arrival as its own column
(about 4.5 ms through tmux on an idle host). Decide whether an input landed
inside a window by its injection time, not by the driver thread's stamp.

## A copied app profile is refused at startup: reuse one per arm instead (TASK-33620.15.18, 2026-10-30)

**Incident.** To give every launch the same established profile, a driver copied
a seeded profile (`cp -R`, then `REUSE=1 launch.sh`) before each launch. Every
launch exited at once: the tmux pane closed, the probe recorded only imports up
to `argparse`, and the app's log had nothing new. Run with stderr kept, the app
printed `Recovery required: recovery_scope_uncertain`. The recovery bootstrap
pins each profile file by inode (`Backup_Recovery/bootstrap.py`,
`inode_token`), so a copy reads as a replaced profile.

**What to do.** Do not copy a profile between launches. Seed one profile per arm
with real launches (record any consent, quit with Ctrl+Q, launch once more), then
reuse it, and undo what each measured launch leaves behind (a typed key: send
Backspace and wait for the draft to save before quitting). When a launch's pane
disappears, rerun its command with stderr captured before changing anything else.

## A walk of CPython's frozen generation costs ten times its micro-benchmark in the live app (TASK-33620.15.18, 2026-10-30)

**Incident.** ADR-198 sized the boot points' bookkeeping walk of the frozen set
(`gc.get_freeze_count()`) at about 2 ms per 700K objects. A probe that timed each
call in the running app measured 15-34 ms per walk on an idle host and
160-290 ms at a load average of about 110, with the GIL held throughout. Every
boot point walked once or twice, `_ui_ready`'s on the UI loop, and the first-send
warm-up's walk delayed a key or click sent during it by 21-23 ms before it
reached the app (a click's Library frame by 16-41 ms). The frozen set of a
live app is scattered across a large heap, so each object is a cache miss.

**What to do.** Time collector calls (`get_freeze_count`, `get_objects`,
`collect`) inside the running app before relying on a micro-benchmark's figure,
and prefer counts that touch only the unfrozen generations.

## At high load, the 4 ms samples of a slow, low-CPU callback show where the thread waited, not what cost (TASK-33620.15.21, 2026-10-30)

**Incident.** TASK-33620.15.8 was filed from 4 ms samples taken at load 78-109.
They put 34 samples in `ConsoleChatStore.publish_durable_turn_identity`.

Re-measured at load 99-127 with exact timers on each piece (48 sends), that
method took 0.17-0.25 ms (median), and it held 7 of the 184 samples taken
inside its step.

At that load, samples land wherever the main thread lost the CPU or the GIL:
- A 161 ms callback with 1.6 ms of CPU had all 10 of its samples in
  importlib's `ModuleSpec.parent`.
- A 157 ms post-commit step with 14.8 ms of CPU had 14 of its 18 samples on
  `SimpleQueue.put` inside `ThreadPoolExecutor.submit`. That is the moment the
  loop wakes the prompt-history worker thread.

Code that releases the GIL (SQLite calls, stat calls, handing work to a
thread) collects these waits far more often than pure Python does. For
example, in 3 of 48 sends the trace request's transaction entry held the
step for 44-167 ms on 1.4-2.1 ms of CPU. Those samples sit in storage
admission's `Path.resolve` (`realpath`'s stat calls), which the entry runs
before it issues BEGIN IMMEDIATE; none is on the BEGIN statement. Reading
"the transaction was slow" as SQLite write-lock contention would have sent
the fix to the wrong place. Follow the stack down to the leaf before naming
the wait.

**What to do.**
- On a loaded host, rank suspects with per-site timers that record both wall
  time and thread CPU, and compare the two.
- If a callback's wall time is many times its CPU, its samples show only where
  it waited. Do not file the method they land in as the cost.
- This is the same wait as the TASK-33620.15.1.6 entry below: I/O on the loop
  releases the GIL, then waits to be scheduled again.

You can create the load yourself with a bounded generator: 88 busy
`python -I -S -c` children, each running the snippet below with its run time
as its argument. A parent kills every child on SIGTERM, SIGINT or at its own
deadline (capped at 1500 s), and the round script stops the parent after each
high-load block. (The generator was a session-local script, not in the repo.)

```python
import signal, sys, time
T = float(sys.argv[1])
signal.alarm(int(T) + 5)  # backstop: the default action terminates the child
end = time.monotonic() + T
while time.monotonic() < end:
    pass
```

On the 14-core host, load1 went from 4 to 75 in 70-75 s, and fell back under
12 within 145-175 s of the stop. Record load1 at every Enter, not only when
the round starts.
## A timing relay's port can belong to another agent's relay: check your own log, not the listener (TASK-36610, 2026-10-30)

**Incident.** P10 copied the pf2 kit, moved its relay to 127.0.0.1:8797 and
started it in a detached tmux session. Another agent's relay (P71) had bound
8797 two minutes earlier. P10's relay died on the bind inside its tmux
session, which then exited without a trace. `lsof -iTCP:8797 -sTCP:LISTEN`
still showed a python listener, so the check passed. The diagnostic launch's
provider requests went through P71's relay and into P71's log; P10's relay
log stayed empty, without even its own "listening" line.

**What to do.** After starting a relay, read the first line of its own log
(the pf2 relay writes `listening` there), or match the listener's command
(`ps -o command -p <pid>`) to your own script. Choose a port that no copy of
the kit uses by default.

## A seeded profile copied for each launch is refused as `recovery_scope_uncertain` (TASK-33620.15.19, 2026-10-30)

**Incident.** The paired first-send rounds needed the same seeded profile on
every launch: a note in Library, a conversation whose Library Auto was set to
Automatic, the BM25 Only RAG profile and the downloaded embedding model, all
made once through the real app. The driver restored it before each launch with
`cp -R` of a pristine copy to the same path. The app then exited before the
splash, and the pane closed with it, so nothing showed what had happened. The
same launch command, with the pane kept open, printed `Recovery required:
recovery_scope_uncertain`. The ADR-126 admission registry under
`home/.config/tldw_cli/recovery-bootstrap/` pins each file's inode
(`Backup_Recovery/bootstrap.py`, `inode_token`), and every file in a copy has a
new inode. Deleting the copy's `recovery-bootstrap/` directory let the app
re-enrol the copied data. It started with the seeded chat, note and policy
intact, and all 8 paired launches ran.

**What to do.** To give each launch a fresh copy of a seeded profile, copy the
whole profile, then remove the copy's `home/.config/tldw_cli/recovery-bootstrap/`
by its literal path. Never remove the one in the template or in your own
HOME. When a launched app's tmux pane disappears at once, rerun the same
command with `; echo EXIT=$?; sleep 60` appended before you start guessing.

## A natural-language prompt finds nothing for an Automatic Library send on a fresh profile (TASK-33620.15.19, 2026-10-30)

**Incident.** Two seed sends meant to exercise the Library evidence path came
back "Library: 0 matches · sent without Library evidence", though a note with
the answer was in Library. On the default Hybrid Basic profile the semantic leg
logged `rag_activation_required` (RAG was never activated in the scratch
profile) and its keyword leg matched nothing. After switching to BM25 Only, the
Library's own keyword search still found nothing for "in one short sentence,
who invented the Fresnel lens for lighthouses?", because its FTS query requires
every term (`Library/library_fts_query.py`). The prompt "Fresnel lens
lighthouse keepers", every term of which is in the note, gave "Library: 1
source sent", and the reply cited it as [S1].

**What to do.** To make an Automatic send carry evidence in a scratch profile,
set the RAG profile to BM25 Only (Settings ▸ Domain Defaults ▸ RAG ▸ Profiles ▸
Set active) and send a prompt whose every word is in the note. Read the line
under the sent message, "Library: N sources sent", before taking timings from
the round.

## A margin on a Console transcript row paints a notch that text checks cannot see (TASK-33621.51, 2026-10-29)

**Incident.** The Library outcome line passed two review rounds: every test read
the compositor's `strip.text`, and the live `.txt` captures showed the line
correctly placed under its turn. The third review read the `.ansi` capture and
the PNG instead. The cell left of each line's text was `ESC[2m ESC[49m`, the
terminal's default background, which showed as a white block in the PNG. The
line was inset with `margin-left: 1`. `#console-transcript-surface` layers a
transparent `#console-transcript-background-effect` under the transcript, and a
margin cell is not painted by the row, so it shows that layer. Switching the
inset to padding (same text column) removed the notch.

**What to do.** Inset a Console transcript row with padding, not margin. To test
paint, read each cell's background from the compositor strip
(`strip.crop(x, x + 1)`, then `segment.style.bgcolor`; `None` is the terminal
default), not `strip.text`. Live, read the `.ansi` or look at the `.png`. The
annotations and citation-chip rows also use a left margin; they were not checked
here.

## A `.txt` capture shows the composer's history ghost text as if it were typed (TASK-33621.51, 2026-10-29)

**Incident.** On the live re-check of the Library outcome line, the second prompt
was typed as `Project Zephyr launch codename` and the pane text read
`Project Zephyr launch codename  and launch lead? One short sentence.` (the caret
cell was blinked off in that capture). It looked like the previous draft had
survived the send, so the driver cleared the composer with 80 Backspaces and typed
again; the next capture read `Project Zephyr launch codename▌ and launch lead? …`. The tail is the
composer's history suggestion (TASK-1364: a render-only suffix of the most recent
sent prompt with that prefix, drawn `bright_black` after the caret).
`capture-pane -p` drops the style, so it reads as typed text. Enter sent only the
typed part: the transcript showed `Project Zephyr launch codename`.

**What to do.** Before deciding the composer holds the wrong draft, look for the
caret cell (`▌`; it blinks, so one capture may not show it). Text after the caret,
when you typed at the end, is ghost text. Confirm it in the `.ansi` capture (a
bright-black run) or by the message the transcript shows after the send, not by
the `.txt` row.
## A boot-bundle-only capture script cannot drive a lazy-CSS screen (TASK-33910.4 B2b Task 12, 2026-10-29)

**Incident.** B2b's screenshot capture script loaded only the boot CSS bundle.
Roleplay's rules load lazily (`screen_feature_roleplay.tcss`), so the toolbar it
drove was laid out by the defaults: the scripted `+ New` click landed on the
conversations ListView under it, and the captures showed the wrong thing until
the script loaded the feature sheet too.

**What to do.** A capture or probe script that drives a screen must load the
same sheets the app loads for it, lazy ones included, before it clicks by
coordinates or reads geometry. Check one known region (a button's `region`)
against the app's own layout before trusting a scripted click.

## `tmux paste-buffer` turns line feeds into carriage returns unless you pass `-r` (TASK-37870, 2026-10-30)

**Incident.** To show live that a paste starting with a line break could not be
expanded from the keyboard, the driver pasted "\n" plus four log lines with
`tmux load-buffer` and `paste-buffer -p`. The chip read "Pasted text | 157
characters" on the caret's own row, with no break row above it, and Left then Enter
asked to expand it -- the opposite of the defect being shown. tmux had replaced every
LF with CR, and the composer does not draw a leading CR outside its chip. Pasted again
with `paste-buffer -p -r`, the chip sat on its own row under the caret, and Left then
Enter sent the message, as the defect says.

**What to do.** Paste with `tmux paste-buffer -p -r` (bracketed, line feeds kept)
whenever line breaks matter, and check in the capture that the paste rendered the way
the scenario needs before reading any result from it.

## Text typed after a Console window closes can run as message shortcuts (TASK-33620.8, 2026-10-29)

**Incident.** In the first TASK-33620.8 live round, the Cited sources window was
closed with its Close button and a follow-up was typed with `tmux send-keys -l`.
Focus had gone back to the assistant message, not the composer, so the letters
ran as message actions. The cited reply was regenerated without its evidence
(the new reply said it had no information), an Edit Message window opened, and
the Trace view opened. Nothing was sent as a follow-up, and the round had to be
redone on a fresh profile.

**What to do.** After any modal closes, click the composer (or check in a
capture that it holds focus) before typing. When a round goes wrong after a
close, look for a regenerated or edited message before blaming the change under
test.

## A fresh live profile cannot send images on gpt-4.1-mini: mark vision in the profile before an image round (TASK-33621.11, 2026-10-30)

**Incident.** To reproduce an image-hint false fact live, the plan was to send a
real image on OpenAI gpt-4.1-mini (vision-capable in the shipped
`DEFAULT_MODEL_PATTERNS`) and then inject a 401. Staging the PNG instead showed
"Send blocked — choose a model to continue", and the app log read "No capability
information found for openai/gpt-4.1-mini, using defaults". The app writes its own
default `[model_capabilities.patterns]` into the profile's config.toml on boot.
That template's OpenAI list has no gpt-4.1 pattern, and a config pattern list
replaces the shipped one (filed as TASK-38332). claude-haiku-4-5 is blocked the
same way (TASK-37031).

**What to do.** For an image round, launch once and quit. Then append
`[model_capabilities.models."<model>"]` with `vision = true` to the profile's
config.toml and relaunch with `REUSE=1`. Send one image through a minimal turn and
confirm the model actually describes it before you inject the failure. A real
image-content 400 is easy to get without a proxy mode: OpenAI rejects a PNG
truncated to its first 60 bytes with "You uploaded an unsupported image" (status
400).
## A real model download in a live run can fill the shared disk through swap (TASK-33621.21, 2026-10-30)

**Incident.** To prove the speech-model download worked in the app, a live run
pressed Dictate against the real Hugging Face hub. With hf_xet the 2.4 GB file's
`.incomplete` stayed at 0 bytes while the app's RSS grew from 1.1 to 1.7 GB in
70 s; free disk on the shared volume fell from 11 GB to 1.2 GB as macOS grew swap
to 9.4 GB. The profile itself held only 13 MB. Killing the app stopped the slide.
The plain-HTTP rerun streamed into the cache file instead (52 -> 178 MB in 4 s),
which is what the progress chip needs.

**What to do.** Before a live download, read `df -h` and `sysctl vm.swapusage`, and
poll them every few seconds while it runs; stop at a fixed byte budget and delete
the profile's cache by literal path. "Cancel" in the app does not stop a model
load already running, so kill the app. Prove failure paths with a loopback host
instead: an unreachable port fails fast, and a listener that accepts and never
answers keeps the load "preparing" long enough to observe bounds and labels.

## A toast that lands under another toast can be unreadable at 80x24 while every capture looks fine (TASK-33621.21, 2026-10-30)

**Incident.** The dictation failure toast passed two rounds of live evidence,
80x24 included. Those 80x24 captures were all of the 120 s stall path, where
the first-run "Preparing the speech model…" detail toast (5 s) had long
expired. On the fast path (an unreachable model host, about 1.5 s) the failure
lands while the detail is still up; the two do not fit in 24 rows, so the
failure showed only "Dictation failed: The" and its first line. Polling the
pane every 0.25 s measured the whole message, next step included, on screen
for about 1 s before both toasts timed out. A 10 s failure timeout gave about
6 s.

**What to do.** When a flow shows an information toast and then an error, check
the fast error path at the smallest size, not only the slow one. One capture
cannot tell you how long text is readable: poll `capture-pane` every 0.25 s and
count the captures that contain the last sentence of the message.
## A cancel refusal does not prove rendering continues (TASK-33621.50, PR3333, 2026-11-01)

**Incident.** The 2026-10-30 MiniMax recordings include an early accepted
DELETE, a 43 s current-status refusal followed by a billed clip, the same
400/code2013/current-status refusal on an already-cancelled task, and a
200/action=deleted on a succeeded task. PR3333 originally inferred continued
rendering from every refusal and treated deletion as unknown running state.
The independent review caught both unsupported claims; recorded-response
replay through real fetch_json reproduces them without another paid request.

**What to do.** Distinguish prospective late-render billing risk from what a
response proves. A current-status refusal leaves state/billing uncertain;
action=deleted proves terminal record deletion without proving success or a
charge. Carry both through typed outcomes and user rows, and log fixed labels
and closed codes rather than vendor messages. Consult the primary status/action
table at https://platform.minimax.io/docs/api-reference/video-generation-v2-delete.
Replay qualifies parsing and request/control flow, not live billing or latency.

## A contrast capture taken under an open modal measures the dimmed backdrop (TASK-33626.1, 2026-10-29)

**Incident.** The first live capture of the Console header on the branch measured
the new "Off" state word at #2F3031 on #151719, 1.36:1, and every other header run
just as low. Nothing was wrong with the word: on dev 3efe8476ce a `ready`-mode launch
opens the "Check model lists online?" consent over the Console after the header has
painted, and a modal's backdrop dims every cell behind it. After Esc the same word
measured #A7ABAF on #242F38, 5.91:1.

**What to do.** Before measuring anything from a capture, check that the screen you
are measuring is on top: look at the PNG, or grep the `.txt` for a dialog title.
Dismiss first-run and catalog dialogs after the app renders, then capture. A uniformly
low ratio across unrelated widgets points at a backdrop, not at your change.

## Queued geometry callbacks can outlive layout during shutdown (TASK-35582, 2026-10-29)

**Incident.** PR3286 Windows GGUF CI timed out in Console reconciliation. A bounded native trace showed142s closing with136s on the owning thread; the earlier suspicion of timer cancellation starvation did not explain that first boundary. `LifecycleMixin._shutdown` set Textual's exit fence before draining owners. Textual stopped layout timer callbacks, but post-refresh callbacks still ran and retried geometry that could no longer settle. Wrapped/native tests queued work while attached, then held the real owner drain: both entered geometry after exit. Guarding the shared queued consumer with public `is_attached` stopped that execution while existing layout controls passed.

**What to do.** During shutdown, mounted/current widgets are not proof that layout can progress. Check the consumer's live attachment state, including callbacks queued before exit; preserve owner drain ordering. Separate native elapsed/CPU evidence from a portable reproduction of the causal callback boundary.
## A live Compact now on a short chat fails before it tests anything (TASK-33621.29, 2026-10-29)

**Incident.** Three live rounds checked captured sends after Compact now. The second used five "Reply with exactly: N" exchanges and the default Summary response max (1024). Compact now answered "Compaction failed and nothing changed: no summary of the older turns would both fit under the chat's target size and make it smaller", so the round never reached the send it existed to check; pressing the button again gave the same message. The third round got the same message after lowering Summary response max to 120. It succeeded only after two ~150-word exchanges raised the tab's "Next request" to 473 tokens: "Conversation memory updated", 473 → 338 tokens.

**What to do.** Before a live compaction check, give the chat more older-turn text than a summary can be. Set Chat settings ▸ Context and memory ▸ Summary response max to about 120 and send a couple of long replies first; a few hundred "Next request" tokens was enough. That failure message means the fixture is too small. It says nothing about the code under test.

## A modal can expose a character launch that bypassed workspace alignment (TASK-37600, 2026-10-29)

**Incident.** The Pixel Migu report combined a provider change with a jump to an
older chat after model Apply. A controlled probe showed that Apply updated the
correct character session; the subsequent resume reconciled its global scope
against a registry still pointing at the source's named workspace. Resume alone
also reproduced the jump. Real served-app UAT after routing both character
launches through the existing alignment seam retained the same session through
Apply, backdrop cancellation, and an HTTP-backed reply.

**Practice.** Check the originating session's committed settings separately from
the session selected after a dialog closes. A correct visible model label also
does not prove character-launch inputs: a second probe reproduced stale vLLM
control mirrors overriding both saved llama.cpp defaults and the active chat.
Evidence: `Docs/superpowers/qa/2026-10-29-character-chat-selection/`.

## A trace reservation that fails mid-send can be provoked live with a held SQLite write lock (TASK-33621.6, 2026-10-29)

**Incident.** The finding needed a provider 429 followed by a retry whose
trace reservation fails. The review proxy's `429` mode gives the first half;
dev no longer refuses the retry on its own (TASK-34368). Holding a write lock
on the profile's `tldw_chatbook_ChaChaNotes.db` from a `sqlite3` shell
(`BEGIN EXCLUSIVE;`, taken the moment the app log shows the first
`phase=provider_entry status=entered`) made the retry's `BEGIN IMMEDIATE` wait
out the 15 s busy timeout and fail (`phase=trace_reservation ... status=failed`,
`sqlite_code=5`), which reproduced the card, the refused Cancel and the false
unknown-delivery panel on dev, with exactly one POST in the proxy log. Three
things cost a round each: tmux `send-keys` ate the trailing `;` as its own
command separator (send `'BEGIN EXCLUSIVE\;'`); the failed stage line puts
other fields between `phase=` and `status=`, so a grep for
`phase=trace_reservation status=failed` never matched and the lock stayed
held until the loop timed out; and a click on **Retry anyway** that "did
nothing" was a disabled button (every composer send records
`evidence_reconstructable=false`; filed TASK-33621.70), visible only as a
`ui_action status=not_dispatched` line in the log.

**What to do.** To fail a write-path step live, hold a real lock from a
second connection and release it (`COMMIT`) as soon as the failure is logged,
before the app's own retries or maintenance pile up behind it. Match log
fields independently (`grep phase=X | grep status=failed`). When a click does
nothing, read the log's `ui_action` status before suspecting coordinates.

**Second incident (review round, same day).** A bash loop polling the log every
0.2 s and typing into the `sqlite3` shell over tmux took the lock 1.8 s after
the send, by which time the proxy's fast 429 and the 1 s retry backoff had
already let both retries reserve and POST (three 429s, no card); and
`send-keys -l 'BEGIN EXCLUSIVE;'` still lost the `;`, leaving the shell at a
`...>` continuation prompt holding nothing. A stdlib-only Python holder (no
app imports) that tails the log every 20 ms, opens its own connection and runs
`BEGIN EXCLUSIVE` on the first `provider_entry`/`entered` line, then `COMMIT`s
on the `trace_reservation`/`failed` line, caught the window first time. Run
it in its own tmux session so the send keystroke is not blocked behind it.

## A native terminal launched by automation can inherit TERM=dumb (TASK-40260, 2026-10-28)

**Incident.** The Windows resize investigation initially launched its native Logs probe through an executor exporting `TERM=dumb`. Both output streams were real TTYs and `os.get_terminal_size` reported 120x36, but Rich's dumb-terminal fallback initialized Textual at 80x25. That extra starting gap obscured verification of the actual defect: Textual 8.2.8 omitted `ENABLE_WINDOW_INPUT`, so subsequent Windows resize events were discarded. Removing only the automation's `TERM=dumb` override in the QA launcher produced matching 98x42 initial panes. Resizing the same Terminal window to 135x68 left stock Textual at 98x42 while the fixed driver filled 135x68, confirmed visually by the user and by independent OS/app/layout traces in `qa/windows-terminal-resize-2026-10-28/`.

**What to do.** Record terminal environment, actual output TTY status, OS dimensions, and settled widget regions separately. A native process alone does not establish a faithful terminal environment. Remove an automation-only dumb-terminal override in the probe; do not change application layout to compensate for it. When automation cannot target Terminal windows, user-operated resize gestures plus native traces still test the real driver; Pilot does not.

## Freeze native ancestor permissions during recovery verification (TASK-37269, 2026-10-28)

**Incident.** A combined Windows recovery/portable run passed 325 cases before
one source-census refusal and 35 subsequent fixture setup errors. Native mode
inspection found the managed worktree ancestor had changed from safe metadata
to shared-writable 0766 during root-file edits; the output/test directories
remained private. The guard correctly refused the newly unsafe ancestor.

**What to do.** Finish filesystem edits before native verification, qualify the
entire ancestor chain and keep it stable during the run. Restrict only the
task-owned worktree/test roots when needed. A changed sandbox write grant is a
real security precondition failure, not grounds to bypass the guard or count an
interrupted test run as passing.

## A native build-tree launch does not qualify a packaged executable location (TASK-37205, 2026-10-28)

**Incident.** The modified WezTerm GUI passed a real deep-Unicode Data/socket
probe from its build directory, but the exact extracted bundle fast-failed
0xC0000409 before Python startup. Identical payloads at short ASCII and Unicode
executable paths worked; a 168-character ASCII path failed. Removing only the
pinned optional ConPTY DLL made that same long path work. Omitting its paired
OpenConsole host also passed, selecting WezTerm's existing system ConPTY fallback.
Changing Lua renderer, child command or Data root did not resolve the failure.
Evidence: output/wezterm-build/packaging-crash/ location and ConPTY A/B records.

**What to do.** Exercise the exact shipped launcher and executable location, in
addition to the data location. Keep native helpers in the A/B matrix. A successful
build-tree process and byte-identical packaged binaries cannot establish that a
native helper tolerates the final extraction path.

The subsequent actual relocation GUI held an NVIDIA GLCache file open beneath
Data/home/AppData/Local, and the conservative source reader refused its read.
The layout census already excluded that volatile subtree, but acquisition still
read it. Applying the same exact nested transient roots at acquisition fixed the
boundary mismatch. New checks prove cache contents are never read/copied while
ordinary siblings remain visible and a junction at the excluded root refuses.

## A bundled-runtime path probe does not establish portable relocation (TASK-37205, 2026-10-28)

**Incident.** The Windows WezTerm spike loaded its installed wheel, found all 93
migrations and persisted a real Chatbook note with every default application path
under its private Data directory. Copying the closed bundle to a path containing
spaces and Unicode then refused startup with `recovery_scope_uncertain`:
recovery-bootstrap ancestry deliberately pins absolute paths and native file
identities. In the live terminal, WezTerm also published its IPC socket under the
real Windows user's `.local/share/wezterm` despite process-local HOME/USERPROFILE
overrides; its Rust known-folder API does not follow those environment variables.

**What to do.** Test the installed terminal's actual process environment and pane,
then reopen real application data after relocation before claiming portability.
Keep the recovery refusal intact: a launcher must not delete/rewrite identity
receipts to make a copied profile start. Track application data and terminal
runtime artifacts separately in evidence, and state both limitations explicitly.
The spike uses a location marker to explain the refusal before opening moved data.

## On a loaded host, one blocking read left on the UI loop still costs 100+ ms: move it, do not just count it (TASK-33620.15.1.6, 2026-10-27)

**Incident.** Each Console Environment refresh made two or three Change
Review consent reads (one SQLite SELECT each, median 2 ms) on the UI loop.
The first fix cut that to one read per refresh, which is what the task's
first criterion asked for. Live at load 36-47 on 14 cores, that one read
still held a rail open 104.5 ms and two poll ticks 145-146 ms, with only
2-14 ms of thread CPU: the thread released the GIL for the query and then
waited to be scheduled again. Moving the read onto a worker took the rail
open to 0.3 ms and every Environment callback under 8 ms at load 29-41
(16 rail opens, 10 run completions, 26 polls).

**What to do.** When a UI-loop hold is I/O (a query, a stat, a subprocess
wait), judge a fix by its worst case on a loaded host, not by how many
calls it removed: under oversubscription the wait to get the CPU back is
the cost, and it does not shrink with the count. Move the call off the loop
when the criterion is a ceiling; keep a read on the loop only where its
answer is needed before the callback returns (here, the Refresh press's
acknowledgment), and say so.

## A live driver that types straight after Enter gets every send refused: count provider requests first (TASK-33620.15.24, 2026-10-27)

**Incident.** To land the 30-second scheduler tick on a Console send, the
driver pressed Enter just before each predicted tick and then typed the next
prompt at once. Two base launches (10 sends) produced zero provider requests:
every turn ended `Console runtime turn ended with exception_type=RecoveryRequired`,
the transcript stayed "No messages yet", and the composer kept the unsent text
with the new typing appended. The tick numbers from those launches looked
normal, so nothing on the probe side flagged that the windows held no send at
all. Three single-launch controls on the same build separated the cause: a 3 s
pause after Enter reached the provider 4/4, a 12 s pause between typing and
Enter 3/3, typing straight after Enter 1/5. The earlier pf2 driver waited 9.5 s
after each Enter and never hit it. Filed as TASK-33620.15.25.

**What to do.** Before you read any timing from a send-driving round, count
the provider requests (a probe `post` record, or the timing relay's log)
against the Enters, and treat a mismatch as a broken round. Leave a pause after
Enter unless typing during the send is what you are measuring.

**Fixed since (TASK-33620.15.25, 2026-11-21).** On dev dc371f0842 the same
eager typing (first key at once, then one every 0.15 s) reached the provider
5 of 5, and each round left only the new text in the composer. The refusal no
longer explains a missing POST, but counting POSTs against Enters is still the
check that tells you a round is broken.

## A per-round count of long callbacks is mostly boot: count per window around the trigger (TASK-33620.15.1.4, 2026-10-27)

**Incident.** TASK-33620.15.1.4 was filed from live rounds that "still
logged 11-14 UI-loop callbacks of 100 ms or more per round (up to 666 ms)"
at Inspect-rail open and run completion, described as MessagePump and
run_app tasks. Re-measured on origin/dev 3be493413a with the same set-up
(235x52, haiku, the rail opened mid-reply, four sends per launch, load
5-8), each launch had 12-13 such callbacks, and 7-10 of them ran before the
first send: the Console's compose (run_app, 575-705 ms), the ChatScreen and
composer mounts (MessagePump, 109-370 ms) and deferred start-up work. Only
1-3 per launch fell within a second of a rail open or 3 s of a completion,
and those were Textual screen-update timers with a generation-2 pass
inside, plus the edge focus cue's restyle. The task's one lead, the Next
Send preview building the turn configuration twice, was not on the
rail-open path at all: that factory belongs to the Conversation Inspector
modal (cost chip, Ctrl+Shift+P).

**What to do.** Have the probe record the trigger itself (the key event, a
run-completion hook) and count long callbacks in a window around each one,
with boot reported on its own line. Before following a lead, find its
callers.

## A full shared disk stops every tool call, and the apps you launched keep running (TASK-33620.15.1.4, 2026-10-27)

**Incident.** Mid-round, the host's data volume reached 197 MB free (other
sessions' 431 worktrees, about 1.2 GB each). Every Bash call then failed
before it ran (ENOSPC on the harness's own output file), the round's driver
died on a screenshot write, and its launched app kept running in tmux with
nobody driving it. Only the Monitor tool still ran commands, which was
enough to kill the app and measure the disk.

**What to do.** Check `df -m /System/Volumes/Data` before a live round. A
live arm needs only the package: `git archive <rev> tldw_chatbook | tar -x`
into a scratch directory under `.worktrees/` is 104 MB against 1.2 GB for a
worktree, and `launch.sh` runs it the same way (`APP_WT=<dir>`). Precompile
it (`python -m compileall`, which imports nothing) so its first launch does
not pay the compile that the other arm's cache already holds.

## Two probe import hooks that each search the rest of `sys.meta_path` recurse into each other (TASK-35961, 2026-10-27)

**Incident.** A live probe for the Console's Character check and poll tick added a `sys.meta_path` finder that, for four Console modules, searched the other finders for the real spec and wrapped its `exec_module`. It ran beside the pf2 kit, whose finder does the same. Each finder called the other for the same module name, and the app died at the splash with `RecursionError` raised in the probe's `find_spec` while `chat_screen` imported (`event=unhandled_exception ... raise_module=p35hooks` in the profile's `tldw_cli_app.log`). The tmux pane closed with the app, so the only trace was that log.

**What to do.** Give a probe's finder a per-name re-entry guard (return None while it is already resolving that name), so a second finder that calls back into it falls through to the real one. When a probed launch's tmux server disappears, read the profile's `tldw_cli_app.log` before relaunching.

## On a quiet host, 4 ms stack samples cannot rank the parts of a 20 ms callback: time the suspects (TASK-33620.15.8, 2026-10-23)

**Incident.** TASK-33620.15.8 was filed from samples taken at load averages of
78-109, where run start's longest callback ran 160-700 ms wall and collected
dozens of 4 ms samples. Re-measured at a load of 4-7, the same callback was
16-23 ms and collected one to three samples, each in a different function
(`_sync_interaction_classes` 1, `_build_durable_trace_request` 1,
`default_prompt_history_path` 1): nothing could be ranked. The rebuilt probe
then wrapped about 30 named methods with `perf_counter`/`thread_time` timers,
recorded only on the main thread inside a timed callback and keyed by its
sequence number. Over 17 sends that ranked them at once: of a 19 ms callback,
the composer's `load_draft("")` took 11-16 ms, `App.update_styles` 13 ms of
that, and one class change 10 ms, because Textual restyles the node's whole
26-node subtree for a class two rules use.

**What to do.** Use samples to find suspects and exact timers to rank them.
Have the probe wrap the suspects on their class from its writer thread once
each module is imported, record inclusive wall and CPU per call, and report
them per callback. When a host is quiet and the callbacks are under about
30 ms, do not attribute from samples alone.

## Two drivers that launch the same tmux names kill each other's apps (TASK-33620.15.8, 2026-10-23)

**Incident.** A paired round was stopped with `pkill -f "rs8/drive.py"`, and a
new round was started under the same names. The driver had been started as
`python drive.py ...` from inside `rs8/`, so its command line did not contain
`rs8/`; the pattern matched nothing and the old driver kept running.
`launch.sh` kills any tmux server with the name it is given and deletes that
profile, so each driver's next launch killed the other's apps mid-send. Both
arms' apps vanished between two log lines, and the driver waited out its
120 s idle timeout on a dead server. Both rounds had to be discarded.

**What to do.** After stopping a driver, check with `pgrep -fl drive.py` (or
`ps`) that it is gone before you start another. Give every round its own
launch-name prefix, so two drivers can never share a tmux server or a
profile. When an app disappears mid-round, look for another launch of its
name before suspecting a crash.

## A probe that wraps an identity-checked method measures its fallback (TASK-33620.15.4, 2026-10-23)

**Incident.** A live `sitecustomize` probe timed the Console's settings
summary by replacing `ConsoleChatController.context_control_inputs` on the
class with a timing wrapper. `read_context_presentation_inputs` checks that
method by identity (`_CONTEXT_DISPLAY_CALLBACKS`, captured when the module
loads). It found a non-original binding and took its fallback: the
synchronous `context_control_inputs`, run inside the eager start of a
Textual worker, on the UI loop. The first sampled round showed the global
context-policy read and storage admission in 31% of the projection's
samples. The unprobed app does not do this: with the wrapper removed, the
same read ran on a worker thread. `ChatScreen._build_console_inspector_state`
is checked the same way (the pending display's readers).

**What to do.** Before a probe replaces a method, search for its name in
the code's identity tables (`__code__ is`, `_CALLBACKS`, `_methods_current`,
`_READERS`). Leave those methods alone and time their callers instead, or
observe them with `threading.setprofile_all_threads` and a code-object
match, as the suite's tests do. If a profile shows work that the code
review says runs elsewhere, suspect the probe first.

## A profile reused across launches can carry one arm's history into the next round (TASK-33620.15.14, 2026-10-20)

**Incident.** Paired rounds typed a 29-character prompt 0.5 s after the
Console's first frame, each arm on its own profile reused from launch to
launch. The prompt landed in 18 of 22 origin/dev launches and 7 of 22 branch
launches, which read as a branch regression in first keystrokes. It was not.
Keys typed before the composer's first focus (the nav bar's Home button holds
it until an idle-time restore, 0.1-2.5 s after the first frame) are dropped on
both arms (TASK-33620.15.17), and an arm whose prompt had landed carried a
restored draft into its later launches while the other did not. On a fresh
seeded profile per launch the arms matched: 7 of 10 each.

**What to do.** For a boot-time measurement, give every launch a fresh
profile: write its `config.toml` (with any consent the run needs) into
`uxrev/profiles/<name>/` and start it with `REUSE=1 launch.sh`, which keeps a
config it finds. If an arm difference grows round after round, look for state
the measurement itself leaves behind. And before typing into a just-launched
Console, wait for the composer to hold focus, or record where the keys went.

## A probe thread that polls `sys.modules` can catch a module mid-import and die unseen (TASK-33620.15.5, 2026-10-19)

**Incident.** The probe-free arm of the run-start latency rounds timed each
provider call from a `sitecustomize` daemon thread. The thread polled
`sys.modules.get("requests.sessions")`, then wrapped `Session.send`. In 2 of
8 launches no timing file appeared at all, although each app's log showed
`provider_entry` and every reply arrived. Another thread was still executing
`requests.sessions` when the poll found it, so `mod.Session` raised
`AttributeError` and the thread died without a word. Once the poll waited
for the class itself, all 6 later launches recorded. Earlier the same day a
whole round recorded nothing for a different reason: the output path went in
as a relative environment variable, and `launch.sh` starts the app in its
profile directory, so the path resolved there.

**What to do.** In a probe thread, wait for the attribute you will patch
(`getattr(mod, "Session", None)`), not for the module's key, and write a
patch failure to the probe's output instead of letting the thread die. Pass
output paths as absolute paths. Before you analyse a round, count each
launch's records and rerun the launches that have none. Otherwise the
analysis silently drops those pairs.

## On a loaded host, count blocking callbacks by thread CPU as well as wall time (TASK-33620.15.3, 2026-10-19)

**Incident.** The idle heap re-freeze was measured live with 16 ABBA-interleaved
send pairs against origin/dev while other sessions held the 14-core host at a
load average of 70-100. Every send window (Enter to the provider call) took
7-20 s, against a median of 1.5 s in the 2026-10-10 profiling round. The
task's criterion, sends with a UI-loop callback of 100 ms or more, read 16/16
on both arms by wall time: a runnable thread waited for a core several times
longer than it ran, so every send crossed the threshold whatever the change
did. The probe also recorded each callback's `time.thread_time()`. By CPU the
count was 13/16 on dev against 1/16 on the branch, and the longest callback
fell from a median of 118 to 69 ms of CPU (fix lower in 14/16 pairs).

**What to do.** Have a live probe record thread CPU next to wall time for every
callback and collection it times: `time.thread_time()` around `Handle._run`,
and in the `gc.callbacks` start/stop pair. Report both. When both arms cross
a wall-clock threshold on every send, the count is saturated and says nothing
about the change. Interleave the launches (ABBA) so the load drift falls on
both arms, and do not compare absolute numbers with a round taken at another
load.

## On a loaded host, judge "longest loop callback" by its thread CPU, not its wall time (TASK-33620.15.6, 2026-10-19)

**Incident.** TASK-33620.15.6's acceptance criteria say the fix must not lengthen the longest UI-loop callback. Its paired live sends ran while other sessions held the host's load average between 50 and 100. The probe recorded wall time for main-thread asyncio callbacks of 10 ms or more. After round 1 (8 sends per arm) the branch looked worse: its longest-callback median was 488 ms against dev's 325, and it lost all 8 pairs. The probe was then changed to also record `time.thread_time()` around each callback, and to label each one with its Textual timer callback, worker name or await chain. That showed callbacks running 5 to 10 times longer in wall time than in CPU. The longest callback was the screen-update timer on both arms, and gen-2 GC dominated it. Over 24 sends with CPU recorded, the longest callback's loop CPU had a mean of 86.6 ms on dev and 86.8 ms on the branch. The wall mean (576 against 643 ms) was set by a few load outliers.

**What to do.** When a live criterion is about loop callbacks, record each callback's thread CPU and an attributable label alongside its wall time. Compare paired arms on CPU before you accept or reject a regression on wall time. Take `uptime` with every round and report it next to the numbers.

## A per-send-window count of timer-driven work measures the host's load too (TASK-33620.15.6, 2026-10-20)

**Incident.** TASK-33620.15.6's AC #2 asked for about 15 SQLite helper starts or fewer per Console send window, about 2 of them from the Character scope check. On 2026-10-19 the paired live rounds ran at load averages of 50 to 100: windows lasted 7.4 s instead of the 1.6 s the task was filed at, and the branch measured 21.2 starts per window, 5.2 of them Character. The task was written up as not meeting #2 and waiting on an owner decision to restate it. The next day, at load averages of 20 to 36, the same code on a rebased head measured 14.4 and 2.2 per window (dev 16.0 and 3.0), over 2.2 s windows. The Character check runs on a 1 s cadence during a run, so its count grows with the window, while the per-send one-shot starts do not.

**What to do.** When a live criterion counts timer-driven work per window, report the window length and the rate per second next to the count, and take `uptime` with every round. If windows are much longer than the length the criterion was written against, re-measure when the host is quieter before calling the criterion unmet or asking for it to be restated.
## Private profiles do not isolate a shared source checkout (TASK-35613, 2026-10-19)

**Incident.** While PR #3166's config/CSS follow-up was adding regressions, another
task rebased the same checkout. HEAD moved to an earlier replayed commit and later
test/harness files disappeared between reads and edits. Private test-data profiles
did not protect the source tree. The follow-up moved to a managed worktree at the
verified head, reconstructed only its own changes, and later rebased onto the
published result without changing the other checkout's rebase state.

**What to do.** Use an isolated checkout for a long profiling/fix cycle when another
task may update the branch. Pin original-code controls and record source hashes;
after a concurrent integration, distinguish earlier A/B measurements from final
combined-code validation. Never abort someone else's rebase to recover a benchmark.

## Runtime detachment must not reopen late read admission (TASK-34406.28, 2026-10-18)

**Incident.** The browser Quit repair passed74 targeted checks, but two added controls actually drained and detached the runtime during approved cleanup and then triggered cache/flat refresh. Each made two original queries: `runtime is not None and runtime._disposed` became false after detachment while the screen was still running. The final76-case repair retains that check and also reads the same App's existing permanent shutdown flag; one new strict live Enter/response/Quit validation passes without extra shutdown errors.

**What to do.** Test the owner-removal transition as well as disposal. Keep terminal admission closed with an existing longer-lived fence, while preserving ordinary missing-owner dispatch before shutdown and the issued callback's original source/refusal/physical-retirement checks. Do not silence refusal logs to qualify the packet.

## A truncated diagnostic dump does not identify the crashing routine (TASK-35612, 2026-10-19)

**Incident.** A Windows performance run ended halfway through its first timed
`faulthandler` dump, while printing a storage worker's frame. The shell wrapper
discarded the native exit code; six later storage-free timer/synchronous stress
runs all exited zero. A CPython timer race was plausible, but neither the last
printed frame nor those successful repeats established the original cause.

**What to do.** Retain partial evidence and exact subprocess exit receipts before
throwing from a runner. Separate diagnostic machinery from application behavior;
never bypass storage checks based on the last sampled frame. This probe moved
periodic dumping to a Python thread while retaining synchronous timeout dumps;
an indefinite GIL-held hang now needs an external debugger. Record that tradeoff
and keep unreproduced causes explicitly unresolved.

## `tmux send-keys M-1` types a character into the composer (TASK-33620.15.2, 2026-10-09)

**Incident.** To switch Console tabs live (Alt+1, Alt+2), `tmux -L <name>
send-keys M-1` was sent to a launch.sh session. The tab did not change; the
composer showed "¡". (The recipe already warns that Ctrl+digit cannot be
sent; Alt+digit cannot be relied on either.) The stray character then had
to be cleared before the run could start.

**What to do.** Switch tabs by clicking the tab labels with the SGR mouse
sequences from the recipe. Take the column from the `.txt` capture with a
character index (Python `str.index`), not awk, which counts the box-drawing
characters as several bytes. Capture after the switch and check the
`Conversation | <title>` header before typing.

## A stack sampler that holds frames breaks SQLite commits in the app it samples (TASK-33620.15, 2026-10-05)

**Incident.** To see what worker threads did during a send, a `sitecustomize`
sampler took `sys._current_frames()` for every thread every 4 ms and built
each stack's text while it held those frames. Twelve seconds after launch, the
app's log showed `cannot commit transaction - SQL statements in progress` on
three threads, plus failed WAL checkpoints, and every send then said "your
conversation database could not be opened". No other run of the same build
showed the error. A held frame keeps its locals alive after the function
returns, including an unfinished cursor, and SQLite refuses to commit while
that statement is open. Main-thread-only samplers of the same build ran clean.

**What to do.** In a sampler, copy only `f_code` objects (they hold no
locals) while walking a stack, drop every frame reference before you format
anything, and sample other threads only when you need them. If the app logs a
database error that no other run of the build shows, suspect the sampler
before the code under test.

## A quit that "never exits" is a join: dump threads after Quit and read the main thread first (TASK-33666, 2026-10-10)

**Incident.** TASK-33666 was filed as "the process never exits" after Quit
during a hung reply. A scratch `sitecustomize` registered
`faulthandler.register(SIGUSR1, all_threads=True)` (it holds no frames, unlike
the sampler above), and the app was dumped 8 s and 30 s after confirming Quit.
The main thread was in `asyncio/runners.py close` → `shutdown_default_executor`;
a helper thread, `_do_shutdown`, was in `ThreadPoolExecutor.shutdown` → `join`;
and the joined worker was the reply's run thread, waiting on a provider turn
whose cancel flag was read only between chunks. The process ended at 120.3 s
with status 1: the exit watchdog, not the reply.

With vLLM the run thread came back and the process still waited 120.4 s. The
last line named `asyncio_0(daemon)`, the provider's worker inside `requests`'
socket read. The model loop's thread is a daemon, so the workers of its
executor inherit the flag, and `concurrent.futures.thread._python_exit` joins
them at interpreter exit anyway.

**What to do.** Dump after Quit, not before. The main thread's frame names the
join: `Runner.close` → `shutdown_default_executor` is a worker of the app
loop's default executor (`run_worker(thread=True)`, `asyncio.to_thread`);
`threading._shutdown` → `_python_exit` is a worker of any other executor.
`daemon=True` does not exempt a `ThreadPoolExecutor` worker from that join;
only a thread that is not one is skipped. A hang that lasts exactly
`[general] shutdown_grace_seconds` and ends with status 1 is the watchdog, and
the pane's last line lists the threads that were still alive.

## `chmod` cannot force a config-save failure; `chflags uchg` can (TASK-34100.4, 2026-10-05)

To live-verify "Exit setup offers *Exit without saving progress* when the save
fails", the first attempt made the isolated profile's `~/.config/tldw_cli`
read-only (`chmod 500`). The save still succeeded and setup closed normally: the
config writer re-secures its application-owned directory to `0700` before
writing (`secure_private_directory`), undoing the chmod. Setting the macOS
user-immutable flag on the file itself (`chflags uchg config.toml`) made the
atomic replace fail for real, the offer appeared, and the file hash was
unchanged afterwards (`chflags nouchg` to undo). Use a file flag the app does not
manage, not a mode it repairs -- and only ever in an isolated profile.

## A tmux key burst loses typed text, and an empty Input shows its placeholder

**TASK-34100.8, 2026-10-04.** Live-editing the Voice step's Endpoint with
`send-keys End C-u` immediately followed by `send-keys -l "http://…:8766/tts"`
left the field "showing" `http://127.0.0.1:8000/tts`. It looked like the
service switch to Custom had stolen focus or reset the value, and it was
nearly filed as a bug. Neither was true. With a burst, Textual dispatches the
bound keys (End, Ctrl+U) after the printable characters it forwards to the
focused Input. So Ctrl+U ran last and emptied the field. The "value" in
`capture-pane` was the Input's **placeholder**, which plain-text capture cannot
tell apart from a value. A bare `App` holding one `Input` reproduces it: post
`end`, `ctrl+u` and then the characters without yielding, and the result is `''`.

**What to do.** Pause between an editing chord and the text that follows. A
condition wait for the field to change is enough; a human never types that
fast. Before calling a field's value wrong from a text capture, check whether
the shown text equals the Input's placeholder. Use an `-e` (ANSI) capture to
see its dim placeholder style, or change one character and re-capture.

**TASK-33003.18, 2026-10-10: the keys are reordered, not dropped.** The same
burst had been filed as a possible app defect. In Chat settings, eight
Backspaces followed at once by `0.9` left Temperature as `0.`, `0` or empty,
and Pilot typing never did. One command settles it:
`tmux send-keys BSpace BSpace 1 2 3` on a field holding `0.7` gave `0.71` in
27 of 27 live runs. In order it would read `0123`. All five keys arrived; the
three characters went in first ("0.7123") and the two Backspaces ran after
them. The cause is Textual's key dispatch (8.2.8), not tmux and not the
modal. `Input._on_key` inserts a printable key at once. A bound key such as
Backspace runs only when its Key event has bubbled through every ancestor's
queue back to `App._on_key`, which checks the bindings; a later key already
waiting in the app's queue is forwarded first. A bare `App` with one `Input`
and no project code gives `''` for the same eleven keys posted without
yielding.

Measured live at 211x44, with a load average between 17 and 67:

| How the eleven keys were sent | Reordered |
|---|---|
| One `send-keys` command | 32 of 32 |
| One command per key, no sleep (7 to 9 ms apart) | 13 of 27 |
| One command per key, 5 ms or more of sleep | 0 of 102 |
| The Backspaces in one command, the text in the next | 0 of 35 |
| The Backspaces, a wait for the empty field, then the text | 0 of 11 |

The task's first report also saw `.9` with keys "paced 100 ms apart". That is
the same reorder with only the `0` ahead of the last Backspaces, and at this
head that pacing kept every key in 27 of 27 runs.

A keyboard does not send keys that close together (key repeat is about 30 ms
a key at its fastest), so on a responsive app this is a rule for the driver.
It is not only the driver's, though. The reorder needs two keys in the app's
queue at once, and a UI loop that is blocked while a person types gives it
that: in the bare app, the five keys posted 100 ms apart gave `0123` in 5 of
5 runs with the loop free and `0.71` in 5 of 5 with it blocked for 0.7 s. A
field that "ate" a Backspace during a freeze is this; chase the freeze.

**What to do.** Never put an editing key (Backspace, Delete, End, Home, an
arrow, Ctrl+U) and the text that follows it in one `send-keys` command.
Send the editing keys, wait until a capture shows their result, then send
the text. To tell a reorder from a lost key, send `BSpace BSpace 1 2 3` in
one command to a field whose value you know: a reorder keeps all three
characters and deletes the wrong ones.

## A held SQLite lock must be released inside the app's 15 s busy timeout (TASK-33628.5, 2026-10-04)

**Incident.** To see a large Delete's "Deleting N messages…" state live, the
write was held behind `BEGIN IMMEDIATE` in a separate `sqlite3` session (the
TASK-33622.15 recipe). The first run held it 23 s while captures, Escape and
Ctrl+Q were taken one at a time. ChaChaNotes connections open with
`timeout=15`, so at 16 s the app logged `Console message delete failed:
OperationalError`. The receipt closed with "Delete could not complete", and
nothing was deleted. The transaction had rolled back cleanly, but this was
not the run being verified. The second run scripted every step and committed
at 3.7 s.

**What to do.** Script the whole held window: take the lock, trigger, capture,
send the keys and commit, all in one command, and record how long the lock was
held. Keep the hold well under 15 s. A hold past the timeout tests the failure
path instead, which is evidence of something else.

## An isolated (`python -I`) worker ignores cwd, so a stale editable install breaks it alone

**TASK-33940, 2026-10-02.** Every Console fs_*/git_* call on the owner's machine failed with
"Private scratch space is unavailable; the tool was not run." while the app itself started fine.
The workspace tool worker runs `sys.executable -I -m tldw_chatbook.Tools.workspace_tool_worker`;
`-I` drops cwd and PYTHONPATH, so it imports the package only through site-packages -- and the
shared `.venv`'s editable install pointed at a deleted worktree. The app process imported fine
because it is launched from the repo root. The error copy (since fixed) blamed scratch.

**What to do.** Before a live file-tool run, check `<venv>/bin/python -I -c "import
tldw_chatbook; print(tldw_chatbook.__file__)"` from OUTSIDE the repo. For a worktree, build the
worktree its own venv (`uv venv` + `uv pip install -e ".[dev,...]"`) so the worker imports the
code under test; a shared venv's editable install points at whichever checkout installed it last.

## `tmux kill-server` does not leave a pending dispatch; SIGKILL the app's own pid

**TASK-33625.5, 2026-10-03.** To show the Console's response-recovery card
live, a turn has to die between acceptance and the reply. Two attempts
failed before one worked:
- **The reply had already arrived.** With the review proxy in `stall` mode,
  a "count to 300" reply streamed in full before the hang. The process was
  SIGKILLed while **Stop** still showed, but after relaunch the turn came
  back complete and no card appeared.
- **The kill never landed.** In `slow` mode (12 s before upstream), the
  capture with **Stop** showing was taken at 09:00:16, then
  `tmux kill-server` ran. My `kill -9` guard silently did not fire. The
  app's log then shows `provider_entry` at 09:00:23 and `reply end` at
  09:00:37: the process outlived its tmux server by about 20 s and
  finished the turn.
- **What worked.** The pid was resolved from the profile's environment
  (`ps eww -p <pid> | grep profiles/<name>/config.toml`) and SIGKILLed while
  **Stop** showed. A `kill -0` loop confirmed it was gone. The log ends
  after `durable_commit` and `reply start`, with no `provider_entry`.
  Reopening the chat showed "Response delivery status is unknown on the
  source device." with **Retry anyway** and **Discard**.

**What to do.** Hang the request before upstream, not mid-stream. Kill the
app by its own pid and confirm it is gone before relaunching. Then read the
log's last `console_send_stage` phase: it says which recovery state the
relaunch will show, before you go looking for it.

**Without a proxy (TASK-34100.35, 2026-12-03).** Pausing your own
llama-server with `kill -STOP` before the send does not work: the provider
readiness probe runs first and the turn ends "Not sent: Provider blocked:
llama.cpp server is not reachable", before any Library search or acceptance.
What worked: restart your server CPU-only on one thread (`-t 1 -tb 1 -ngl 0
-b 16 -ub 16`) so prompt processing takes seconds, poll the pane every 0.1 s
for the turn's `Library: N sources sent` line (written at acceptance), then
`kill -STOP` the server and SIGKILL the app. `pgrep -f "<venv>/python -m
tldw_chatbook.app"` also matched the tmux server and its zsh, and the
multi-line pid list made `kill -9 "$APP"` fail; kill each pid. The relaunch
showed "Response delivery status is unknown." with **Retry anyway**
(evidence `setup-wizard-ux-qa/evidence/g13v6-retry/02`-`05`).

## A live race control needs proof the race happened, not a fixed sleep (TASK-33622.15, 2026-10-04)

**Incident.** The fix under test: a fork that finishes while Ctrl+Q's "Quit while still working?"
covers the fork dialog must still close the dialog after Wait. The live recipe held the fork
commit behind `BEGIN EXCLUSIVE` in `sqlite3`, raised the question, ran `COMMIT`, slept 3 s and
pressed Wait. The fixed build closed the dialog. The pre-fix control, same script, closed it too,
which read as "the bug does not reproduce live". The capture taken before Wait showed why: the
Console beneath was still on the source chat, so on that run the fork opened only after Wait,
when nothing covered the dialog. Rerun with a longer wait, and with the fork's own toast ("Fork
created and opened.") captured under the question before Wait, the control left the dialog stuck
on "Forking..." as the tests predicted.

**What to do.** For a cover-then-finish race, gate each step on on-screen proof that the previous
one happened, and keep the capture taken just before the deciding key. A control that "passes"
is only evidence once that capture shows the race was actually entered. (Also: `tmux send-keys`
treats a `;` argument as its own command separator; send SQL as `-l 'COMMIT\;'`.)

## A dead modal after a send can be the app pump, not tmux (TASK-33622.15, 2026-10-03)

**Incident.** Live-verifying the generated video's Save-to-disk picker, three runs looked like
the detached-tmux trap below: the `/generate-video` cost confirm (then the capacity choice) ignored
Tab, Escape and clicks, the process sat idle, and a SIGUSR2 dump showed the main loop in
`_run_once` and the input thread in `select`. Attaching a client changed nothing, and the MiniMax
request kept polling in a worker thread. The fault was in the app, not tmux: priority
**Ctrl+Q** never logged `Application quit initiated`, F1 did nothing, and the same freeze
reproduced on clean dev. A **mouse** click on Send took a path that left input alive, and the
choice, the picker and their quit prompts then all worked. The likely mechanism -- the Enter-key
send awaiting the whole `/generate-video` command, so input queues behind it -- is inferred from
those symptoms and was **not** confirmed with a stack of the send path.

**What to do.** When a modal goes dead right after a send, press Ctrl+Q and grep the app log
for `Application quit initiated`. If it is missing, input is probably queued behind the send:
check `console_send_stage ... status=entered` with no outcome line, and retry with a different
send path before blaming the harness. Before filing it as yours, reproduce it on the merge base.

## A client timeout does not cancel work on a serialized local inference server

**TASK-32931, 2026-09-27.** Console speech stopped working for ~15 minutes after
one long reply. The app requests the whole utterance in a single call and gives
up at its 60s HTTP timeout (`TTS/base_backends.py`, `build_httpx_async_client(
timeout=60.0)`); the local Qwen3-TTS server needed far longer than that for a
2099-character message. The abandonment is one-sided: the server has no cancel
path and holds one global inference lock (`_infer_lock` in its own
`qwen3_tts_clone_server.py`), so the orphaned generation kept the GPU while
every later request -- 416 characters, 451 characters, and a five-character
probe -- queued behind it and timed out in turn. It looked like the whole
feature was broken; it recovered by itself when the orphan finally finished.

The misleading part is the reporting, not just the wait: the failure surfaces as
`outcome_code=connection_unavailable` (TASK-15530's reachability copy), because
`httpx.ReadTimeout` subclasses `RequestError`, while `/health` on the same
server answered in under a millisecond throughout. A busy-but-alive server and a
dead port are indistinguishable to the client at that layer.

**What to do.** When a locally-hosted model server serializes inference, treat
its queue as a shared resource that outlives your request: never abandon a long
call and assume the resource was freed, and keep requests short enough to finish
inside the client timeout rather than raising the timeout alone. Measure an
endpoint's actual throughput before sizing a request against a deadline. Tell
"hung" from "busy" cheaply: an invalid body returning 400 in 0.4ms while a valid
one hangs forever localizes the stall to the inference lock rather than the
process, which is how this was diagnosed. And read the outcome code as a
symptom, not a diagnosis -- a read timeout on a reachable endpoint is not a
connectivity failure.

## CSS overflow alone does not provide keyboard scrolling

**TASK-32879, 2026-09-20.** The restored MCP review made a plain Container
scrollable after mounting. At 80×24 Cancel started offscreen; Page Down did
nothing because that container has no scrolling key bindings. A focusable
VerticalScroll for the body, with actions outside it, passed real keyboard and
compositor checks for every wrapped path row. Check actual key-driven scrolling
and initial focus visibility, not just max-scroll geometry or mouse scrolling.

## Pin the checkout before a shared validator imports the application

**TASK-32841 integration, 2026-09-20.** The native runner called the shared CLI
validator before putting its worktree on `sys.path`. That validator imported
application utilities through an editable installation, caching the main checkout
package. Later path insertion and hashes of the intended files did not change the
already loaded package. A sidebar difference in the captures and an independent
review exposed the mismatch. The final runner pins the worktree before any project
import and asserts/records actual loaded module paths, including the controller.
The first run is unqualified; a fresh run with explicit import provenance supplies
the current evidence. Hashing a file is not proof that Python executed that file.

## A clipped region check does not prove a control is painted

**TASK-32841, 2026-09-19.** A native approval probe completed real controller
round trips and accepted `region.intersection(clip) == region`, yet all eight
screenshots showed the provider-setup overlay instead of the approval card.
The empty/occluded geometry was not useful visual evidence. The corrected
disposable profile represents completed onboarding; the final probe requires
positive dimensions, the expected widget at the control's center, and its full
label in the screen compositor's painted strips before pressing it. Replacement
captures visibly show the real approval controls. Keep functional round-trip
results distinct from visual qualification and inspect the captures.

## Private config and data paths do not replace a private recovery HOME

**TASK-32749, 2026-09-17.** The first integration probe selected private config
and data paths before imports, but startup refused with `recovery_scope_uncertain`:
incoming recovery ownership also derives a fixed control root from HOME. A fresh
probe set HOME and USERPROFILE inside its owned profile before imports and reached
the real app. Keep that refusal as an unqualified attempt; do not relax admission
or reuse the user's recovery root to make a visual probe run. Verify the actual
roots, process exit and default-file fingerprints separately.

## Keep Textual's rendering stream attached to the native terminal

**TASK-2530, 2026-09-16.** Two private audit launches redirected stderr to a
file. They still constructed LinuxDriver and could save compositor SVGs, while
tmux showed no app: Textual's console was rendering into the redirected stream.
Those attempts also stopped on an early navigation check and were not counted
as native qualification. The final runner asserts `app.console.file.isatty()`,
keeps both output streams attached, and uses the private app log for diagnostics.
Driver identity plus an SVG alone does not prove terminal-backed rendering.


## Complete terminal capability probes before driving text input

**TASK-32667, 2026-09-16.** Native queue run-002 timed out in preflight even
though its private source existed. The captured input contained a trailing
`[?1;2;4c`; the image library had queried terminal capabilities after Textual
owned stdin, and the reply became path text. Its log also reported a probe
timeout. The final audit runner invokes the real cached `probe_terminal()` before
`app.run()`, as that dependency requires. This qualifies the queue journey with
an explicitly primed terminal probe; it does not qualify the app's ordinary
lazy image-probe startup ordering. Both failed-run exit receipts were checked
before starting a fresh profile.

**TASK-32839 integration, 2026-09-19.** The restored-roots runner reused that
dependency's private `probe_terminal` import, but the current worktree's installed
version has no such function. It exited before app construction or restore setup.
Using the application's `warm_up_image_protocol()` entry-point helper before
`app.run()` completed the fresh native journey. Reuse the application's supported
startup helper instead of assuming a private dependency API is portable across
worktrees; preserve early launch failures separately from native qualification.


## Clear exit receipts before reusing a native probe session

**TASK-32603, 2026-09-14.** A compact Prompt journey wrote successful UI
results while its process remained active. Its exit file still contained zero
from an earlier run. Checking the terminal's current process caught the stale
receipt before closeout; the final compact shutdown was left unqualified.
Remove prior completion files before launch or use a unique run directory, and
tie the exit receipt to the current process/run. UI assertions and shutdown are
separate evidence. The owned session was closed and process absence checked.

**TASK-32666, 2026-09-16.** The same audit mistake recurred with a different
signal: tmux reported `zsh` while the native runner's `app_run_returned` and exit
receipt were still absent. Closing that session invalidated its shutdown
qualification. After confirming its process was gone, fresh runs recorded both
receipts and healthy private persistence before cleanup. A terminal command name
alone does not establish application exit.

## Screen worker waits can include unrelated app jobs

**TASK-32462, 2026-09-14.** A native Library probe copied
`screen.workers.wait_for_complete()` from a small mounted harness and stalled
with Notes already rendered. That manager included long-lived app workers,
not just the Library projection. A retry warned that the first audit process
still held the profile; checking its exact command confirmed the stale probe.
The first process was terminated, and a final run asserted exclusive profile
ownership, waited for Library's rendered snapshot generation, retained Notes
focus through three refreshes, and saved a Prompt before exiting 0.

Wait for the specific domain's completion state in the real app. A worker wait
that terminates in a minimal test harness need not terminate with the app's
background services present. Confirm the old probe exited before reusing its
profile; a successful second window does not prove sole ownership.


## A dismissed modal may still report is_mounted

**TASK-32709, 2026-09-16.** A mounted model-popover Escape regression showed
`is_mounted=True` after the screen left the stack. A delayed resolver that
suppressed cancellation then changed that dismissed popover's context window
from 32,000 to 12,000. Another gated test exercised model A → B → A, where
target equality alone accepted the original A's late result.

Async modal publication must check screen-stack ownership and an operation
generation, as well as mount state and target identity. Cancellation alone is
not evidence that a callback cannot finish. The regression tests in
`Tests/UI/test_console_popover_context_window.py` and
`Tests/UI/test_console_context_window_modal.py` hold the old work across the
navigation boundary before releasing it.

**Recurred, TASK-35010 review, 2026-10-20.** A guard written as `if
self.is_mounted:` to skip a closed Settings screen never skipped: in Textual
8.2.8 `_is_mounted` is set on mount and never cleared, so popping a screen
unmounts and detaches it but leaves `is_mounted` True. The guard was copied
from `SettingsScreen._raw_config_changed`, whose `is_mounted` check only skips a
screen not yet mounted (its unmount detaches that callback): a convention in
the same file had answered a different question, "mounted yet?", not "left the
stack?". For "has this screen left the stack": a screen that is not installed
(not a `reusable` route, like Settings) is removed on pop, so `is_attached`
answers it; an installed screen (the `reusable` routes Home, Chat and Library
in screen_registry.py) stays attached after a pop, so check
`screen in app.screen_stack` there. Pin it with a test that
pops the screen first
(`test_a_late_advanced_config_save_after_settings_closed_updates_only_the_lists`
failed with `is_mounted`).

## A server can construct native reasoning prefill outside its chat template

**TASK-32523, 2026-09-13.** The running llama.cpp b10430 Gemma 4 template
rendered historical reasoning only alongside tool calls, suggesting a fresh
reasoning prefix would disappear. The actual `/apply-template` route instead
returned the exact seed at an unfinished thought boundary. Matching upstream
source showed the native adapter separates the last assistant message and builds
that continuation outside Jinja. Stream and non-stream generation confirmed it.
The same server preserved leading whitespace in the input prompt but consumed
it while parsing the echoed reasoning; literal full-echo comparison was therefore
wrong for whitespace-prefixed seeds.

The helper's review then demonstrated that echoing the seed plus one space and
immediately answering could pass its initial continuation check. A recognized
full echo must have a nonblank generated suffix; echoed input alone is not proof
of generated reasoning. Both actual live responses met the corrected check.

Inspect the complete server projection and parser, not only the model template
or accepted JSON fields. Verify exact authored bytes on input separately from
echo attribution on output. Evidence is recorded in
[native reasoning feasibility](console-native-reasoning-prefill-feasibility.md).

## A process's No route to host can be an app privacy denial

**TASK-32459, 2026-09-10.** curl and Python sockets to the user-authorized
llama.cpp endpoint failed immediately, including outside the execution sandbox.
The initial report incorrectly called the server unreachable from the Mac.
The user could load its UI in Firefox. A route lookup found the target on en0;
macOS nehelper logs explicitly said
`Local network denied by preference for ChatGPT (com.openai.codex)`.

Attribute connection evidence to the process that produced it. Check the
route and app-specific network permission diagnostics before asking the user to
repair a working server. Sandbox escalation does not grant macOS Local Network
permission. Obtain approval to change that privacy setting; do not route around
the denial through another app.

The same sample initially constructed provider resolution manually, skipping
native-tool capability discovery, and attempted an edit before confirming the
temporary Canvas settlement. Normal `resolve_for_send` and an assertion of
committed, reachable source resolved those harness defects. Keep that headless
bridge evidence separate from the full Console UI and durable persistence.

## A refused `localhost` is an exception group, not one ECONNREFUSED

**TASK-33005.5, 2026-10-02.** Every unit test of the "refused :PORT" word
passed, because each faked a refusal as one `ConnectError` whose cause was
one `OSError(ECONNREFUSED)`. In the live switcher, the shipped defaults
(Aphrodite `localhost:2242`, the custom slots, llama.cpp's own
`localhost:8080`) read "Not ready · unreachable" instead. `localhost` resolves
to ::1 and 127.0.0.1, and httpx then reports `ConnectError <- OSError <-
ExceptionGroup(two ConnectionRefusedError)`. `connect_error_is_refused`
walked only `__cause__`/`__context__`, so it never saw the errno. A numeric
`127.0.0.1` host gave the plain chain and read "refused" correctly, so the
bug only showed against a host name. Build a fake failure from a real one:
print the live exception chain once (plain httpx, no app import), then copy
its shape into the test.

## A healthy local model does not prove capture or tool outcomes (TASK-32194–32197)

**2026-09-09.** The llama.cpp server answered uncaptured messages while captured
tool runs failed: visible planning text before a valid tool fence disagreed with
the trace classifier. Saved COMPLETE provider calls still belonged to a FAILED,
empty assistant response, so a successful uncaptured follow-up did not establish
that the next captured send could recover. Reproduce through the real Console
controller, inspect both call and assistant closure, and test a cold captured
successor after the uncaptured turn.

The same investigation received HTTP 202 from DuckDuckGo containing a challenge
form. The backend reported no matches, and other backend error strings became
successful ToolResults. Check the actual backend response and structured outcome
through the provider/runtime boundary. Vary retry arguments in the regression:
an identical-call loop test alone misses repeated execution failures.

## Check the target platform's exact interpreter build before pinning CI

**TASK-32160 Task14, 2026-09-08.** A fresh macOS ARM64 evidence job pinned the
local Python3.12.11 version to keep qualification comparable. The job passed
checkout, then setup-python failed before any lock control or product test:
GitHub's manifest contained 3.12.11 only for Linux, not Darwin. The same manifest
listed 3.12.10 for Darwin ARM64/x64. Fifteen local workflow-contract tests and a
scoped review validated the intended pin, not external build availability.
[Run34292597991](https://github.com/rmusser01/tldw_chatbook/actions/runs/34292597991)
had zero artifacts because setup failed before runtime metadata was written.

**What to do.** Before dispatch, check the official installer manifest for the
exact version/platform/architecture tuple. A local install or a release version
does not establish hosted-installer availability. Preserve setup logs when
runtime evidence cannot be created; do not relabel unrun cases as test failures
or passes. A different patch pin qualifies that build, not the original one.

## A mount-started worker may run before is_mounted becomes true

**TASK-31645 post-merge UAT, 2026-09-05.** Normal real-terminal Library entry
stayed on Loading local recovery through reopening and restart, despite the
earlier mounted-test passes. Temporary tracing observed the Lab load worker
enter and exit with `is_mounted=False`, its message widget present and no
coordinator. Textual sets the mounted flag after Mount dispatch; an inherited
handler can yield while a worker started by the subclass already runs. The
worker's teardown guard silently rejected this valid initialization attempt.
A yielding inherited Mount-handler regression failed with readiness timeout;
deferring lazy dispatch with `call_after_refresh` made it pass while retaining
teardown protection. Real A/B, local save and force-kill recovery then worked.

**What to do.** Schedule mount-sensitive background initialization after the
mount boundary, and keep its teardown guard. Test a yielding Mount handler,
not just an immediately completing fixture. Verify real route entry; passing
tests that await an already-mounted screen cannot alone qualify that ordering.

**PR #2743 Windows CI, 2026-09-19.** A lazy GGUF selector was queryable before
its SelectCurrent label mounted; an inventory callback then crashed on `#label`.
A controlled child-mount barrier reproduced it. Gate selector writes on completed
mounting and replay retained results from the existing mount-ready callback,
including when the user has already left that pane; queryability alone is not
readiness. Exact-reference handoffs need the same boundary.

**TASK-32732, 2026-12-11.** The native llama.cpp gate returned to the Lab
after Console adopted the rollback endpoint. Start was queryable before the
registered-runtime picker had mounted, and the harness raised `NoMatches`.
Earlier, a read during the runtime selection worker also raised while the
registry was busy. Wait for the controls the next action uses and for the
registry's available revision before opening the picker or asserting the
persisted selection. The full two-build gate passed after those waits.

**TASK-32733, 2026-12-11.** llama.cpp b13144 started with `--ctx-size 1024`
and two slots. The default launch reported 512 tokens per slot, while
`--kv-unified` reported 1,024 per slot. The startup diagnostic reported
1,024 total in both cases. Use the per-slot value for conversation capacity and
the separately observed total for runtime capacity. Multiplying by slot count
would have reported 2,048 for the shared pool. [Native observations](../../Docs/superpowers/reviews/2026-12-11-llamacpp-runtime-observations.md)

**TASK-34406.7 / PR #3141, 2026-10-16.** Required Console CI crashed a
workbench Send worker with `NoMatches('#console-trace-save-send')`: the recovery
card's title existed while its nested action container had not mounted. A real
child-mount barrier reproduced the same failure on exact merged production
(3 failed, 1 passed). A pre-mount return alone left all four changed/cleared
recovery states stale. Queuing one fresh builder read from the owning region's
Mount handler, after Textual sets `is_mounted`, passed the four controls and
original failing hook-review journey; mounted missing controls still raise.
Queryability and a guard alone do not replace a current-state mount replay.

## A card with no detected server may mean discovery never ran: count the server's requests

**TASK-33008.3, 2026-10-04.** The live check of the Get started card's "Use
detected \<server\>" ran at 211x44 on a scratch profile, with a stub listing
models on `127.0.0.1:8080`. On four launches, at base `fba5026064` and with the
task's change, the card never offered the action and the stub logged zero
requests. The same `discover_local_servers(load_settings())` call in a bare
interpreter found the stub at once. A scratch launcher that wrapped the call
showed the cause: the first attempt, made by the card's mount-time worker,
raised `ProviderReconnectRequired`, caused by
`RecoveryRequired('raw_operation_provenance_invalid')` from
`raw_participants._check`; a retry 1.7 s later succeeded. Discovery runs once
per screen and its `except` logs at debug level, so the refusal reads as "no
server found". The mounted tests inject `app.console_local_server_discovery`,
which bypasses the refused function, so they stay green.

**Fixed in the same task (fix round 1, 2026-10-05).** The card's worker now
runs discovery in its own thread and loop (`asyncio.to_thread(asyncio.run,
...)`, the switcher probe's pattern). Same scratch profile and stub: before the
change, zero requests and no action; after it, two `GET /v1/models` and "Use
detected llama.cpp (127.0.0.1:8080)" focused on the first launch. A guess that
does NOT reproduce it: setting `raw_participants._local.operation` to a stray
object — `_runtime_operation` ignores an unregistered operation. The mounted
real-discovery test passes at both base and head, so the thread is pinned by
recording the discovery thread, not by a reproduction. The hop moved one
caller; it did not fix the cause.

**The cause, and why no mounted test saw it (TASK-33641.6, 2026-10-09).** The
rider guessed a raw scope held across an `await`. There was none. A scratch
launcher ran discovery on the UI loop again and logged two things: every raw
scope still open when the loop next ran (none, through boot and minutes of
idle), and every `_check` made by a task other than the operation's owner
(exactly one, the discovery worker).
`run_console_config_sync` (`UI/Console_Modules/config_sync.py`) holds the
Console's `config` scope while `ChatScreen._sync_console_rail_and_controls`
renders, and that render reaches `run_worker`. `App.run_async` installs
`asyncio.eager_task_factory`, so the worker's first step ran inside
`create_task`, inside the open scope, as a different `asyncio.current_task()`.
`raw_participants._local` was a plain `threading.local`: the worker found the
pump task's operation and `_check` refused it. `App.run_test` installs no eager
factory, so the mounted real-discovery test stayed green. The slot is now kept
per thread and task (`raw_participants._TaskLocal`) and `_check` is unchanged;
a task that enters a source or a file other than config while another task of
its thread is in the middle of it is still refused. The un-hopped launcher then
found the server on its first launch. A plain `ContextVar` would not have fixed
it: `create_task` copies the creator's context, and the eager worker read the
owner's value.

**Letting the second task in turned one refusal into a freeze (TASK-33641.6
review, 2026-10-10).** Before that change a second task of the thread could not
enter config at all, so it never reached a lock. After it, a config write from
a task started under `_config_write_lock` reentered both thread RLocks and then
slept on the OS file lock in 50 ms steps, on the loop thread. That lock is
taken on a fresh descriptor, so it is not reentrant, and its holder was the
thread now sleeping. The first report had passed this because "all 18 holders
are in `config.py`, which starts no task". The holders are there. The code that
runs under the lock is not: `locked_hooks_config_snapshot` yields it to
`Agents/hook_permissions.py` and `Chat/console_runtime.py`, and the
literal-settings transaction calls its callers' `mutation_builder`,
`before_replace` and `after_replace`. `_config_write_lock` now refuses a thread
that is already inside the same file's write transaction. The refusal has to
come before any operation opens: raised from inside one, it left
`_CONFIG_PERSISTENCE_ERROR` set to `config_operation_failed` (measured), which
keeps the config participant from draining until the next successful write.

**"Before any operation opens" held for the lock, not for two of its callers
(second review, 2026-10-10).** The check was the first line of
`_config_write_lock`, and the notes said the refusal recorded nothing.
`read_cli_config_snapshot` and `replace_cli_config_serialized` open an
operation of their own and then take the lock. For those two the refusal was
raised inside an entered operation and the flag was set; under a holder that
does not write (`locked_hooks_config_snapshot`) nothing cleared it. The test
asserted the claim for `save_setting_to_cli_config` only, the one caller that
had been read. Both now run the check (`_refuse_config_write_lock_reentry`)
ahead of their own operation. The decorated one is split into a plain entry
and a `_guarded` body, because `@guarded` opens the operation before the
body's first line. The test runs all three calls and counts the operations the
refused task opened.

**Both file guards were keyed by something other than the lock they stand in
for (same two reviews).** A second task is refused a file another task of its
thread is in, because the path lock is reentrant and cannot make it wait. The
first guard compared source objects, but every object on one file shares the
lock. The second compared the selected path, but the lock is keyed by the
resolved path (`/var/...` and `/private/var/...` are one lock) and, for a
settings source, by its bound root whichever file the scope selects: two
`EvalConfigLoader` objects, one saving and one exporting, both got in. The
scope's state now carries the lock's own key and the guard compares that.

**Those two entry points were then given a caller they do not have (third
review, 2026-10-10).** The round 2 texts called the pair "the Settings raw
editor's read and save". Only the read is the editor's, and
`settings_advanced_config.py` runs it through `asyncio.to_thread`, on a worker
thread that is not inside the write transaction. `replace_cli_config_serialized`
is reached only through `SettingsConfigAdapter.replace_serialized`, which
nothing calls, tests included. The editor saves through
`replace_cli_config_snapshot`, also on a worker thread; that one opens no
operation ahead of the lock, so the lock's own first line was already early
enough for it. Neither round 2 refusal can fire from the UI today: the change
is correct, and defensive. The adapter does wrap both functions; the callers of
its methods had not been grepped, nor the thread they run on. The wrong label
then did two things. It told the Capture phase that opening the editor and
saving once would cover both changed entry points, when that run never calls
the changed save. And it credited the change with one passing run of an
intermittent test, `test_console_artifacts_roundtrip.py`, which calls neither
function (logged: no call in a failing run, none in a passing one).

**What to do.** Count the stub's requests before reading the card: zero means
discovery did not run, not that nothing answered. A test that injects the
discovery seam does not cover the real entry point. A guard that compares tasks
needs a test under `loop.set_task_factory(asyncio.eager_task_factory)`
(`Tests/Backup_Recovery/test_raw_operation_task_discovery.py`), because only
then does a task run inside its creator. When a change admits code that used to
be refused, list every lock that code can now reach, and ask of each whether
its holder can run while the newcomer waits. Audit a lock by what runs under
it, not by where it is taken: follow every `yield` and every callback parameter
out of the module. A check that must run before an operation opens goes ahead
of each caller's outermost operation: list the callers and mark the ones that
open one first, decorators included. A guard that stands in for a lock compares
the lock's own key, not a value that usually equals it. Before writing which
surface uses a function, follow it to a real call site: grep the callers of its
wrapper too, and note the thread each one runs on. Send a human gap between
keys when driving Enter, Enter (`send-keys Enter`, ~150 ms, `send-keys
Enter`): two keys in one tmux write reach the card before Switch model mounts,
and the second is dropped.

## Send synthetic Paste through the app, not directly to TextArea

**TASK-31645, 2026-09-04.** The Chunking Lab viewport harness posted an
unforwarded `events.Paste` directly to TextArea. Textual inserted it, bubbled
the event to `App.on_event`, then forwarded it back to the focused TextArea,
inserting it again. Depending on scheduling, Run captured the first insertion
and Pin correctly refused the later doubled sample as stale. The captured hash
`3cc894cc23cca5b36707b14e37ee4c59905b1dc276a3892619b9364ea796a3a0`
matched the intended sample; current hash
`895e98e9a2050a04891df2b276b4884983d0054182ea74c988a639e5ea7de382`
matched that exact sample concatenated with itself. Posting Paste to the app,
which performs the normal driver forwarding, removed the extra insertion.

**What to do.** Inject driver events at the app boundary and assert exact text
before executing. A synthetically doubled paste is a fixture defect, not grounds
to weaken a production stale-result guard. Wait for the Lab-owned render workers
and assert the editor is enabled/focused first: the load-complete event can precede
the initial render. A later failed-write transfer fixture injected text into that
disabled editor and exported an empty sample until the readiness/exact-copy
preconditions were made explicit.

Traps found by running the app and talking to a real server, which the test suite
structurally could not surface. Every entry states the incident that produced it.

## Modal return can race an admitted operation (TASK-31552, 2026-09-05)

The llama.cpp snapshot live UAT saved successfully but rejected confirmed Restore
three times with `launch_unavailable`. Returning from the confirmation scheduled
a screen-reentry readiness refresh; its temporary `ready=False` collided with the
already-admitted Restore's staging. The same real runtime/image round-trip passed
when only that callback was suppressed. Retaining the last completed observation
while a new probe is pending fixes that distinction; actual failed probes must
still invalidate readiness. Test these interleavings with barriers, including
failure assertions **after** operation settlement, not merely after releasing it.

The subsequent UAT retention loop also sent Enter twice within Textual Button's
0.2-second `-active` feedback interval. The second key was ignored, and a harness
waiting only for completion misreported a ten-minute operation timeout. Wait for
the control to accept keyboard input and separately bound operation admission;
do not infer that a server request exists just because the harness sent a key.

**TASK-32739, 2026-09-17.** The Settings discovery audit repeated this trap:
its loopback 503 returned while Discover still had `-active`, and an immediate
Enter retry sent no request. The corrected runner waits for that class to clear
before retrying. A separate fixture mistake added `llama_cpp` beside the existing
`Llama_cpp` list, correctly triggering ambiguous-provider recovery. Reuse the
exact saved catalog key when qualifying persistence rather than adding an alias.

---

## Opaque-origin module-worker policy must be proven in the target browser

**TASK-31226, 2026-09-03.** The Canvas renderer's first implementation used the
obvious `new Worker(new URL("worker.js", import.meta.url), {type: "module"})`
inside an iframe sandboxed without `allow-same-origin`. Unit reasoning said the
worker was a packaged same-site asset, but real Chromium rejected the constructor
because the iframe's effective origin was opaque. Wrapping that URL in a blob
module failed for the same reason. A fixed `data:` module bootstrap could import
the packaged CORS-enabled worker, but the next real run showed that QuickJS's
embedded WASM also required the narrower CSP token `wasm-unsafe-eval`. Neither
failure was visible to source checks or Python unit tests.

**What to do.** Qualify worker construction and WASM compilation from the exact
production iframe sandbox and response CSP in every mandatory browser. Record
all startup requests before acknowledging generated execution. When a trusted
bootstrap is unavoidable, keep its bytes and imported URL entirely renderer-owned,
scope CSP to the minimum scheme, and prove generated input cannot influence it.
Do not infer opaque-origin behavior from same-origin pages or substitute
`unsafe-eval` for `wasm-unsafe-eval`.

---

## Shell width equality does not prove pane containment

**TASK-18919, 2026-09-01.** The Collections reader's production-shaped 120×35 and
100×30 walkthroughs proved that every shell child width added up exactly to the
shell width, yet visible controls still escaped their panes. The Items toolbar
put Quick Capture, Filters, and Sort on one row; the Work toolbar did the same
with four primary actions. Both parents were geometrically correct while their
own descendants overflowed.

**What to do.** At every compact breakpoint, check every visible descendant's
left and right edge against its owning pane, not only the top-level shell sum.
Split action groups into additional rows when the controls are semantically
distinct; do not shrink labels until the full control hierarchy has been
measured.

---

## A manually pinned tmux window can make a correct TUI look as if its right rail vanished

**TASK-20937.6, 2026-08-24.** A Console QA session was created at 235x52 and
then forced to `window-size manual` before an iTerm2 operator attached. The
server-side `tmux capture-pane` showed the complete `<-Inspect` handle at the
right application edge. Both operator screenshots omitted it, and were initially
misclassified as partial acceptance evidence. The screenshots also truncated the
header's Hands-free control and tmux's own right-side date/status text, proving
that the whole tmux canvas—not only the Inspector—extended past the client
viewport. The fixed manual canvas was wider than the actual iTerm2 client, so the
client clipped its rightmost columns.

**What to do.** For operator captures, use tmux `window-size latest` (or the
normal client-following policy), then record the resulting client/window/pane
cells after attachment. A detached `capture-pane` proves the server buffer, not
that the terminal client can see all of it. Reject any screenshot whose terminal
status line or app header is cut at the same edge as the feature under test; do
not diagnose product geometry until the client and tmux window sizes agree.

---

## The suite cannot see a contract you guessed

**What happened.** The Library ingest UAT (tasks 673–702) found **seven** defects
through live contact that a green suite never would:

| Defect | Why tests missed it |
|---|---|
| Runtime policy refuses `…launch.server` outside server mode | 941 unit tests passed; direct API probes bypass the app's enforcer |
| Server accepts only `video\|audio\|document\|pdf\|ebook` | The accepted set is **not in its OpenAPI spec** — `media_type` is a bare string with a runtime validator |
| `result` typed as another domain's model | Only a *completed* job triggers it; cancel-only testing never does |
| `offset` never sent | The fake declared it |
| `/ingest-web-content` needs a lowercase `token` header | Not exercised by any test |
| YouTube URL grouped as an unsupported *file* | Two classifiers disagreed; nothing compared them |
| Pre-flight vetoed pages the backend could fetch | Its own 403 became the user's error |

**What to do.** Before building on a remote contract, **ask the service**, not the
spec. Submit one real request. A spec that types a field as `string` may still have a
runtime validator behind it.

---

## This server reports denials as 429, not 401

**What happened.** `token` alone on `/ingest-web-content` returned
`429 {"error": "rate_limited"}` with `retry_after: 1`. That reads as throttling, so the
obvious response is to back off — and backing off never helps, because it is a
**denial**. ~80 seconds were lost to retries before a control request against a
route known to accept `X-API-KEY` returned 200 and distinguished the two.

**What to do.** On a 429 from this server, send a **control request** to a route you
know works. If that succeeds, you are being denied, not throttled. Unauthenticated
calls to media routes return 429 `policy_id: media.access` — not 401.

---

## Verify at the surface the user touches

**What happened.** A feature was fully unit-tested and unusable: the switch was
offered, the user could select it, and every submission failed with
*"requires server mode"*. Only driving the real TUI exposed it. Separately, an action
button rendered *above* its own status line, so the screen read as a contradiction
top-to-bottom — no unit test would ever say so.

**What to do.** For anything user-facing, run the app and look at it. Ask: does the
screen read correctly top-to-bottom, and does the affordance actually lead somewhere?

**TASK-32680, pending Stop hooks, 2026-09-17.** The initial mounted test called
`_stop_console_generation_from_visible_action` directly during streaming; the
91-test core run passed. Review then reproduced Stop failing while a completed
parent's Stop hook was still running. Fixing the callable controller entry still
left both composer Stop buttons hidden because visibility followed the completed
parent's generation state. Two actual-button tests failed on `display=False`.
The final fix projects pending-hook Stop separately from generation/Redirect and
keeps the original cancellation Event through that exact settlement. Four mounted
actual Send/Stop cases at 80x24 and 120x35 verify cancellation, once-only Interrupt,
retained process cleanup and a fresh Send. These targeted checks do not resolve
the separately recorded aggregate descriptor warning or predecessor UI failures.

**Add to the check.** Exercise the visible action in each lifecycle phase where
users need it, including after generation ends while follow-up work is pending.
A mounted app plus direct handler invocation proves neither button reachability
nor transfer of cancellation ownership across that phase boundary.

Headless recipe (no repo tooling required):

```bash
tmux -L verify new-session -d -x 235 -y 52 '.venv/bin/python -m tldw_chatbook.app'
sleep 12                                    # cold start is ~10s, import-dominated
tmux -L verify capture-pane -p | head -8    # pane as text
tmux -L verify send-keys C-p                # command palette
tmux -L verify kill-server                  # done
```

Use `TLDW_CONFIG_PATH=<scratch>/config.toml` so the run cannot touch real state (see
the profile-isolation entry below). Ctrl+digit hotkeys cannot be sent through tmux --
verify those bindings by reading `BINDINGS` in the code instead.

Ctrl+Enter, though, can be sent (TASK-33006.5, 2026-10-03): its kitty-protocol CSI u
form reaches Textual as `ctrl+enter`: `tmux -L verify send-keys -l $'\e[13;5u'`.
Chat settings' Apply (Ctrl+Enter) ran from a focused field this way, so the
advertised key itself was exercised live. Also send typed values with `-l`
(`send-keys -l "0.9"`): in that run the same text without `-l` left the
Temperature field empty.

---

## A widget fed only by a sync method is blank on the first frame

**TASK-33005.3, 2026-10-01.** The new Console readiness chip was filled only by
`sync_readiness_chip`, which the settings-summary sync calls. Every integration test
passed, because each one drives a sync before asserting. Live at 211x44 the chip was
missing when the Console opened. It appeared only after an unrelated rail toggle
happened to run the sync, because nothing runs that sync after the first mount
when readiness has not changed. The fix was the existing F1 precedent in
`ConsoleStatusChips` (`ephemeral`, `cost_state`, `run_copy`): pass the
compose-time value into the constructor (`readiness_word`). Review round 1 then
deleted the chip and `sync_readiness_chip` (the word moved to the header badge, see
below), so neither name exists any more; the lesson stands. Whenever a new widget is
refreshed by a sync method, open the screen fresh and capture it before touching
anything. A test that syncs first cannot see the first frame.

The same captures hid a second defect that only a reviewer saw: the status strip
already overflowed at 211x44 before the chip existed (it ended "Context 0% · Current
$0.00 · O…"), so the new chip pushed the Context/cost chip off-screen in every
capture, and with "Not ready · refused :9199" it vanished entirely. Review round 1
moved the word into the header badge instead. When you add to a row, diff its last
visible cells against a base capture at the primary size, not just the new widget.

---

## A route-activated geometry test does not prove the untouched startup state

**TASK-22857, 2026-08-26.** The production-styled Library width matrix passed at
235, 170, 120, 100, 80, and 60 columns, but its ordinary-route setup selected
Prompts before measuring geometry. Detached tmux UAT entered a fresh Library
landing without selecting a row and found that the legacy graduated landing
clause still forced rail-only mode at 100 and 80 columns. The selected-route
matrix had changed the exact state that triggered the defect. The same live run
also found that the visible emergency return could not be reached by keyboard
and that Settings reported ASCII glyphs Disabled while the runtime rendered the
saved ASCII form; mounted tests had verified the underlying actions and config
values without exercising those complete user journeys.

**What to do.** For responsive shells, verify at least three distinct lifecycle
entries: untouched startup/landing, route activation, and resize restoration.
Do not let a helper select a route before the startup assertion. For a visible
keyboard affordance, drive focus to it through the advertised production keys
and activate it; calling its action directly proves behavior, not reachability.
When Settings owns a runtime preference, restart a scratch-profile process and
compare the visible Settings value with the behavior rendered by that same
process. Keep the pre-fix capture as failed evidence instead of replacing it
with the post-fix pass.

---

## "It resolves" is not "it resolves the right thing"

**What happened.** Verifying an "open the item the server created" action, the fetch
returned without error but with `title=None`. Accepting that would have been a false
positive. Inspecting the payload confirmed a real `MediaDetailResponse(media_id=1125)`
— the exact row the ingest reported.

**What to do.** Assert on **identifying content**, not on the absence of an exception.
The chain that matters is: real submit → real completion → real reconcile → the
affordance → *the thing it opens*.

---

## A lasting-sync folder under the harness run dir is refused as "inside Chatbook's own data directory" (TASK-34000.17, 2026-10-22)

**What happened.** The live plan said to write the three Markdown files for Keep a folder
synced under `$R/runs/<socket>/cwd/sync-folder/`. The configure form accepted the folder,
but Check changes answered "That folder is inside Chatbook's own data directory. Pick a
folder outside it, then Check again." and no review ever came: the run dir holds the
profile's `config.toml` and `data/`, and the rule fences the whole profile tree, not only
`data_dir`. The first "receipt" capture of the session was that refusal, named as a
receipt, before the status line was read. Moving the folders to
`$R/fixtures/<socket>/sync-folder/` (outside every run dir) let the same walk reach
"3 safe · 0 need attention" and activate. The harness's own `seed_t4_sync_root.py` is not
a counter-example: it writes its root straight into the state DB, which is why that seeded
`VSync` root then reads "✕ Blocked · Next: Review settings" in Manage sync folders.

**What to do.** Put any folder a live lasting-sync walk will activate OUTSIDE
`$R/runs/<socket>/` (a `$R/fixtures/<socket>/` subfolder is fine), and read the
configure form's status line before trusting a wait that only timed out.

---

## Isolate the profile before touching runtime state

**What happened.** The runtime-policy state file (which records local vs. server mode)
resolved from a hardcoded home path, ignoring `TLDW_CONFIG_PATH`. Putting a *scratch*
profile into server mode would have left the **real** profile in server mode — and the
self-healing demote would not fire, because a server was configured. This blocked
server-mode verification entirely until fixed (task-701).

**What to do.** Launch with `TLDW_CONFIG_PATH=<scratch>/config.toml`, then **verify the
isolation actually held**: back up the real file, and diff it afterwards. Never assume
an env var isolates everything — check which paths derive from it.

**A second incident, same rule (task-842).** `NLTK_DATA` *appends* to `nltk.data.path`;
it does not replace it. A run that set `NLTK_DATA` to an empty directory therefore kept
finding the machine's real corpus at `~/nltk_data`, exercised the working tokeniser, and
was reported as proof that the *fallback* worked — a fallback that had never run. That
false positive reached a PR description. Isolation held only after
`nltk.data.path[:] = [scratch]`, and the very first honest run failed immediately.

The general form: **an env var that adds a search path is not isolation.** Before
trusting a negative-condition run, confirm the resource is genuinely unreachable — the
setup should fail the way the real broken environment fails.

**A third incident, same rule (TASK-15482).** A post-run payload-invariant probe
set a scratch `TLDW_CONFIG_PATH` before importing the visual evaluator. The import
created the scratch config as intended, but `load_settings()` still logged that it
ensured `chat_dicts` beneath the normal `~/.local/share/tldw_cli/default_user`
profile. The directory already existed and before/after fingerprints proved no
file changed, but the log exposed that the probe was not actually data-isolated.

**What to do.** For an ad hoc run that imports application config, create the
scratch config before the import and set its `[paths].data_dir` to a scratch
directory. `TLDW_CONFIG_PATH` controls the config file only; it does not relocate
data paths selected from that config. Keep before/after fingerprints as the final
backstop because path isolation and proof of non-mutation are separate claims.

**A fourth incident, same rule (TASK-3401.14 / TASK-15674).** After a long real
Textual UAT session configured with a disposable profile, the unrelated default
config's post-run byte fingerprint differed from its validated pre-run snapshot.
The byte delta consisted of built-in default keys appearing while existing values
remained unchanged.
Restoring that exact snapshot before scratch cleanup was the right containment
action. It was not, however, proof that the isolated app lifecycle caused the
mutation: unrelated concurrent activity existed, so the fingerprint established
that bytes changed, not which actor changed them.

TASK-15674 tested attribution under controlled current-development conditions. It
used a disposable `HOME`, the relevant XDG config, data, and cache directories, an
effective scratch `TLDW_CONFIG_PATH`, a distinct decoy default config, a scratch
`[paths].data_dir`,
and disabled model-catalog networking. Through the real mounted app's
startup-to-approved-quit lifecycle, persistence ran and selected only the exact
effective profile path; the decoy remained byte-identical.

**What to do.** Keep a validated recovery snapshot and compare before deleting it;
restore on unexplained drift. To identify the writer, separately reproduce with a
distinct decoy default and effective profile under an isolated lifecycle. A
fingerprint difference proves mutation, not actor identity. Track sensitive
unexplained mutation as an investigation or provisional defect, but do not label a
confirmed cross-profile writer or actor until causality is demonstrated.

---

## A configured data root is not necessarily the database's final parent (TASK-22453, 2026-08-27)

**What happened.** Roleplay pagination UAT set `[paths].data_dir` to a disposable
root and seeded `tldw_chatbook_ChaChaNotes.db` directly beneath it. The app opened
`<data_dir>/default_user/tldw_chatbook_ChaChaNotes.db` instead, populated its normal
starter characters, and honestly reported no saved conversations for the selected
card. Both databases were scratch-only, so the isolation boundary held, but the
fixture targeted a plausible path rather than the production-resolved path and
produced a false product failure.

**What to do.** Before seeding a live scratch database, launch once or call the
same profile-aware path resolver production uses, then verify the exact open file
with `lsof` (or an equivalent read-only probe). A configured root proves the
storage boundary; it does not prove the final filename or profile namespace.

---

## A schema bump is a one-way door for every OTHER worktree on this machine (2026-08-04)

**What happened.** task-2364 added `messages.metadata_json` and moved
ChaChaNotes from v30 to v31. Every checkout on this machine shares ONE real
database (`~/.local/share/tldw_cli/`), and `CharactersRAGDB._initialize_schema`
refuses — by design — to open a database whose version is newer than the code:

```
SchemaError: Database schema 'rag_char_chat_schema' version (31) is newer than
supported by code (30). Aborting.
```

So a single live launch of a schema-bumping branch migrates the shared database
and every concurrent worktree still on the old version stops opening it. There
is no downgrade path; the fix is restoring a backup or moving every other branch
forward. The migration itself is additive and idempotent, which is exactly what
makes this easy to under-rate: the DANGER is not a broken migration, it is a
correct one applied to a database other work is still reading.

**What to do.** While a schema bump is in flight, verify it with in-memory or
`tmp_path` databases only — `CharactersRAGDB(":memory:")` and the seeded-old-version
pattern in `Tests/DB/test_chachanotes_*_migration.py` cover the migration, the
version bump, the sync-trigger exclusion and the idempotence guard without
touching a real file. Do not launch the app. `TLDW_CONFIG_PATH` alone does NOT
protect you here: it redirects the config FILE only, and the database path comes
from `[paths] data_dir` *inside* that file (`config.get_user_data_dir`), so a
scratch config that omits `data_dir` still opens the real
`tldw_chatbook_ChaChaNotes.db` — the same shape as the profile-isolation lesson
above. Live verification of a schema-bumping branch waits until the branch is
the one everything else is on.

---

## A bare interpreter call is not an isolated test

**What happened (TASK-1264/Task 5, first-run wizard skeleton).** After the
required Pilot tests passed, extra ad hoc verification of the real
Next-button click path was run via `python3 -c "..."` directly against the
venv interpreter — not through `pytest`. `Tests/conftest.py`'s
`isolate_test_environment` autouse fixture (which redirects `HOME`,
`XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `TLDW_CONFIG_PATH` to a temp directory)
only runs inside a pytest session; a bare script gets none of it. The
wizard's `on_mount()` fired a `@work(thread=True)` worker that called the
real `save_settings_to_cli_config()`, which wrote
`[first_run]\nsetup_started = true` into the actual
`~/.config/tldw_cli/config.toml` — a real user's live config file, mutated
by a "just checking" verification script. It was caught immediately from
the write in the log output, diffed, and the exact three added lines were
removed to restore the file; no other content had changed.

**What to do.** Before running any ad hoc script (not just `pytest`) against
code that can reach `save_settings_to_cli_config()` or any other real I/O
path, set the same isolation env vars the test suite's autouse fixture
uses — `TLDW_TEST_MODE=1`, `XDG_DATA_HOME`, `XDG_CONFIG_HOME`, `HOME`,
`TLDW_CONFIG_PATH`, all pointed at a scratch directory — *before* importing
anything from `tldw_chatbook`. "It's just a quick check outside the test
suite" is exactly when the suite's isolation fixture is absent.

---

## Redirecting the TUI's stderr blanks the pane — the app renders there, and an empty `capture-pane` looks like a hung app (TASK-15700, 2026-08-13)

**What happened.** A live check launched the app in tmux with the usual
recipe plus `2>$SCRATCH/app.log`, to keep the log out of the pane.
`capture-pane -p` then returned **52 blank lines** while the process sat at
~10% CPU — which reads exactly like "the app hung during startup". Two
launches and a round of log-archaeology were spent on that: the app's own
file log ended at `scheduler_configured`, and the redirected `app.log` turned
out to contain 16,537 lines of **ANSI render output** — the splash screen's
starfield. The render goes to **stderr**; sending stderr to a file (or
`/dev/null`) leaves the pane genuinely empty and there is nothing to capture.
Relaunching with no redirect at all painted the nav bar immediately.

**What to do.** Launch with stderr left attached to the pane. If a log is in
the way, read the app's own file sink under the profile's data directory
(`<data_dir>/<user>/tldw_cli_app.log`) instead of redirecting. And before
concluding a launch hung, check that a *process* is alive AND that something
was written where the render should be going — an empty pane plus a live PID
is more often a redirect than a hang.

---

## A green process test does not prove multiprocessing starts under Textual (TASK-18926, 2026-08-27)

**What happened.** The raw CLI executor's focused process suite passed, including
real spawned shells and process-tree cleanup. The first mounted Console run still
failed every command before launch. Textual had replaced `sys.stderr` with a
capture whose `fileno()` returns `-1`; the first spawn-context `Event()` started
CPython's process-global resource tracker, which blindly passed that sentinel to
`fork_exec` and raised `ValueError: bad value(s) in fds_to_keep`. The controller
correctly rendered its generic local `spawn_failed` marker, so only capturing the
underlying executor exception revealed the cause. Library ingest had already met
the same CPython/Textual interaction, but the separately built raw executor had
not inherited that launch guard.

**What to do.** Any feature that first constructs spawn-context primitives from a
mounted Textual worker must construct them under an fd-backed stderr (and serialize
the brief redirect because `sys.stderr` is process-global). Keep a fresh-process
regression with `fileno() == -1`; an ordinary executor test may reuse an already
running resource tracker and cannot prove first-launch behavior. Finish with a
mounted command that reaches the actual subprocess, not only a synthetic executor.

## A spawned worker replays package initializers in a fresh import order (TASK-22510, 2026-08-28)

**What happened.** The model raw-shell suites passed because their pytest process
had already imported Chatbook's Chat package. The first real command from a mounted
Console still failed inside the spawned worker before shell launch. In the fresh
interpreter, `raw_cli_executor` imported the general `input_validation` module;
that module eagerly imported `Chat.console_chat_models`, which executed the eager
`Chat/__init__.py` and `Library/__init__.py` chains. Library then imported
`sanitize_string` from the still-partially initialized validation module and raised
a circular-import `ImportError`. Preloading Chat made the same executor import pass,
which is why ordinary in-process coverage hid the defect.

**What to do.** Treat every spawn target's transitive imports as a fresh-interpreter
contract. Keep a subprocess regression that imports the target with the repository
root explicitly first on `sys.path`, and verify one mounted first launch as well as
the in-process suite. General boundary modules should not eagerly import feature
packages with nontrivial `__init__.py` files; defer the feature-specific dependency
behind the narrow function that needs it while preserving any established patch
seam.

## Credentials in a live run

A live credential pasted into a session is a real secret. Keep it in an env var for the
run; never write it to a config file that could be committed; and before committing,
confirm `git diff | grep -c "<key-fragment>"` is `0`. Advise rotation afterwards.

**Grep the key's own first characters, never the prefix family (TASK-34000.21,
2026-10-09).** A `grep -c "sk-"` over an isolated run's app log reported 18 hits and
was read as a leaked OpenAI key for a full investigation round. All 18 were the
worktree path: `task-34000-clarify` contains `sk-`. The rule above already says
"key-fragment" for this reason -- read the first 6-12 characters of the key file into
a shell variable (`K=$(head -c12 <key-file>)`, never echoed) and count THAT, and when
a pattern must stand in for the key, shape it like one (`sk-(ant-)?[A-Za-z0-9_-]{20,}`)
so a path or a task id cannot match. A false positive here costs as much time as a
real leak, and a check that cries wolf is one that gets skipped next time.

---

## Validate the multimodal fixture before blaming the request path (2026-08-21)

**What happened.** Console AGENTS.md native-provider UAT reached OpenAI with the
expected model, message roles, native tool schemas, and redacted credential logging,
but the first request returned HTTP 400 before any model output. The application
surface intentionally converted that into content-free provider failure copy, so the
response body was not available there. A minimal authenticated control request using
the same inline one-pixel PNG exposed the actual provider error:
`image_parse_error` / "unsupported image." Replacing only that fixture with a
synthetic 32x32 checkerboard PNG made the control return HTTP 200 and the unchanged
full native tool UAT pass. The original feature path was correct; the supposedly
convenient test image was not accepted by the real provider.

**What to do.** Before diagnosing a multimodal live failure as an adapter or message
conversion defect, send the exact image through a minimal provider control request.
Use a synthetic scratch image rather than repository/user content, require an HTTP
success from that control, and only then add tools, project context, and persistence
assertions. Tiny base64 fixtures that satisfy local shape tests are not proof that a
provider will decode them.

---

## SGR click columns from `awk index()` are byte offsets, not terminal columns

**What happened.** A Watchlists UAT drove the TUI with injected SGR mouse clicks,
computing each target column with `awk '{print index($0, "Items")}'` over
`tmux capture-pane` output. Clicking "Items" activated "Runs"; clicking
"New Source" toggled "Filters"; a modal's "Create" button ignored clicks that
`Enter` accepted. All three were filed or half-filed as hit-region defects.

None of them were real. `awk`'s `index()` counts **bytes**. Every line of this
app contains box-drawing and arrow glyphs — `▊`, `▔`, `▼`, `╭` — which are three
bytes each in UTF-8, so the byte offset runs ahead of the true column by three
per glyph already on the line. On one measured row:

```
New Source   char-col=169   byte-offset=181
Filters      char-col=186   byte-offset=198
```

A click computed at 185 "inside New Source" actually lands on Filters. The
error grows left-to-right, so the further right a control sits, the more
confidently you will click the wrong one.

`awk index()` is not the only source: `grep -bo` and `wc -c` are byte counters too,
and a 2026-08-03 Library ingest round re-derived this same bug through them —
mis-clicking a Clear button by ~12 columns and filing it as "dead to mouse", then
spending a diagnosis round proving the button was fine.

**What to do.** Compute the column by **character** position, not bytes:

```python
line = capture.splitlines()[row - 1]
col = line.find(label) + 1          # 1-based, character-accurate
```

Then verify the click did what you expected before concluding anything about
the app. A click that activates the *neighbouring* control is the signature of
this bug, not of a broken hit region — the app was fine every time.

---

## A terminal capture is not evidence about what rendered

**TASK-1210, 2026-07-27.** A new cadence dropdown on the Watchlists create form
appeared, in `tmux capture-pane`, to open with **no options at all** — just an
empty bordered box:

```
┌──────────────┐
│▊▔▔▔▔▔▔▔▔▔▔▔▔▎│
│▊  Every  ▼  ▎│
```

The pre-existing `All statuses` Select in the same pane looked identical, at
both 160x42 and 235x52. Two controls, two terminal sizes, same symptom: it read
as a screen-wide defect, and the next step was going to be replacing the Select
with a cycling Button to route around it.

It was not real. `Screen._compositor.render_strips()` shows all four options
painted:

```
PAINTROW 37: │  Every 15m   │
PAINTROW 38: │  Every 1h    │
PAINTROW 39: │  Every 6h    │
PAINTROW 40: │  Every 24h   │
```

**Widget state does not settle this either.** `select.region`, `overlay.visible`
and `overlay.option_count` are all *pre-paint* facts — they describe what the
layout engine decided, not what reached the screen. They were correct here, but
they would have been correct for a genuinely clipped overlay too. Only the
compositor answers the question actually being asked.

**What to do.** When a live capture suggests something did not render, confirm
with `Screen._compositor.render_strips()` before believing it, and certainly
before redesigning around it:

```python
strips = screen._compositor.render_strips()
row_text = "".join(seg.text for seg in strips[y])
```

This is the **fourth** capture-harness artifact on this programme — after the
byte-offset click bug above, a stale screenshot that produced a whole spec, and
a defect filed against a control that was working. The pattern is consistent
enough to state as a rule: **the harness is wrong more often than the app is.**
Terminal art is a hint about where to look, never a finding.

---

## `pilot.click()` can silently miss and no one tells you

**TASK-1264/Task 12, 2026-07-29.** An app-level Pilot test drove the
first-run wizard's Summary step to completion after a burst of rapid,
unsettled Back/Next clicks, then clicked its "Start chatting" exit button.
The click reported no error, but the wizard never dismissed — `current_step`
was unchanged 0.3s and then 10s later. `container._advancing` was `False`
and `can_proceed` was `True` the whole time, so nothing about the
container's own state explained it.

`Button.query_one(...).region` reported a plausible, non-empty, on-screen
rectangle, and `button.visible` was `True` — every pre-paint fact available
said the click should have landed. It was resolved only by asking the
compositor directly what widget actually owns that pixel:

```python
widget_at, _ = app.get_widget_at(*button.region.center)
assert widget_at is button  # was SummaryStep (the parent), not the Button
```

`pilot.click(selector)` computes its target coordinate from the selected
widget's own **cached** `region` attribute, then dispatches a mouse event at
that screen position — it does **not** verify the region still matches
reality. `Pilot.click()`'s own docstring says exactly this and is easy to
miss: it returns `True` only "if ... the selected widget was under the
mouse when the click was initiated" and `False` otherwise, with **no
exception** either way. A test that does not check the return value (every
test in this suite up to this point did not) cannot tell "clicked
successfully" from "silently missed."

**What to do.** For any Pilot test that drives a control through a **state
machine** (a wizard step, not a one-shot visual check), prefer driving the
widget directly over a pixel-coordinate click: `Button.press()` posts the
identical `Button.Pressed` message a click ultimately posts, and setting
`RadioButton.value = True` posts the identical `Changed` message a click's
`toggle()` would. Both still honor `disabled`/`display` correctly, so they
do not mask a genuinely un-interactable control — they only remove the
irrelevant risk of stale-region hit-testing. Reserve pixel-coordinate
`pilot.click()` for tests that are actually verifying the click surface
itself (hit-region size/placement, obscured-widget detection); check its
return value there, and cross-check with `app.get_widget_at()` or
`Screen._compositor.render_strips()` (see the entry above) rather than
trusting `region` alone.

---

## Related

- `lessons-testing-evidence.md` — why the green suite was not evidence

---

## When live behavior diverges from your probes on the same machine, diff the INTERPRETERS first (2026-07-31)

**Incident.** Four live-gate rounds of Console voice commands failed with "broken" /
"nothing", while every probe — headless controller, full-app harness, real-microphone
rig — passed on the same machine, same branch, same config. Three real defects were
found and fixed along the way (loop starvation, slow model, missing feedback), but the
final "nothing." had a one-line cause: the user launches with `python3`, which resolves
to `/usr/bin/python3` (system Python 3.9.6) — it has enough of the stack to run the app
and record audio (textual, sounddevice, faster-whisper) but no `webrtcvad`, so the
recorder delivers every frame, the silence gate never fires, and no segment, final, or
command can ever exist. Every probe ran on the repo `.venv` (Python 3.12, full stack).
Two interpreters, one machine, opposite behavior — and the degraded-VAD toast that
should have flagged it claimed "dictation still works; commands execute when you stop",
which was no longer true under the current architecture.

**What to do.** The first question when a user's live run contradicts your own live
verification is "which interpreter/environment ran it?" — `which python3` costs one
second and would have cut three rounds of debugging to zero. Give run instructions with
the ABSOLUTE venv python path, never bare `python3`. And when a feature degrades
without a dependency, the warning must state the actual current consequences — copy
written for an old architecture ("commands execute when you stop") becomes actively
misleading after a rework and nobody re-reads it unless a review targets it.

**Later incident (TASK-32822, 2026-09-18).** A shutdown database probe run with
bare `python3`/SQLite 3.51.0 could not open six private databases read-only. The
identical probe using the app's `.venv` Python 3.12/SQLite 3.49.1 passed all ten
without changing the database files. Run lifecycle probes with the same explicit
interpreter as the app and record the runtime; this observation alone does not
establish a SQLite compatibility defect or database corruption.

---

## Scratch-profile live launches: copy `chromadb/` too, expect a config rewrite, and the real provider lever is `[API] default_api` (PR-3 Task 8, 2026-08-03)

**Incident.** Live-verifying the Library's honest RAG answering (PR-3 Task 8) needed a
scratch profile pointed at a copy of the real Library DBs, with a real provider
configured, launched via `TLDW_CONFIG_PATH`. Three things about that recipe were wrong
on the first attempt, each costing a full relaunch to diagnose.

**1. The DB-copy recipe must copy `chromadb/` too, BEFORE first launch.** The plan
copied only the SQLite DB files. The app auto-creates an empty `chromadb/` directory
the moment it boots against a scratch profile with none present. Copying the real
`chromadb/` directory in AFTER that first boot nests it under the auto-created one
instead of replacing it, so embeddings resolve against the empty nested copy and
retrieval looks broken for a reason that has nothing to do with the code under test.
This is exactly what happened on the first attempt. Copy `chromadb/` in the same
pre-launch pass as the DB files, never after.

**2. The app rewrites its scratch config on boot.** A scratch `config.toml` written by
hand with an `[API]` table already present gets a SECOND `[API]` table appended by the
app's own startup config-write path. A duplicate table is enough to make the first-run
wizard reappear on the next launch, overriding the scratch config's intent (skip
first-run, use a real provider). Do not hand-author a config and trust it to survive
untouched — expect the app to rewrite it, and diff the file AFTER first boot, not just
before.

**3. The real-provider lever is the legacy `[API] default_api` key, not
`[llm_api_settings] default_api_endpoint`.** The verification plan pointed a scratch
config at the latter, which the running app never reads for this purpose, so the
provider stayed unconfigured despite the file looking correct.
`resolve_library_rag_answer_provider()` (`Library/library_rag_answer_service.py`) reads
`config.default_api_endpoint`, which `config.py` resolves from `[API] default_api` — the
legacy key, still the one a live launch actually honors.

**What to do.** For any scratch-profile live TUI verification against real Library data
and a real provider: copy `chromadb/` alongside the SQLite DBs in the SAME pre-launch
pass, before the scratch profile is ever launched; treat the scratch `config.toml` as
something the app WILL rewrite on boot and diff it AFTER first launch rather than
trusting the hand-authored version; and set the provider via `[API] default_api`, not
`[llm_api_settings] default_api_endpoint`.

---

## A control that moves when the form changes produces phantom "dead click" bugs (2026-08-04)

**What happened.** Two consecutive Library ingest critiques reported an intermittent
**dead Start button**: a click at the commit moment that produced no job, no toast, and
no queue row, while the identical click worked moments later. It was filed as a
suspected event-handling defect and cost a round of investigation plus a regression
test that could never fail, because the harness reproduces nothing.

The mechanism turned out to be geometric. Typing a valid path replaces the gate line
("Enter a file path to start.") with a forecast line and a commit summary — **the Start
button moves down three rows**. A driver that reads the button's coordinates, types a
path, and then clicks is clicking where the button *was*. The evidence arm hit the same
trap in its own probe run, re-located the button in a fresh capture, and the first
click submitted in 0.18s.

**What to do.** Re-locate every control **in the same capture you click from**, never
from one taken before the last state-changing keystroke:

```bash
ROW=$(tmux -L "$SOCK" capture-pane -p | grep -n "Start ingest" | head -1 | cut -d: -f1)
COL=$(tmux -L "$SOCK" capture-pane -p | sed -n "${ROW}p" \
      | python3 -c "import sys; print(sys.stdin.readline().find('Start ingest')+5)")
```

And treat "the same click works sometimes" as a **layout-shift** signature, not a
hit-region defect — the two look identical from outside and only one of them is real.

---

## Critique scores from different agent instances are not like-for-like (2026-08-04)

**What happened.** Seven rounds of dual-agent design critique on one surface scored
21 → 24 → 29 → 25 → 26 → 31 → 22 out of 40. Read as a time series, round 7 looks like a
nine-point collapse immediately after four approved improvements shipped. It was the
opposite: the round-7 reviewer drove paths no previous round had touched (typo paths,
404 URLs, Retry behaviour, measured WCAG contrast, cross-run counter reconciliation)
and graded harder — while the same round's **mechanical arm ran 14 probes against every
shipped behaviour and all 14 passed**, the first fully clean run of the arc. The dips at
rounds 4 and 7 were both new coverage; the two genuine regressions in the whole arc were
each caught by mechanical probes, not by the score.

**What to do.** Treat the score as a **prompt for reading the findings**, never as the
finding. When it moves, say why in the same breath, and cite the comparable signal:

- **Comparable:** deterministic probes over fixed behaviours, pass/fail, same script.
- **Not comparable:** a judgement score across agent instances, prompts, or coverage depth.

Keep a mechanical arm in every round precisely so there is something to compare when the
judgement number swings, and never report a delta without stating whether coverage
changed underneath it.

---

## A backend fix proven by a unit test can still be dead code from the only real UI entry point (2026-08-04)

**What happened (TASK-2450, voice-profiles slice 1).** Two review-and-test-passed fixes
turned out to be unreachable from the app they shipped in, and only driving the real TUI
against a real OpenAI account found either one.

1. A slice fixed `_generate_legacy`'s provenance construction so a legacy-provider TTS
   generation would carry a `TTSRequestedSelectionSnapshot`, making "Save result as
   profile" eligible — reviewed, unit-tested, green. Live-clicking Generate in the real
   Playground never made the Save button appear. The Playground pane is *always*
   constructed with a non-`None` `studio_preferences` snapshot (`UI/STTS_Window.py`), so
   every real click's request carries `studio_preferences != None` and the dispatcher
   (`_generate_tts_worker`) always routes to `_generate_studio_effective`, never to
   `_generate_legacy` — which is only reachable when `studio_preferences is None`, a state
   the live UI can never produce. `_generate_studio_effective` had its own, separate,
   untouched provenance construction that only fires for `provider_id == "audio_cpp"`.
   The fixed function was correct and completely unreachable.
2. In the same slice, the backend's assignment path (`TTSProfileService.set_assignment`,
   the character resolver) was correctly extended to accept the new provider set, and a
   profile classified `"unverified"` accordingly. The **client-side** Select widget that
   is the only way to create an assignment (`personas_character_tts_widget.py`,
   `_profile_changed`) still read `if option.availability != "available":
   self._restore_selected_value()` — written when `"available"`/`"unavailable"` was the
   whole vocabulary, never taught the new third state. Every attempt to assign a legacy
   profile silently reverted with no error. The backend was correct; the one widget that
   calls it was stale.

Both were found by clicking the real button in a real running app, not by reading either
function in isolation — a code reviewer reading `_generate_legacy`'s diff has no reason
to go looking for a sibling function with the same job, and a reviewer of the assignment
service has no reason to open an unrelated, untouched widget file three directories away.

**What to do.** When a fix changes what one function accepts, ask a second question
before calling it shippable: **is this the function the real UI actually calls on the
path a user takes?** `grep` for the dispatcher/conditional that chooses between it and
any sibling implementing the "same" behavior, and check what determines the choice at
the actual call site — not what the test harness passes. Separately, `grep` for every
manual string comparison against a status/enum field the change touches
(`!= "available"`, `== "unavailable"`, etc.) outside the files the diff itself modified;
a new state must be taught to every comparison, not just the ones in the changed files.
Live-clicking the real affordance is the cheapest thing that reliably catches both
shapes — a unit test that constructs the request/selection by hand cannot, because it
never asks who else was supposed to construct it that way.

**Addendum (2026-08-05, TASK-2453 fix): the same stale check can exist at two layers, and fixing the one you found does not prove you found all of them.** Shape (2) above (the Roleplay assignment Select silently refusing anything not exactly `"available"`) turned out to have a **second, independent copy** one layer deeper: `personas_screen.py`'s `_character_tts_assignment_worker` had its own `if tokens[1].state != "available": return`, entirely separate from the widget's own gate, with no log line and no error on the silent early return. Fixing only the widget (its own `Select.Changed` handler correctly stopped reverting the value) produced a **convincing false positive**: the Select's displayed value updated immediately, matching what a successful assignment should look like — but navigating away and back showed it had reverted, because the message posted correctly and then hit the second gate on the way to the database. The paragraph above already prescribed the right process (grep every manual comparison against the touched enum, everywhere, before calling a fix complete) — and it was not followed mechanically the first time around; the second gate was found only because live re-verification checked **persistence across a remount**, not just the widget's own immediate-post-click state. The generalizable rule, sharpened: after fixing a UI-level stale-enum-comparison bug, grep the *whole codebase* for the same literal comparison pattern (`!= "available"` was one string away from the actual second occurrence) before declaring the feature reachable, and verify any "it looks assigned now" result survives a full remount/reload — an optimistic local render and a persisted round trip look identical for exactly as long as you don't check.

**Second addendum (2026-08-05, TASK-2450 AC#8/#9, found by review not live verification): there was a third instance, one layer further out.** `TTSProfileService.commit_portable_profile_import` — the character-*import* path, not the Roleplay assignment path either of the first two instances lived in — had the identical `current.availability == "available"` gate blocking auto-apply of an imported legacy voice, plus three toast strings inheriting the same "not currently available" mislabel. This one was **not** caught by the live-verification sessions that found and fixed the first two; it was caught by a reviewer explicitly re-running the "grep for every occurrence of this comparison" step this same entry already prescribes, against the full diff, as its own dedicated pass — confirming the remedy works when actually performed as a full-codebase sweep rather than scoped to the one feature just fixed. Three independent occurrences of one enum being taught in exactly two of its three call sites is not a coincidence of this feature; it is what happens whenever a state gains a new value after several call sites already hard-coded the old two. **The actionable form going forward:** when a value's vocabulary grows (two states becoming three, in this repo's case), grep is cheap enough to run as its own numbered step *before* any live verification, not as a thing live verification occasionally happens to surface — treat "how many places compare against the old vocabulary" as a question with a countable, checkable answer, not a hunch.

**Third addendum (2026-08-06, slice-3 TASK-4 review): the sweep the two addenda above prescribe is real and it works — and it structurally cannot see the fourth shape.** Slice 3 added a *second failure domain* to an existing bounded-code table: alongside the four character-voice resolution codes, two new `default_profile_*` codes, each with copy naming the app-wide default voice instead of a character's. The implementer ran exactly the full-codebase identifier sweep this entry prescribes (`_RESOLUTION_COPY`, `_GLOBAL_OVERRIDE_CODES`, `CharacterTTSResolutionError`, `CharacterTTSResolutionCode`), and the sweep was **accurate and complete for every surface that references those identifiers**. It still missed the defect, because the defect was not a reference to any of them: `app.py::_offer_tts_global_override` built its `ConfirmationDialog` from a **hardcoded literal** — "The assigned character voice could not be resolved" — shown for *every* override offer. So a user with no character in play, whose app-wide default voice had been deleted, was asked to consent to a voice substitution by a dialog describing a character assignment that did not exist. The toast (built from `event.error`, i.e. the bounded copy) was correct; the prompt the user must read *in order to consent* was not.

**Why the grep could not find it.** An identifier sweep finds code that *reads* the state. It cannot find code that *restates the state in prose* — a string literal that duplicates, in English, an assumption the code no longer guarantees. The dialog was correct when exactly one failure domain existed; adding the second falsified a sentence in a different file that nothing links to the code table.

**What to do.** When a bounded vocabulary gains a new *domain* (not merely a new value), run a second sweep the identifier grep cannot substitute for: grep the **old copy's distinctive phrases** across every user-facing string in the repo — here, "character voice" / "assigned character" — and for each hit ask whether it is still true for every path that now reaches it. Then apply the structural remedy so the next domain cannot reintroduce it: the fix threaded a `domain` field derived *from the code itself* (frozenset membership, not a per-call-site argument) through to the UI, which selects from a bounded copy dict with an honest neutral fallback for an unknown domain — making desync impossible by construction rather than by discipline. **The general principle: a hardcoded sentence is an untested assertion about program state. Audit user-facing copy by asking "what does this screen claim, and is that true on every path that reaches it," not by grepping for symbols the copy never mentions.**

---

## Notification storage and visible toast behavior need separate checks

**What happened.** TASK-2154.16 (FB-05) added an error toast on Console stream
failure. The notification fired correctly — visible in `app._notifications` with
`severity="error"`, alive 2.5s after posting — yet the UAT SVG capture
(`app.save_screenshot`, Textual 8.2.8) showed no trace of it, and neither did a
control probe that called `notify()` manually and screenshotted 0.3s later. The
toast rack was absent from SVG exports in that pilot configuration, so a
screenshot alone could not establish whether the notification was posted.

**Follow-up incident (TASK-32629, 2026-09-15).** Prompt Copy/Export journeys
passed in the headless production-CSS harness, but the same sequence under
`LinuxDriver` at 80×24 stacked two toasts over focused Copy and the FileSave
Save button. Waiting for the action to paint merely waited 1–3 seconds for
toast expiry. This native run's SVG did contain the toast rack; the
[before capture](../../Docs/superpowers/qa/2026-09-15-prompt-export/before-picker-80.svg)
shows both notices covering Save. Inline Prompt status feedback resolved the
obstruction without moving focus or rebuilding fields.

**What to do.** Assert notification text and severity in `app._notifications`
to establish posting, then check the next focused control in the actual native
journey to establish visibility. Do not generalize one headless driver's toast
capture behavior to every runtime, or mask obstruction by waiting for expiry.
Inspect the rendered native capture and terminal output when they disagree with
a headless check.

---

## A child return code does not prove `asyncio.Process.wait()` can finish when descendants inherit its pipes (TASK-3792, 2026-08-08)

**What happened.** The managed audio.cpp supervisor's injected-process suite was
green, but the first real subprocess fixture on macOS exposed a cleanup hang. The
exact child exited and its `returncode` became available; a test-only descendant
kept the child's inherited stdout/stderr descriptors open. The supervisor's sole
`Process.wait()` call nevertheless remained pending, so cleanup could not reach
the output-drain join or generation retirement. Waiting harder, cancelling drain
readers, or signaling the descendant would either remain unbounded or violate
the exact-child ownership contract.

**What to do.** Characterize subprocess ownership with a real executable fixture,
including a descendant that holds inherited stdout/stderr after the owned child
exits. Keep exactly one reaper task. Once that task observes the exact child's
return code, immediately invalidate public endpoint, readiness, health, and
catalog evidence even if `wait()` and pipe cleanup are still pending. Close only
the parent's pipe transports so the existing wait can finish; independently
bound and join/cancel the drain tasks. Assert cleanup finishes while the
descendant is still alive, then let the test finalizer kill only its captured
fixture PID. Injected launchers remain useful for races, but they cannot prove
event-loop child-watcher and pipe-transport behavior on the host platform.

---

## `.value = "x"` in a Pilot test cannot see a widget that never paints its own text (TASK-13154.1, 2026-08-09)

**What happened.** Live-verifying the new Settings ▸ Agents CRUD editor (fleet
PR-1), clicking into the Name field and typing produced no visible change at
all — not the typed text, not even the field's own placeholder. Tab-cycling
focus between fields *did* move a visible border, and blindly typing anyway,
then pressing Save, produced `Saved 'researcher'.` and a correct row in the
list — so the value was reaching `Input.value` and the DB write was correct.
The bug was 100% cosmetic and 100% severe: a real user typing into this form
sees nothing happen, no matter how many characters they type, with no error.

Root cause: `AgentsSettingsPanel`'s four `Input(...)` calls omitted
`classes="settings-compact-input"` — the one class every other Settings Input
in this screen carries. `.settings-input-row { height: 1 }` (task-1586's
one-row control convention) gives the row exactly one line; `.settings-compact
-input` is what turns off Textual's default 3-row bordered `Input` chrome
(`border: none; border-left: solid …`) so the single row is spent on text, not
on a border. Without the class, Textual's default border ate the only
available row, so the field painted a slice of box-drawing characters (a
"┌────" top edge when focused, a squashed "▔"-style artifact unfocused) and
**never painted the placeholder or the value on any state** — not empty, not
typed, not populated via a ListView selection round-trip.

**Why every existing test passed anyway.** `Tests/UI/test_settings_agents_category.py`'s
four tests all write `panel.query_one("#agents-name-input").value = "researcher"`
directly and assert against `.value` afterward — never a real keypress, never
a render check. That is the only way this class of tests can exercise the
widget, and it is structurally blind to "does this widget paint what it
holds" — the exact shape the "geometry assertions, not just display/text"
entry in `lessons-testing-evidence.md` already names, now with a `Switch`
widget confirmed as a second instance in the same panel (the Enabled switch's
render is a narrow fixed-width glyph, not a crushed border, but it is the
*only* raw `Switch` in the whole Settings screen — every sibling category uses
a button-as-toggle instead — so it too had zero prior test coverage of "does
a click on it actually change `.value`").

**What to do.** When a new Settings (or any `.settings-input-row`-family)
field uses a bare `Input`/`Switch`/similar without copying the class list of a
working sibling field verbatim, grep the screen for the compact/style class
every other instance of that widget carries and add it explicitly — do not
assume default widget styling is safe inside a height-constrained row. And
before trusting a form's Pilot-test coverage, check whether any of its
assertions actually simulate a keypress or a real click-and-observe against
the compositor; a suite built entirely from `.value = "x"` assignments proves
the data model works and says nothing about whether a human can see or drive
the same field.

---

## The app's own config-rewrite-on-boot can corrupt its own file into invalid TOML, and the failure mode is a silent profile swap, not an error (TASK-13154.1, 2026-08-09)

**What happened.** Mid live-verification of the same fleet PR-1 task, a
scratch profile launched via `TLDW_CONFIG_PATH=<scratch>/config.toml` (the
standard recipe: `[general] users_name = "verify_x"`) started opening real
`~/.local/share/tldw_cli/default_user/*.db` file handles — the actual live
user's profile — confirmed via `lsof -p <pid>`. This was caught, the process
was killed immediately, and a direct check of `default_user`'s tables
(`agent_definitions`, recent `conversations`, `agent_runs` for today's date)
confirmed nothing had actually been written there; only benign WAL-mode mtime
touches occurred. No real damage, but the near-miss is the finding.

Root cause: across two boots of the same scratch config, the app's own
config-normalization write path appended a *second* `api_key = "…"` line into
an `[api_settings.openrouter]` table that already had one (each boot rewrites
the file — see the existing "app rewrites its scratch config on boot" entry
above) — producing a table with the same key defined twice, which is invalid
TOML (`tomllib` raises `"Cannot overwrite a value"`). `TLDW_CONFIG_PATH` was
confirmed correctly set in the process's own environment
(`ps -wwE -p <pid>`) and the *config file itself* was never touched (its mtime
never moved) — the corruption was entirely inside the scratch file the app was
supposed to read from, not a config-path/env-var isolation failure. With the
file unparseable, every setting inside it — including `users_name` — silently
had nowhere to come from, and `get_user_folder_name()`'s own fallback
(`"default_user"`) took over with no error, toast, or log line naming the
parse failure. The first-run wizard also re-offered itself on that same boot,
consistent with the loader seeing none of the `[first_run]` flags that were,
in fact, sitting right there in the (invalid) file.

**What to do.** Never hand-edit a scratch `config.toml` a running app has
already rewritten without validating it parses (`python3 -c "import tomllib;
tomllib.load(open(path,'rb'))"`) immediately after the edit AND immediately
after the next boot — a `printf >> file` append that looked fine in isolation
combined with the app's own next rewrite pass to produce the duplicate key;
neither edit alone was the problem. After any multi-boot scratch-profile
session, confirm isolation held by `lsof`-checking the actual running PID for
open file handles under the real profile directory (`grep -o
"default_user\|<scratch_profile_name>"`), not just by trusting the launch
command's env var — a `ps -wwE` showing the right `TLDW_CONFIG_PATH` is
necessary but, as this incident shows, not sufficient evidence that the
*content* of that file is still valid. This is also a real product defect
independent of the verification recipe: a config loader whose own
normalization pass can write itself into unparseable TOML, with no visible
failure and a silent fallback to the default profile, is a data-integrity and
privacy-boundary risk for real users, not just scratch-profile verification —
filed as task-13157.

## Your own library may not contain the precondition the defect needs — check it before the live check counts (TASK-4110, 2026-08-10)

**Incident.** TASK-4110's failure mode is structural: a keyword-only document
cannot enter hybrid's fused top-k *when the vector leg returns k or more
distinct documents*. The closing task's live check was to run a keyword-only
query against a scratch profile holding a copy of the real Library DBs and
vector index, per the usual recipe. One `sqlite3` count over the copied
`chromadb/chroma.sqlite3` first, purely to pick a target, showed what the
recipe would have hidden: **453 embeddings but only four distinct documents**
(450 of them chunks of one media item). The vector leg on that library can
never fill a top-5, so a keyword-only row was going to appear no matter what
the fusion weighting was — the very sighting the task's own description warns
is not evidence. The check would have rendered a green screenshot of the
intended behaviour while proving nothing about the fix.

**What to do.** Before running a live check, write down the *precondition* the
defect requires and query the live environment for it — row counts, distinct
ids, index population — rather than assuming a copy of real data is
representative. Real personal data is usually *smaller and lumpier* than the
test fixtures, so the shape a bug needs is often exactly what it lacks. If the
precondition is absent, build it through the app's own paths (here: 60 real
documentation files ingested via `index_entries`, the seam both production
indexing routes converge on, giving a 64-document library) and say in the
write-up that you did, and why. Then run **both arms in the same UI on the same
data** — ship value, then the previous value, one constant apart. That pair is
what turns "the row I hoped for appeared" into evidence: here the shipped value
put the keyword-only document in the last visible slot and the reverted value
put an ordinary vector row there, with the four rows above it byte-identical in
both runs — which also proves the change did not disturb the ranking it was not
supposed to touch.

## Importing the test harness outside pytest is NOT config-isolated (2026-08-10, task-4023 Task 3)

**Incident.** While root-causing a scroll race, three quick probes ran
`python - <<EOF` scripts that imported `Tests.UI.test_library_shell`'s harness
helpers directly and drove a real `LibraryScreen` (typed a query, pressed Run).
The probes "used the same harness as the green tests", so they looked safe —
but the `TLDW_CONFIG_PATH` bootstrap that isolates the suite lives in
`Tests/conftest.py`, which only runs UNDER PYTEST. The probe's app therefore
resolved the REAL user config, and the query it executed ("tides") was
persisted into the live `~/.config/tldw_cli/config.toml`
`[library.search] history` by `_save_library_search_history`. Found only
because the close-out self-review greped the live config; repaired by hand.

**Rule.** The harness is not the isolation — the conftest is. Any ad-hoc
`python` invocation that imports app or test modules must set
`TLDW_CONFIG_PATH` to a scratch config itself, or be written as a real
(possibly throwaway) pytest test. After ANY non-pytest probe that could have
driven app behavior, grep the live config for the probe's own inputs before
declaring the session clean.

## A refusal gate after imports is not a refusal gate (TASK-15262, 2026-08-11)

**Incident.** The first visual-compaction evaluation CLI checked
`--confirm-billable` before its explicit `load_settings()` call, which looked
like a safe charge boundary. A dry `--help` run still imported
`tldw_chatbook.Chat.console_provider_gateway` at module load. Importing the Chat
package transitively initialized `config.py` and attempted to create or update
the normal profile before argument parsing; on the verification machine it
failed against the real profile path. The command made no provider request, but
its supposed refusal/help path had already crossed the profile boundary.

**Rule.** For confirmation-gated or profile-isolated CLIs, keep every
application import that can initialize config behind the validated boundary.
Prove both `--help` and the unconfirmed refusal path in a subprocess whose
`TLDW_CONFIG_PATH` points to a nonexistent file, then assert that file was not
created. A guard is only real if importing the command cannot bypass it.

## Detecting Textual focus from a captured pane: diff the STYLE, not the line — a ticking counter is not focus (supervisor-fleet PR 3a-1 Task 7, 2026-08-11)

**Incident.** Live-verifying the Console fleet panel's per-row cancel (focus a
sub-agent row, press `Delete`) needed a way to know *when* the row had focus, since
`tmux` gives no focus readout. The first attempt tabbed one key at a time and compared
the row's captured line by `md5`, treating any change as "focus moved here". It fired on
Tab #2 — and it was wrong twice over:

- The row's text contains a **live elapsed segment** (`· 48s`). It ticks. Any
  line-content hash changes on its own, with no focus anywhere near it.
- Tab **scrolls the rail** as focus walks widgets above the panel, so the row's line can
  move or disappear entirely; `grep | head -1` then returns empty, whose hash also
  differs.

Both false positives were "confirmed" by a capture that looked right. Meanwhile the real
signal is one CSS rule — `.console-inspector-section-row:focus { background: ... }` — so
the honest probe is to extract just the background SGR codes from the row's line
(`grep -o '48;2;[0-9;]*'`) and watch for the focus tint appearing. With that, the row was
found at Shift-Tab #7 and `Delete` cancelled the child for real (`running` → `cancelled`).

Three live sub-agents were spent chasing this: each check needed a child still running,
and the diagnosis cost longer than the children lived.

**What to do.** To prove a Textual widget has focus from a terminal capture, find its
`:focus` rule in the TCSS first and assert on **that specific style token**, not on the
line's bytes. Never treat "the captured line changed" as evidence about focus when the
widget renders anything time-varying. And prefer `Shift+Tab` when the target sits near
the end of a scrollable container — walking forward from the top scrolls the target out
of the very capture you are reading.
## PNG compression is not image-token compression (TASK-15482 / TASK-15505, 2026-08-11)

**Incident.** The first valid raw-context visual-compaction run sent two
deterministic PNG pages to GPT-5.6 Terra and used 2,909 input tokens versus
1,060 for the text control. The PNGs were compact on disk, but the provider
charged 174.4% more input. TASK-15505 then traced the geometry: the renderer
drew each page on a 512x512 logical canvas and mechanically enlarged it to
1024x1024 before dispatch. Current OpenAI image-input documentation says
GPT-5.6 omitted/auto detail preserves original dimensions and meters 32x32
patches, so the enlargement changed each page from 256 raw patches to 1,024
without adding transcript content.

**What to do.** For image-context optimizations, record the exact dispatched
dimensions, detail setting, model family, and provider-reported usage. Treat
local byte size and raw patch geometry as diagnostics only, never as measured
token savings. Remove redundant geometry in an evaluation-only renderer first,
then run the same downstream quality gate before changing production; smaller
text can reduce recall even when its patch count is lower.
## `extra="allow"` on a request model says nothing about the server (task-3309)

**Incident.** The Library forwarded per-type ingest options to the server by
name, relying on `MediaIngestJobSubmitRequest`'s `extra="allow"`. That was read,
for months, as "the server accepts these". It does not mean that — it only means
the *client* will serialize them onto the wire. The receiving endpoint binds
each form field with an explicit `Form(...)` and never reads `request.form()`,
so FastAPI discarded every undeclared field silently and answered `200`.
Nineteen fields were in that state: a user could set OCR language, speaker
diarization, timestamps or VAD in server mode and nothing at all happened, with
a successful-looking job to show for it.

**Why nothing caught it.** Two of the repo's own tests asserted the broken
names travelled verbatim (`assert kwargs["pdf_engine"] == "docling"`), which
converted the silent drop into a requirement. Every one of them passed.

**The check that works.** Ask the *running server* what it declares —
`/openapi.json` enumerates the endpoint's form fields — and assert that every
field the client puts on the wire is in that set. Capture the list as a fixture
with its provenance so the assertion is against a real server of a known
version, not against a hand-written list that drifts the same way the code did.

**Widen it past the obvious loop.** The first version of the guard checked only
the per-type options loop and passed. The nineteenth field,
`force_regenerate_embeddings`, was named in the *service method's own signature*
and sent on every submission. Check what reaches the request, not what one
code path contributes to it.

**"No server equivalent" is a claim about the whole server, and it needs the
whole server to back it.** The first version of this fix labelled eleven fields
"no server equivalent" on the strength of one endpoint's schema. The owner
pushed back -- "the server should have full support" -- and was right. Checked
against the server *source*, two of them (`transcription_provider`,
`translate_to_english`) are real capabilities of the transcription core that its
HTTP API simply does not expose; two more are server-side config rather than
request fields; one is accepted on a different endpoint; and two were not
missing at all -- they are accepted by the web endpoint that the client already
routes to correctly. Only four were genuine absences. The behaviour (do not send
them here) was right either way, but the *reason* attached to each one is what a
reader acts on later, and four of the seven wrong reasons pointed at the wrong
repo to fix. Compare endpoint surfaces before concluding a capability is
missing: `/media/add` turned out to be a strict subset of
`/media/ingest/jobs`, so "the client is on the wrong endpoint" was also wrong.

**A blocked live call is not a blocked verification.** Real submissions were
impossible here (the instance rejected the configured API key, and its key is
env-only on the server process). That did not weaken the finding: a field the
endpoint never binds cannot take effect, whatever a submission would have
shown. Reach for the server's own contract before concluding a live check is
unavailable.

**Postscript: the key existed.** The live check was called impossible because
`~/.config/tldw_cli/config.toml` held a stale key the server rejected. The real
one was in the server repo's own `Config_Files/.env` all along. Before
recording a live check as blocked on credentials, look in the server repo -- the
running process was started from it.

---

## Trace the whole stream sequence, not only the first failing event (TASK-16074, 2026-08-13)

**Incident.** Moonshot's paid Kimi K3 native-tool UAT failed behind Console's
safe synthetic 502. A keys-only trace of the first rejected SSE event isolated
`system_fingerprint`; the parser fix passed every deterministic and joined
fixture, but the paid UAT still failed. The next structural trace found terminal
`choices[0].usage`; supporting that also passed the suite, but the paid UAT still
failed because Moonshot repeated the identical usage mapping in the following
top-level empty-choice event. The first probe was correct but incomplete: three
valid shapes appeared at different points in one live stream.

**What to do.** When a strict streaming parser rejects a real provider, trace
the complete event sequence using only key names, container types/counts,
bounded enums, and parser state transitions. Do not stop after the first
unexpected field, and do not log raw values or bodies. Turn every newly observed
sequence rule into RED/GREEN coverage, including negative controls for repeated,
conflicting, misplaced, and JSON-type-distinct data. A first-event trace proves
one incompatibility; only consuming the whole live stream proves the contract.

## Pilot-mouse tests cannot certify real-terminal mouse flows (console text selection, 2026-08-15)

**Incident.** The Console drag-text-selection feature passed 400+ pilot-driven
widget tests (including a real-ChatScreen smoke test) and still did nothing in
kitty, iTerm2, and Terminal.app. Three successive live-spike rounds each found a
defect invisible to the synthetic suite: (1) real-terminal `MouseDown`/`MouseUp`
events arrive with `event.widget` unset -- Textual's screen forwarding only
assigns it on the translated `MouseMove` path -- so arming logic keyed on
`event.control` no-oped while pilot events (which carry the widget) stayed
green; (2) a menu anchored via `dock: top` + `styles.offset` painted translated
by the offset but CLIPPED to the un-translated dock slot, and hit-tested at the
un-translated region, so most buttons were invisible AND unclickable; (3) a
drag's synthesized release Click can dispatch LATE, after an intervening press
already consumed the suppression flag it relied on. Every fix shipped with a
regression test that drives the REAL event shape (`widget=None`), the real
anchor geometry, or the real message ordering.

**What to do.** A mouse-interaction suite is not certified until the flow has
run in a real terminal. When pilot tests pass but the live terminal disagrees,
instrument the widget's event handlers to a scratch log and diff the real event
shapes against the synthetic ones before touching logic. Anything anchored or
positioned in Textual must use `position: absolute` + `absolute_offset` (the
tooltip mechanism, where region/paint/clip agree) -- never `dock` plus
`styles.offset`, whose paint and hit regions diverge. Interaction suppression
meant for a synthesized follow-up event needs its own one-shot token, not a
shared flag that other handlers consume.

## `position: absolute` still eats 1fr budget in textual 8.2.8 — screen-mounted overlays need `overlay: screen` (console "black bar" spike, 2026-08-16)

The user's screenshots of the Console all showed a black bar of dead rows under
the composer whenever a selection was active. Three vision passes analyzed the
selection menu (my most recent work) and called it correct — which it was; the
menu was also the *cause*. Textual 8.2.8's vertical layout excludes
`position: absolute` children from sibling stacking
(`layouts/vertical.py`: `if not overlay and not absolute: y = next_y`) but
still passes **every** child's height into `resolve_box_models`, the fr
denominator — so the 9-row menu mounted on the screen silently subtracted 9
rows from `#screen-content`'s `1fr`, floating the composer above dead rows.
`overlay: screen` is the style that removes an overlay from the container's
flow math entirely; `absolute + overlay: screen` keeps the anchor and frees
the budget. Fixed in d2b4d2630.

Two process failures made this cost hours: (1) every reproduction attempt
measured layouts **without the menu open**, because the harness flows that
mount the menu didn't have a 1fr sibling for it to rob — the defect's
precondition (screen-mounted overlay + 1fr sibling) never existed in one
place until the real app was booted with the menu mounted; the "Your own
library may not contain the precondition" lesson above is the same trap.
(2) I analyzed what I had most recently changed instead of what the user was
pointing at. A temporary keybinding that dumps the live geometry of the whole
bottom chain (F12 → regions/display/dock/height of every screen child) turned
one angry screenshot into an exact attribution — screen-children dumps beat
fixed-widget dumps because they can name a consumer you didn't think to ask
about.

## Mouse capture reroutes the synthesized Click to the capturer — pilot clicks bypass capture entirely (console "dead buttons"/"can't select messages" spike, 2026-08-16)

Two live-only mouse defects, both invisible to pilot tests, both traced only
after a user-run F12-style event dump:

1. **The drag's synthesized release Click can arrive after `just_finished`
   was already consumed.** The row guard's `or` chain short-circuited past
   `consume_release_click()` and did not stop the event, so the artifact
   click bubbled to the transcript's `on_click`, whose dismissal cleanup
   (`_remove_selection_menu` → `row.clear_selection()`) erased the selection
   the just-opened menu existed to act on. Every selection-dependent menu
   action then read an empty quote and hit the silent blank-selection guard
   — "buttons only work once", because the first menu of a session usually
   won the message-queue race and later ones (after a modal round-trip
   reordered the queues) reliably lost. One-shot suppression tokens must be
   consumed at EVERY layer that can see the artifact, and the artifact must
   be `stop()`ped where identified.
2. **A plain click's synthesized Click routes to the mouse CAPTURER, not the
   widget under the pointer.** Arming the selection drag captures the mouse
   on press; the capture only releases when the MouseUp is *processed*, which
   happens after the Click was already forwarded — so the click landed on
   the transcript while the row the user clicked never saw it, and mouse
   click-to-select a message never toggled in any real terminal. Pilot
   `click()` computes the target itself and delivers directly, bypassing
   capture — the same pilot-vs-real divergence class as the phase-1 arming
   bug. Widgets that capture on press must re-dispatch clicks themselves:
   the transcript's `on_click` walks `event.control` (the true target,
   preserved on the synthesized event) up to the row and applies the row's
   click semantics.

Fixed in 78cd9aeba and 86f5807c9. The diagnostic pattern that cracked both:
log events at the WIDGET level (menu received down/up, hit-test result,
app-level `_mouse_down_widget`) and — when the chain completes but nothing
happens — at the app's raw-event boundary. A fixed widget list cannot name a
consumer you did not think to ask about; a screen-children dump can.

---

## A pytest probe outside the repo tree runs with NO conftest — no sandbox, no egress guard (TASK-16198, 2026-08-15)

**Incident.** While tracing the knowledge_entry teardown egress, a scratch
probe test was written to the session scratchpad (`/private/tmp/...`) and run
with `pytest $SCRATCH/test_probe.py` from the worktree. pytest's conftest
discovery walks the TEST FILE's ancestors, not the invoking directory's — so
`Tests/conftest.py` never loaded: no `TLDW_CONFIG_PATH`/HOME sandbox, no
network-guard install, no autouse isolation. The probe booted the full
`TldwCli` against the LIVE `~/.config/tldw_cli/config.toml` and
`~/.local/share/tldw_cli/default_user/` — opening the user's real databases
and overwriting `model_catalog_cache.json` (two entries dropped). Only the
app's own consent gate happened to prevent real network egress. The run
LOOKED sandboxed: it printed `blocked_attempts=()` from an imported-but-never-
installed guard module — a green that measured nothing.

**What to do.** Scratch pytest probes that import the app go INSIDE the
worktree's `Tests/` tree (delete after), never in /tmp or the scratchpad —
placement is what activates the sandbox and the guard. If a probe must live
outside, it does not get to import `tldw_chatbook` without first setting
HOME/XDG_*/TLDW_CONFIG_PATH to a throwaway root by hand (and asserting the
config path took). Treat an imported guard whose `install()` conftest never
ran as adversarial: `blocked_attempts=()` from an uninstalled guard is not
evidence of no egress.

---

## The venv's editable install points `tldw_chatbook` at a FOREIGN worktree; you win only by import ordering (task-15860, 2026-08-14 → 2026-08-17)

**What happened.** Every headless-wake landing ran its tests from a
worktree under `.worktrees/`, using the repo-root `.venv`. That venv's
editable install resolves the package elsewhere entirely:

```
.venv/lib/python3.12/site-packages/__editable___tldw_chatbook_0_1_8_0_finder.py
    tldw_chatbook -> .worktrees/task-2512-mcp-unified/tldw_chatbook
```

Every result in this arc would have been a statement about *someone
else's branch* if that finder had won. It does not win — setuptools'
editable finder is **appended** to `sys.meta_path`, so the stdlib
`PathFinder` searching the rootdir pytest prepends (because `Tests/` is a
package) resolves first. That is the entire margin: an ordering detail in
a third-party install hook, with nothing in the repo pinning it.

It is silent in both directions. A run against the foreign worktree
raises nothing, prints nothing, and produces plausible passes and
plausible failures — the arc's own baseline "measure the failure at the
merge-base" discipline would have compared two branches neither of which
was yours.

**What to do.** Keep an executable assertion of import provenance in the
gate, not a habit: `Tests/test_probe_import_provenance.py` asserts
`tldw_chatbook.__file__` lives under the worktree the test file is in.
Run it first, read its printed path, and treat a green suite whose
provenance probe was not in the run as unproven. The same shape applies
to any machine with several checkouts sharing one venv — which, on this
repo, is every machine.

**Recurrence — TASK-32160, 2026-09-08.** The shared environment's
`tldw_profile_core` editable `.pth` and `direct_url.json` still pointed at the
removed `task-26042-workspace-files-read-only` checkout. The main Canvas
qualification selection and five actual-child nodes failed collection; a
26-file continuation passed 1,483 cases but included 22 subprocess performance
failures from the missing package. Pointing the parent at the current local
package source passed 26 interop tests and 22 performance checks, but nine
subprocess guards rebuilt `PYTHONPATH` and remained blocked. Parent import
success therefore did not qualify the children. The stale target was diagnosed
by reading installation metadata and checking that exact path, without importing
the app or modifying the shared environment. Preserve these setup failures and
label source-path diagnostics; do not silently rewrite nested gates or install
into a shared environment as part of read-only qualification.

After explicit user approval, this incident was repaired by building the same
local package version as a non-editable wheel from an archived commit and
installing with `--no-index --no-deps`. The wheel and old metadata were retained;
261 distribution names/versions stayed unchanged, and an unrelated-cwd isolated
import resolved from the venv. The five exact Canvas nodes then passed without
an override. The previously blocked startup guard exposed a real 979/972 budget
failure (973/972 on the pre-correction archive): repairing setup enables the
measurement, not an assumption that the measured behavior will pass.

## A DB append is invisible to a live Console *and* to the next mount — the STORE is what the transcript and the payload are built from (task-15860, Task 0 probe P1)

**What happened.** Two of the three designs for headless wake rested on
one assumption: write the wake's rows straight to ChaChaNotes while
Console is down, and the user sees them when they come back. Executed
through the production `ChatPersistenceService.create_message` and the
real navigation API, rows written with Console unmounted were, at the
next mount: **absent from the transcript, absent from the rendered
widgets, absent from the next send's provider payload** — and the next
persisted append *forked the tree*, parenting itself to the pre-nav
assistant and stranding the headless rows on a dead branch. Maintaining
the durable active-leaf pointer as well changed none of it. Two runs,
identical. The composed case was worse: a wake turn that genuinely ran,
spent real tokens and stamped its ledger persisted four rows, and the
returning user saw two.

The mechanism is ordinary once seen and invisible until then: Console
history travelled across a navigation as an in-memory `ScreenStateStore`
snapshot, and the restore path rebuilt the store from that payload
**without ever re-reading the database**. The DB was a write-only mirror
for this purpose.

**What to do.** Before treating a database as the place a background
writer can deposit user-visible state, find out what the READER is
actually built from. Grep the restore/hydrate path for the DB read and,
if there isn't one, say so out loud — "it's persisted" is not "it will be
shown". The general form: a durable write is evidence about durability
and about nothing else. Two live sessions of this programme were spent on
designs that a single executed probe retired in an afternoon.
## A worktree's live probe imports the MAIN checkout, and a redirected log hides its own progress (task-17370/17380, 2026-08-17)

Two mechanical traps cost a cycle each while measuring the research pipeline
from a worktree.

The venv here is an editable install pointing at
`/Users/.../tldw_chatbook/tldw_chatbook`, i.e. the MAIN checkout. A probe run
from a worktree with the venv's python imported the main checkout's package,
which was on an unrelated branch — the first attempt died with
`ModuleNotFoundError: No module named
'tldw_chatbook.Research_Interop.local_research_engine'` on a module that exists
in the worktree. Fix: `PYTHONPATH=<worktree>` (or run the script from the
worktree root, so `sys.path[0]` wins).

Second: the baseline recorder prints progress with `print()`, and Python
block-buffers stdout when it is redirected to a file — so a 50-minute run's
per-question lines all appeared at the very end, while loguru's stderr flowed
continuously. A monitor watching for `Running:` saw nothing for the whole run
and a `grep -c` for it returned 0 on a live, healthy process. Fix:
`PYTHONUNBUFFERED=1` for anything whose stdout you intend to watch.

**Also worth stating**: verifying a UI launch path means launching it the way
the UI does. A window-created research run is CHECKPOINTED (the scope service
never passes `autonomy_mode`, so the service default applies), so it parks at
`plan_review` and never reaches `collecting` until the checkpoint is approved.
A harness that used `autonomy_mode="autonomous"` would have "verified" a path
no user takes.

## tmux synthetic mouse (`send-keys -l` SGR bytes) reaches some widgets and not others — a dead click is not a dead control (task-17500, 2026-08-17)

**What happened.** Live-verifying the fixed approval card, clicks synthesized as
raw SGR sequences (`\e[<0;COL;ROWM` / `…m` via `tmux send-keys -l`) worked on
the Console session TAB STRIP (they created a tab and switched sessions, with
one-shot coordinates computed from a single capture) but never registered on
anything inside the transcript region — the approval card's fast Deny, Deny
all, and its decision Select all ignored identical sequences at verified
coordinates, across press/release timing variants and a hover-first attempt.
Real user mouse input is not this selective; ~15 minutes went into suspecting
the buttons before the pattern (tab strip yes, transcript region no) showed it
was the harness. Blind Tab-walking (25 presses with probes) never reached the
card either.

**What to do.** When a synthetic click does not land, test a KNOWN-clickable
control elsewhere on screen before concluding anything about the target — and
compute coordinates from ONE capture in the same shell invocation as the click
(captures taken across separate invocations race the UI and land clicks on
stale coordinates). If the control stays unreachable, do not force it: prove
press-resolution with the automated widget test (a mounted-widget `press()`
drives the same production seam) and use a documented keyboard path (here:
quit-denies) to end the live round. Record which regions accepted synthetic
mouse so the next rig starts there.

## The Console's provider-error text replaces the provider's own 400 body — go direct with curl to get it back (TASK-18414, 2026-08-18)

**What happened.** TASK-18414 was filed off a live-observed failure: a scratch-profile
Console on `claude-opus-5` failed every send, and the preserved pane read

    Agent run failed: provider returned HTTP 400 (Provider error from anthropic: bad
    request. Status: 400. Selected model: claude-opus-5. The provider rejected this
    request. Confirm the model is still available, or choose another model from the
    model picker.)

That message is entirely the app's own text. Anthropic had actually answered
``` `temperature` is deprecated for this model. ``` — naming the offending parameter —
and the mapping layer discarded it in favour of advice ("confirm the model is still
available") that points at the wrong cause: the model was fine, the payload was not.
So the filed task could say a 400 happened but not *which* of two candidate parameters
caused it, and it explicitly left that as owed work. Recovering it took one `curl`.
The second failure shape was more valuable still: for `budget_tokens` the provider
replies ``` "thinking.type.enabled" is not supported for this model. Use
"thinking.type.adaptive" and "output_config.effort" to control thinking behavior. ``` —
i.e. the provider hands you the exact remediation, and the app throws it away.

**What to do.** A provider 400 seen through this app is a *report that* a 400 happened,
never *why*. Before theorising, re-issue the minimal failing request straight at the
provider with `curl` and the repo-root key file, and paste the verbatim body into the
task. Two cheap habits that paid off here: probe **every** shape the builder can emit
(the two shapes had different causes and different fixes), and probe the **controls**
that must keep working in the same batch — Opus 4.6, Sonnet 4.5 and Haiku 4.5 returning
200 for the identical payload is what turned "don't break older models" from an
intention into evidence. Keep this out of the app's config path entirely: a standalone
`curl` imports no `tldw_chatbook` module and cannot touch the live config.
---

## An "unchanged behavior" AC can faithfully pin behavior that is already broken — run the control leg live

**TASK-18802, 2026-08-20.** The summarization fix gated sampling params on the
modern-Anthropic predicate and pinned AC #4 ("models that still accept these
parameters are unchanged") with payload tests: legacy models keep receiving
`temperature=0.1, top_k=0, top_p=1.0` byte-for-byte. Those pins were green,
mutation-hardened — and pinning a payload that no served model accepts. Only
running the *legacy* leg of the live pass (claude-haiku-4-5, expected to just
work) surfaced it: HTTP 400 ``` `temperature` and `top_p` cannot both be
specified for this model. Please use only one. ``` (req_011CeEDXPHNyF7apkaZepbTN).
Follow-up probes showed every currently-served Claude 4.x rejects the
temperature+top_p combination, and the function's own fallback default
(`claude-3-haiku-20240307`) now 404s as retired — so the "preserved" legacy
path had no live model it worked on. Filed as TASK-19020 rather than silently
widening the fix, since changing those payloads is exactly what the AC forbade.

**What to do.** When an AC says "X is unchanged", the payload pin proves only
*unchanged*, not *working*. Give the control leg one live request in the same
pass as the fixed leg — it is one extra call, and it is the only thing that can
distinguish "preserved" from "preserved a fossil". If the control fails live,
probe the minimal shapes standalone, and file the discovery against its own
task instead of mutating the payloads your current AC pins.

---

## A Textual live harness needs screen, event, and paint readiness (TASK-18913, 2026-08-16)

**Incident.** The first Prompt-pagination live attempts failed even though the
mounted product state was correct. The harness treated app-level `_ui_ready` as
Library readiness, called Textual 8's async `Input.action_submit()` without
awaiting it, and sampled the compositor in the same cycle that focus/scroll was
scheduled. Those three harness errors respectively lost the initial rail action,
never posted `Input.Submitted`, and reported a reachable row as unpainted. A later
real run exposed the inverse product race: loading recomposed disabled pager
buttons and moved focus before the ready page could restore the invoking button.

**What to do.** A live Textual check must wait at each boundary for all three
layers it claims: authoritative screen state, the freshly mounted DOM, and the
compositor text/geometry. Read the installed Textual method contract before
driving it (`Button.press()` and `focus()` are synchronous schedulers;
`Input.action_submit()` is async), re-query widgets after recomposition, and
settle then re-check side-effect-free predicates. App startup readiness does not
prove a destination screen has loaded. A correct harness can then reveal a real
focus race instead of manufacturing one.

---

## Four Console-inspector traps from one programme (task-18300, 2026-08-18 → 2026-08-20)

**A migration `.sql` file must be registered in FOUR packaging registries or
an installed build cannot open the DB.** `aae305cbf` found that the v40→v41
`message_exchanges` migration was missing from `pyproject.toml`
`[tool.setuptools.package-data]`, `MANIFEST.in`, both sdist/wheel lists in
`Packaging/check_manifest.py`, and `RUNTIME_MIGRATION_PATHS` in
`Tests/Packaging/test_installed_distribution.py` — and, digging further,
`46945ebbe`'s earlier v39→v40 `transcript_annotations` migration had the
identical gap already sitting on `dev`, undiscovered, meaning any packaged
wheel/sdist already could not open a pre-v39 database before this task even
started (`422534a5f` proved it: reverting one registry line turned a green
release-checker probe red through the real migration chain). The release
checker validates against this same enumerated list, so a registry that is
itself incomplete cannot catch its own gap — only a `uv build` against the
real artifact plus a direct tar/zip listing does. **What to do:** after
adding any migration `.sql` file, grep for every existing migration's
filename across the repo (`pyproject.toml`, `MANIFEST.in`,
`check_manifest.py`, `test_installed_distribution.py`) and confirm the new
file appears in the same four places — then build a real sdist+wheel and
list their contents, don't trust the checker alone to catch its own
enumeration gap.

**A Textual `Collapsible(title=...)` is markup-parsed even when sibling
`Static`s pass `markup=False`.** `1850ea3dc`: a bracketed model id such as
`[test]` was silently eaten from a Collapsible title, and one containing
`[/]` raised `MarkupError` *inside* `compose()`, taking the whole modal down
— reproduced directly against the installed Textual both before and after
the fix. `Static(..., markup=False)` protects only that one widget class;
`Collapsible`'s title has no equivalent constructor flag and needs
`Content.from_text(title_text, markup=False)` built explicitly. **What to
do:** when any user- or model-supplied string (an id, a filename, a free-text
label) becomes a `Collapsible` title, assume it can contain `[` and build the
title via `Content.from_text(..., markup=False)` — grep for other
`Collapsible(title=` construction sites using an f-string or raw variable
directly and check each one.

**Naming a Textual reactive `loading` shadows `Widget`'s own built-in
loading-overlay reactive — and the collision surfaces as a `NoMatches`, not
an obvious name clash.** While porting `ConsoleConversationInspector`'s
Next-Send-tab loading flag, a bare `loading = reactive(False)` collided with
`Widget`/`ModalScreen`'s own `loading` (whole-widget loading-overlay
semantics): Textual's internal `loading` reads (e.g.
`Screen.update_pointer_shape`) walk the ancestor chain and invoke the new
reactive's `init=True` watcher before the pane's own DOM subtree exists to
query, producing a real `NoMatches`. The fix (still in the shipped code as a
comment at the reactive's declaration) was simply renaming it to
`next_send_loading`. **What to do:** never name a widget-local reactive
`loading` (or any other name that shadows a `Widget`/`Screen` base
attribute — `disabled`, `visible`, `styles` are the same trap); grep
`class Widget` / `class Screen` reactive declarations in the installed
Textual before picking a name for anything state-flag-shaped, and prefer a
prefixed name (`next_send_loading`, not `loading`) by default.

**Stale comments asserting `diagnose=True` overstated a security finding's
severity — verify sink config by grepping `logger.add(`, not by reading
comments.** `cee88d074`'s task-9 review had two prior rounds disagreeing
about whether the app's file log sink ran `diagnose=True` (which would dump
frame-locals — i.e. secrets — into the log on any traceback). Three `app.py`
comments asserted it did. Empirically, every live `logger.add()` call in the
codebase is `diagnose=False`; the comments were stale and had led a reviewer
to treat them as ground truth, overstating the finding's blast radius.
**What to do:** when a security or logging-config claim rests on what a sink
"does," grep every `logger.add(` call site directly and read the actual
keyword arguments — treat a comment describing sink behavior as an
unverified claim, not a source of truth, especially in a codebase old enough
for the comment to have drifted out of sync with a later refactor.

---

## `capture-pane -e` colours carry across lines — parse the dump as one stream (TASK-33003.6, 2026-09-29)

**What happened.** Measuring the Settings category rail's new focus edge from a
`tmux capture-pane -p -e` dump, the first cells of every rail row came back with no
background at all, so the edge's contrast could not be taken. The parser reset its
colour state at every newline, like the Chat settings script before it. tmux writes an
SGR sequence only when a colour changes, so a captured line starts in whatever state
the previous line ended in: the rail row's raw text was
`│\x1b[39m \x1b[38;2;0;255;0m \x1b[39m …` with no `48;2;…` until the fifth cell. The
earlier script got away with it only because it measured cells that sat after an
explicit sequence on the same line.

**What to do.** Parse the whole dump as one stream and carry fg, bg and attributes
across newlines (Phase 3's one-off `ansi_cells.py` did this in `rows()`; it is not kept). In a
truecolor Textual capture every painted cell has a background, so a `None`
*background* is a parser bug, not a transparent cell. A `None` foreground can be real:
`\x1b[39m` (default foreground) is exactly what the sample above emits for blank cells.

## A capture taken after resizing the session carries the first size's scroll state (TASK-33003.9, 2026-09-30)

**What happened.** The Phase 2 capture of Settings ▸ Console Behavior with the
Temperature fallback focused at 211x44 showed the Focused field guide cut off after
"Saved as", with "Validation" below the inspector's fold. The capture triage re-drove it
live at 211x44 by click, and by Shift+Tab then Tab, and every time the whole guide was in
view, so the filed task called the route unknown. The capture was not a fresh 211x44
state: the captures were taken at 235x52 and at 211x44, and in this one the terminal had
been resized from 235x52 after Temperature took focus. Focus pins the guide once
(`_scroll_impact_pane_to_field_guide`). The resize re-wrapped the narrower inspector but
kept the 235x52 scroll offset. A pilot that focused at 235x52 and then called
`resize_terminal(211, 44)` put every guide row on the captured screen row ("Focused
setting" y=32, "Purpose" y=34, "Saved as" y=38, "Validation" y=40 against a 16..39
view). The same pilot started directly at 211x44 put the guide at y=18..27.

**What to do.** When a capture shows a state that a re-drive at that size cannot
produce, ask how the capture reached that size before hunting for a focus route. Re-drive
in the same size order, and treat "resized after the focus" as a route of its own.
Anything that scrolls to follow focus has to run again on a resize: here
`SettingsScreen._reveal_settings_focus_after_refresh`, which already ran on resize for
the focused control, now re-pins the guide too.

## A model's response can reveal in the transcript UI as one late batch, not incrementally — "stop while nothing is visible yet" is not proof the click missed (task-18300, 2026-08-20)

**What happened.** Live-verifying Console's Stop-mid-stream capture (a real
OpenAI `gpt-4o-mini` session, `~$0.03` total spend across the whole
programme), the most reliable way to *see* partial content before stopping
was expected to be watching the transcript pane fill in gradually. It did
not, for several prompt shapes tried in sequence: a 1200-word essay, a
2000-word essay, and "count 1 to 300" all showed a bare `Assistant
Generating…` label for anywhere from 3 to 20+ seconds with zero visible
characters, then — for the one case left to run to completion instead of
being stopped — painted nearly the entire response in one step once it
finished (reached "241, 242, … 267" out of a 300-target count, cut off by
`max_tokens`, appearing all at once around the 13s mark with nothing visible
before it). By contrast, short repeated-word prompts ("write 'apple' 100
times") revealed content within ~1s and then completed within another
1-2s — too fast to reliably win a tmux-round-trip race to click Stop in the
middle. Two *genuinely* early Stop clicks (landing within ~1-4.5s of send,
before the essay-style prompts had revealed anything) produced real
`call 0 [stopped]` entries in the Exchange tab with `Response (~0 tokens
est.)` — a legitimate empty-partial-content capture, not a harness failure,
confirmed by checking the *capture*, not just the transcript pane. Several
further attempts to reproduce a **non-empty** stopped capture all instead
raced past natural completion (`call 0 [complete]`) because the fast
word-repeat prompts finish before a tmux-driven click lands, while the
slow-reveal essay prompts show nothing to click "during."

**What to do.** Do not infer "the click missed" or "nothing streamed yet"
from an unchanging transcript pane — Console's transcript rendering can
legitimately hold back all visible content until a late point (observed:
right around natural completion) regardless of whether the underlying
provider stream has been delivering deltas the whole time. To confirm
whether a Stop-click genuinely raced ahead of the first token (true empty
capture) versus arrived after the response had already finished (a
`complete` call wearing a truncated look), check the *Exchange tab's own
call status and Response section* for that specific turn, never the
transcript pane's rendered text or a "Stopped" label's mere presence. When a
manual UI repro like this consumes several real provider round-trips without
converging (this one used ~10), that is itself the signal to stop chasing a
single visual confirmation and report exactly what was and was not observed,
per the honesty rule already in this file's header — a slow repro can
consume the very verification budget it was meant to spend on other
scenarios.

---

## A streaming generator must not yield from `finally` when Stop closes it (TASK-18300, 2026-08-26)

**What happened.** A direct real-OpenAI lifecycle replay finally produced the
non-empty stopped capture that the earlier tmux session could not time. The
capture itself was correct, but Python emitted `RuntimeError: generator ignored
GeneratorExit` after Stop. A focused regression reproduced the same failure
without the network: `chat_with_openai()` was suspended at a content yield,
`generator.close()` injected `GeneratorExit`, and the generator's `finally`
block tried to yield its synthetic SSE `[DONE]` sentinel before closing the
response/session. Yielding while handling `GeneratorExit` converted normal
cancellation into a runtime error and postponed cleanup.

**What to do.** Reserve `finally` for cleanup that cannot suspend. If a stream
needs a terminal sentinel on normal or handled-error exhaustion, emit it after
the `try`/`except`/`finally` block. Then an early `close()` still runs cleanup
and skips the sentinel naturally. Pin both halves: a unit regression that
closes after the first chunk and asserts transport cleanup, plus a real-provider
Stop replay that confirms the warning is gone and the partial capture remains
durable.

## A broad screen needle can certify the wrong subview (TASK-19012, 2026-08-21)

**What happened.** The isolated Notes journey sent the Library's advertised
`n` shortcut and waited for `Library notes`. The check passed at wide and
60-column sizes, and the helper reported that it had captured the Database
Notes route. Reading the frames top-to-bottom showed the shortcut had opened
**New note**: the heading, authority strip, and template list all contained the
broad `Library notes` needle, but the Add-from-files entry the run meant to
verify was not present. The process was healthy, the route was real, and the
assertion was still false evidence.

**What to do.** After every synthetic navigation input, assert a marker unique
to the intended subview and inspect the capture itself. Here the verifier now
captures New note honestly, sends Escape, and requires `Add from files` before
recording the Notes-list frames. A parent-surface title proves only that the
parent mounted; it cannot certify which retained child view is active.

---

## A live app launch can rewrite a tracked generated artifact (TASK-21161, 2026-08-23)

**What happened.** The isolated Console/DeepSeek UAT changed only the generated
timestamp in tracked `tldw_chatbook/css/tldw_cli_modular.tcss`. No source CSS
had changed; app startup had rebuilt the consolidated file. Left in the
working tree, that runtime side effect would have looked like an intentional
implementation change and polluted the review diff.

**What to do.** Capture `git status --short` before a live app launch and again
after clean exit. For tracked generated artifacts, compare the body as well as
the header before deciding whether a delta belongs to the task. Restore a
timestamp-only runtime rebuild to the pre-UAT content; regenerate and commit it
only when its source modules actually changed.

## A recovery modal can complete while the owning run stays non-terminal (TASK-20941, 2026-08-22)

**What happened.** Persona Buddy full-app UAT sent a real Console prompt through
a disposable loopback provider. Console first opened the project-instructions
folder recovery modal because the scratch profile had no eligible workspace
binding. Choosing **Disable** dismissed the modal and updated the session, but
the controller returned a raw rejected result without replacing its earlier
`VALIDATING` run state. The transcript, Console header, composer, and Buddy then
remained stuck at `Running` / `thinking`; no provider request was made. Unit
coverage had verified the setup decision and session mutation separately, so it
never observed the owning run after the modal completed.

**What to do.** For every modal or async recovery branch that rejects an active
run, assert both the domain mutation and the owner-facing terminal state, then
retry through the same controller. A dismissed modal or a returned failure value
is not sufficient evidence: the run-state ledger, composer admission, dependent
UI state, and retry path must all be terminal/current together.

---

## Restart the partial-review state, not only each isolated choice (TASK-97, 2026-08-23)

**What happened.** Real-authority integration tests proved Keep file, Keep
note, Keep both, Skip, receipts, restart history, and Undo one choice at a time.
The isolated live run then applied three choices and skipped the fourth. After
restart, the fresh plan correctly contained three `NO_CHANGE` rows plus the
remaining conflict, but Apply rejected the reviewed no-change IDs as an invalid
review. The single-choice cases never produced that mixed plan shape.

**What to do.** For a reviewed batch that permits partial completion, restart
after a genuinely mixed partial Apply and resolve the remainder through the
same public boundary. Per-choice restart tests prove each operation is durable;
they do not prove the next review accepts terminal no-op rows alongside work
that still mutates.

---

**A green seam is not a green flow; a bound can exist at two layers.**
TASK-23089 / PR #2158, 2026-08-27. First-run setup was verified against a real
OpenAI key for the first time and failed three ways in a row. Each fix was
verified *at the seam it changed* and each time the flow was still broken:

1. `settings_endpoint_probe` never sent `Accept-Encoding: identity`, so a valid
   key read as "connection error". Fixed; probe returned `reachable`, 100 models.
2. Discovery's `DISCOVERED_MODEL_MAX_COUNT` was 100 while api.openai.com returns
   128, so discovery failed closed. Raised to 512; discovery returned 128 models.
3. That success then hit the wizard's *own* still-100 bound in
   `_model_ids_from_discovery_result`, which raised, and the caller folds any
   raise into a failed discovery -- so a successful 128-model discovery rendered
   as "Couldn't reach the server (request failed)". Fix #2 had moved the failure
   up a layer, and only the live walk revealed it.

Two traps generalize. **Mocked peers never compress, throttle, or return
production-sized payloads** -- every test here used `MockTransport` with a
handful of uncompressed models, and a 401 returns before the body read, so no
existing test could see any of this. **When you relax a bound, grep for every
layer that re-checks the same quantity**; here `MODEL_IDS_MAX_COUNT` was
imported by four call sites with two different meanings (a probe's truncation
sample vs. a fail-closed catalog limit), and aliasing them is what put the
fail-closed bound below reality.

**What to do.** For provider-facing work, verify against a real credential and
walk the actual UI to the end state a user reaches -- not just the function you
changed. Two intermediate diagnoses in this task ("the key never reaches the
request", "the stale keyless failure is reused") were both wrong and both came
from repros built by hand; the malformed one passed staged settings as a flat
dict where the caller wraps them under `api_settings`. When a headless repro
disagrees with the running app, suspect the repro, and instrument the app --
a file-append probe reads out where `logger` does not, because the persistent
sink only records structured `diagnostics.*` events.

---

## A compact pane can pass one frame and still collapse mid-flow (TASK-18915, 2026-08-29)

**What happened.** The 80-column Skills reader correctly started with Items
collapsed and exposed its five-cell expansion grip. Expanding Items made the
pager visible, and the first paging assertions passed, but a later ordinary
layout sync discarded the inherited Items priority and collapsed the pane
again before filtering. Point-in-time geometry tests and wider terminal runs
all passed; only the multi-step 80x24 walkthrough observed the state transition.

**What to do.** Compact reader verification must exercise an explicit pane
toggle followed by at least one normal refresh-producing action, then recheck
the pane, focus target, and controls. Testing only the frame immediately after
the toggle proves that expansion is possible, not that the user's pane choice
survives the next resize or data refresh.

---

## A `1fr` child with `min_width: 0` starves silently; a static `min_width` "fix" clips the trailing controls instead (TASK-24415, 2026-08-29)

**What happened.** A user reported the Console `/` command trigger as "funky
in a bad way". The popup logic was fine — the live tmux run traced it to the
composer row: `#console-send-disabled-reason` toggled to `width: auto`
(capped 52) while the `1fr` visible draft carried an explicit
`min_width: 0`, so at ≤90 columns the advisory strip consumed the row and the
draft laid out at ZERO columns — no text, no caret, no placeholder, with the
suggestion popup filtering invisible input above. A constants comment
(TASK-2154.14) had promised "the draft keeps its 32-cell floor" in arithmetic
only; nothing in layout derived from it. The whole suite missed it because no
test asserted a draft REGION width while an advisory strip was visible.

The naive fix is wrong in a non-obvious way: giving the draft a static
`min_width: 32` makes Textual clamp the fr child and OVERFLOW the row — the
children painted last (Send/Dictate) get clipped off-screen, trading an
invisible draft for unreachable buttons. The working pattern is the one the
composer already used for its actions row: compute the advisory element's
cap in Python from the live row width (`row − fixed furniture − draft
floor`), hide it below a legibility budget, and re-derive on resize.

**What to do.** For any Textual row mixing `1fr` content with advisory
strips: assert the fr child's `region.width` at your narrowest supported
width with every advisory visible, and budget the advisory elements
dynamically in Python rather than trusting `max_width` to yield — an `auto`
element never shrinks below its content width, and `min_width` on the fr
child overflows rather than protects. Same-class suspects here:
`#console-voice-status` (dictation chip, up to 53 cells) during dictation.

---

## Provider seams differ per consumer — probe resolution before headless runs (TASK-21513, 2026-08-29)

**Incident.** The Daily-Reports live run needed three scratch-config rewrites before the demo saw the provider. First config used `[llm_api_settings] default = ...` per config.py's reader (line ~6946 reads `settings["llm_api_settings"]["default_api"]`): the brief still went to `openai` and failed "OpenAI API Key is required" — silent fallback, no error pointing at the key name. Second rewrite used `[API] default_api` + `anthropic_api_key` (the legacy bridge, `_LEGACY_PROVIDER_API_KEY_BRIDGE`), which the endpoint resolver honored — but the stored Anthropic key was dead at the provider, and the pivot to DeepSeek then failed "returned an empty response" because `chat_with_deepseek` reads its model from `[api_settings.deepseek]`, not `[API] deepseek_model`: the config-default `deepseek-v4-flash` spent all 2000 `BRIEFING_MAX_TOKENS` on `reasoning_content` (finish=length, content empty). Each trap was invisible from the TUI (a generic failed row) and only diagnosable by replaying `generate_briefing` with a spy on the chat seam.

**What to do.** Before a headless provider-dependent run, resolve the seam in one python -c (`config.default_api_endpoint`, key non-empty, and the handler's own `[api_settings.<provider>]` model). Never trust one section name because a different consumer reads a different one. When a row says "empty response" from a reasoning-capable model, suspect `finish_reason=length` with reasoning consuming the budget before assuming an extraction bug.

## The TUI renders on stderr — redirecting it blinds tmux capture (TASK-21513, 2026-08-29)

**Incident.** The first tmux launch used `2>stderr.log` to keep diagnostics; the pane went visually blank while `capture-pane` returned empty lines, yet the app was alive and painting — into the log. The render stream is stderr, so redirecting it for "clean logs" removes the very surface the verification is supposed to observe.

**What to do.** In tmux live runs, leave both stdout and stderr attached to the pane (the pane IS the capture artifact); take diagnostics from the app's own file log under the profile's data dir. Also note `tmux send-keys -H` can emit SGR mouse sequences (`ESC [ < 0 ; col ; row M/m`) to click Textual buttons that Tab/Enter cannot reliably reach, but the row/col must be recomputed from a fresh capture after every repaint.

## Three scratch-profile traps that masquerade as app bugs (Home recents UAT, 2026-08-30)

**What happened.** Live-UATing the Home recents PR against a copy of the real
profile failed four consecutive times with the same symptom — Home empty, no
errors — each for a DIFFERENT environmental reason that read like a product bug:

1. **`[database]` absolute `*_db_path` pins override `[paths] data_dir`.** The
   copied real config pins `chachanotes_db_path` etc. to absolute home paths;
   a scratch `data_dir` does not relocate them. The app silently opened
   nonexistent pinned paths (services wired as `None`, never re-wired) while
   unrelated DBs (workspaces) resolved through the scratch — so Console's
   workspace rail restored while every conversation/notes seam returned empty.
   Redirect EVERY `*_db_path` (and `USER_DB_BASE_DIR`) in the scratch config.
2. **`verify_trusted_directory` rejects `/tmp` scratch data dirs**
   (`unsafe_parent: shared_sticky_directory_not_allowed`). A disposable HOME
   nested under /tmp fails the same guard. Scratch profiles must live under
   the real `$HOME` (a private subdir is fine).
3. **`rsync`ing a live WAL-mode SQLite file produces a torn snapshot.** The
   copied DB later failed its v51→v52 migration with "database disk image is
   malformed" — while the app swallowed the error and booted with no
   ChaChaNotes at all. Copy live DBs with the online-backup API
   (`sqlite3.connect(src).backup(dst_con)`), and run `PRAGMA integrity_check`
   on the RESULT before blaming the migration: here the source DB itself
   carried a corrupt index (`idx_sync_log_entity` — wrong entry count), which
   `REINDEX` on the copy repaired before the migration could complete.

**What to do.** For a scratch-profile run against real data: build it under
`$HOME`, redirect every `[database]` pin, copy DBs via the backup API, and
integrity-check the copies. When a scratch boot shows "everything restored
except one subsystem", suspect per-service path resolution before the code.

## A green header test hid a feature that never worked end to end (TASK-26022 AC#7, 2026-09-02)

**What happened.** The Claude-subscription credential borrow shipped with six
green ACs and 16 passing tests — including one asserting the subscription path
sends `authorization: Bearer …` and no `x-api-key`. AC#7 ("verified against a
real account") was the only one left. Running a single real send against the
owner's Max account exposed that the feature was **non-functional end to end**
for two reasons no header-shape test could catch:

1. **The credential wasn't where the code read it.** On macOS Claude Code stores
   its OAuth credential in the login Keychain (`security find-generic-password
   -s "Claude Code-credentials"`), NOT in `~/.claude/.credentials.json`. The
   file-only reader returned `None`, so the subscription path never even
   engaged on the primary dev platform.
2. **The token is gated to the Claude Code identity.** With the credential
   supplied by hand, the send still failed: the OAuth token is rejected — as a
   *misleading* `429 rate_limit_error`, not an auth error — unless the request's
   `system` leads with "You are Claude Code, Anthropic's official CLI for
   Claude." Deterministic: that identity → 200; no system or any other system →
   429 (a Claude-Code request immediately after succeeded, ruling out real rate
   limiting). The shipped code set headers but never sent the identity.

**What to do.** For any feature that borrows a real, externally-minted
credential, the header-shape unit test is necessary but proves almost nothing —
credentials carry constraints (where they're stored per-OS, what identity/scopes
the token is bound to, what the server demands beyond auth) that only a live
send reveals. Do the one real call before closing the task, and read the failure
body literally: a `rate_limit_error` here was really "this token is Claude-Code
only." Corollary: a misleading upstream error code (429 for an identity
rejection) will send you chasing the wrong fix unless you test the discriminating
cases (identity present vs absent vs other) rather than trusting the label.

---

## `TLDW_CONFIG_PATH` does not isolate the OS keyring, and the app writes your config token into it on first use (schedules-handoff PR-6 task 6, 2026-09-02)

**What happened.** The PR-6 live gate launched a scratch profile
(`TLDW_CONFIG_PATH`, `users_name = "verify_pr6"`) against a local tldw_server and
could not authenticate: every scheduling call returned 401 and the Automations tab
said only *"Could not load server automations — see the log."* The scratch config
carried the real `SINGLE_USER_API_KEY`. A direct `httpx` probe with that key
returned 200. A header-dumping listener proved the app was putting the **correct**
`X-API-KEY` on the wire when pointed at a different port. It still 401'd on the
original one. Roughly 25 minutes went into this before the cause was read out of
`RuntimeServerContextProvider._resolve_auth_token`: credentials resolve from
`KeyringServerCredentialStore` — the **machine-global** OS keyring, service
`tldw_chatbook.server_credentials`, keyed by `server_id` — *before* the
`[tldw_api]` config fallback, and `_import_legacy_token` writes the config token
into that keyring the first time it is used. The scratch profile's very first boot
had happened with a placeholder token (see the sibling trap below), which was
imported under `server_id = "http://127.0.0.1:8000"` and from then on outranked
every corrected config value. Moving the server to an unused port (`:8010`, a
`server_id` with no keyring entry) made the identical client and identical config
authenticate on the first request.

**Fixed (task-31416, task-31417).** Both root causes are closed now, not worked
around. `RuntimeServerContextProvider` takes a `credential_profile_id` and every
credential read/write goes through `ServerCredentialScope` keyed on
`(server_profile_id, normalized_origin, purpose)` instead of the bare `server_id`.
`app.py` wires `default_server_credential_profile_id()`: the default
(un-retargeted) config path keeps `server_profile_id == server_id` — byte-for-byte
the old unscoped behavior, so an existing single-profile install needs no
re-entry — but a `TLDW_CONFIG_PATH`-retargeted profile gets `server_profile_id =
str(get_cli_config_path())`, its own namespace distinct from every other
profile's, even at the same base URL. A scratch profile's first-boot import can
no longer seed an entry that outranks another profile's corrected config.
Separately, `_legacy_config_token` now screens `auth_token` through
`config.py`'s `resolve_tldw_api_auth_token` (reusing `resolve_provider_api_key` +
`TLDW_API_PLACEHOLDER_AUTH_TOKEN`) before letting it beat `api_key`/
`bearer_token`, so the boot-rewrite placeholder falls through to a real
`api_key` instead of winning. Both the credential-store import and the
placeholder-screened fallback now log which source was chosen
(`Imported [tldw_api] config credential...`; `auth_token is the boot-rewrite
placeholder; using api_key instead...`), so "the wire carries the right key but
the server says 401" is diagnosable from the log, not just from reading the
resolver. **If you still hit this on a live run**, you are on code that predates
the fix; the port-picking workaround (`:8010`, a fresh `server_id`) and writing
`auth_token` instead of `api_key` still apply there, but treat them as pre-fix
workarounds, not the current guidance — verify `credential_profile_id` is wired
in `app.py`'s `_wire_server_context_provider` first.

---

## A captured server fixture that drifted from the real response hides a whole class of routing defect (schedules-handoff PR-6 task 6, 2026-09-02)

**What happened.** The Schedules workbench decides whether an automation is
server-executed with `is_server_scoped_owner(row["owner_id"])`, which requires a
`server:` prefix. `Tests/Scheduling/fixtures/server_responses/automation_definition_list.json`
supplies `"owner_id": "server:42"` for every item, and every test passed. The live
server sends `"owner_id": "1"` — a bare user id. `_load_server_automations` stamps
an owner only when the field is **absent** (`if not item.get("owner_id")`), which a
present-but-wrong-shaped value defeats, so against a real server *every* server
automation is classified local. Live consequences, all in one pane: rows render
`[This device] …` while the pane's own notice says "2 automations on the server";
`r` (run now) refuses with the **local** health message instead of dispatching
server-side; `m` (move to this device) refuses with "This automation no longer
exists." Leg (b) of the live plan could not be started at all. The same session
found the sibling of this bug — a synced result carries the server's
`definition_id` while the mark-solved eligibility check looks it up among **local**
ids, so `o` always refuses on exactly the rows it exists for.

**What to do.** A fixture is a *recording*, not a contract: re-capture it from a
running server whenever the code that reads it changes shape, and diff the field
values, not just the field names. When a guard has the form "fill this in if the
server omitted it", ask what happens when the server sends something present but
different — that is the case a fixture written by hand never covers. And whenever
an id crosses the client/server boundary, check which id space every lookup keyed
on it lives in.

---

## An attribute assignment a test can read back is not a render (schedules-handoff PR-6 task 6, 2026-09-02)

**What happened.** The Results tab's unread badge is written as
`pane.label = f"Results ({unread})"` on a `TabPane`, mirroring the Conflicts tab.
`Tests/UI/test_schedules_results_tab.py:408` asserts `str(pane.label) == "Results (2)"`
and passes. Live, with two unread results in the database, the tab bar reads plain
`Results`. Textual 8.2.8's `TabPane` has no `label` attribute or reactive at all —
it stores `self._title`, and the tab text is rendered by a separate `Tab` widget —
so the assignment creates an inert Python attribute on the widget and nothing
repaints. The user-guide had already been written promising the badge. The bug was
pre-existing in the Conflicts badge and was copied verbatim into the new code
because "the Conflicts tab does it this way" was taken as proof it works.

**What to do.** For any widget property you assign to drive a visual, confirm the
framework actually declares it (`'x' in Widget._reactives`, or read the class) —
Python will happily accept an assignment to a name the widget has never heard of.
A test that asserts on the same attribute it set proves the assignment ran, nothing
more; the assertion has to read the rendered surface (or at minimum the widget the
framework really renders from). And "the neighbouring feature does it this way" is
a precedent for the *shape* of the code, never evidence that the shape works.

---

## A detached tmux session renders the app but never feeds it input — and that reads exactly like a hung app (schedules-handoff PR-6 task 6 round 2, 2026-09-02)

**What happened.** Round 1 of the PR-6 live gate ended with a defect filed as "the UI froze after
saving a reminder": the screen stopped repainting, no injected key or click had any effect, the process
sat at 0% CPU while its background DB threads kept logging. It was recorded as uncharacterised because
`py-spy dump` needs root on this machine. Round 2 reproduced it **at boot**, before any interaction,
which made it diagnosable:

1. **The app was never hung.** This app registers `SIGUSR2` for an on-demand all-threads dump
   (`Logging_Config.py`, `faulthandler.register(..., all_threads=True)`) — non-destructive and needing
   no privileges, unlike `SIGABRT` or `py-spy`. The dump showed the main thread idle in
   `asyncio.base_events._run_once` → `selectors.select`, Textual's input thread parked in `select`
   inside `linux_driver.run_input_thread`, and the `WriterThread` idle in `queue.get`. A healthy,
   *idle* loop — not the output-queue deadlock that `Utils/fd_protection.py` documents.
2. **The harness was the cause.** `tmux -L x new-session -d` with no client attached rendered the app
   fine but delivered it nothing: `Ctrl+Q` was ignored, and writing SGR bytes straight to the pane's
   `/dev/ttys018` was ignored too. A stock 15-line Textual app in the *same* tmux server, venv and
   terminal answered an injected key immediately (`GOT KEY: z`), proving tmux, Textual and the OS were
   fine. Starting a client — `tmux -L outer new-session -d 'tmux -L verify6b attach'` — made the very
   next keypress land, and everything worked for the rest of the session. (Round 1 was also detached
   and did work for ~25 minutes, so the delivery is flaky rather than absolutely broken, which is worse:
   it fails partway through a session and looks like a regression in whatever you just did.)

**What to do.** Attach a client before driving the TUI: run `tmux -L <inner> attach` inside a second
tmux server. Before concluding "the app froze", send `SIGUSR2` and read
`<profile>/faulthandler.log` — an idle `run_forever` frame means the app is waiting for input it never
got, not deadlocked. And keep one trivial Textual app around as a harness control; it separates "our app
is broken" from "the harness is not delivering" in under a minute.

---

## A placeholder that reads like a value turns a working button into a phantom defect (schedules-handoff PR-6 task 6 round 2, 2026-09-02)

**What happened.** The reminder create form's Save button appeared inert across two rounds and roughly
a dozen attempts — recomputed SGR coordinates, a preceding mouse-move event, `Enter` on the focused
button, both "Runs on" values, all fields filled. It was nearly filed as a defect. It was working the
whole time: the form was rejecting the submission with `Run At is required for one-time tasks`, because
the `Run at` field *displays* `2026-08-28 09:00` as its **placeholder** — a string identical to the help
text underneath it — so it looks populated while `.value` is empty. Typing a real value made the same
click save instantly. The error line sits directly above the button row and was never in the
`capture-pane | cut -c110-235` windows being used, so two rounds of captures showed a blank modal.

**What to do.** When a control "does nothing", capture the WHOLE pane before concluding anything — an
inline validation message is the single most likely explanation and it is usually rendered next to the
control you are blaming. Read the handler (`_save`, `on_button_pressed`) and check what it validates
before theorising about click delivery. And treat a placeholder that is indistinguishable from a real
value as a finding in its own right: in a terminal there is no greyed-out affordance to tell them apart.

---

## The right escape function depends on the surface, not the app — and one widget can undo another's fix (schedules-handoff PR-6 task 6 round 2, 2026-09-02)

**What happened.** A fix round replaced `rich.markup.escape` with an escape-every-`[` helper because the
detail pane renders through `Content.from_markup`, which consumes ANY `[...]` token — that fix verified
live. The same round explicitly scoped out the results **table**, whose cells go through
`rich.text.Text.from_markup` (lowercase-initial tags only), on the grounds that the bracketed content it
had seen (`[PR-6]`) survives there. Round 2 then found the Automations table silently eating the owner
prefix it had just fixed the routing for: `automation_name_cell` emits
`[http://127.0.0.1:8020] <name>`, and `http` starts with a lowercase letter, so `Text.from_markup`
swallows the whole prefix. Local rows keep `[This device]` (capital T) and server rows show nothing —
one pane where the count line says "1 automation on the server" and every row claims to be local. The
pre-fix fixture value `server:42` would have been swallowed identically, so no fixture shape could have
caught it either.

**What to do.** Enumerate every widget a string reaches and the parser each one uses before deciding a
string is safe; "this particular example survives" is not the same as "this surface is escaped". Be
especially suspicious of generated prefixes — URLs, ids, scope labels — because whether they trip a
markup parser depends on their first character, which is data, not code.

## tmux SGR click columns must be counted in CELLS — BSD `awk index()`/`cut -c` count BYTES (review-set picker, task-28243, 2026-09-02)

**What happened.** Live-verifying the review-set picker, clicks computed from
`capture-pane` output via `awk '{ print index($0, "Dismiss") }'` (and slices
via `cut -c`) reliably "missed": the modal closed but the DB showed the set
never dismissed, three rounds in a row, while the same button worked via
keyboard and `pilot.click`. That read as an app-side hit-region bug and burned
a debugging round with region probes and app-log archaeology. The real cause:
macOS/BSD `awk index()` and `cut -c` count **bytes**, and every multi-byte
glyph earlier in the captured line (`▊` `✓` `—` `·` = 2–3 bytes each) inflated
the computed column, so the SGR click (which addresses screen **cells**)
landed ~6 cells right of the target — on the neighbouring 1fr button, whose
"open" action closed the modal and made the state look untouched. A DB-oracle
column bisect (`col=154` no, `col=150` fired) pinned it.

**What to do.** Compute click columns with a character-aware tool — e.g. pipe
the captured line through python `line.find(needle)` (see
`scratchpad/click.sh` pattern: find by char index, then emit the SGR press +
release from that) — and treat "the click closes the dialog but the action
didn't happen" as a coordinates smell, not an app bug, whenever the row
contains any non-ASCII glyph. Verify a suspected hit-region bug with the
widget's own oracle (DB row, `pilot.click`) before touching app code.

## Region assertions are blind to paint-over — the `*:focus` outline family (media type chooser, task-31221, 2026-09-03)

**What happened.** The Library media type chooser rendered live as an empty
bordered band with its options invisible, while every harness test on it
passed. Two hypotheses died on evidence (the OptionList height math; a
compact-variant focus border) before compositor painted-text probes showed
the truth: the app-global `*:focus { outline: solid }` fallback
(core/_reset.tcss) PAINTS OVER a widget's outermost rows without costing
geometry, and the screen focuses the option-count-height chooser on open —
with a two-option catalogue the outline's top and bottom rows covered every
option. Every geometry assertion (`region`, `scrollable_content_region`)
measured *correct* the whole time, because outlines do not participate in
layout. This was the THIRD widget bitten by that reset (TASK-1160 DataTable,
TASK-2300 SelectOverlay — whose block literally predicts "a bare box with
nothing in it" for two-option compacts).

**What to do.** When a widget looks empty or clipped live but its regions
measure fine, suspect paint-over (outline, overlay, ANSI layer) before
layout, and assert on **compositor painted text**
(`screen._compositor.render_strips()` cropped to the region — see
`_painted_text_in_region` in test_library_media_reader_shell.py) rather
than on geometry. Check the TASK-1160/TASK-2300 blocks in
components/_lists.tcss first: any focusable widget whose outermost rows
carry content needs the same `outline: none` + content-safe-cue opt-out.
Two auxiliary traps from the same hunt: widget-tier CSS (BUNDLED_CSS /
DEFAULT_CSS) loses to app-tier rules regardless of specificity, so an
opt-out fighting an app-tier reset must live at app tier; and a sentinel
edit used to test code provenance MUST be verified to have landed
(`assert old in s` before replace) — an unverified no-op replace produced a
false "app runs foreign code" scare mid-hunt.

---

## `Tab` walks the ENTIRE nav bar before reaching screen content, and "clicks don't reach Buttons/Selects" can itself be a symptom of a rendering bug, not a platform limit (TASK-31551 task 13, 2026-09-04)

**Incident.** Driving the Meetings screen for live verification, `tmux send-keys
... Tab` was sent repeatedly to reach the Start button, per the standard
"Tab through the rail, verify focus by capture, press Enter" recipe. 17
consecutive Tab presses never left the nav bar: diffing full-pane ANSI captures
before/after each press showed only the underlined nav-bar destination moving
(Home → ... → wrapping back around), never any change inside the screen's own
content. `MainNavigationBar` is composed BEFORE `Container(id="screen-content")`
in `BaseAppScreen.compose()` (see that file), so Tab's DOM-order focus chain
visits every one of the ~14 nav-bar destinations before it ever reaches a
screen's own Select/Button/Input — on a screen with this many nav items, that is
a lot of wasted Tab presses and diff-reading before concluding anything about
the screen itself. `F6` ("next pane") does NOT help either: on a screen that
never registers a workbench pane focus target (Meetings did not), it only shows
"No workbench pane focus target is available." and changes nothing.

Separately, this same session initially trusted a controller note claiming "SGR
mouse clicks do NOT reach Textual Buttons or Selects" on this screen. That note
had been written against the screen while it was suffering the CSS-collapse bug
in the entry above ("the shared UI harness never loads the app stylesheet")
— every visible control was squeezed into zero rows, so of course a click at
any coordinate hit nothing. Once the CSS bug was fixed and the rail actually
painted, an SGR click at the real character coordinates of both a `Select` (`\
x1b[<0;COL;ROWM\x1b[<0;COL;ROWm` via `tmux load-buffer`/`paste-buffer`) and a
`Button` worked immediately and reliably for the rest of the session (Start,
Stop, Recover, Open in Library, a queued Library-import row) — no Tab
navigation was needed at all once the geometry was real.

**What to do.** To reach a specific screen's own control from a cold launch,
prefer a direct SGR mouse click at freshly-recomputed coordinates (recompute
the row/column from the CURRENT capture, per the existing "re-locate every
control in the same capture you click from" entry) over counting Tab presses
through the nav bar — it is faster and does not depend on knowing the nav bar's
current item count. If a click appears not to land, before concluding the
platform/widget cannot be clicked, first suspect that the target genuinely has
no paintable area (check with a plain `tmux capture-pane -p` for an empty
bordered box, per the CSS-collapse entry above) rather than trusting a prior
session's negative claim about clickability — a screen that cannot render its
own controls will fail every click for a reason that has nothing to do with
mouse-event routing.
## A live report names a SYMPTOM — re-derive the mechanism from code before you fix it (schedules-handoff PR-6 rounds 1-2, 2026-09-02)

**What happened.** A live run is expensive, so its findings arrive with authority: you
watched the thing fail. That authority attaches to the *symptom*, and PR-6's two fix
rounds each shipped a wrong mechanism inferred from a correct symptom.

**Mis-diagnosis 1 — results sorted wrong (D4).** The live observation was exact: the
server emits `2026-09-02T23:25:45.681750Z` while local rows write `+00:00`, and
`list_automation_results` ordered on the raw string, so `Z` (0x5A) vs `.` (0x2E) inverted
neighbouring rows. The obvious reading — "the string comparison is the bug, sort by a real
instant instead" — produced `ORDER BY datetime(created_at)`. That is worse than it looks:
SQLite's `datetime()` **truncates to whole seconds**, and whole seconds is *precisely* the
resolution at which a `Z` and a `+00:00` stamp of the same instant can disagree. The fix
threw away the only information that distinguished the rows, leaving them tied and ordered
arbitrarily by the UUID tiebreak — and a sync pull mirroring a page of results all stamped
in the same second is the normal case, not a corner one. The real fix needed sub-second
precision (`strftime('%Y-%m-%dT%H:%M:%f', …)`, and the docstring records that even `%f` is
only milliseconds against microsecond local writes). Reading the comparison semantics of
the function being reached for would have caught it before the round shipped.

**Mis-diagnosis 2 — bracketed content eaten.** Covered in detail in *"The right escape
function depends on the surface, not the app"* above. Same shape: a correct symptom
(brackets disappearing), a mechanism generalised from one surface (`Content.from_markup`)
to a second one it did not describe (`rich.text.Text.from_markup`, lowercase-tag regex),
and a scope-out justified by "the example I have survives there" rather than by reading
the second parser. Round 2 found the same bug in the pane the round-1 fix had explicitly
excluded.

**Why live findings are especially prone to this.** The symptom is vivid and the run was
costly, so there is real pressure to fix on the spot with the terminal still open. Both
mis-diagnoses were plausible readings of the evidence actually in hand — the evidence just
did not reach as far as the mechanism did.

**What to do.**

- Write the symptom and the mechanism as **separate claims**. The live run establishes the
  symptom; only code establishes the mechanism. A fix round justified by "we saw it fail"
  has skipped a step.
- Before reaching for a stdlib/SQL/framework function as the fix, **read what it actually
  does to your data** — precision, truncation, escaping, ordering. A function that
  *sounds* like the right abstraction is where these mis-diagnoses land.
- When a fix is deliberately **scoped out** of a second surface, state the mechanism-level
  reason ("this parser does not consume that token"), never the example-level one ("the
  string I tried survives"). An example-level scope-out is exactly how round 1 shipped a
  fix that round 2 had to make again.
- Re-derive before re-driving. The cheapest step in a fix round is grepping the call sites
  of the function you are about to change; the most expensive is a second live gate.

## The theme palette matches "Theme: Switch to Textual Light", not the theme id (TASK-31429, 2026-09-04)

**What happened.** Driving a live theme switch through the command palette
for the Console-rail colour check: typing `textual-light` (the id every
config file and test uses) returned zero hits, and the one hit for the
generic query, "Theme: Change Theme", only posts a notification telling
you to search — activating it looked like the palette had silently
dismissed itself (the TASK-397 fast-Down+Enter trap was the first, wrong,
suspect). `ThemeCommandProvider.search` (app.py) builds each hit as
`"Theme: Switch to " + name.replace("_"," ").replace("-"," ").title()` and
fuzzy-matches the QUERY against that Title-Cased string, so the hyphen in
the id is what killed the match.

**What to do.** Query the palette with the rendered command text — `Switch
to Textual Light`, `Switch to Apricot` — narrow to one hit, then Down,
Enter. Two smaller traps from the same session: SGR clicks on the rail's
section-header toggles registered only on the NEXT input event (the header
looked untoggled in the capture taken right after the click, then opened
when the following key arrived), so capture again before concluding a
click was dead; and Ctrl+Shift+Right (expand every rail section) did
nothing when sent through tmux — open sections one at a time instead.

## A host out of POSIX semaphores fails every multiprocessing pool with "No space left on device" — and the disk is fine (media wave 4 PR D, 2026-09-04)

**The incident.** The Task 3 implementer's live import run (two text files through the
Library Import canvas) died with `OSError(28, 'No space left on device')` from
`multiprocessing.Pool`. The data volume was 84% used with 300 GB free. Reproduced outside
the app with nothing but `python -c "import multiprocessing as mp; mp.Lock()"` — same
error. Root cause: macOS's named-semaphore limit was exhausted by 38-40 `pytest`
processes that four other Claude sessions were running in parallel on the same machine;
it stayed exhausted for the rest of the evening. Every live import for PR #2400 was
blocked; the gate, the id set and the per-row receipts were verified in real-screen
app-tests with a stubbed resolver and generator instead, and the PR body says so.

**What to do.**
- When a live step dies with ENOSPC on a disk that is not full, run the one-line
  `mp.Lock()` probe before touching the app; count `pytest` processes with
  `ps -axo command | grep -c '[p]ytest'`.
- Do not kill other sessions' runs to free the semaphores. Either wait for them to finish
  or reboot; until then, substitute app-tests and state the gap in the PR — never report a
  live verification you could not run.

## Playback cleanup does not prove the Buddy received playback state

**PR #2404 / TASK-31585, 2026-09-05.** After rebasing onto dev, trusted
readback lifecycle tests passed and real Kokoro drained 128,000 PCM bytes, but
Migu stayed idle throughout. Manual Speak correctly tracked its own presentation
while only the realtime loop published Buddy voice leases. Connecting the
existing trusted playback callbacks to a unique request-owned lease produced
idle → speaking → idle in the real replay; stale-session terminal tests also
proved that cleanup preserves another voice owner.

**What to do.** Observe the actual Buddy controller and rendered availability
alongside audio completion. A successful sink and cleared speaking-message ID
prove audio ownership, not delivery to a separate visual state consumer. Re-run
from the current PR tree: older live evidence can exercise a superseded host.

## Two live assessments on one profile reproduce a wedge the app warned you about (media critique #5, 2026-09-04)

**The incident.** Critique #5 ran its two assessment agents in parallel, each launching the real app under its own tmux socket against the same real profile and media DB. The app's startup guard — "Another copy of tldw is already using this profile" — fired in both and both continued. Both then hit the same P0 within minutes: a bulk delete painted `✓ deleted` while the DB row stayed untouched, and the bulk-mutation interlock left Undo, Retry, every row and `s` inert until the process was killed. That is task-31220's storage wedge, which a 24-round single-instance repro had never triggered. Concurrent writers made the failed-write path reachable; the product's dishonest presentation of it is what the critique scored.

**What to do.** Never run two live-app assessments concurrently on one profile: serialize their live phases, or give the second a scratch profile (`TLDW_CONFIG_PATH`, and note the keyring caveat above). When the app's own guard fires, treat it as a real signal and stop. And when a wedge is only reachable under contention, say so in the finding — the trigger is the environment, the presentation is the product's — and file the mechanism, not just the symptom.

## A manually mounted test screen must claim initial-screen ownership (TASK-31645)

**Incident, 2026-09-04.** Chunking Lab's combined verification passed 470 tests but
failed its narrow workflow after `pilot.click` found ChatScreen instead of the Lab.
Both local fixtures constructed the real app and tests directly pushed their own
Lab screen. The factory's settings patch ended before Textual `compose`, so the
real seven-second splash remained enabled. When it closed, the still-unclaimed
initial-screen callback pushed Chat over the Lab. The isolated workflow passed
before seven seconds; that pass did not disprove the slower combined failure.

An isolated diagnostic with a 0.5-second enabled splash observed the actual
Lab-to-Chat push. Keeping that setup but claiming `_initial_screen_pushed`
preserved the Lab. Permanent regressions then called the real startup callback
directly: both local fixtures failed before the ownership flag and passed after it.
No production startup, shared factory, timer, or splash-setting change was needed.

**What to do.** A fixture that deliberately supplies its own initial screen must
also establish the matching startup-ownership state. Keep this scoped to that
fixture; tests of automatic startup must instead await the real startup boundary.
Exercise the late callback deterministically, rather than assuming a fast pass or
increasing sleeps proves that deferred startup cannot take over the screen.
---

## A scratch profile de-authenticates every keychain/XDG-backed CLI the feature shells out to (TASK-31450, 2026-09-04)

**Incident.** Live-verifying the Console Inspect rail's Environment panel, whose
PR and CI rows come from `gh pr view`. `gh auth status` in the ordinary shell
reported a logged-in account, an open PR existed for the bound branch, and the
same `gh pr view … --json …` command returned a full payload with a 13-check
rollup in 0.7 s. Inside the app — launched with the mandatory scratch profile
(`HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `TLDW_CONFIG_PATH` all redirected)
— the PR and check rows never appeared. That is *exactly* what the feature's
"no gh" degradation is supposed to look like, so the first reading was "the rows
are correctly absent" and the second was "the gh gatherer is broken". Both were
wrong. `gh` reads its own config from **`$XDG_CONFIG_HOME/gh`** and resolves its
token through the macOS keychain in a context that follows the **real `HOME`**;
the scratch profile redirects both, so `gh` exits 4 (`gh auth login`) and
`gather_pr_env` reports `ERROR`. Setting `GH_CONFIG_DIR` back to the real
directory was not enough — with `HOME` still redirected the keychain lookup
returned an invalid token (`HTTP 401`). The two requirements are mutually
exclusive: profile isolation and a working `gh` cannot both hold in one run.

**What to do.** Before concluding anything about a feature that shells out to an
external CLI, ask which of *its* configuration and credential paths your
isolation just moved — `XDG_CONFIG_HOME` and `HOME` are not private to the app
under test. Run the CLI itself once inside the isolated environment
(`env HOME=<scratch> XDG_CONFIG_HOME=<scratch> gh auth status`) and record the
result as a stated precondition of the run; a green "degraded" capture proves
the degradation path only if you have shown the tool really is unavailable.
Where isolation and the credential are irreconcilable, verify the success path
**out of the app** against real data — gatherer plus pure projection, with the
real profile's byte fingerprint checked before and after — and say in the report
that the in-app render of that path was never observed. Do not relax the profile
isolation to make the screenshot nicer.

---

## Killing the app mid-initialisation can permanently disable a feature, silently (TASK-31450, 2026-09-04)

**Incident.** The same session's Environment panel sat on its muted
"No git workspace" row for over 60 seconds against a workspace that was
demonstrably a git repo, surviving the 10 s poll and a restart. It had rendered
real counts minutes earlier. The panel reads the *change-review-admitted* roots,
and root readiness is rebuilt in memory on every boot by
`ChangeReviewConsentService`, which snapshots a shadow repo under
`<data_dir>/change_review/<hash>/`. An earlier `kill-server` had interrupted that
first snapshot on a 743 MB worktree, leaving a shadow repo with 129 MB of loose
objects and no `HEAD`, refs, or index. Every later boot re-failed against it,
recorded `FAILED` readiness, and **logged nothing** — so the honest empty state
and a hard failure looked identical. `rm -rf` on that one shadow directory
restored the panel on the next launch.

**What to do.** When a feature's data depends on a background initialisation
that persists to disk, do not interrupt the first run of it — and when a
"correct empty state" persists past the point where data should have arrived,
check the initialisation artifact on disk (here: does the shadow repo have a
`HEAD`?) before filing a defect against the surface that is merely reporting it.
An empty state that cannot distinguish "nothing to show" from "the thing that
would show it is broken" is itself worth recording as a product concern.

## Capture native-run revision and exit identity together (PR #2418, 2026-09-05)

**Incident.** Migu move/resize/restart receipts captured geometry and PIDs but omitted
the Git revision and dirty state. The separate exit file reported a null app exception
without a PID, timestamp, or return code. Qodo review exposed that these artifacts
could not establish the claimed exact tested revision or the preceding process's
graceful exit; the published claims were narrowed rather than backfilled.

**What to do.** At launch, capture the resolved source revision and dirty state with
a run ID/PID. Bind the final exception and process-exit result to that same identity.
Keep source-checkout paths distinct from runtime/evidence directories. When historical
receipts omit these fields, preserve the originals and state the evidence limits.

## A security-relevant regex needs the reviewer to RUN probes, not read the pins (media wave 5 PR G, 2026-09-05)

**The incident.** Qodo flagged that OS/SQLite exception text could carry filesystem or
database paths into the Library landing callout. The fix added `_redact_paths` with pins
for a POSIX path, a home-relative path, a Windows drive path and two negatives; every pin
passed and the implementer reported the finding closed. The scoped re-review was told to
execute six probes of its own choosing rather than read the tests:
`~/Library/Application Support/media.db is missing` came back as
`<path> Support/media.db is missing` — the regex stopped at the first space, so any macOS
`Application Support` or Windows `Program Files` path leaked its tail. A second fix round
consumed spaced segments; the controller then ran eight probes (four positive, four
negative) against the committed function before pushing.

**What to do.** For any change whose correctness is "input X never reaches the screen",
the review gate is executed probes with inputs the implementer did not choose — paths with
spaces, quoted paths, Windows drives, `file:` URIs — and the negatives that must survive
(`and`/`or`, dates, product words like `Library`). Pins written by the same hand that wrote
the regex only prove the cases that hand imagined.

## `call_after_refresh` can focus a widget that the same recompose is about to detach — and an orphan with focus swallows every key (media wave 5 PR H, 2026-09-06)

**The incident.** Task 3 of the wide-layout PR turned the Reader's `More` menu into a
one-row `ItemGrid` and set an explicit focus target on the `More` button after the toggle.
The first cut used `screen.call_after_refresh(button.focus)`: the callback ran against the
OLD `More` button, which the recompose then detached, leaving focus on an orphan. Nothing
painted a focus ring, and every key — Escape included — was delivered to the orphan and
dropped. Textual raises no error for this. Routing the target through the viewer's own
`queue_after_recompose` (which fires after the new children mount) fixed it; the test that
caught it waits for the mounted widget before asserting focus. Four sibling sites still
carry the original pattern (task-31950).

**What to do.** When a handler sets focus across a recompose of the widget that owns the
target, schedule it through that widget's post-recompose hook, never through a
screen-level `call_after_refresh`. Any focus pin must assert `screen.focused` is a MOUNTED
widget (`focused.is_attached` / present in the DOM), otherwise an orphan with focus passes
the assertion while the app is effectively dead to the keyboard.

## A shipped scratch config can still point at the REAL user database (media riders PR M, 2026-09-07)

**Incident.** PR M's batch-2 live pass launched the app on a scratch profile (`TLDW_CONFIG_PATH`) whose `media_db_path` was deliberately broken to provoke the load-failure callout. The scratch config had been copied from the shipped template, and its `chachanotes_db_path` still pointed at `~/.local/share/tldw_cli/default_user/…` — the real database, which three other sessions' app instances also held open. The first launch hung on `Upgrading database (schema v65 -> v68)` against that file. The real DB was not written (mtime unchanged), but only because the upgrade blocked on the other holders.

**Rule.** Before launching on a scratch profile, grep the config for every `*_db_path` and confirm each one resolves under the scratch directory: `grep -n "_db_path" <scratch>/config.toml`. A profile that breaks ONE path on purpose is exactly the profile most likely to have the others still pointing home. A stray launch on a branch with a newer schema migrates the real DB, and older branches cannot open it afterwards (see the `TLDW_CONFIG_PATH` scratch-profile note above).

## Redirecting the app's stderr swallows the whole TUI (media riders PR M, 2026-09-07)

**Incident.** Driving the app under tmux with `python -m tldw_chatbook.app 2>log` to catch tracebacks left a blank pane with a live process: Textual renders to stderr here, so the redirect took the UI with it. The pass cost a full relaunch.

**Rule.** Never redirect stderr when driving the TUI; read loguru's file sink (or `[logging]` in the scratch config) for tracebacks instead. A fresh scratch profile's first-run wizard also does not reliably take Escape (PR O, same day) — set `[first_run] setup_completed = true` in the scratch config before the first launch.

## Pass the existing browser path explicitly in private archives (TASK-32160, 2026-09-08)

**Incident.** SQLite closeout Task16 verified an installed Chromium binary but
the first Canvas benchmark sample in /private/tmp still failed before browser
launch. Tests/conftest.py correctly replaced the home directory for privacy;
canvas_live_harness.py's fallback also walked the archive's ancestors, which
no longer included the developer's home. An executable existing on disk was
not evidence that the isolated invocation could resolve it. The fail-stop
series ended with one failed sample and no valid timing.

**What to do.** For archive-based Canvas runs, pass the harness's existing
TLDW_CANVAS_CHROMIUM_EXECUTABLE override explicitly in both compared arms and
record the binary hash. Keep test-state isolation; do not restore the real home
or install another browser to work around a missing invocation parameter.

## Observe each native segment when validating speech cancellation

**TASK-32148 / TASK-32150 / TASK-32162, 2026-09-09.** Kokoro cancellation had
passing outer-worker ownership tests. A real CPU run observing unchanged
`KModel.forward` calls showed that Stop joined the active segment but the retained
pipeline started another segment before returning. Separately, the actual
kokoro-onnx 0.6.1 producer cancelled its executor future while its native thread
continued running. Async task completion alone established neither native
completion nor cooperative stopping between segments.

Record entry and exit around the actual delegated model calls, issue Stop while
one is active, and assert that ownership lasts through its exit and no later
segment begins. Then send and play a successor through the same service. Keep
native joining and between-segment cancellation as separate assertions.

The new mounted Lab harness also initially omitted `STTS_Window`'s
`_seed_axis_defaults`, producing a false voice-default failure. Reproduce the
owner's normal initialization before diagnosing a child pane; manually setting
selectors cannot establish that saved defaults work.

## Complete audio and empty model-owner counts do not prove sink shutdown

**TASK-32151 / TASK-32165, 2026-09-09.** Two real Higgs CPU runs generated
complete speech with exact full-content transcripts. The Console device callback
rendered the expected PCM, the sink reported a terminal state, and tracked model
owners reached zero. Nevertheless, `SinkDrained` never arrived and the process
stalled at exit. Native samples showed the sink notify thread and CoreAudio IO
thread in the inverse locks described by [PortAudio #1174](https://github.com/PortAudio/portaudio/issues/1174).
Changing sounddevice from 0.5.5 to 0.5.6 did not fix it; the newer environment
loaded the same bundled PortAudio binary as the passing Kokoro environment.

Require terminal sink-event delivery, actual stream/notify completion and a
clean worker exit in addition to generated audio and model-owner counters.
Resolve the loaded native library path and hash when comparing environments;
the Python package version alone does not identify the native implementation.

## Native imports can change fork safety when a test leaves the sandbox

**TASK-32675, 2026-09-16.** Native APFS root tests needed a narrowly elevated
`kern.bootsessionuuid` read. Their covering run then warned at an existing real
`os.fork()` ownership test. Python thread enumeration showed only MainThread
both before fork and after lifecycle teardown, but that did not establish a
single-threaded process: a native sample showed CoreAudio
`caulk.messenger.shared` threads through libportaudio.

Fresh isolated controls distinguished the cause. With only stdlib imports,
fork produced no warning; adding only `import sounddevice` reproduced the
warning under elevation, still with only MainThread visible to Python. Neither
arm warned in the normal sandbox. Attribute such differences with a minimal
import control and native sampling before blaming a new service's teardown or
calling a warning unchanged baseline. Python enumeration cannot see all native
library threads.

The resolution preserved the real inherited-owner and replaced-lock refusal
assertions in `Tests/Plugins/test_runtime_owner.py`, running them in a fresh
`-I -W error::DeprecationWarning` subprocess with a 20-second bound, exact
worktree provenance, isolated profile, null keyring and network refusal. No
warning filter or ownership assertion was removed. The final covering run
passed 440 tests without warnings; native test elevation remained limited to
the OS API that required it.

## Wheel identity includes deleted files, and dependency checks can open profiles

**PR #2545, TTS qualification, 2026-09-09.** After rebasing onto the Library
reader split, setuptools reused an ignored `build/lib` copy of the deleted
`library_media_reader_shell.py`. The wheel built and installed successfully,
but complete source/wheel file-set comparison rejected the extra module. A
controller launched despite that failed prerequisite; its successful playback
was retained as excluded evidence. Archiving the owned build directory and
rebuilding produced an exact 2,275-file source/wheel/install match, followed by
a fresh serial playback run with an explicit identity gate.

In the same review, routing standalone ASR discovery through `optional_deps`
imported application configuration outside pytest. A private temporary profile
must be selected before that lookup, then removed and the environment restored.
The final five real ASR runs used a profile-access audit with a denied-open
positive control, and the real user configuration hash remained unchanged.

Check complete file sets as well as hashes, and make failed prerequisite checks
stop dependent controllers. Qualify standalone dependency discovery outside the
test suite's profile fixtures; a missing-dependency guard can itself initialize
configuration before model loading begins. Receipts are retained in
`Docs/QA/tts-macos-burndown-2026-09-09/review/`.

**PR #2648, 2026-09-12 follow-up.** A stronger final check rejected nine
installed profile-core files that were missing from the source census: their
sources live under `packages/tldw_profile_core/src/`, not alongside the app.
The wheel was correct; the observer's package-root assumption was not. Retaining
the failed prerequisite, mapping both declared source roots and comparing complete
sets produced a 2,350-file match in both environments before the final playback
run. Read packaging source-root mappings before claiming whole-install identity;
a matching subset of application hashes does not cover separately rooted packages.

## Discard recovery must survive a completed uncaptured turn

PR #2561 review (2026-09-09) reproduced a missing combination after the
failed-empty recovery repair: interrupt a captured tool run, explicitly Discard,
complete a Capture Off send, then turn capture back on. All four project-on/off
and warm/cold cases blocked because the closed-history proof lost the original
discarded owner's RESPONSE_STARTED allowance. Direct Discard recovery and failed
empty recovery each passed separately. Re-reading the durable original Discard
marker at final binding repaired the mixed sequence without changing prior trace
records. Mutation controls changing only that marker to failed still reject.
Test transitions between recovery modes, not just each mode in isolation.

## A mounted avatar can be hidden behind a same-screen setup overlay

**TASK-32023, 2026-09-07.** Internal frame-pixel assertions passed, but the first
three Console screenshots were identical: the setup overlay covered the rail.
Textual's `is_on_screen` reported that the underlying avatar had a layout region;
it did not prove that its pixels were the topmost visible content. Entering a
conversation through the real store removed setup guidance, and the captured SVGs
then contained red/blue/red avatar pixels for Dynamic frame one, frame two, and
Static respectively. Playback now checks the topmost widget at its center and a
mounted overlay test proves hidden time is excluded.

**What to do.** Pair mounted-state assertions with actual screen pixels. Check
same-screen overlays as well as screen-stack visibility when gating animation.

## A scratch `HOME` turns the OS keychain from slow into an infinite block

**TASK-32344 (filed as TASK-32275), 2026-09-10.** The critique reported "first
agent send after a restart stalls ~70 s" and named the built-in MCP server spawn
as the suspect.
Timing marks between "console agent reply start" and "Routing to endpoint"
cleared MCP outright — catalog composition was 15 ms — and pointed at the lazy
Personal Context bootstrap. Under the scratch `HOME` recipe the same send was
still waiting after **six minutes**, and `sample <pid> 2` (no root needed,
unlike `py-spy dump`) put 1686 of 1686 samples in `SecItemAdd` →
`makeLoginAuthUI` → `AuthorizationCopyRights`: the macOS Keychain
authorization UI, waiting for a dialog nobody would ever answer, because the
redirected `HOME` has no login keychain. On a real profile the same call is
merely slow (3.7 s measured cold, 70 s–3.5 min reported).

**What to do.** Two things. First, when the log narrows a stall to a range but
not to a call, take a native stack sample before adding more log lines —
`sample <pid> 2 -f out.txt` works on your own processes without root and named
the frame in one shot. Second, treat an unbounded wait under a scratch `HOME`
as the *worst case* of a real defect, not as an artifact to dismiss: it
reproduced on demand what two observers had only seen intermittently, and it
is the case a timeout has to survive. (Companion to the TASK-31450 entry
above: a scratch profile does not merely de-authenticate keychain-backed
tooling, it can make it hang.)

## A fixture vault in the scratchpad or the profile dir cannot be lasting-synced

**Library ▸ Notes critiques, 2026-09-09 and 2026-09-10.** Two consecutive live
reviews put their 71-file Obsidian vault fixture where every other fixture in
this repo goes: inside the isolated scratch profile's config directory, under
`/private/tmp/claude-501/...`. Both times "Keep a folder synced" failed at
`Check changes` for every assessor on every folder, and both times it was
written up as a product P0 — the second run graded heuristic 9 (Error
Recovery) at 1/40 largely on it.

Bisecting the second one found the harness in the loop twice. A vault inside
the profile's own config directory trips
`notes_sync_coordinator.private_path_overlap` by design. And everything under
`/private/tmp` on macOS carries group `wheel`, while
`notes_sync_filesystem.py:191-192` admits a file only when
`owner_group == os.getegid()` — so all 60 fixture files returned
`unsupported_metadata` and the root failed `root_discovery_incomplete`. The
same vault copied to `$HOME/vault-fixture` was admitted in **0.19 s**.

The product defects were real and are filed (task-32243: the named refusal is
destroyed by a secondary crash, the failed root leaks for the session, the
controller substitutes a blaming string and logs nothing; task-32244: the
primary-group check itself). But their *incidence* was pure harness: the
critique could not distinguish "this feature is broken for everyone" from
"this feature refuses my fixture", and reported the stronger claim for two
runs.

Put fixture trees for any feature that inspects filesystem ownership,
permissions or path containment under `$HOME`, outside the config directory the
profile itself uses — and when a whole journey fails at step one for every
assessor, check whether the harness is inside the feature's own exclusion rules
before grading it.

## Reasoning fields on the wire do not prove a template retained them

**TASK-32273 / PR #2575, 2026-09-10.** Local replay payload assertions passed,
but rendering the exact Gemma 4 template showed two limits: `preserve_thinking`
retained older tool-call thinking while omitting older final-answer thinking,
and legacy fenced tool results looked like new user turns and discarded active
thinking. A live native calculator exchange on port 9099 retained its exact
thinking in `/apply-template` and returned 221. Keep wire-field, rendered-prompt,
and transcript-retention assertions separate; only claim the layer verified.

## Observe populated rails across cache expiry, not just initial layout

**TASK-32311, 2026-09-10.** Portrait resize tests settled, but the user saw the
actual served Console rail repeatedly move. Tracing the populated local profile
showed the Conversations body alternating between 53 and 13 rows every two
seconds: TTL expiry returned an empty list while its background query ran.
Retaining the same-key cached rows during refresh stopped the motion. Actual
browser screenshots taken 23 seconds apart then had identical left-rail pixels.
Use a populated profile and observe across refresh intervals; a single screenshot
or an empty harness cannot establish that a layout stays still.
## A shell cwd reset between commands split my patch across two checkouts — the wrong tree's green run looked like progress (TASK-24620, 2026-08-30)

**What happened.** Mid-verification, one command ended with a `cd` into a
throwaway `/tmp` worktree; the shell reset cwd back to the MAIN checkout.
Every later `python3` patch and `pytest` invocation with relative paths then
ran against the main checkout (a pre-feature branch), not the feature
worktree: a test-file update landed in the wrong tree, and two pytest runs
"passed"/"failed" against code that had none of the changes under test. It
was caught only because an assertion referenced an attribute the wrong tree
could not have (`AttributeError: _voice_chip_last_width`) — a greppable
smell, since the feature code demonstrably defined it.

**What to do.** In multi-worktree sessions, anchor EVERY patch script and
pytest invocation with an explicit absolute `cd <worktree> && ...` in the
same command — never rely on cwd persisting. When a test failure names a
symbol your feature defines, grep BOTH trees for the symbol before
believing either result: a zero count in the tree you thought you were
testing means you are testing the wrong tree, not that the code is missing.
After any suspicious run, `pwd` plus `git -C <tree> status` is one second
of insurance against a split-brain patch.

## zsh does not word-split `$var`, so my computed SGR click typed itself into the note (TASK-32186, 2026-09-11)

**What happened.** I located a row with `L=$(capture-pane -p | awk '…{print NR" "i}')`
and then `set -- $L` to get row and column. In bash that splits into `$1`/`$2`;
**zsh does not word-split unquoted parameters**, so `$1` became `"24 62"` and
`$2` was empty. The click escape came out as `\e[<0;;24 62M` — not a mouse
report at all. The first such "click" silently did nothing (I read that as a
wedge and started debugging the app). The second, sent while the body TextArea
had focus, was typed into the note: `^[<0;;12 189M…` landed at the top of the
open note's body and autosaved.

**What to do.** In zsh use `${L%% *}` / `${L##* }`, or `read row col <<< "$L"`,
or pass the two numbers as separate command substitutions — never `set -- $var`.
Echo the assembled escape once before sending it: a real SGR click is
`\e[<0;<col>;<row>M`, and any space or empty field in it means the split failed.
A click that "does nothing" is more often a malformed escape than a broken app,
and if a text field has focus the malformed escape becomes input — check the
note body before blaming the feature.

## A performance claim gets re-measured at the commit it was made on, before you go hunting (TASK-32260, 2026-09-11)

**What happened.** The critique reported Library opening in 12.6 s on a
27-item profile against 2.7 s on an empty one — a 12x gap, cause untraced.
Rebuilding the profile with the same seed script and driving the same open
at 235x52 gave 0.68 s to the painted shell and 1.01 s fully settled. Rather
than argue about the machine, I added a detached worktree at the critique's
OWN base commit (`git worktree add --detach ... e6cb464239`), re-seeded a
profile with THAT tree's code, and measured the same open: 1.24 s. Two
numbers, one branch apart, and the reported gap in neither — which
distinguishes "already fixed by something in the 509 intervening commits"
from "never reproducible", and those call for completely different work.
The likeliest real cause was the measuring session: the same crit-base tree
booted in 9.1 s cold against 4.1 s warm, and that review ran several app
instances at once.

**What to do.** Before optimising anything from a reported number, measure
it (a) on your branch and (b) at the commit the report names, with the same
fixture. A detached worktree plus a re-seed is ten minutes. Then ship the
pin the report should have had: a budget test on a fixture that HAS content,
with an assertion that the content really reached the screen — an
open-latency test on an empty profile is how a 12x claim stands for a week.

## A peer's ad-hoc script in the shared scratch dir shadowed a real package (wave-3, 2026-09-11)

**What happened.** Several wave agents shared one scratch directory. A peer
had written `click.py` and `find.py` there as tmux helpers. Running my own
probe from that cwd made `import click` load the peer's script, which read
`sys.argv[1]` and exited — so the app probe died with a bare `NOT FOUND` on
stderr and exit 1, no traceback, and it only misbehaved when PYTHONPATH
pointed at my worktree, which sent me looking for a sitecustomize that did
not exist.

**The same hazard bit the test baseline, harder.** The wave also shared a
detached `devbase` worktree at the merge-base, and a peer had left it DIRTY
(a modified `test_library_notes_wave_list.py` plus an untracked new test
file). My branch-vs-base FAILED-set diff for that one file was therefore
comparing against a peer's edits, and it read as "base has a failure my
branch does not" — i.e. as though my change had fixed something. It had
not; the failing test only existed in the peer's copy. `git status` in the
"base" worktree took two seconds and dissolved it.

**What to do.** Run scratch scripts from a directory only you write to
(`<scratch>/<group>-scripts/`), never from the shared wave root. Create
your OWN detached base worktree for test comparisons and remove it when
done — never reuse a shared one, and `git status` it before trusting a
single number out of it. When a Python process dies with output that
belongs to no code you can find, list `*.py` in the cwd before anything
else: `sys.path[0]` is the cwd, and a one-word filename there outranks
site-packages.

## A blank modal in a tmux capture was two modals, not a broken picker (task-32250 wave, 2026-09-11)

**What happened.** Driving Library ▸ Notes ▸ Add from files ▸ Import once, the
`FileOpen` picker rendered as an empty box: a border fragment down the right of
the work pane and nothing inside it. Three sessions reproduced it, and an
isolated `run_test` harness — with and without the app stylesheet — laid the
dialog out perfectly, which made it look like an app-level regression. It was
not. The drive script was clicking a Textual `Button` twice (focus, then
activate) and THEN pressing Enter, so the same action fired twice and pushed
two modals; what the capture showed was one dialog painted over another. With
one click and one Enter, plus a settle pause, the picker rendered normally,
breadcrumbs and all — about forty minutes after it was written off as broken.

**What to do.** In this app a click on a Button focuses it and a second click
or Enter activates it, so "click twice" and "click then Enter" are two
presses, not one. Before concluding a widget is broken, check the screen for a
SECOND instance of what you just opened, and confirm the same fragment
survives a single, unambiguous activation. An isolated harness that renders
the widget fine is evidence about the driver, not about the widget.

## Helper scripts in a shared wave scratchpad get overwritten by peers (task-32250 wave, 2026-09-11)

**What happened.** I wrote a tmux driver at `scratchpad/wave3/drive.py` and
used it for a dozen captures. A later call failed with `NameError: name 'cap'
is not defined` — a peer implementer working the same wave had written their
own `drive.py` at the same path, and my imports were silently resolving to
theirs. The failure looked like a Python import bug, not a file swap.

**What to do.** The wave directory is shared by every implementer in the wave.
Put helper scripts in a per-task subdirectory (`scratchpad/wave3/tools-<group>/`)
and import them by that absolute path. A `NameError` for a symbol you know you
defined means you are reading a different file, the same way an
`AttributeError` for a symbol your feature defines means the wrong tree.

**Second incident (TASK-33662, 2026-10-02).** A merge-base tree extracted to
the generic `scratchpad/base` vanished in the middle of a 25-minute comparison
run. pytest ended with `FileNotFoundError` on `os.chdir(.../scratchpad/base)`,
and the other runs died with SIGTERM in the same minute. Files with other
owners' names (`base_only.txt`, `rerun_head.log`) had appeared beside it. The
same rule covers whole trees: use a task-named directory (`scratchpad/t33662/base`).

**Third incident (TASK-34100.16, 2026-10-05).** I made the same mistake: I ran
`rm -rf <scratchpad>/base && mkdir` for a base export. Twenty minutes later
that directory held a full repo tree that another agent had extracted, while
my pytest runs were using it. My first `rm -rf` may also have removed a peer's
tree. Use the task-named path from the first command, not after the first
collision.

## A provider can satisfy the response envelope and still ignore the task (2026-09-11)

**What happened.** Live-verifying a new default "Improve My Prompt" optimizer
template (four-section Situation/Task/Objective/Knowledge structure), the
end-to-end flow looked green: real DeepSeek call, valid `prompt_rewrite` JSON,
draft replaced, modal closed, Undo armed. But the rewritten prompt was a lazy
near-copy ("write a short poem about tea" -> "Write a short poem about tea.").
The suite was green; the strict-JSON envelope parse was green; the improvement
was useless. `console_auxiliary_attempts` was empty, so the DB could not
confirm the call — only replaying the EXACT app-built payload via curl
reproduced it. Both deepseek-chat and deepseek-reasoner returned the near-copy.
The same model given the template as a plain user message produced the full
four sections, so the packaging (system role + untrusted-JSON payload +
envelope instruction LAST) was the cause: the terminal "JSON object only"
instruction is what the model recency-anchors on. Appending a final
task-re-anchor line ("Now apply the full transformation defined above... never
a minor edit, summary, or near-copy") restored full compliance on both models.

**What to do.** For structured-output optimizer prompts, verify content
quality, not just envelope validity: a schema-conformant response can still
be a no-op. Put the output-contract instruction BEFORE the final task
directive, and end the system prompt with a recency anchor that names the
required output shape and forbids near-copies. When the DB has no attempt
row, replay the exact request payload against the provider before believing
any UI state.

## A plain-text tmux capture cannot tell a focused control from an unfocused one — two reports were "focus is missing" when it was only invisible (task-32246, task-32252, 2026-09-11)

**What happened.** Two wave-3 tasks were filed from `capture-pane -p` evidence
that focus had gone somewhere it had not.

- task-32246 reported "no focused control anywhere in the visible pane" after
  Tab out of the note body, reproduced twice. Focus was on
  `#library-notes-source-database` the whole time. `capture-pane -e` on that
  one row decoded `1;4` bold+underline on `48;2;16;49;75` — identical to what
  the button already wears for its own `-selected` class. Invisible, not
  absent.
- task-32252 reported `/` typing itself into the Notes filter "from a state
  where no control on the canvas is focused", three clean repros. Rebuilt live
  and in the harness from a genuinely unfocused canvas (`set_focus(None)`),
  the behaviour is correct. A Textual `Input` renders its placeholder whenever
  its value is empty, focused or not, and a plain-text capture shows no focus
  border colour — so an already-focused empty filter is pixel-identical to an
  unfocused one, and `/` typing literally into it (the task-32131 ruling, kept
  deliberately so `Work/Q3` stays typeable) reads as a leak.

**What to do.** Before filing or fixing "nothing is focused" / "focus went
nowhere", get the focus identity from something other than the glyphs:
`capture-pane -e` and decode the SGR on the candidate row, or reproduce in a
harness and read `screen.focused`. And when a control's focus treatment is a
colour swap that its own selected/active state also uses, that is itself the
bug worth filing — a reader cannot see focus there either.

**Refinement (TASK-32787, 2026-09-18): calling `focus()` is not evidence
that it succeeded.** The second Tool Profile recreation native fixture tried to
focus Import while a real service lock kept the listing in its loading state.
Import was disabled, so Textual correctly retained category focus. A helper that
checked geometry alone accepted the no-op and the later focus assertion failed.
The final helper checks enabled state and `screen.focused is widget`, while the
journey deliberately preserves category focus until Import becomes available.
All four final recreation cells pass. Pair actual identity with rendered focus
and visibility checks; none of the three substitutes for the others.

## "The key is being swallowed" — check the framework binds it at all before hunting the swallower (task-32247, 2026-09-11)

**What happened.** The task recorded, as an inferred cause, "Textual's
`TextArea` binds `ctrl+end` to `cursor_document_end`, so something upstream is
swallowing it", and pointed at this repo's several layers of priority
bindings, `on_key` handlers and screen-level grabs. Textual 8.2.8 binds no
such key and defines no `action_cursor_document_end`: its only end binding is
`"end,ctrl+e" -> cursor_line_end`. Nothing was swallowing anything. Two
one-minute checks settled it — `grep -n "ctrl+end" textual/widgets/_text_area.py`
(no hits) and a harness probe asserting
`"ctrl+end" in body._bindings.key_to_bindings` (False).

**What to do.** An inert key has two very different causes — consumed
upstream, or never bound — and the cheap check distinguishes them before any
tracing: grep the third-party widget's `BINDINGS` and `action_*` for the key
and the action, and assert the key's presence in the live widget's
`_bindings.key_to_bindings`. Only if it IS bound is the swallower hunt worth
starting. Note also that every encoding a terminal might send for one key
usually normalises to a single Textual name (`\x1b[1;5F`, `\x1b[1;5H` →
`ctrl+end`/`ctrl+home` in `_ansi_sequences.py`), so "it failed in three
encodings" is one failure, not three.

## A new menu label can ship pre-truncated — only the running app says so (task-32146, 2026-09-11)

**What happened.** A new Console message action shipped with the label
"Save answer as note" (19 chars). Every test was green: the action-row
contracts assert `action_id`/label STRINGS, never rendered width. The first
live walk showed the More menu — a fixed 24-cell overlay — rendering it as
"Save answer as": Textual had cut it at about fifteen characters with no
ellipsis, so the live label named no destination at all. The two TASK-31759
note labels beside it ("Summarize up to here as note", "Save transcript up to
here as note") were already taking the same cut, undetected, since they
shipped.

**What to do.** A label is not verified until a capture shows it rendered.
Any new entry in a fixed-width surface (this More menu, the composer menu, a
rail row) gets one `tmux capture-pane` before the guide is written — and if
the incumbents in that surface are also truncated, say so in the guide rather
than assuming the copy on screen is the copy in the source. Choosing a label
that fits is a one-line fix; widening a shared menu for one row is not.

## Appending a `[table]` to a scratch config the app has already expanded silently lands you in the REAL profile (task-32271 docs sweep, 2026-09-12)

**What happened.** The scratch profile's `config.toml` was written by
`mkprofile.sh` as ~30 lines. By the time the Console leg needed a provider,
the app had rewritten it to ~1,400 lines with every default table present —
including `[api_settings.openai]`. Appending a second `[api_settings.openai]`
block made the file invalid TOML ("Cannot declare ('api_settings', 'openai')
twice"). The app did not stop: it renamed the file to `config.toml.corrupt-…`,
ran on built-in defaults, and opened `~/.local/share/tldw_cli/default_user`
— the user's real databases — where dev's ChaChaNotes schema migration
(v72 → v73) ran at once. A toast said so, but only after boot, and only in the
corner of a 235x52 pane the driver was not reading.

**What to do.** Never append tables to a scratch config; edit the existing
table in place (parse with `tomllib` after every edit), or pass the credential
as the env var the table already names (`api_key_env_var`) on the tmux launch
line. Before any launch that follows a config edit, `tomllib.loads` the file;
after the launch, grep the pane for "Config file failed to load" before doing
anything else. `TLDW_CONFIG_PATH` protects the profile only while its file
parses.

## A click-by-text driver lands on the status copy that echoes the button (task-32519 sync-tail walk, 2026-09-12)

**What happened.** Driving Manage sync folders with a find-the-text-then-SGR-click
helper, three clicks in a row hit the wrong target: "Check changes" matched the
root row's "✓ Up to date · Next: Check changes" one line above the button;
"Review" matched "Manual check finished. Review exact effects." and then
"Next: Review changes" before reaching the button; "Select folder" matched the
picker's hint "Select folder to use this folder", and that stray click
dismissed the picker, so the next capture read as a setup canvas that had
never accepted a folder. None of these was a product defect: every Library
canvas deliberately names its next action in the status copy, so the label a
click helper searches for is on screen at least twice, and the button is
always the LAST occurrence.

**What to do.** Match the last occurrence (or the exact padded button
rendering), and grep the capture for the expected next state after every
click before sending the next one — a silent mis-click leaves the app in a
state the following command misreads, and the capture then documents the
wrong bug.

## A live-review crash leaves no site behind unless the launch script keeps stderr (critique #3 P0, 2026-09-13)

**What happened.** During the Library ▸ Notes critique #3 the fresh-profile app
exited once with an unhandled `InvalidSelectValueError`. The profile log has one
line for it — `event=unhandled_exception component=app
exception_type=InvalidSelectValueError` (`app.py:18225-18257` persists the
exception *type* only, by design: the message may quote user or model content)
— and `faulthandler.log` is empty because nothing faulted. The traceback went
where Textual always sends it: the process stderr, i.e. the tmux pane. The
launch script (`notes-crit/launch3.sh`) starts the app as the pane's command,
so the pane, the server and the traceback died together; the assessor's next
capture was an empty file. Replaying the keystrokes did not reproduce it, and
attributing the site afterwards took a 15-minute read-only trace that ended
INFERRED (the crash is filed with that caveat).

**What to do.** In any live-review launch line, tee the app's stderr to a file
in the profile directory — `… -m tldw_chatbook.app 2>>"$PROFILE/stderr.log"` —
before the first capture. A crash then costs one `tail`, not a trace. And when
a hard exit is observed, capture `tmux capture-pane -p -S -200` from the pane
*before* relaunching if the server is still up; once `kill-server` or a
relaunch runs, the scrollback is gone. The product-side half — persisting the
raising frame in the diagnostic — is task-32533 AC#3.

## "The list is not on screen in editor mode" is a `compose()` claim, not a screen claim

**TASK-32461, Library ▸ Prompts dirty vetoes, 2026-09-14.** Two of the three
refusals to be wired sit on the prompt-row press and the **Select** button —
both in the Prompts *list*. `LibraryPromptsCanvas.compose` switches wholesale
(`if self.mode == "editor": yield from self._compose_editor(); return`), and
the rows are only built in `_compose_list`, so reading the widget said the list
and a dirty editor cannot coexist and both seams are defensive-only. The plan
that followed was "pin them, they are unreachable live". At 235x52 the real
screen paints the list pane and the editor pane side by side — the Library
reader shell hosts both — so pressing a row and pressing **Select** on a dirty
editor are ordinary gestures, and both refusals were captured live in minutes.

**What to do.** Reachability is a property of the composed SCREEN, not of one
widget's `compose`. Before writing off a seam as unreachable, put the state on
screen once at the review width and look; a shell that hosts two panes, an
adaptive reader layout, or a modal over a live canvas all defeat the single-
widget reading. Write "unreachable" only about a path you tried to reach —
here exactly one of the three genuinely was (the deep link: every route to it
is itself vetoed while the editor is dirty), and that one is worth stating
because it is now evidence, not an assumption.

### Correction: do NOT tee this app's stderr in the tmux launch line

**TASK-32461 fix round 1, 2026-09-14.** Following the entry above, the live
run was launched as
`… -m tldw_chatbook.app 2>>"$PROFILE/stderr.log"`. The app started (the pane's
process was `python3.12`) but the pane rendered **blank** — 52 empty lines from
`capture-pane` — and `stderr.log` filled with the rendered frames themselves
(`[25;2H[38;2;163;164;166;48;2;25;29;33m …`). Relaunching the identical command
without the redirect rendered normally on the first capture. Whatever the
mechanism (the app writes its paint through a stream that follows the stderr
redirect when stderr is not a tty), the cost is a silent blank pane that looks
like a crashed app.

**What to do.** Launch without the redirect, and get the traceback the other
way when you need it: `tmux capture-pane -p -S -200` from the pane *before*
relaunching, or start the app under `script`/a wrapper that keeps stderr a tty.
Verify the first capture actually shows the nav bar before driving anything —
a blank capture after 25s is this, not a slow start.

## A surviving app is no longer evidence of no crash (task-32533, 2026-09-14)

**What happened.** task-32533 stopped an unhandled widget-handler exception from
exiting the app: the screen stays and a toast names the site. That is the right
product behaviour and it silently retires the review signal every live walk had
relied on — "the app is still up, so nothing crashed". It was already misleading
during this very task: at 12:42:49 the Notes folder dialog raised
`InvalidSelectValueError` on a fresh profile, the app kept running and kept
logging for five more minutes, and the only trace was one line in
`tldw_cli_app.log`. Whoever was driving would have walked straight past it.
Worse, the toast is mounted into the current screen's `ToastRack` and repainted
through that screen — when the raising pump *is* the screen, the notification
may never appear at all, so the capture can look completely clean.

**What to do.** After every live walk, before writing the verdict:

```
grep -nE "unhandled_exception|app_stopping" "$PROFILE/data/<users_name>/tldw_cli_app.log"
```

Zero new lines is the pass, not a live app. Cite the grep in the report the way
captures are cited. A surviving `unhandled_exception` line now carries
`raise_*`/`site_*` and `widget_type`/`widget_id`, so it names the site in one
read — but only if someone looks.

**Which frames mean "a pump's own handler raised".** The keep-alive that creates
this blind spot is deliberately narrow, and getting the frame list right took
reading `textual/message_pump.py` rather than guessing: `on_idle` handlers are
invoked inline in `_process_messages_loop` with no frame of their own, and
`_pre_process` mount failures — the P0's own path, a `Select` that dies while
mounting — carry `_dispatch_message` *without* `_process_messages_loop`. So all
three of `_dispatch_message`, `_flush_next_callbacks` and
`_process_messages_loop` are needed and none is redundant; matching only
`_dispatch_message` (the first version) was an accident of which path the P0
happened to hit, and it silently left `call_after_refresh` and `on_idle`
failures exiting the app. The App's own pump is excluded (`pump is not self`):
skipping `super()` there breaks the *application* loop with no return code and
no `panic()`. Evidence for that one is sharper than the reasoning was — with the
clause removed, the pin does not fail an assertion, it hangs the pilot for 35 s
and dies on `WaitForScreenTimeout`, which is the silent vanish itself.

## A scan-filter change turns the files it stops visiting into "Recently deleted" — only a profile that already used the feature shows it (task-32552, 2026-09-13)

**What happened.** task-32552 hid every dot-directory from the Folder files
walk (`.obsidian` and `.trash` had differed only by whether one held a
Markdown file). Every test was green on fresh in-memory replicas. The first
live run on the wave's scratch profile — whose replica had indexed
`.trash/Old idea.md` on the previous launch — listed that file under
**Recently deleted**: the reconcile tombstones any replica row the walk no
longer reports, and a file the walk now skips looks exactly like a file that
was removed. The file was still on disk (Restore would have said "exists"),
and it stayed searchable through the replica's FTS.

**What to do.** When a change narrows what an indexed walk visits, run the
fixed build against a profile that indexed the old set — a fresh fixture
cannot show the migration — and decide explicitly what the index does with
the rows it will never see again (here: forget them, `FileNotesReplica.
forget_file`, never tombstone). Pin it with a replica seeded by hand
(`Tests/Notes/test_file_notes_service.py::test_a_file_indexed_under_a_dot_
directory_is_forgotten_not_recently_deleted`).

## Check notification overlays on the active screen (TASK-32696, 2026-09-16)

The first Recent imports native capture batch waited for `app.query("Toast")`
to be empty, yet six inspected images still carried import-finished notices.
The query did not inspect the pushed Library screen. Waiting on
`app.screen.query("Toast")` produced the clean confirmation batch without
suppressing notifications or changing product behavior. Scope screenshot-readiness
checks to the surface actually being captured; a successful empty query alone
is not evidence that the picture is unobscured.

## A "Verified against" stamp verifies what it names, not the page around it (task-32558, 2026-09-14)

> **2026-09-27:** verification is now recorded in the task's Implementation Notes, not
> as a "Verified against" paragraph on the User Guide page (CLAUDE.md "UI changes").
> The discipline below -- run it before you claim it -- is unchanged; only where the
> claim is written moved.

**task-32558, 2026-09-14.** `Docs/User_Guide/library/file-notes.md` told
readers the Session Git panel is headed "Prepare session for commit", with
the scope line "Session paths only · stages complete file state" and the
keyboard guide "Up/Down Select | Tab Actions | Enter Run | Esc Back". All
three were true once. All three were rewritten by commit `67fec3f350`
(task-15122) on **2026-08-11** and the page was never touched. Between then
and the sweep this page received **fifteen** "Verified against" stamps,
across **six** dates. Counted, not remembered: the pre-sweep file carries 17
stamps and 2 of them predate the rewrite (both 2026-08-07), so 15 fall in the
window —

```
git show <pre-sweep-rev>:Docs/User_Guide/library/file-notes.md \
  | grep -o '^\*Verified against [^(]*— 20[0-9-]*' | sed 's/.*— //' \
  | sort | uniq -c
```

**Three** of the fifteen named this panel. Two of those three were live walks
against a real git-backed vault that drove it end to end —
`fix/library-notes-w3-pickers-git` (2026-09-11, "keyboard staging and a real
commit") and `fix/library-notes-wave3-docs` (2026-09-12, "Trust and check
status → … → committed"). The third, `fix/library-notes-w4-import-kbd`
(2026-09-14), **captured the panel's own header control** and cited the
capture — and **all three true strings sit inside that same captured frame**.
`wave4-caps/import-kbd/import-21-back-cue-files.txt` paints `‹ Files` (the
control the stamp quoted) at `:16`, then `Review session changes` at `:17`,
`Review and commit only notes changed during this Chatbook session.` at
`:19`, and `Up/Down select · Tab actions · Enter run · Esc back` at `:20`.
The stamp read one line of that frame, quoted it, and shipped — while the
lines under it contradicted three sentences of the page it was stamping.
Each stamp was honest: each verified the claim it named. None
re-read the chapter it sat in. The false sentences survived all fifteen, and
`grep -rF "Prepare session for commit" tldw_chatbook/` — no hits at all —
would have found them in one second on any of those six days.

Same sweep, same disease elsewhere: `file-notes.md` described a "Chunking
Lab | Try selected text" strip under every Library canvas that task-32064 had
already removed (and said its removal was "tracked as task-32064", which was
Done); `console.md` said the Get started card has two actions, while its own
task-32555 stamp, in the page's own stamp section, names three. The wave had
already found eight authoritative-sounding false guide sentences before this
sweep started; the sweep itself found nine more, on pages that between them
carried dozens of stamps. None of the seventeen was found by the stamp
process.

**What to do.**

1. **Grep the quoted strings, don't re-read the prose.** A guide sentence
   that quotes what the app prints is falsifiable in one command. Extract
   every quoted string on a page you are stamping and `grep -rF` each against
   `tldw_chatbook/`; composed lines (f-strings) need the longest literal run.
   Most hits are noise; the misses are the list worth reading.
   `scripts/check_guide_claim_strings.py <page>` does exactly this and is in
   the tree — run it before you stamp anything. It prints a read-list and
   exits 0 on purpose, because a guide legitimately quotes strings no source
   emits (historical "(Was …)" clauses, composed examples, the reader's own
   input). Making it a `Tests/Docs/` gate, with those exceptions in a
   reviewed allowlist, is **task-32589**.
2. **A stamp should say what was CHECKED, not only what was fixed.** Listing
   the claims that HELD is what makes the next sweep cheaper and what stops a
   reader assuming an unstamped paragraph was looked at. The task-32558
   stamps do this deliberately.
3. **Say which half of a correction you walked.** Some of this sweep's fixes
   came from a capture (the empty-profile rail, the 100x30 heading clip) and
   some from reading the widget's `compose` (the Session Git strings, the
   Console card's third action). The stamps name which is which, because a
   stamp that implies a walk it did not do is the failure stamps exist to
   prevent.
4. **When a task that a guide cites as "tracked" closes, the citation is now
   a claim.** `grep -n "tracked as task-" Docs/` and check each one's status
   before stamping; three of this wave's false sentences were of exactly that
   shape.

## A correction in a lessons file must stay next to the entry it corrects (task-32558, 2026-09-14)

**Wave 4, PR #2678 conflict resolution, 2026-09-14.** `dev` and the P0 branch
had both appended sections to `lessons-live-verification.md`, and the house
rule for that conflict is "compose both, dev's block first". Here that rule
happened to be right for a reason bigger than the rule: dev's block contained
a **correction to a lesson one of this wave's own earlier agents had
written** — teeing the app's stderr into the tmux launch line makes the pane
render blank and fills the log with rendered frames, which the earlier entry
had recommended. Resolving the conflict by ordering the blocks any other way,
or by deduplicating the two nearly-identical launch-recipe sections, would
have parked the correction somewhere a reader of the original entry never
reaches.

These files are append-only and long. A reader arrives by grep, reads the
entry the grep hit, and leaves. A correction three thousand lines away is a
correction nobody receives, and the entry it corrects goes on being followed
— which is exactly how the tee-stderr advice was still in use after it had
been disproved.

**What to do.** When composing lessons files across a merge, or adding a
census, caveat or reversal to an existing entry: put it immediately under
that entry's own heading, not in a new section at the end, and say what it
corrects. The task-32558 wave-4 self-supplied-pin census in
`lessons-testing-evidence.md` is placed that way on purpose and says so in
its first line. Never reorder a block that contains a correction away from
its subject to satisfy a merge convention; the convention is a tiebreaker for
independent additions, not a licence to separate the two.

## Cite by name inside the artefact you are editing; cite by number only into another file (task-32558, 2026-09-14)

**Three occurrences in one task, 2026-09-14 — and the third was inside the fix
for the second.** A pointer that says *where* something is decays the next time
anything is inserted above it. A pointer that says *what* it is does not.

1. A `console.md` stamp said the task-32555 stamp was "four paragraphs below"
   the Get started card. It was ~455 lines below, in the page's own "Verified
   against" section. Caught in review round 1.
2. A lesson entry said "the false heading is three lines above the control it
   captured". In the cited capture the real heading is one line *below* — the
   direction inverted and the count wrong in both. Caught in re-review round 1,
   after shipping into three committed files.
3. Fixing (2), the replacement stamp cited the two corrected sentences as
   `:22-25` and `:323-326` — **already off by one from its own rewrap in the
   same commit**, and pointing *inside the page that contained them*, so every
   future edit to that page would move them again. Caught by me, re-reading my
   own fix.

Each of the three was written by someone who had just looked at the thing. The
position was true at the moment of writing and false by the time it was read.

**The rule, and the reason it is not "be careful with line numbers".** A
citation into the artefact you are editing is invalidated *by your own edit* —
you cannot be careful enough, because the act of writing the citation can move
what it points at. A citation into a different file, or into a frozen capture
under `wave4-caps/`, is invalidated only by someone editing that other thing,
which is a normal staleness problem and a much slower one.

So:

- **Inside the file you are editing** — name the section, the heading, the step
  ("step 5 of Common tasks", "the Scoped exports paragraph", "this same
  Verified-against section"). Never a line number, never "N paragraphs
  above/below".
- **Into another source file** — line numbers are good and worth keeping
  (`library_notes_canvas.py:1842`), because the reader can check them and your
  edit cannot move them.
- **Into a capture** — line numbers are the *best* form, because the capture is
  immutable evidence (`import-21-back-cue-files.txt:17`).
- **Positional adjacency claims** ("three lines above", "four paragraphs
  below") — do not write them at all. State the relationship that is checkable
  instead: "all three true strings are inside that same captured frame" is both
  stronger and unfalsifiable-by-drift.

**Refinement (task-32605, 2026-09-15): "another file" is not far enough — it
has to be a file your branch does not touch.** A review round on task-32605
whose entire purpose was citation accuracy — its two findings were a wrong
mechanism and an off-by-one — corrected an AC to cite
`notes_sync_runtime.py:2154-2157`, `:3283-3284` and `:2692`. All three were
exact when written. The *next commit in the same round* added two import lines
and a three-line annotation above them, and shipped the AC two-to-three lines
stale. The citation pointed into another file, which the rule above permits,
but that file was one this branch was itself editing. So the decay mechanism is
not "the artefact you are editing" — it is **any file your own commits move**,
and a line number written mid-branch is a prediction about your own future
diff. Cite those by symbol with the file and no line number
(`_blocked_plan_status` in `notes_sync_runtime.py`, not `:2154-2157`); grep
finds a symbol after any rewrite, and a reader who greps never learns the
number was wrong. Line numbers stay right for files outside the branch's diff
and best of all for frozen captures.


## Debounced grid refresh can replace a search query (TASK-32816)

The Appearance layout repair passed its existing filter tests, but native
run 001 typed `rocket` and ended with `ket`, selecting a ticket on Enter.
`EmojiGrid.populate_grid` briefly focused an icon; the modal returned focus to
its search Input, whose default select-on-focus behavior selected the typed
prefix. Later keystrokes replaced that prefix. The existing filter test assigned
`Input.value` directly and could not expose this interaction.

For search controls that rebuild focusable children, verify actual keystrokes
with pauses beyond the debounce interval and assert both text and cursor/selection.
Preserve the search cursor on programmatic refocus. The two-theme failing test,
minimal `select_on_focus=False` repair and corrected native captures are retained
in `Docs/superpowers/qa/2026-09-18-console-appearance/README.md`.

**Recurrence — TASK-33008.2, 2026-10-11.** Switch model opens with a query
in Find ("<provider> ", kept with its space "for the model id") and its own
status line says "type its name and an id". Find takes focus on open, the
query was selected, and the first key replaced the provider's name: the id
paired with the chat's provider instead, and Enter moved the chat to OpenAI ·
llama-live-x where SambaNova was meant. No test that opened the list with a
query pressed a text key (each set `find.value`; the ones that typed opened
with an empty Find), so it was found on a live look at the guide's new
sentence. A
field that opens with text the user is told to type after needs one test
that presses the keys (`pilot.press(*"gpt-new")`) and asserts the whole value.
That fix changed the constructor only. The list's own refocus was left: Enter
on an "… N more" row puts "<provider> " in Find and focuses it, and reached
from Temperature that focus still selected the name (the next review read it
from the code). Grep every `.focus()` on the field, and press the keys from a
state where the field does not already hold focus.


## A CSS route tour can leave a native compiler alive (TASK-32818, 2026-09-18)

During TASK-32816 verification, both private CSS-tour runs printed their
passing assertion but exceeded 180 seconds during teardown. A child-side timed
stack dump identified Runner.close draining an executor worker in Meetings
prepare → system_audio_tap.ensure_helper → swiftc. Cancelling a Textual worker
does not stop its synchronous subprocess. The CSS-only builder now isolates
only its instance's tap probe; real owner/preparation, screens, fifteen route
sentinels and source limits remain, and both tours terminate normally. A passing
dot is not a completed test; inspect child cleanup and retain the nonzero run.
This fixture isolation does not establish production audio/compiler shutdown.


## Paging can push compact modal actions outside the clip

PR2707 Qodo follow-up (TASK32824): three Persona paging rows passed keyboard Apply
assertions, but the real 80×24 default modal painted no action buttons. Focus and
Enter still reached the clipped Apply control. The form used auto height inside a
capped dialog. A compositor-region regression now requires the whole action to be
visible; the form fills remaining space and scrolls, with validation errors and
actions outside the scroller. Keep the existing error-paint assertion too: making
the form scroll initially hid the unavailable-Persona explanation.

## Assert painted button labels, and use real role enums (TASK-32826–32828)

**2026-09-18, Debian SSH verification.** The conversation action label tests
passed while the actual menu clipped “Change icon and colour…” and the unread
button painted `[unread` without its closing bracket. Textual's internal
`line_pad` consumes two cells even when CSS padding is zero. Shorter menu copy
and `styles.line_pad = 0` on the fixed icon target resolved the captures. Assert
painted strips with literal Rich Text (plain bracketed strings are parsed as
markup), not just the label property or outer geometry.

The same run exposed `ConsoleMessageRole.ASSISTANT` in usage rows and counted
assistant estimates as input. Existing cost tests used strings; a parameterized
case with the production enum failed. Normalize its `.value` before string
conversion and include the real enum in boundary tests.


## Markdown scroll restoration must wait for parsing and mount

**Incident (TASK-32871, 2026-09-20).** The Library artifact reader restored a
Reports scroll position of 40 to 0 after switching from Chatbooks. The query,
selected identity, and list offset were correct, and waiting another two
seconds did not repair the body. `call_after_refresh` had run while Textual's
`Markdown.update()` was still parsing/mounting asynchronously, so the empty
body clamped the requested offset to zero. Awaiting the update's `AwaitComplete`
before the layout callback fixed the real production-CSS regression. Keep the
existing profile, selection, visit, and exact shell guards around the final
scroll application; a layout refresh alone is not evidence that Markdown
children are ready.


## A handoff test over a mounted Console skips the first mount's own config write (TASK-33001.5, 2026-09-26)

**Incident.** A review asked when Console's mount-time rail-state write runs
relative to the first-run "Start chatting" handoff. The mounted handoff tests
passed, and the implementer's notes assumed the handoff lands first. A tmux run
on a fresh scratch profile showed the opposite, on BASE and HEAD alike. Setup
committed; then Console's compose found no rail scope and wrote one to the
config file on a worker; then `on_mount` consumed the handoff. The write
advanced the config generation, so the handoff's fence released it and Console
warned "Provider settings changed before Console opened. Review setup and try
again." The chat was right anyway (TASK-33001.5's convergence delivers it),
which is why no test noticed. Every mounted handoff test opens the wizard over
a Console that is already mounted, so its rail scope already exists and nothing
writes between stage and consume. Rider: TASK-33001.10.

**What to do.** For a first-run or first-mount flow, drive it from a fresh
profile where the destination screen has never mounted. A wizard pushed over an
already-mounted screen skips every "seed what is missing" write the first mount
makes. The app log orders these writes for you: grep `tldw_cli_app.log` for
"caches invalidated", "Navigating to screen" and "Screen <name> mounted". Local
servers the flow probes can be a stdlib `ThreadingHTTPServer` answering
`/v1/models`; the wizard only offers "Start chatting" after a probe succeeds.

## Measure both ends of the served websocket before trusting a "laggy UI" report (TASK-33130, 2026-09-23)

**Incident.** The textual-serve webui was reported "super laggy and
unresponsive". Static reading found suspects (patched browser JS, disabled GPU
renderers), but the root cause only fell out of measurement: wrapping
`WebSocket.prototype.send` in the live page counted **370 resize messages in
6.9s at pure idle** (~54/s, all one constant size), while `ps` showed the
served app child at 60-100% CPU at idle and an unattached WebDriver child at
0.4%. The loop: the viewport patch ran its full resize handler on *every* app
output frame (`first-byte` hook fires per message, not once), with an
unconditional `sendSize()` inside every repaint -- and the app answers every
resize with output. A `sample` of the child showed the expected compositor/GC
burn but no Python symbols; stack traces captured from the *browser* side
named the exact patched handler in one step. faulthandler SIGUSR2 (registered
by `Logging_Config`) then confirmed the app's own loop state.

**Practice.** For served-UI performance reports, measure both ends before
changing anything: count outgoing websocket traffic from the page
(`WebSocket.prototype.send` wrapper) and CPU of both the aiohttp server and
the spawned app child, each compared against an unattached spawn of the same
command. A feedback loop is invisible to single-sided profiling -- each end
looks "busy rendering" on its own. When patching minified bundle hooks,
check whether the hook site is once-per-connection or per-message; appending
a resize/sendSize call to a per-message hook is how this loop was born.

## Textual paints its UI to STDERR, so `2>log` in a live launch blanks the pane (Console UX review, 2026-09-29)

**Incident.** The first isolated launch for the 2026-09-29 Console UX review wrapped
the app as `tmux new-session '… -m tldw_chatbook.app 2>$P/stderr.log'` to keep boot
noise out of the pane. `tmux capture-pane` came back **empty** after 16 s, which read
as "the app crashed or hangs at boot". The "log" file held the full screen instead:
256 KB of SGR-positioned cells (`[33;1H…Details…Status ▾…`) — Textual's driver writes
the rendered UI to `sys.__stderr__`, not stdout. Dropping the redirect gave a normal
pane at once.

**What to do.** Never redirect stderr for a live Textual launch you intend to look at.
Read diagnostics from the app log in the profile's data dir
(`<data_dir>/<user>/tldw_cli_app.log`) instead. An empty capture right after a launch
that redirects stderr is a harness artefact, not an app symptom.

**A related trap from the same run.** The app writes trace exports to its **current
working directory**. One review agent's export landed a 2.3 MB `trace-export.json` in
the reviewed worktree's root, which then showed up as an untracked file in the review
branch. Launch the app from a scratch cwd whenever the checkout must stay clean.

## A redirected stdout or stderr leaves the tmux pane blank, not broken (TASK-34000.71, 2026-10-23)

**Incident.** Two isolated launches of `python -m tldw_chatbook` inside `tmux -L p1b-t5-1` painted nothing for 30 s, while the profile's `tldw_cli_app.log` showed an ordinary boot. The first launch redirected stdout to a file (to keep a crash readable); the frames landed in that file, sized 80x24. The second redirected only stderr; the 160x45 frames landed in that file instead. Textual's driver writes the screen to whichever of those streams it is given, so either redirect takes the paint away from the pane and nothing in the pane says why. Two relaunches, about four minutes.

**What to do.** Launch the TUI in tmux with no redirect on either stream. A crash is already readable: the profile's `tldw_cli_app.log` under `get_user_data_dir()` carries the traceback, and `tmux capture-pane` shows Textual's own crash screen. If stdout must go somewhere, read the file as the frame it is before concluding the app is hung.

## A pytest file outside `Tests/` gets none of `Tests/conftest.py`'s isolation (Console UX review, 2026-09-29)

**Incident.** Two review verifiers wrote scratch probes in the session scratchpad:
`test_probe_fork_g1_09.py`, run with `pytest --rootdir=<worktree>`, and
`probe_scroll_persist.py`, run with bare `python`. Both imported `Tests.UI` helpers and
app modules, so neither sat under `Tests/`. Pytest collects a conftest only from the
test file's own directory and its parents, and `--rootdir` does not change that, so the
HOME/XDG/`TLDW_CONFIG_PATH` redirect never ran. The first built a real app against the
owner's live profile. It appended two lines ("first user message", "second turn") to
`~/.local/share/tldw_cli/default_user/prompt_history.jsonl`, rewrote `config.toml` with
identical bytes, and ticked the scheduler heartbeat. The second loaded the real config
and created `~/.config/tldw_cli/recovery-bootstrap/`. Attribution was proven by
matching each agent's command timestamps (22:05:55Z and 21:10:02Z) to the files' mtimes
and to the probe's own log line "Successfully loaded and merged CLI config from
/Users/…/.config/tldw_cli/config.toml".

**What to do.** Put a probe under `Tests/` (for example `Tests/UI/test_zz_probe_*.py`)
and delete it afterwards, or build its environment exactly as `Tests/conftest.py` does:
a scratch HOME, XDG dirs, `TLDW_CONFIG_PATH` and `[paths].data_dir`, all set **before**
the first `tldw_chatbook` import. A `--rootdir` flag or a `sys.path` insert gives no
isolation. Check afterwards: the real `config.toml` sha256 and the mtimes under
`~/.local/share/tldw_cli/default_user` must be unchanged.


## Finite native Console readers must retire their own worker connections

**TASK-32680, 2026-09-30.** H5 mounted qualification accumulated native SQLite
leases despite passing visible Send/Stop assertions. Registration stacks traced
fresh handles to archive, hook configuration, run-log selection and fleet history
reads. Reusing operation-owned connection retirement fixed the actual workers;
closing only the main-thread database or collecting Python objects did not.
The final 105-case run passed without resource warnings or raised FD thresholds.

## A worker cannot keep UI polling responsive when both share its writer lock (TASK-33431, 2026-09-29)

**Incident.** Independent durable-progress review found that clicking Discard
called SQLite on the UI thread. A mounted test held `BEGIN IMMEDIATE` from a
separate real connection; the click prevented the heartbeat from running until
the writer released its 1.2-second hold. Moving SQL into a thread alone would
still leave the modal timer and navigation counts waiting on the global queue
lock that protects the transaction. The repair publishes bounded immutable
observations after commits and leaves every mutation and capability check under
the authoritative lock. Both open-view and close-during-write cases passed with
heartbeat/count reads observed while SQLite was still blocked, followed by
exact selected-ID removal and retention of the other report.

**Practice.** For an off-thread persistence fix, exercise the actual contention
with another SQLite writer and measure every UI polling path during the wait.
A launched worker or a responsive click before it enters SQL does not prove the
UI remains responsive. Read-only observations may show the last committed
state; they must never become mutation, permission or budget authority.


**Native lifecycle follow-up (TASK-33431).** The first repair kept the open
modal responsive, but a second mounted probe found actual native chat close,
runtime disposal, and native bridge registration still waited synchronously
on the same writer lock. Registration also held native identity while waiting,
so putting that caller in a worker still blocked UI metadata reads. A final
review probe found replacement registration held the bridge initialization lock
while draining SQL; disposal still waited on that lock. Seventeen mounted contention
modes now cover open/closed views, native close, disposal, caller cancellation,
runtime replacement, real native rebinding, disposal during registration,
first-fleet and sender binding, live-child cancellation, saved hydration and
rollback. Immediate
exact-generation revocation precedes runtime-owned physical cleanup; replacement
drains outside native identity before loading committed rows. The important
check is every lifecycle caller of the shared writer lock, including the locks
it holds while waiting, not just the original button handler.

Whole-store revocation must avoid initialization locks held through physical
drains as well as queue and identity locks. The final regression waits until
actual replacement registration has entered that boundary, disposes immediately,
and proves heartbeat/count/identity reads run before SQLite releases. Delayed
positive store access must then refuse rather than publish a reopened store.


The lock audit also found first-fleet creation and live sender cancellation
waiting on another chat's SQL while retaining native identity or coordinator
ownership. Saved hydration still called synchronous preparation on the UI loop,
and its rollback released the inbox under identity. The mounted matrix now
holds the actual writer across these entry points and requires heartbeat,
counts, identity reads and fleet fences before release. Preparation waits
outside lifecycle locks; binding retries exact ownership; rollback immediately
revokes and gives physical release to the existing finite worker.

A cancellation-only subprocess then reproduced a different failure: an
asyncio Task cancelled before its preparation started made a repeated shield
loop spin forever. The final helper observes the existing worker's concurrent
receipt, handles terminal cancellation, and retains an already-started leaf
through caller or asyncio-observer cancellation. Mounted in-flight cancellation
and bounded pre-start teardown probes verify both sides. A shield is not proof
of physical ownership; inspect which future owns the work and how a terminal
cancelled observer settles.


**Worker cache follow-up (TASK-33431).** The 247-test affected selection passed
but its descriptor sentinel reported growth of 282. A focused probe confirmed
a concrete new path: saved-progress preparation opened a file-backed cache on
the reused Chat worker, and shutting down the pool plus closing the UI handle
left that connection registered and usable. Independent mounted probes found
the same defect in the modal's prepare and discard callbacks; participant
maintenance could not drain those leftover handles. Fresh/borrowed regressions
now observe each actual worker entry. The repair reuses the existing finite
local worker boundary to retire only caches opened by that operation, while
keeping borrowed worker handles and the UI connection live for their owners.
Aggregate descriptor counts do not identify ownership. Probe the new worker's
registered cache after settlement and actual maintenance drain before calling
a warning inherited; a completed Future does not prove its native handle was
retired.


The complete sink audit found a fourth instance on an actual AgentService child
thread: spawn, report, wait and done committed a saved report, but joining the
finished fleet thread and closing the UI database still left one registered
Chat connection and a failed maintenance drain. Its existing worker guard
retired AgentRuns/workspace handles, which did not cover the newly introduced
Chat data owner. The exact runtime report callback now uses the same finite
local worker boundary. Fresh/borrowed threaded regressions inspect the physical
child after its report receipt, preserve prior caller ownership and prove drain
after shutdown. Follow each new SQL sink through its real physical owner; a
general worker guard only covers the database families it actually retires.


## Importing the test bootstrap also installs its socket guard

**TASK-33660, 2026-10-02.** A standalone audio-auth UAT probe reused
`Tests/conftest.py` for a private client profile. Two connection attempts failed
even though the owned server listener was reachable: importing that bootstrap
also installs the socket guard in blocked mode. The initial startup-delay
explanation was not established. The guard's documented numeric-loopback-only
mode allowed the four protected GET requests while retaining external socket
denial; all four produced the expected 401/auth_required recovery state.

Use `loopback_network` for a pytest probe, or the documented guard mode for a
standalone probe against an owned numeric loopback address. Restore blocked mode
in `finally` and assert that no blocked attempts were swallowed. Keep failed
setup attempts out of the passing receipt.


## Verify saved settings through the startup reader and a new process

**TASK-32108.2, 2026-10-03.** Chatbook Buddy Apply and in-process navigation
worked, and TOML contained the saved conversation binding and Static choice.
Restart retained artwork and geometry but returned Follow to None and motion to
Dynamic: `_load_settings_uncached` projected `persona_buddy` while omitting
`buddy_interaction`. Tests that kept the updated `app_config` never crossed that
reader. A real persisted-settings load and the supported Textual browser restart
reproduced the loss; adding the copied table projection restored both choices.
Keep absent-table semantics and parser defaults, and verify the startup reader
instead of treating a successful writer or cached form as restart evidence.


## Wait for Resume presentation before ending UAT; fence queued rebuilds at shutdown

**Incident:** TASK-32108.4 on 2026-10-03 selected the correct saved conversation ID, then the Home UAT exited while ordered Resume still awaited UI refresh/focus. Its application log showed runtime disposal and Home removal before a focus `No screens on stack` error and duplicate IDs in two trays. A held-Resume regression proved runtime shutdown returned while its presentation worker was RUNNING. Draining that worker fixed this gap, but independent review reproduced a queued automatic tray rebuild across actual child removal after the app stopped. Textual's direct test shutdown had not set the exit flag that normal Quit sets, allowing orphan child registration and a second rebuild collision.

Wait for ordered presentation and final modal dismissal, not only selected identity. At shutdown, drain view workers before runtime disposal and close existing Textual mount admission before screen pumps stop. A completed worker alone does not prove its queued widget callbacks are settled. The two production regressions verify these separate boundaries; the discarded initial-mount lock experiment did not establish either repair.

## A gap between tmux frames is not a blocked UI loop until the main thread says so (TASK-34100.1 review, 2026-10-03)

**Incident.** A review of the first-run wizard reported mid-track Nexts that "froze" for
0.6-1.6 s with no busy line, from `capture-pane` timelines showing no frame between the
key press and the next step. Choosing Full was a real loop block: synchronous TLS and
storage setup in the localhost scan, fixed by moving it to a thread. The mid-track cases
were different. The app was relaunched under a wrapper that sampled the main thread's stack
every 10 ms and logged busy-line, checkpoint and `show_step` marks
(`setup-wizard-ux-qa/evidence/g1-r1x-prof/`). At load 60-65 on 14 cores, the main thread
sat idle in the selector for 85-95% of those windows. The wait was a checkpoint write on a
worker thread (0.1-1.35 s), and the busy line did show during it. What it could not cover
was the incoming step's synchronous mount and CSS matching after `show_step`, plus tmux
receiving the repaint in chunks (one Model step arrived over 2.08-2.15 s). The same Nexts
headless took 0.15-0.4 s.

**Practice.** Before attributing a no-frame window to blocking work, sample the main
thread: a `runpy` wrapper that starts a sampler thread and then runs `tldw_chatbook.app`
needs no repo change and no root, unlike `py-spy` on macOS. Record the load average with
every timing. Also, in this app a focused `Input` draws a solid `┌─┐` border
(`components/_forms.tcss`) and an unfocused one the tall `▊▔` border, so read focus from
that glyph or `capture-pane -e`, not from "the border changed".

## Read the whole screen after a live action, not just the line you added (TASK-34350, 2026-10-04)

**Incident.** TASK-34350 gave a send that cannot fit its model a precise alert:
"Your message was not sent: gpt-5.6-terra's 32,000-token context window (an
estimate) is used up by … Max tokens (32,000) … Lower Max tokens …". Controller
tests pinned the copy exactly and passed. The live run in the real app showed the
copy correctly, and also, on the same screen, "Response accepted; waiting for
dispatch." with [Retry response] [Discard] and a composer hint of "Send blocked —
resolve response recovery first". The alert fired after the turn was accepted,
and the durable dispatch checkpoint it left behind surfaced as a recovery panel
that contradicted the alert and blocked the composer. That is the TASK-33621.4
symptom, reached by a new path. No test looked at anything but the alert's own
text. The fix moved the refusal before commit, and the live re-run then showed
the alert alone, with the message in the "Unsent turn needs attention" shelf and
Restore putting it back in the composer.

The same session's live run also caught a second claim no test had checked: a
custom 1,500-token budget was described as coming "from an estimated context
window". It did not.

**What to do.** After each live action, capture the full pane and read every
surface that can carry state: the transcript rows, the composer hint, the shelf
above the composer, callouts at the top of the transcript, and the run chip. Ask
whether any of them contradicts what you just added. When a change adds copy
that explains a state, grep the capture for the competing copies the app already
has for nearby states ("waiting for dispatch", "Send blocked", "Unsent turn",
"Failed"). A test that asserts only your new string cannot see them.

## A no-key probe that passes says nothing about a key-only listing (TASK-34361/34362, 2026-10-04)

**Incident.** The TASK-33640 no-key probes were green for Together: its chat route
existed and a bad key mapped to "authentication failed". Its model listing answered 401
without a key, so nothing checked the listing's shape. The first capture with a real key
found three bugs that had kept Together from working at all:
- `/v1/models` is a bare JSON array, which discovery rejected;
- 30 of its 264 models carry a chat template of up to 16 KB, and one oversized field
  rejected the whole listing;
- every streamed reply failed on a null `logprobs` key and a missing usage chunk.

Non-streamed replies worked, which is how these hid.

The same day, a public listing hid a bug too. `test_public_listing_parses_through_discovery`
passed for Vercel, but its no-key fixture keeps only the model ids. The real listing
failed discovery for every user: seven models' tiered pricing exceeded the 256-item
metadata bound, and one model's details rejected all 407 (TASK-34363). A fixture that
stores less than the real response cannot test the parts it dropped.

The same goes for a report that checks fewer levels than the parser does. The Fireworks
capture printed "uncovered keys: none" and then failed replay: each tool-call object
carried `index` and `name`, and `uncovered_keys` never looked inside call objects
(TASK-34364).

**What to do.** Treat a no-key probe as covering only what it actually saw (routes and
the error mapping), and say so. 15 key-only listings remain unseen as of this entry. When
a key arrives, run the capture and also run the app's own discovery and a streamed reply
through the engine against the real API, not just the replay.

## A public route that ignores a bad key cannot show the key was never sent (TASK-34100.2.2, 2026-12-03)

**Incident.** The smoke script's new OpenRouter check must never send a key. A live run
with `OPENROUTER_API_KEY` set to the repo's invalid key exited 0, and its evidence file
first said "the key answers 401, so no key was sent". A curl check then showed
`GET https://openrouter.ai/api/v1/models` answers 200 with that key and with none: the
public route ignores `Authorization`, so the green run proved nothing about the header.

**What to do.** Before citing a live run as proof that something was *not* sent, show
that sending it would change the answer on that exact route. If it would not, the proof
is a test that inspects the outgoing request
(`Tests/LLM_Provider_Catalog/test_smoke_shipped_model_ids.py::test_the_openrouter_check_never_sends_a_key`),
and the live evidence says only what it shows.

## Normal workflow cancellation can leave an always() job queued

**PR3011, 2026-10-04.** The superseded required workflow run37232967293 stayed queued after normal cancellation because its final job uses `if: always()`. The replacement run37237159500 remained pending behind the same concurrency group. After verifying the old run's head differed from the current PR head, GitHub's force-cancel endpoint ended only that obsolete run; the replacement then created its test jobs. Normal cancellation is still the first step. If it leaves an always job queued, verify the exact obsolete run and current head before using the [documented force-cancel endpoint](https://docs.github.com/en/rest/actions/workflow-runs#force-cancel-a-workflow-run). No current gate, policy or peer run was bypassed.

## A fixed recovery issue code hides the exception: record it at `issue_code` (TASK-34100.16, 2026-10-05)

**Incident.** Live-verifying Restore needed a real archive from **Create backup**.
On fresh isolated profiles every Create ended in "Failed: capturing … Open the
detailed recovery evidence if the problem continues. (backup_operation_failed)",
on this branch and on the base build alike. Nothing was logged. By design,
`Backup_Recovery/recovery_service.py` maps every exception to a fixed code in
`issue_code()`, so that exception text never reaches a view. A standalone probe
that called `RecoveryService.start_backup` was no substitute either. Run on a
copied HOME, it failed with `recovery_scope_uncertain`, because the admission
registry pins absolute paths. Run in-process, it failed with
`admission_timeout`, because the probe's own admitted startup lease blocks
maintenance.

**What worked.** Run the real `tldw-cli` through a small wrapper. The wrapper
installs a `sys.meta_path` finder that, after
`tldw_chatbook.Backup_Recovery.recovery_service` executes, wraps `issue_code`
(and `RecoveryService.issue_code`) to append the traceback to a scratch file.
It must not import that module before the ADR-126 fence. The wrapped call then
named the cause: `RecoveryRequired("capture_source_outside_scope")` from
`storage_admission._discover_capture_inventory`, because the selected config
path was not inside the admitted roots. Profiles that had already sent a chat
failed another way, with `admission_timeout` after 60 s.

**Rule.** When a live run ends in a generic recovery code, record the
exception at `issue_code` in the real app before you guess. Probes outside the
app hit different fences. Never print the recorded text raw if credentials
could be in it.

## The provider recovery guard refuses work on the UI loop that runs fine on a thread

**TASK-34100.6, 2026-10-04.** Console's 'Get started' card had a designed local-server
offer, and live it never offered anything: with a real llama-server on :9099 the card
said "no key". Its discovery ran on the UI loop, and `recovery_review.unqualified` (which
wraps `discover_local_servers`) raised `ProviderReconnectRequired`; the card swallowed it
at debug level, so the app log at INFO showed nothing. The first-run wizard scanned the
same profile *off the loop* (`first_run_step_guard.off_loop`) and found the server. The
cause only surfaced with a temporary warning-level log line in the `except`. In-process
tests passed both ways (the test profile has no recovery history), so the regression
test models the measured failure: a stand-in scan that raises on the main thread and
answers on a worker thread. Run provider-guarded work off the loop
(`local_server_discovery.discover_local_servers_off_loop`), and when a background call
"never fires", log the swallowed exception before theorising.

## A live driver that types while Console is ready sends real chat messages

**TASK-34100.6, 2026-10-04.** A scripted run with `OPENAI_API_KEY` exported meant
Console was ready, and its composer had focus. The script pressed Ctrl+P to open the
palette, but the composer took it, then typed "setup", "openai", "openrouter", "groq",
each followed by Enter. Four real chat messages went to OpenAI on the owner's key before
the run was stopped. Before typing text in a live run, check that the screen you expect
is on screen (grep the capture for its title, abort if absent). With a ready Console,
move focus off the composer (Escape, F6) and confirm the palette prompt is visible
before typing into it.

**Addendum (review round 2, 2026-10-06): a guard only helps if the caller stops on it.**
A helper script checked that the palette had opened, printed "PALETTE NOT OPEN -
abort" and exited, but the shell line that called it went on with `;`. The next
commands clicked, typed a placeholder key string and pressed Ctrl+N. The palette opened
a moment later, so the typed string landed in its search box (harmless this time,
`g6-r2env2`). The same session's `wait` helper printed TIMEOUT but exited 0, so an `&&`
chain carried on after a step that never came. Four captures named "keyboard skip" then
showed a different flow and had to be deleted and recaptured. Every guard and wait in a
live driver must exit nonzero on failure, and the caller must chain with `&&` (or `set
-e`) across every keystroke that follows it. Never type a real key after a step you
have not seen land.

## An honest-looking "can't be checked" can hide a request that was never sent (TASK-34100.6 review round 1, 2026-10-05)

A reviewer reported Cloudflare Workers AI's key check reading "can't be checked without
a paid request" and Model saying "Couldn't reach the server (request failed). Check it's
running". The obvious fix (classify Cloudflare's HTTP 405 as 'listing unavailable') was
written and unit-tested -- and the live Model step still said "Couldn't reach the
server". Instrumenting the live app at the discovery boundary showed no request had
left the process: for all 33 engine-driven presets the wizard staged the resolved chat
URL as `api_base_url`, and the catalog service's hosted resolver refused it ("must not
include a terminal /chat/completions endpoint path") as `invalid_provider_settings`. A
real MiniMax key got the same "can't be checked" line. The verdict copy was plausible
for every one of them, so nothing looked wrong. When a check's verdict is a negative
("can't", "unavailable", "couldn't reach"), log the outcome kind at the boundary once
live (`status`, `error.kind`, `error.category`) before trusting the copy; and verify a
check reaches the network with a deliberately wrong key against a real API (Together
now answers 401 -> "rejected this key"). Evidence:
`.worktrees/setup-wizard-ux-qa/evidence/g6-r1fix/19a`, `20`.

## Reach the wizard with exported keys through Resume, never through a ready Console (TASK-34100.6 pass 2, 2026-10-06)

With any provider key exported, a fresh profile never offers the wizard: it opens a
ready Console with the composer focused, the state in which a palette script sent four
real chat messages in pass 1 (see "A live driver that types while Console is ready").
Pass 2 needed the Provider step with two exported keys at 120x40 and 80x24. What
worked without touching Console: launch the profile with the keys stripped, go Welcome
-> Provider, `kill -9` the app, then relaunch the same HOME with the keys exported.
`setup_recovery_action` returns "prompt", the app lands on Home with "Continue setup?",
and Enter on Resume opens the wizard at Provider with the exported keys live (evidence
`setup-wizard-ux-qa/evidence/g6b-env/01`, `g6b-env80/01`). Stop the run (kill the tmux
server) before Summary finishes setup; that is where a ready Console would appear.

## A live test that flips a repo-wide switch must restore it in the same command (TASK-34668, 2026-10-10)

**Incident.** The live test of the merge-queue fix (#3039) needed
`MERGE_QUEUE=on` for one throwaway PR (#3060). The agent set the variable at
01:57Z, started a watcher capped at 50 minutes, and planned to set it back to
`off` in its next turn. The machine slept, the session stalled, and the next
turn came 23.5 hours later. The queue ran live for that whole day without the
owner's go-ahead to re-enable it. It rebased and landed seven real PRs and
evicted three (#3058 on a refused rebase, #3059 and #2882 on flaky tests).
Four PRs the agent had disarmed "for a few minutes" stayed disarmed for the
day and lost their place in the line. Nothing was damaged, and the day of
traffic turned up three real defects (TASK-34788, 34789, 34790), but none of
that was approved.

**Rule.** Put the restore in the command that runs the test: end the watch
loop with the command that turns the switch back (or set a `trap ... EXIT`),
and give the loop a hard deadline. The same goes for anything disarmed,
disabled or paused "temporarily". A restore that depends on the agent coming
back is not a restore. Tell the owner the deadline before flipping the switch.


## A launcher that seeds a served service with asyncio.run() before serve() drops approvals on a dead loop (TASK-35030, 2026-10-15)

**Incident.** The /m live check (task 35030.6) seeded `MobileChatService`
state with `asyncio.run(service.create_session(...))` before
`server.serve()`. `asyncio.run` bound the service's captured `_loop` to a
loop it then destroyed; `_ensure_started` never rebinds a non-None loop, so
every approval capture (`loop.call_soon_threadsafe(...)`) marshalled onto
the dead loop and was silently dropped — the run blocked forever at the
tool boundary and `/approvals` stayed empty while every test passed.

**Rule.** Seed a served service's state from inside the serving loop (an
`on_startup` wrapper or the first request), never from a separate
`asyncio.run()` before `serve()`. A service that captures
`asyncio.get_running_loop()` once is welded to that loop's lifetime; when a
live check hangs exactly at a thread→loop handoff with no error anywhere,
look for a destroyed-loop capture first.

## Live-check HOME under /tmp is refused by private-path hardening — use mktemp -d (TASK-35030, 2026-10-15)

**Incident.** The same /m live check redirected the launcher's `HOME` to a
directory under `/tmp`. The app's private-path hardening refuses any path
with a sticky world-writable ancestor, so `/tmp`-located HOMEs (and the user
data they imply) are rejected outright. Redirecting to `mktemp -d` instead —
which on macOS resolves under `/var/folders/...`, no sticky world-writable
parent — passed. A first attempt that only `os.environ.setdefault`-ed HOME
also leaked probe artifacts into the real `~/.local/share/tldw_cli/` because
the shell's exported `HOME` won; both the leak and the cleanup by timestamp
cost a round trip.

**Rule.** For a live check that must isolate user state, export `HOME` to a
fresh `mktemp -d` directory (never a `/tmp/...` literal path — the sticky
parent trips private-path validation), and export it in the shell so the
child cannot inherit the real one. Afterwards, diff the real user data dir
by mtime to confirm nothing leaked.

**Recurred, S1 live verification (2026-10-20).** A HOME made with `mktemp -d`
was still refused. The app opened on Backup & Restore with "Recovery required:
configuration_unavailable", wrote nothing under the scratch HOME, and never
reached `issue_code` (the issue_code wrapper above logged nothing).
`mktemp -d` returns `/var/folders/...`, and on macOS `/var` is a symlink to
`/private/var`. Passing the resolved path instead
(`os.path.realpath(tempfile.mkdtemp())`, `/private/var/folders/...`) started the
app normally, with config and data under the scratch HOME. The mechanism is
not identified. It is not the private-path walk: that follows root-owned
platform symlinks, and `Utils/private_paths.py::_trusted_symlink` names
`/var -> private/var` as one. `launcher.startup_preflight` turns any other
`OSError` (a missing file reads as no config) or `ValueError`/`RuntimeError`
from `_read_recovery_file` (storage
admission's `RecoveryRequired` included) into the fixed
`configuration_unavailable` without calling `issue_code`, which is why the
wrapper saw nothing. Storage admission's lexical-versus-resolved path checks are
candidates, untraced. To find it, wrap `_read_recovery_file` inside
`startup_preflight` the same way, and record the exception. **Rule addition:**
export HOME as the realpath of the `mktemp -d` directory.

PR3141 connected recovery qualification also exposed two false test waits: waiting on all App workers raised WorkerCancelled for normal exclusive console-sync replacement, and matching a child Static title returned while its recovery-card ancestor was still hidden. Wait on the actual recovery worker and the card display predicate, retaining the original10s/4s bounds and all provider/persistence/screenshot assertions; the corrected three-action journey passed31.80s.

## Canvas UAT needs independent startup, terminal-paint and status-history evidence (TASK-35520–35522, 2026-10-18)

**Incident.** The Canvas native/served startup failure showed `NoMatches` for a
missing Console rail, but that was a secondary Resize exception after the
scripted provider omitted the live Console's offline `cached_context_window`
contract. Five actual partial-subtree tests reproduced the unsafe lookup or
premature width-band consumption. Guard the entire required subtree before
consuming the transition, and inspect the original composition failure too;
reuse the existing ready-provider double rather than suppressing readiness.

The two TLS journeys received and visibly painted `CANVAS_LIVE_REOPENED` while
`#terminal.textContent` stayed empty: the existing performant xterm renderer uses
Canvas layers. Observe fresh received terminal content and independent visible
text-layer paint, excluding cursor/selection changes. Do not switch renderers
to satisfy a DOM-text assertion. Retaining the collection-admitted profile also
moved inherited `XDG_DATA_HOME`; child receipts appeared outside the per-stack
directory the test watched. Give only the freshly spawned test child its owned
data root; do not retarget the parent's admitted config source.

The timer corpus exposed a separate observer race. A delayed real-browser probe
proved trusted `execution-started → ready → timer-rate-limit` messages in both
profiles, with the same nonce, unchanged quotas and zero generated egress. A
second round trip reading only mutable latest status lost the intermediate
receipt. Return the retained initial outcome for fresh-page startup assertions,
while independently requiring the actual terminal failure and disabled scripts;
if a future caller reuses a page, scope that lookup to its execution identity.

## Classify a superseded navigation result without replaying it (TASK-35552, 2026-10-18)

**Incident.** Once the Canvas UAT harness reached real create/update, one natural
run permanently disconnected at `api/navigate` even though the child remained
connected and its selection request succeeded. Parent reconciliation advanced
the selection epoch while navigation awaited the child; the old-scope completion
became `503 navigation_unavailable`. A deterministic route test also showed the
same-revision epoch change could be overwritten with a stale result. Recognize
the existing stale-selection response only when the same conversation's current
browser-session object is independently live and available; discard the result
without replay. Keep revoked, expired, replaced, unavailable and foreign-session
controls refused, and leave unrelated authority exceptions on their original
failure paths. A later passing natural run alone did not disprove this race.


## Windows pytest needs a private temporary parent (PR3181/3185 replacement, 2026-10-20)

**Incident.** The replacement review initially could not collect targeted tests: the native privacy walker rejected the existing Windows Temp parent as `shared_writable_parent` (mode 0o766). Moving a test profile below that same parent did not fix the ancestor failure. A profile under the managed worktree, whose ancestors were independently verified through `platform_files.os.stat`, collected and passed.

**What worked.** Create an owned test-only parent using `platform_files.os.mkdir(path, 0o700)`, then set `TMP`, `TEMP`, and `TLDW_TEST_CONFIG_ROOT` beneath it before pytest starts. Use separate bootstrap roots for concurrent test processes. Keep the real profile and existing directory ACLs untouched; changing a privacy guard to get collection past this error would discard the condition under test. On Windows the native facade supplies ACL-derived modes and file change times; stdlib stat's creation time does not substitute for ChangeTime in cache invalidation tests.

## A live round can be frozen by the host's own maintenance sleep (TASK-33620.15.1, 2026-10-10)

**Incident.** The config-sync cadence round's paired sends kept stalling for about
15 minutes between sends (908, 933 and 1,016 s), and one hover poller took 17 minutes
over a 12 s window. One provider call never finished ("no first token after 90 s"), so
that app's queue paused and every later send was queued. App Tamer (`autoStopEnabled`)
was suspected first, and the pollers were moved off the Command Line Tools Python. That
was not the cause: `pmset -g log` showed the Mac entering "Maintenance Sleep" for about
976 s at a time, which froze the apps, the proxies and the pollers together. A send
that straddles one of those sleeps measures the sleep. The previous agent's seven pairs
from the same host (`uxrev/evidence/bd3/C4/`) had provider calls 3-12 s after Enter and
two sends with no provider call.

**Practice.** Before a live round, hold a no-idle-sleep assertion for its length
(`caffeinate -i -s -t <seconds>` in your own tmux server, killed when done; check it with
`pmset -g assertions`). Run pollers and helpers with the venv interpreter, not
`/usr/bin/python3`. After the round, check `pmset -g log | grep Sleep` for its window,
and drop any send that spans a sleep or a hung provider call. Do not average it in.

## A small, consistent live gap is a mechanism until a probe says otherwise (TASK-33620.15.1, 2026-10-20)

**Incident.** The config-sync cadence's first live round on dev 2d071d6d71 showed every
visible-latency row slightly later on the branch (Agent rail "done" median +180 ms, cost
chip +136 ms, n=5, pane sampled every 0.25 s). It was written up as "not the cadence"
because the probe showed every projection near the transition ran. The re-measurement
at lower load made the gap larger and one-sided: "done" +380 ms and the cost chip
+612 ms in 5 of 5 rounds. A probe that recorded who started each cold historical read
found the cause in two rounds: the cadence's input read called the Agent rail's
presentation readers, and at run completion `_console_agent_fleet_rows` started the
rail's cold historical read before the tick's projection deferred. The read's
publication (the fleet sync, and an Environment refresh it nudges that holds the UI loop
0.35-0.77 s) then ran ahead of the deferral's replay. On dev the projection's own replay
started that read, after the chip and the rail had rendered. Holding those reads during
the input read made the branch sooner than dev in 5 of 5 rounds.

**Practice.** When a change shows a same-sign difference in every round, however small,
find the ordering before calling it noise: record when each worker starts and from which
call chain (a probe that walks `sys._getframe` at the worker's creation), and compare
the arms' timelines around the transition. A function used as a cheap change detector
must be read for side effects first; a "reader" that starts a worker moves that worker's
publication to wherever the detector runs.


### CoreAudio finished acknowledgement can precede scheduled output (TASK-36550)

During Console radio portrait qualification on 2026-10-23, real PCM and WAV output
on MacBook Pro Speakers reported NativeFinished about 24 ms before the final
outputBufferDacTime interval ended. All fake-device ACK tests had passed; the WAV
handler could still release its next-sentence/listening completion early. A complete
known-waveform capture, exact sample-boundary/DAC mapping and terminal-flush trace
exposed it. Natural drain now requires the native ACK **and** any valid final output
tail, independently of portrait amplitude analysis; invalid timing keeps ACK fallback.
Keep an early-ACK future-tail control and a held-close/settle control. Driver timing
and device-submitted WAVs are not physical-loopback or audible-syllable evidence.
Evidence: `Docs/superpowers/qa/console-radio-portraits/2026-10-23/qualification.md`.

### A common image reference does not guarantee paired animation frames (TASK-36550)

On 2026-10-24, user review rejected seven ChatGPT reference edits that had passed
six-slot import and fitted-preview checks: exposure drifted and mouth shapes did
not match across blink pairs despite each request using the same original. Tiny
24×24 mosaic previews hid the problem. After explicit local-edit authorization,
shared mouth/eyelid patches on one original base produced exact paired frames.
Review a full-resolution labeled 2×3 matrix as well as the actual rail preview;
role names and six distinct hashes prove neither state correctness nor consistency.
Assert invariant pixels and paired expression regions when compositing is used.
Evidence: `Docs/superpowers/qa/console-radio-portraits/2026-10-23/qualification.md`.

### Exact crop data can still be resampled by the final renderer (TASK-36554)

On 2026-10-24, pair-review tests proved the matrix PNG contained exact original RGBA
crops and retained a one-pixel marker, yet the actual modal compressed them vertically.
The new caller passed `fit="stretch"` to `mosaic_from_image`; that helper supported
only contain/cover and silently treated the unknown value as contain. A production-CSS
capture also exposed numeric pan fields squeezed to zero width by their sibling label.
A real `native` grid mode, a test that makes any resize fail, visible labeled numeric
fields and a second capture fixed the complete presentation path. Native rendering
now explicitly closes only owned conversion/sampling cores; its caller's image survives.
Check the final renderer and measured controls as well as intermediate image bytes;
a correct exported raster alone does not prove an in-app detail viewer works.
Evidence: `Docs/superpowers/qa/portrait-compositing/2026-10-24/`, including the retained
raw rasters and actual modal screenshots; `Tests/Utils/test_mosaic_render.py`.

## One rendered pixel can visibly move a small portrait (TASK-36699, 2026-10-25)

**Incident.** The seven-character Pocket TTS preview used a ±1px whole-portrait
idle shift on a 24×24 fallback. The comparison exporter scaled that displacement
to ±16px in its 384px detail panel. The user rejected the result as pictures
scrolling up and down; prior static-pair checks and timing review missed this.

**What to do.** Review whole-image registration at the actual fallback resolution
and at the exported viewing scale. Do not infer that a one-pixel shift is subtle.
Keep codec portraits stationary; verify native painted pixels equal one of the
prepared eye/mouth poses. An enlarged detail replay must not add displacement.

## Finer session identities change retention and late-response cleanup (TASK-37143, 2026-10-27)

**Incident.** Fixing two served tabs sharing a login required fresh per-page
terminal scopes. The existing gateway retained booted sessions for 30 minutes;
unique page scopes could therefore exhaust its slots after repeated refreshes.
A capacity-two regression reproduced HTTP 500 on the third page after one closed.
Review then found that a snapshot awaited before tab closure could recreate the
already revoked shell. Holding a real child snapshot across closure reproduced a
stale ready response; holding it across Canvas disable reproduced HTTP 500.

**What to do.** When identity granularity becomes finer, test retirement against
the actual finite capacity and hold in-flight operations across that retirement.
Free unreachable session/shell/capability state, and revalidate the captured owner
and runtime after awaits before publishing a replacement resource.

### Mounted review readers exposed an owning-loop authority failure (TASK-35582, 2026-10-26)

The scripted Console continuation tests originally used a non-Textual app stub.
Replacing it with a mounted report reader exposed two real thread-boundary errors:
a raw `run_coroutine_threadsafe` handoff lacked Textual's active-app context, and a
retained project-authority callback always called `App.call_from_thread`, even when
native wake validation was already on the owning loop. Textual rejected the latter;
review source validation translated it to `source_authority_unavailable`, so two
reviewers completed but the authorized next stage never launched. Use the native
Textual dispatcher from workers and execute the same guard directly on its captured
owning loop. Four actual default-two-child schedules passed after this correction;
a separate mounted test observes worker dispatch and owner-thread guard execution,
and permission revocation still refuses captured reads. A queued callback or model
report is not proof that a reader was mounted or a continuation admitted.


## Inspect both prepared system and message carriers (TASK-35582, 2026-10-27)

The AC24 private trace reported missing child tool schemas in all four cloud sends
because it searched only `PreparedProviderRequest.messages_payload`. Single-preamble
serialization stores leading instructions in `system_message`; the gateway sends
both. A zero-network actual Console-child/provider-wire probe preserved schemas and
the complete source-list result for OpenAI and DeepSeek. Inspect both prepared
carriers and label that seam accurately; claim final wire presence only after the
provider transformation. Model claims and hash/length metadata cannot recover
historical live body semantics or explain a missing structured submission.


## Native protocol checks need the persistent Console boundary (TASK-35582, 2026-10-27)

A real local native request returned HTTP200 but Console rejected the first tool
handoff: accepted custom-ep selection/disclosure origin differed from canonical
custom-hosted/full API identity. AgentService/gateway protocol probes had passed
without the persistent dispatch owner. A real SQLite/controller control reproduced
the conflict, then two-request/reopened controls exposed dropped private groups,
a missing production Resume expander and terminal live-status activation. Fake
resolvers also hid the normal configured endpoint's materialized request URL.
Keep at least one normal-resolver/controller/admission/store/native HTTP control;
assert the frozen mapping, committed tool state, exact call/result and final owner.
Protocol parsing, isolated injected resolutions and no-response probes prove their
own seams and cannot stand in for that boundary.


## Qualification observers must enforce the actual actor contract (TASK-35582, 2026-10-27)

The remaining37 AC24 run completed32physical calls and a sealed Luna review, then
the QA wrapper stopped the host-admitted V1 continuation beforePOST33. A60-second
serving-cache expiry intentionally froze the ordinary primary's32000estimated
fallback, even though its background refresh later knew133120. Input3835 fit;
production primary admission permits this nonblocking behavior. The observer had
applied review-bound verifier capacity requirements to every primary request. A
normal-owner fakeHTTP reproduction proved the distinction, and an offline-only
correction preserves all child/unknown-actor and overflow refusals. Treat a QA
exception as QA evidence until its exact production throw site is established;
verify actor-specific positive and negative observation paths before spending a
full workflow. Never relabel the estimate verified to get past the observer.

## Diagnose the first trace failure before its later surface symptom (TASK-35582, 2026-10-27)

Native CaptureOn first appeared to fail at a count/span guard afterPOST1. Persisted
trace inspection showed POST1 itself was already an alignment-mismatch omission.
A passive verifier observer proved only api_base_url differed: custom-hosted
dispatch correctly stripped the chat route, while independent reconstruction kept
the full endpoint. Sharing the established pure adapter projection repaired that
first failure and made the subsequent live checkpoint/message mixed-delta failure
visible atPOST3. The legacy-custom parity case had missed the actual custom-hosted
full endpoint. Inspect earliest available-shadow/header and final-value parity,
including the real execution key, before changing a later trace planner guard.


## Retry error paths need the real native loop after capture changes (TASK-35582, 2026-10-27)

The CaptureOn live-continuation repair passed20native cases and56owner controls,
but independent review injected503after a completed tool batch and found valid
unchanged retry custody was rejected. Three transport attempts settle one ERROR
logical call; the next runtime retry has the same checkpoint rather than a new
round. A focused actual Console test now verifies six physical attempts, four
logical outcomes, exact failed/retry request and surface-head equality, one tool
execution per ID, and later normal advance. A changed result still refuses. Model
transport retries, runtime retries and new native batches are distinct boundaries;
prove them with real custody rather than reusing a +1round admission check.


## Transcript origin is not the final provider role (TASK-35582, 2026-10-28)

The AC24 accepted verifier wake had a SYSTEM transcript row and a local400-shaped
error. A standalone mixed-SYSTEM gateway probe rejected the synthetic payload,
and the first diagnosis incorrectly treated that as the actual wire shape. The
normal controller deliberately projects automatic notices as trailing USER
payload while preserving their host origin. A full-handler test instead failed
at strict continuation ownership: a saved completed checkpoint lacked its native
assistant/tool replay rows. Inspect the exact normal-controller prepared payload
and first throw site before changing role/carrier policy. Keep the disproved
probe as noncausal evidence, and test the completed next-turn history rather than
only an isolated fresh request.


## Console provider_started does not count physical requests (TASK-35582, 2026-10-28)

A bounded exact-BASE cleanup probe completed one fake POST, then accepted a second
manual turn whose trace reservation refused before HTTP. Both submit receipts
reported provider_started=true, while the physical counter stayed at one and the
second durable dispatch remained dispatch_started/paused. That flag records a
controller lifecycle boundary, not a completed network event. Count qualification
spend at actual transport admission and keep accepted/pending recovery distinct
from observed requests and successful shutdown.


## HTTP success does not establish automatic-work usage settlement (TASK-35582, 2026-10-28)

The approved fresh40 qualifier completed35 HTTP200 generations, then its accepted
verifier continuation paused with usage_unknown before Haiku. The new primary's
token reservation became uncertain before spawn approval was revoked and the run
cancelled; both pre-shutdown and final rows were already cancelled. Exit0 and a
null runner stop_reason did not establish success or a runner shutdown race.

Check native accounting and run events before attributing a cancelled continuation
to teardown. A provider response must also supply usable usage for this automatic
path. Preserve the fail-closed guard and report the evidence limit: without retained
raw usage, missing server fields and adapter/parser loss cannot be distinguished.
Evidence: Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/fresh40-after-wake-outcome/.


The follow-up differential for this incident made two real requests to the same
local endpoint: no stream option produced no usage; include_usage=true produced
complete57/22/79. The existing custom preset now requests usage. A separate native
regression found that the gateway lost already-supported terminal choice usage;
both fixes retain strict settlement. One repaired real handler/gateway request
settled83 tokens and passed the next authority check. Retain both upstream wire
evidence and downstream ledger evidence: either alone misses part of this failure.
This synthetic accepted accounting check does not revive the closed review or
qualify its missing verifier. Evidence: QA/ac24/usage-unknown-repair/ under the
same multi-model-code-review qualification directory above.


## Model-name metadata readiness does not validate generation options (TASK-35582, 2026-10-28)

The fresh42 reviewer/verifier journey reached Haiku5.5 with valid model metadata,
then its first Messages POST returned400. It carried temperature0.6/top_k50; the
existing modern-Anthropic capability table omitted the newly released exactfamily.
The official Haiku5.5 migration guide disallows sampling and fixedthinkingbudget.
Adding only that family to the existing table passes671 covering tests; a real
streaming handler request with the same tool schemas then returned200 after
production omitted sampling. No historicalerrorbody was retained, so the original
400's exacttext staysunknown. Model-list success and fake-HTTP payload construction
alone did not catch this gap; check current exact-model request rules as part of
provider qualification. The compatibility probe cannot complete a closed review.
Evidence: Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/fresh42-after-usage-outcome/.


## Submission revisions cannot reconstruct expired review evidence (TASK-35582, 2026-10-28)

The Haiku-fixed fresh43 qualifier reached a real verifier and recorded one accepted
submit followed by two rejected submits, ending at revision1 with
submission_conflict. Its final report and expansion reads already refused
stage_grant_unavailable. Durable steps intentionally omitted arguments/results;
disclosure feedback retained only hashes. Thus revision1 proved an accepted submit,
but could not identify its kind, dispositions or evidence. The last presented
reviewer packets predated V1. All43HTTP200 responses and clean shutdown could not
prove a complete unified report or recover the exact conflicting payload.

Qualification observers need authorized evidence while its stage is still live,
including refusal detail and accepted-checkpoint identity. Do not infer decisions
from counters or bypass an expired stage to reconstruct them. Preserve the existing
privacy boundary; use admitted report/export paths rather than adding bodies to
durable runtime metadata. Evidence: Docs/superpowers/qa/2026-10-18-multi-model-code-review/ac24/fresh43-after-haiku-outcome/.
## Disposable HOME does not isolate the macOS Keychain

**TASK-33020, archive recovery live qualification, 2026-09-27.** Native
TldwCli ran with scratch HOME/XDG/config/data paths and real local inference.
After Quit unmounted the UI, process 27476 still waited; its 23:33:30 UTC sample
showed a worker in SecItemAdd→AuthorizationCopyRights. The OS authorization
was not approved. The process exited before the guarded termination action,
so no signal was sent. Filesystem isolation alone had not excluded an OS
credential backend.

Final synthetic-profile launches selected the installed no-op backend with
PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring in that launcher only,
verified the backend class before importing the app, and exited through native
Ctrl+Q without leaving the private tmux server. Include the OS credential
backend in disposable-profile isolation; do not approve an authorization or
change normal Keychain preferences merely to qualify synthetic data.

## A local-model probe can still download embeddings through a tool

**TASK-33020, archive recovery, 2026-09-27.** A separate native probe intended
to verify archive recovery with no retrieval index used only local Gemma for
LLM transport. The model selected the generic search_library_rag tool before
the dedicated archive search. That call initialized scratch chromadb and
created downloaded MiniLM cache blobs under the new disposable data root;
ten recorded LLM HTTP responses were all localhost200, but that narrower
transport evidence did not exclude asset downloads by other tools.

The probe was stopped through native Quit and excluded from no-index
qualification. For a no-download/no-index probe, independently constrain
embedding/index initialization as well as the LLM endpoint and starting data.
A verbal constraint and an initially empty index do not enforce that boundary.

## Count native tool discovery in a bounded model probe (TASK-33164, 2026-09-28)

A Capture-On archive recovery probe reserved four remaining requests for corrected Direct mode after RAG-only qualified. Repairing the real shared Library constructor restored its full lazy catalog. The model then used two find_tools calls, one load_tools and the archive search, consuming all four requests before its post-tool reply or restore follow-up. Earlier two-request Direct search ran with the failed Library factory and was an invalid budget reference. Keep the hard cap, budget for discovery plus search/restore settlement, and report a capped walkthrough separately from a source failure. All actual requests returned200/DONE; the next request was refused locally, with a separate ERROR trace.

## Match a model-request observer to the actual selected transport (TASK-33164, 2026-10-18)

The fresh archive recovery probe moved from Gemma9099 to the user’s Qwen8010 server. Its copied requests.Session.post observer recorded no model events, yet the native gateway completed two HTTPX llama.cpp calls and showed archive findings. The observer was not a cap for that branch. Two COMPLETE durable call admissions/provider-entry events with no fallback route accounted for those calls; no HTTP-status/SSE-wire evidence was claimed. Before the next send, native Settings reduced the private run to two model turns and native conversation settings disabled streaming/fallback; that send then refused before reservation.

Before bounded inference, verify the selected adapter and cover both generic requests and native HTTPX, including stream fallback and auxiliary calls. Exercise the observer/deny path without inference first, retain an external consumed offset across restarts, and reconcile it against durable call/admission evidence. An empty observation file proves nothing about traffic on an unobserved transport. Evidence: Docs/superpowers/qa/console/2026-10-18-archive-recovery-live.md.

## Structured reasoning is separate from native tool capability (TASK-33164, 2026-10-18)

Qwen8010 parsed reasoning_content and the new version2 trace profile established a live terminal revision/verified_equal. The subsequent natural restore still had no result-reference rider. Production GET-only resolution showed /health200, /props404, no override and native_tools=false; the bridge used fenced text tools while the rider required native function-call support. The earlier real-stack fake structured fixture explicitly supplied native_tools=true, so it qualified that contract rather than this endpoint. Five observed HTTPX200/SSE-DONE calls were real, but the overall follow-up failed and no restore was claimed. Evidence: Docs/superpowers/qa/console/2026-10-18-versioned-profile-live.md.

Check the actual resolved protocol/capability independently of reasoning parsing and model identity. Do not infer native tool support from structured reasoning or force a flag to make qualification pass. Observe optional metadata routes before inference: the first new guard refused GET /props and spent zero model calls; the corrected closed read-only allowance was rechecked offline. Preserve the consumed offset and bound all transport attempts, including a terminal budget-summary request beyond the ordinary model-turn loop.


### Fence calls need the runtime dispatch identity (TASK33164,2026-10-18)

After the approved fenced reference handoff reached the current user, an ordinary supported no-ID tool fence still refused Native recovery call identity required: restore dispatch passed raw empty call.call_id while proposal/guard/review/trace already used turn-2-call-0. Reusing that existing app-owned correlation at only the restore callsite preserved the guard and exact keyed confirmation. Inventing a model call_id in the fixture would have hidden the bug. Real localhost8010 Direct/RAG then succeeded with no-ID fences and run-scoped turn-1-call-0, exact workspace confirmation and original-history Open. See2026-10-18-archive-fenced-live QA; native origin and native wire IDs are separate facts.
## Native terminal portability needs real discovery and path tests (TASK-37205, 2026-10-28)

**Incident.** The bundled Windows WezTerm ignored HOME for its known-folder
roots. Explicit roots then exposed AF_UNIX's 108-byte address limit, a global
desktop discovery mapping, and `--always-new-process`/explicit config disabling
discovery publication. A real GUI plus matching CLI with `--no-auto-start`
revealed each caller seam. A 158-byte absolute socket path failed while its
35-byte Data-relative address completed a byte round trip. Host-directory
snapshots before/during/after and a real pane query established containment.

The native OpenSSL build also failed on a long generated object path. A read-only
8.3 spelling of the same owned build tree fixed it. A narrower Cargo test feature
graph rebuilt native dependencies even with `--release`; exact-source helper
tests plus the full compiled caller graph and real GUI/CLI supplied focused proof.
Do not infer terminal portability from environment strings or a successful build.

## Recovery validators must retain pure import boundaries (TASK-37205, 2026-10-28)

**Incident.** Detached owner discovery imported normal config and retained a
startup lease, so same-process publication correctly timed out. An exiting
validation worker retired that lease without bypassing admission. Actual native
recovery then exposed `goal_models -> agent_models -> Chat.provider_continuation`
executing Chat's eager server-service exports and importing config inside the
recovery fence. Lazy existing Chat exports fixed the pure-model boundary; the
same staged operation then committed, reopened its real note and retained all
80 activation requirements. A later move with its old folder absent also passed.
Never clear leases or ancestry to hide a runtime import crossing recovery.

## See exactly what a llama.cpp request carried: `llama-server --log-prompts-dir`

**TASK-34100.5.3, 2026-10-05.** To prove which tools plain Console chat sends, the
app log was no help (it records no request bodies), and `llama-server --verbose`
logged 3,800 lines per request without the prompt. `--log-prompts-dir <dir>` writes
each request's rendered prompt, system row and tool template included, to one file
per request. It showed the first send after setup as a 235-byte tool-less prompt,
and a later send as 3,288 bytes carrying exactly `calculator`,
`get_current_datetime` and `ask_user` in the model's native `<tools>` block.

**What to do.** Start your own server on a free port with `--log-prompts-dir` inside
the QA evidence directory (never restart a shared one), clear the directory before
each send you want to attribute, and stop the server when done. A port in use makes
`llama-server` exit at once ("exiting due to HTTP server error"), so check
`lsof -iTCP:<port> -sTCP:LISTEN` first.

## Re-run size-sensitive live checks after a rebase: schemas grow on dev (TASK-34100.5.3, 2026-10-19)

**Incident.** Before the branch was rebased (review round 2, 2026-10-06), switching on Read file on
an 8,192-token llama.cpp window sent the light set plus `read_file` (captured with
`--log-prompts-dir`). After the rebase onto a dev ~2,000 commits newer, the same
steps sent no tools at all: dev had grown `read_file`'s parameter schema, so the
light set plus `read_file` measured 907 fenced tokens against the planner's
all-or-nothing direct-disclosure limit of 819 (10% of the window). No test failed;
only the live request body showed it.

**What to do.** Any claim that depends on a token budget (what a small window
carries, whether a request is held or refused) is a measurement of today's schemas
and prompts. After a rebase, re-run those live checks rather than citing earlier
evidence, and record the measured sizes next to the claim so a later drift is
visible.

## The meter's tool share is not the planner's measure, and the Context view's window is not the send's (TASK-34100.5.3, 2026-10-27)

**Incident.** To make a llama.cpp send exercise the "safe set outlasts opt-in
tools" fallback live, I sized a server window from the context meter: it read
"tool schemas 489" for the light set and 572 with Read file, so a share
between them meant `-c 5400`. The planner does not use that number. It tests
`catalog_schema_tokens`, which measures the same schemas at 780 and 907 (under
the short model id and the full `.gguf` path alike), so the window the meter
suggested could not even hold the light set. The sends still carried exactly
the light set, which only happens at a planning window of about 7,800-9,069
tokens. And at a server-verified, config-pinned 8,192 window (the Context view
said "8,192 tokens (server metadata)", verified), three sends in a row carried
all four tools, which needs at least 9,070, while an in-process
production-bridge send at a verified 8,192 carried three. On llama.cpp the window
the send is planned against can differ from the one the Context view shows
(task-33081 / TASK-34100.5 #6). Earlier in the same run, sends alternated
between no tools (an unverified 4,096) and all four (no window, so the model's
own limit).

**What to do.** Compute disclosure thresholds with the planner's own measure
(`catalog_schema_tokens`, or `build_first_request_schema_plan` in a pytest probe
under `bootstrap_profile`), never from the meter's tool share. Attribute what a
send carried by its request body (`--log-prompts-dir`), and by outcome where the
outcome alone proves the path (here, the light set without `read_file` while
Read file is on). Do not treat the Context view's "Model window" as proof of
the window that send was planned against.

## The meter's tool-share number does not name a tool set, and a llama.cpp send's window can fall back to unverified (TASK-34100.5.3.1, 2026-12-12)

**Incident.** Live checks of full mode's light rung on a verified 8,192-token
llama.cpp window read the Context view's "Request overhead … (tool schemas 137)"
as the light set (calculator and date/time) the send carried. The gateway counts
137 for that set, and also 137 for `find_tools` (listing calculator, date/time,
ask_user) plus `load_tools`, and 134 for the same pair without ask_user in the
listing (evidence `setup-wizard-ux-qa/evidence/g22v6-live/63-meter-tool-share-by-set.txt`).
A temporary log line in the meter's re-plan showed that the first full send
since the app started (each check began from a fresh launch) was estimated over
the bridge's small shared registry, which planned compact discovery while the
send carried the light set. Separately, a session's second
send was planned against the unverified 32,000-token "application fallback"
window (so as 4,096: no tools), even right after the Context view showed
"8,192 tokens (server metadata)"; a send made without opening the Context view
first did the same. Pinning `[model_capabilities.models."<model>"] context_window
= 8192` made later sends plan against 8,192.

**What to do.** Never identify a tool set by the meter's tool share: compare
the request body (`--log-prompts-dir`) and, for the meter, log the re-plan's
tool names temporarily. The first full send since the app started (no
remembered full-send inputs in any session) is metered over the shared
registry, an estimate; a later session's first full send is metered over the
most recent session's remembered inputs (`ToolSurfaceMemory.full_inputs`). To
check the meter against a session's own remembered inputs, make the attributed
send a session's second. On llama.cpp, open the Context view before each
attributed send, and pin the model's window when a later send must be planned
against the verified one; record the pin as a config deviation. The cause is
the send path's window cache, not load (review round 2, TASK-34100.5.4): a send
reads only a probe younger than 60 s and refreshes in the background. Opening
the Context view probes, so send within 60 s of opening it. Sends 85 s and 79 s
after a probe went out with no tools; one 10 s after carried the rung
(`g22v6-vr2/18`-`20`, `64`).

## A Select constructor choice is not yet its reactive value (TASK-38542)

**2026-11-01.** The new Library type filter recorded `Select.value` before mount as its initial choice. Textual still returned `Select.NULL`; mounting the retained All-types page then emitted a change that superseded the user's pending Mix-ins request. Retain the requested constructor choice itself when distinguishing mount events. The real-DB production-style regression now verifies 22 filtered mix-ins stay on a 20-row first page and a two-row second page.

## Find stale guide screenshots by their painted nav row, not by one label (TASK-36521, 2026-11-05)

**Incident.** The task listed 11 User Guide SVGs with retired nav labels, found by
searching for the `⌃9 MCP` form. Extracting each SVG's painted rows (join the
`<text>` runs per `y`) found 25: fourteen older captures use the
`1 Home … 4 Artifacts … 9 MCP … More: Ctrl+P` form, which that search never
matched. Five of the 25 were not referenced by any page at all.

**What to do.** Survey every image by its painted text and compare the nav row with
the shipped bar exactly, after joining the runs. Check each image's references before
recapturing it; delete an image no page uses. A real-`TldwCli` capture in
`run_test` can sit for 300 s at interpreter exit after `save_screenshot` (the
executor joining a worker thread). End a capture script with `os._exit(0)` after
saving. Parallel capture runs need separate HOME/profile directories: a capture
that resets its profile wipes a concurrent run's.

### Served reconnect needs renderer and native receipts (TASK-36761, 2026-10-25)

The actual-App retained-terminal probe emitted over 91 KiB of terminal output
while the `.xterm-rows` DOM text remained empty: the installed renderer uses a
canvas. Observe xterm's public active buffer through a passive harness reference,
and combine it with native receipts for input-thread identity, dimensions and
input effects. Do not swap the production renderer to make a DOM assertion pass.
The same probe found xterm normalizes multiline paste separators to carriage
returns; compare logical lines, then wait for the native composer event to settle
before asserting the next key's effect. An F11 receipt can precede asynchronous
paste/selection settlement even though both inputs arrived correctly.

A bootstrap-profile browser fixture also inherited a collection-owned XDG data
root; its receipt path was therefore different from the test's `tmp_path`.
An explicit child test-data-root variable fixed artifact placement while keeping
the admitted bootstrap config and real native stores/permission paths intact.

### Same config filename does not prove the same storage selection (TASK-36769, 2026-11-01)

The actual served child and parent shared explicit canonical DB overrides, yet
the phone's cutover gate refused a genuine NoData claim. The parent reconstructed
the legacy mobile source from `load_settings()`, whose runtime projection omits
`[paths]`/`[Paths]`; the public producer used the authoritative selected config.
A read-only comparison showed the raw/atomic config accepted the same real claim
while the runtime projection selected a different legacy directory. Using one
existing atomic config snapshot for all three parent path selectors fixed the
selection mismatch. Check canonical DB, media and legacy-source identities
against the actual selected snapshot; matching only DB filenames misses this
boundary.

The same qualification initially pre-created an optional tokenizer directory to
get past first-Send admission. That proved only an already-enrolled cohort. The
fresh-profile check became valid only after a native read-only availability fix
and a new unseeded NoData cohort kept the directory absent at provider entry,
phone continuation and final teardown. Record fixture preparation as part of
first-use evidence; a prepared cohort cannot qualify an absent-state boundary.

### TASK-36769: qualify the real wire envelope and read phase

The first actual two-worker phone run returned `console_unavailable` although
its projection unit test passed `json.dumps`. The live fleet carried native float
timestamps, and the served control envelope deliberately accepts only integral
JSON numbers. R161 removed the two unused timestamp fields and tested the actual
`ControlMessage` boundary with running and completed native float-valued handles.
A JSON encoder succeeding is not evidence that a stricter transport accepts it.

The same qualification found cold Create/Send copying a live WAL database under
a stable-byte preview guard. R160's ordinary read transaction was verified with
a real native writer committed inside the read boundary; merely changing the
old copy hook would have made that regression vacuously pass. Preview and
maintenance retained separate strict-copy controls. The restored path also
exposed one missing prepaid digest workspace on the accounting adapter, so its
actual native consumers were audited before claiming the adapter complete.

### A coalesced refresh is not completion of the requested observation (TASK-36769)

The final trusted-proxy cold phone run accepted Create, then awaited `refresh()`
and searched the current list once. Another refresh was already running, so the
coalescing branch returned immediately; its older list lacked the new chat. A
later list contained the exact native session, but the composer stayed unselected.
R162 ties pending selection to the original receipt, host and selection revision
until an authoritative live row arrives, while later navigation cancels it.
A deterministic delayed-list regression and real cold TLS/proxy journeys qualify
the fix. Deliver unrelated receipts through the actual fixture response too:
an earlier passing test inserted one in a fake store whose snapshot filtered it
out, so only the later response-body witness established that negative control.

## A missing one-use runner is not proof its allowance is unused (TASK-40127, 2026-11-08)

While PR3473 waited for CI, three prepared qualification scopes under /private/tmp
disappeared; their cause and exact deletion time remain unknown. Recovery did not
reset claims or infer unused allowance from absent paths. A durable reviewed
baseline, previously recorded output hashes and an independent audit of 154 root
plus 14 reviewer calls/results established the owned history before rebuilding
the same unused grant in ~/.codex/artifacts. Fresh CI, process, claim and hash
checks then admitted exactly one run (49 requests/3 children). Keep one-use
preparations, grants and evidence durable; recover provenance and execution history
before treating a lost scope as safe to replace. Missing historical raw logs stay
missing. See Docs/superpowers/qa/2026-11-07-review-completion-recovery/README.md.

## Off-loop parsing can still freeze the loop: the GIL goes to the loop only when Python code runs (TASK-33910.44, PR #3518, 2026-11-24)

**Incident.** PR #3518's ADR-011 runs timed a 9 MB lore import. Its threaded
`json.loads` held the Roleplay loop for 115-225 ms (the "parse window" gap), though
the parse ran in `asyncio.to_thread`. With a Python-level `object_hook` in the
call, the same window measured 44-63 ms. The same runs logged generation-2
collections of 44-87 ms during the threaded write and landing phases, each coinciding
with a loop gap.

**Why (checked locally, CPython 3.12.11, a 16 MB document parsed in a thread while
the main thread slept 1 ms in a loop).** Without a hook the C scanner never returns
to the eval loop, so it never offers the GIL: the loop's worst gap was 27.7 ms and
25.5 ms against a 30-31 ms parse. With `object_hook=lambda d: d` the C scanner calls
back into Python once per object, the interpreter yields on its 5 ms switch
interval, and the worst gap fell to 9.0 ms (parse wall 31 to 32-33 ms). A
`gc.collect(2)` called from a worker thread stalled the same heartbeat for 18.4 ms of
its 18 ms wall. A generation-2 pass holds the GIL whichever thread triggers it, so a
worker that allocates enough to trigger one stalls the loop for the length of the
pass.

**What to do.** Do not read `to_thread` as "the loop is free". For a long
call that stays in C (`json.loads` is the verified case) check the loop's gap
during the call, and, when it is big, hand the GIL back with a cheap Python
callback (a no-op `object_hook`) or split the work. When
the loop stalls during a threaded phase with a heap this size, record the
collection records (generation, duration) with the heartbeat, and expect a
worker's allocations to produce loop stalls. The ADR-011 JSON does not tag a pass's
thread, so that last attribution is by timing only.

See also: "A full collection that keeps almost nothing brings CPython's next generation-2 passes forward: compare the next send window, not just the new collection" (above).

## Stray terminal text lands at the cursor row, and a no-splash first launch has an empty Logs screen (TASK-34100.44, 2026-12-03)

**Incident.** The brief for TASK-34100.44's live check was written from a 2026-10-27 capture that showed the `huggingface_hub.utils._http` WARNING on row 2, over the tab bar. So it asked for rows 1-3 to be scanned. On base dev the same import drew the line on **row 11**, over the import path field (`evidence/g14v6-a-base/frames/frame-0027`), and rows 1-3 stayed clean in all 76 frames. A rows-1-3-only scan would have called base clean and proved nothing about the fix. The text is a raw write at wherever Textual last left the cursor, and the next frame repaints over it. In the same run, the branch's Logs screen read "No log entries yet" (0 of 0 lines), though the private log had the record. The first launch went straight into setup with no splash ("Splash screen: None" in the log). `LogsBufferHandler` is installed only on `SplashScreen.Closed` (app.py:5656), so that session's Logs screen gets no records at all. A relaunch of the same profile played the splash, and the Logs screen then showed the WARNING (filed as TASK-34100.50).

Frame sampling missed it, even with no fixed band. In the review of that run, a base leg sampled every 0.44 s caught nothing in 54 frames, although the private log had the record (`evidence/g14v6-vr1-a/17-log-model-load-and-warning.txt`). A second base leg caught it in 1 frame of 85, and review round r1's base leg in 1 of 366. A missed line therefore looks the same as a fixed one. The raw pty bytes, recorded with `tmux pipe-pane`, held the write every time: `ESC[8;37H` then the line (`g14v6-vr1-a/15-run2-pty-raw-scan.txt`), and `ESC[11;37H` then the line (`g14v6-r1-a/10-pty-raw-scan.txt`). The branch had 0 occurrences in 1.2-2.0 MB per run.

**What to do.** To prove stray output is gone, record the pane's raw bytes from launch with `tmux -L <server> pipe-pane -o 'cat >> raw.bin'`, and assert on those bytes: the base leg shows the text and the fix shows none. Use `capture-pane` frames only as illustration, and scan every row for the text rather than a fixed band. Two caveats. A screen that displays the record on purpose, such as the Logs screen, puts it in the byte stream too, so cut the scan at the point where you open that screen. Search for the raw format (`[WARNING ] name:line`), which differs from the Logs widget's rendering. For any check that reads the Logs screen, first confirm the session logged "Persistent logging handler set up". On a fresh profile's first, splash-less launch it does not, so check from a relaunch.

## An input you shaped so the live check passes is a limit the copy must state (TASK-34100.35 review r1, 2026-12-03)

**Incident.** The Console's keyword fallback was proven live with the prompt
"lighthouse code word", not a question, because the Library's keyword query
ANDs every term; the task notes even said so. The setup, Settings and guide
copy written on the same branch still promised that keyword search "finds
passages that share your message's words". Review r1 ran the real FTS forms
over a real ChaChaNotes note ("The lighthouse code word is TANGERINE-47."):
"What is the lighthouse code word?" matched through the prefix rescue, which
trims function words, but "Tell me the lighthouse code word please",
"Can you remind me of the lighthouse code word?" and "what's the code word for
the lighthouse" matched nothing. A user typing a normal sentence would have
seen "0 matches · keyword search" with the answer sitting in a note.

**What to do.** When a live check only passes with an input you tailored to
the feature, write down why it had to be tailored, then check the
user-facing copy against an untailored input: a sentence a user would really
type. The tailoring is a limit, and the copy has to state it ("contain every
word of your message (small words like "the" are skipped, but contractions
like "what's" are not)"), not the best case.

**Then check the stated limit against every input that failed.** Review r1's
copy said "(small words like "the" aside)". Review r2 found that this
was still too generous. In r1's own probe, the only thing that stopped "what's
the code word for the lighthouse" was "what's". The rescue drops "the" and
"for", but FTS5 reads "what's" as "what" followed by "s", which no list
entry matches. The probe output showed the culprit (`"what's"*` was left in
the prefix form), but the copy was written from the passing inputs.

## Read an edited Research workspace from the other product

During TASK-1602.16.1, Chromium moved a source from first to second in the
server Research editor. The UI and component tests both showed the new order,
while the native server still returned the old order. The browser's scoped
transport rejected the workspace read before it dispatched an HTTP request.
The paired Settings tests had reached that same workspace through the native API.

When verifying a browser edit, read the result through the other product,
then make a different edit there and reopen the browser. Exercise the
route-and-method guard alongside the component tests.


## Research workspace identity with a real API-key profile (TASK-1602.16.2)

The Research adapter tests used a credential source named `test`. On a real enrolled connection, the provider emitted a principal fingerprint containing `credential_store:api_key:`. Research rejected that label before it could open the workspace even though both sync controls worked. The paired Quick Notes test now lists the owned workspace and removes its link through the connected Research adapter using the same enrolled profile. [Paired check](../../Tests/Sync_Interop/test_workspace_quick_notes_live.py)

## Separate companion startup from timer verification (TASK-1602.21)

The full binary companion missed its 100-second startup deadline under load before personal collection enrollment could run. The isolated `reading_home` profile with personal collections, Notes and its ledger took 156 seconds to set up, then passed the two-way test with the real one-minute interval. For paired timer checks, select the required native routes and check server readiness before timing a sync pass. [Paired test](../../Tests/Sync_Interop/test_automatic_personal_collections_live.py)

## Match the app's SQLite helper when profiling sync (TASK-1602.24)

The combined sync test took over 19 minutes. Ten local enrollment checks spent 1.6 seconds opening SQLite connections. Under pytest each ordinary POSIX connection launched its own private validation helper. The app already shares one helper and repeats the checks. With the app helper enabled the initial callbacks took 27 seconds, including 1,014 profile opens. Counting opens also caught a timer harness that exposed the repository only on its service, so the first optimization missed Notes, personal Chat and Media.

Use the [opt-in profiler](../../Tests/Sync_Interop/automatic_sync_profile.py) to time actual callbacks independently of startup, enrollment and idle time. Keep an ordinary paired run to cover one-shot helpers. Compare the native reads and opens per callback before attributing elapsed time to the server.

## Keep timer measurements through pytest output capture (TASK-1602.25)

A five-pass sync run passed in 330 seconds, but the redirected pytest log contained only the test duration. The callback reports written inside the test disappeared into output capture. The [timer profiler](../../Tests/Sync_Interop/automatic_sync_profile.py) now stores just the callback names, elapsed times and counts until the terminal summary. Check for eight measurement rows per completed pass before comparing runs. Total test duration includes the real minute waits.

## Check the sync file limit independently of native import (TASK-1602.26)

The server imported a 4,370,000-byte document and Chatbook imported an 8 MiB WAV. The first paired stress run returned HTTP 413 on both Media capture and upload creation before the transport saw a single chunk. The tested server fell back to a 1 MiB attachment limit. The [large Media fixture](../../Tests/Sync_Interop/test_reading_live_interop.py) now configures a 16 MiB per-file limit for this scenario and keeps 64 KiB chunks. Check both limits before diagnosing a missing resume offset.

## Check original retention before diagnosing file sync (TASK-1602.31)

The disposable server returned a Media ID for a 22-byte upload, but Chatbook could not find the document. The runtime snapshot had omitted `sqlite_users.sql`. On the first migration-only startup, the server ran the retained-byte upgrade before the users table existed. Quota accounting then failed and ingest removed the file. Check `original_file_stored` and the ingest warnings at the source, then compare downloaded bytes. Keep the packaged schema in the paired fixture and cover the migration-only path in the server pool tests.

## Time the renderer separately from sign-in on desktop handoff (PR #3345)

The second desktop sometimes timed out waiting for `#terminal-region`. Its
login POST succeeded and the redirected shell returned 200 in milliseconds.
Timing Canvas context creation on the successor page showed an 18-second
WebGL2 request inside a 44.7-second browser task. The terminal then replaced
that renderer with Canvas. Loading the same Canvas addon directly brought
the load handler down to 11 ms in the local repeat. The real handoff check
passed with its original five-second visibility assertion.

When diagnosing this path, check the response status, browser main-thread
timing and actual terminal glyphs separately. A visible shell alone does
not establish that the new attachment can accept input.

## Two places the `issue_code` recorder goes blind (TASK-34100.16.1.3, 2026-12-03)

Replace restore needs **Continue in recovery mode**, and that re-exec
(`recovery_restart.restart`, `isolated_restore._recovery_launch_environment`)
keeps only an allowlist of variables. It dropped the recorder's own env
switches, so a wrapper installed from the `tldw-cli` entry recorded nothing in
the recovery process that actually ran the replacement. It also sets `PYTHONPATH`
to the running code's root, so provenance survives (the editable install never
takes over). **It no longer keeps you off the real keychain:** since TASK-48430
(2026-12-23) recovery mode uses the user's keyring, so start the app itself with
`PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` or a stand-in; the restart
passes that on. What worked: a `sitecustomize.py` at the root of a throwaway
base worktree (it is on that `PYTHONPATH`), switched on by the scratch
`HOME` path instead of an env var.
Second, a Replace that stops for credential review raises a
`CaptureReviewRequired` subclass, and `RecoveryService._start` records it as
`review_issues` without calling `issue_code`, so wrapping `issue_code` sees
nothing. The cause sat one level down, swallowed by `_capture_record`'s broad
`except`; wrapping `credentials._credential_store` caught
`CredentialStoreUnavailable` 21 times (evidence `g12v6-L3/07`). Record at the
raise site that the broad `except` hides, not only at `issue_code`.

## A probe on the coalesced control-bar sync timed a whole Console replay at 1 ms; the work ran later, in a worker it started (TASK-47460, 2026-12-14)

**Incident.** To cost the whole Console sync that a refused config-lock probe hands to a replay, a probe wrapped `config_sync.run_coalesced_control_bar_sync` and logged its wall and CPU time with a `whole` flag. A quiet-machine pilot gave 1.1 ms for each whole replay (max 1.8) against 4.6 ms for a partial one, which read as "replays cost nothing". When no sync is already running and maintenance has not paused syncing, the flag's branch only calls `screen.run_worker(screen._sync_native_console_chat_ui, exclusive=True, group="console-sync")` and returns. Otherwise it may run the core-state push at once and re-request itself, delayed. The sync itself then runs as a separate task on the UI loop, spread over several steps between its awaits. A second probe wrapped `ChatScreen._sync_native_console_chat_ui` and drove its coroutine one step at a time, summing each step's time on the UI thread. It found 14 ms per replay on a quiet machine (max 30), 21 ms under busy loops (max 100) and 44 ms on an overloaded machine (max 258). The trigger was told apart by a mark the coalesced sync leaves when it starts the worker.

**What to do.** Before timing a UI function as "the cost of X", read whether it does X or only schedules it (`run_worker`, `call_later`, `set_timer`, a `_request_..._sync(delayed=True)`). For async work, sum the time of each step the coroutine runs on the UI thread. Its wall time from start to finish includes the awaits, and timing only its first step repeats the same mistake.

## Verify sync with Chatbook's runtime credential provider (TASK-1602.5, 2026-12-02)

The two-library Notes fixture originally used the server's user ID for both peers. Swapping in Chatbook's runtime credential provider stopped a fresh device at cursor zero. The local enrollment used a credential fingerprint and the server-origin Note named its authenticated account. The engine now learns the home account from the pinned profile response and keeps receipts scoped to the local credential. The companion test checks both identities while restoring active and trashed Notes on a new device. [Regression test](../../../Tests/Sync_Interop/test_notes_first_link_run_companion.py)

## Restore both sides of a deletion acknowledgement (TASK-1602.7, 2026-12-02)

Restoring the home Sync and Notes databases together left the independent deletion decision intact but rolled back the home’s record that a Chatbook had already applied it. The Note stayed deleted while unrelated Notes sync waited for an acknowledgement the device thought it had already sent. The barrier feed now returns the home's acknowledged position. A returning Chatbook compares it with its own durable receipt and resends the missing acknowledgement.

The companion test keeps the device database open across the home rollback and then checks both the deleted Note and an unrelated one. A second test restores an old SQLite database into the same file and queries an already-populated search cache. File identity and a fresh application start alone would have missed that read. [Home rollback](../../../Tests/Sync_Interop/test_notes_delete_forever_companion.py) · [Restored search](../../../Tests/RAG_Search/test_notes_purge_admission.py)
