# Lessons: Live Verification & Real-Host Measurement

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-live-verification-archive.md](lessons-archive/lessons-live-verification-archive.md)
- See also: [lessons-testing-evidence.md](lessons-testing-evidence.md), [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md)

## Sync enrollment and backup recovery

- Test with the runtime credential provider. A fixture that gave both peers the same account ID hid a first-link stall on a fresh installation (TASK-1602.5).
- Keep a device online while restoring the home databases. The external deletion decision survived a rollback that lost the home’s acknowledgement and blocked unrelated Notes (TASK-1602.7).

## Host Load, Clocks & Paired Benchmarking

- **Measure merged code, not a pre-rebase head (TASK-33620.15.51, TASK-34100.5.3).** Regressions filed against an earlier head can vanish after merge, and schema/prompt growth on `dev` shifts size-sensitive checks — re-run after rebase.
- **Gate live pairs on active load-generator processes, not just `load1` (TASK-33620.15.51, TASK-33620.15.38, TASK-33620.15.47).** Another session's load generator can start or stop mid-round; count busy child processes before each block and bound every send.
- **Pair arms launch-by-launch and record chat length (TASK-36571, TASK-33620.15.38).** Run-projection cost grows with chat length; time the changed segment beside end-to-end Enter-to-POST so launch-to-launch spread is visible.
- **Isolate boot from the measured trigger window (TASK-33620.15.1.4).** Per-round counts of long callbacks are dominated by startup; count callbacks in a tight window around the trigger after background settlement.
- **Time from input injection, not arrival on Textual's driver thread (TASK-33620.15.18).** Driver-thread timestamps already include GIL wait; measure from the external injection point and use monotonic clocks rather than wall clocks that can step mid-launch (TASK-33620.15.51).
- **Instrument suspects directly instead of trusting coarse samples (TASK-33620.15.8, TASK-33620.15.21).** At 4 ms sampling under load, low-CPU callbacks show where the thread waited, not what consumed CPU; verify live whether a cache actually hits before optimizing its check (TASK-33620.15.38).
- **Time the work a function does, not the scheduling (TASK-47460).** A probe on `config_sync.run_coalesced_control_bar_sync` timed a whole Console replay at 1 ms, but when no sync is running and maintenance has not paused syncing, that branch only starts a worker (`_sync_native_console_chat_ui`) and returns; summing each step of that coroutine on the UI thread gave 14 ms on a quiet machine and up to 258 ms overloaded. Before timing a function as "the cost of X", check that it does not only schedule X (`run_worker`, `call_later`, `set_timer`, `delayed=True`), and for async work sum the time of each step it runs on the UI thread.
- **Never excuse a blocking read left on the UI loop (TASK-33620.15.1.6).** A single un-offloaded read costs 100+ ms on a loaded host; move it off the loop rather than merely counting it.
- **A start-up gain larger than the work you moved is noise until more runs say otherwise (TASK-47434).** Seven quiet runs a side showed mount -> first frame 97 ms sooner (interval -322 to -21) for about 48 ms of moved UI-thread work; at nine quiet runs a side it was 38 ms (-184 to -2), and over all 13 runs a side the interval spanned zero. Account for a gain by summing UI-thread callback time inside the window on both sides, and keep a do-almost-nothing variant in the rotation: its interval is the noise floor at that run count.
- **Give a live comparison a control, and count what only the defect can do (TASK-49587).** Enter twice on a note seemed to close the navigation pane in 11 of 14 tries on `dev` and in none on the branch. But opening a note closes that pane by design until the user has reopened it once in that run, and only the branch's app had been through that. With a single Enter as the control, and counting changes of the saved `library_open`, which only the pane's own button makes, it was 2 of 28.

## Profiles, Isolation, Credentials & Disk Hygiene

- **Do not copy a seeded app profile between launches (TASK-33620.15.18, TASK-33620.15.19).** Copied profiles are refused at startup as `recovery_scope_uncertain`; reuse one profile per arm cleanly instead.
- **Disposable `HOME` does not isolate the macOS Keychain.** Account for host keychain entries when testing fresh-profile credential flows, and freeze native ancestor permissions when verifying recovery paths (TASK-37269).
- **A restart into recovery mode reaches the real keyring (TASK-48430).** It uses the keyring of the app that starts it; until 2026-12-23 it always forced the null one. Before a live check of Replace, set `PYTHON_KEYRING_BACKEND` in the app's own environment to the null backend or a [stand-in](../../Tests/Backup_Recovery/secretservice_standin.py).
- **Set the null keyring for every scratch-`HOME` launch, not only recovery (TASK-38935).** Creating a workspace on the first launch called the macOS Keychain, which has no login keychain under a scratch `HOME`: the app froze there and may have put a system dialog on the owner's screen. With `PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring` the same launch went through.
- **Watch shared disk space and orphaned processes (TASK-33620.15.1.4, TASK-33621.21).** Real model downloads or swap spikes can fill the shared disk, stalling every tool call while previously launched apps keep running. Keep live evidence out of `/tmp` (TASK-37653).
- **Configure fresh profiles for the capability under test:**
  - Sub-agent / wake checks require Full agent tools and, on a fresh profile, capture off; inspect child steps read-only in `agent_runs.db` (TASK-33621.80).
  - Vision/image rounds on `gpt-4.1-mini` need vision enabled in the profile first (TASK-33621.11).
  - Reused RAG fixtures must be checked for still-searchable vectors (TASK-40290); natural-language prompts find nothing on an unseeded Automatic Library profile (TASK-33620.15.19).
  - Live `Compact now` on a short chat refuses before exercising compaction (TASK-33621.29).
- **A recorder switched on by its own environment variable goes blind in recovery mode (TASK-34100.16.1.3).** The restart passes on only an allowlist, and the real keychain is in reach there (see the TASK-48430 bullet above). Load the recorder from a `sitecustomize.py` at the root of the code under test, switched on by the scratch `HOME`, and record where a broad `except` hides the error, not only at `issue_code`.

## Terminal, tmux & Visual Captures

- **Pass `-r` to `tmux paste-buffer` (TASK-37870).** Without `-r`, tmux turns line feeds into carriage returns and submits premature lines.
- **Check `TERM` in automated launches (TASK-40260).** Automation can inherit `TERM=dumb`, altering rendering and key handling.
- **Do not trust `.txt` captures alone for visual verification:**
  - History ghost text in the composer appears in `.txt` captures as if typed (TASK-33621.51).
  - Transcript row margins can paint visual notches invisible to text checks (TASK-33621.51).
  - A contrast capture taken under an open modal measures the dimmed backdrop, not the live screen (TASK-33626.1).
  - Stacked toasts can cover each other at `80x24` while individual captures look fine (TASK-33621.21).
  - Detect stale guide screenshots by their painted nav row, not a single label (TASK-36521).
- **Wait for send settlement before typing the next prompt (TASK-33620.15.24, TASK-33620.8).** Typing immediately after Enter gets sends refused, and typing after a Console window closes fires single-key shortcuts. Verify physical provider request counts first.
- **Boot-bundle-only capture scripts cannot drive lazy-CSS screens (TASK-33910.4).** Load the real app/screen CSS path when capturing lazy screens.

## Real Servers, Relays & Packaged Binaries

- **Inspect actual wire requests with `llama-server --log-prompts-dir` and verify your own relay log (TASK-36610).** A listening port can belong to another agent's relay; confirm ownership in your own log and match observers to the active transport (TASK-33164).
- **Distinguish internal markers from real network/usage outcomes (TASK-35582):**
  - `provider_started` does not count physical HTTP requests.
  - HTTP `200` does not prove automatic-work usage settlement.
  - A scripted streaming server must send a `usage` chunk. Without one the automatic-work budget stops the turn that reports a sub-agent's result ("Failed" although the answer arrived; `automatic_work_chains` says `usage_unknown`), which looked like the bug under test (TASK-48853).
  - Model-name metadata readiness does not validate generation options.
  - Structured reasoning capability is separate from native tool capability (TASK-33164).
  - A local-model probe can still download embeddings implicitly through a tool.
- **Qualify packaged/relocated binaries outside the build tree (TASK-37205, TASK-34569).** Build-tree launches and bundled-runtime probes do not prove portable relocation; on Windows, bind the actual interpreter rather than the venv launcher and separate startup from fixture work.
- **Diagnose the first trace failure before later surface symptoms (TASK-35582).** When provoking mid-send failures live (e.g., via a held SQLite write lock in TASK-33621.6), check the earliest trace record and verify rendering continues after a cancel refusal (TASK-33621.50).
- **Read a value in a stored document by its key path, not by the last match of its name (TASK-47541).** A live check took the last `record_fields` in the Chunking Lab's saved checkpoint. That was an Undo entry, one edit behind, so every round seemed to lose its last key. A trace of the running app showed that the draft was complete.
- **Be cautious with import-hook probes (TASK-35961, TASK-33620.15.53).** Wrapping `importlib._bootstrap._find_and_load` cannot safely call `sys._getframe(1)`, and two `sys.meta_path` probes that scan the rest of `sys.meta_path` recurse into each other.
