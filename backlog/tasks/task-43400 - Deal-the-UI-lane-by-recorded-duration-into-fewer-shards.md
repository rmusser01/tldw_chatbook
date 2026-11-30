---
id: TASK-43400
title: Deal the UI lane by recorded duration into fewer shards
status: Done
assignee:
  - '@claude'
created_date: '2026-11-30 01:15'
updated_date: '2026-11-30 05:10'
labels:
  - ci
dependencies:
  - TASK-43230
references:
  - scripts/check_ui_pr_gate_census.py
  - scripts/ui_lane_durations.py
  - scripts/ui_lane_durations.json
  - scripts/ui_lane_serial_only.txt
  - scripts/ui_lane_hybrid_runner.py
  - scripts/ui_lane_serial_candidates.py
  - .github/workflows/derived-artifacts.yml
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Owner-approved work, 2026-11-30: make the UI Fast Lane far cheaper in jobs and runner-minutes. Shards are balanced by recorded duration, as NousResearch/hermes-agent balances its Python slices with longest-processing-time-first from durations saved only from green main pushes.

The account's hosted pool runs about 40 jobs at once and is currently throttled. The lane's 42 round-robin shards at 21 at once took about half of it for every UI run.

Later the same day the owner chose the hybrid: four census-ordered pytest streams per runner for most of the census, with the files that fail beside other streams kept on serial shards. It ships behind the repository variable `UI_LANE_MODE` (pull requests run it only when set to `hybrid`), and the nightly runs it always. The review of the first three commits (I1-I3, M1-M7) is folded in.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Setup, collection and test time per shard, and the payload, are measured from recent UI shard logs (read-only, within about 300 API calls). The ADR has the expected wall time, runner-minutes and concurrency for 6, 8, 10, 12, 16, 21 and 42 shards, serial and with in-shard parallelism.
- [x] #2 In-shard parallelism is tried locally on a real shard and reported to the owner before anything is built, because running tests beside each other changes how the census was verified (the owner then chose the hybrid, #8-#12)
- [x] #3 The lane deals the census longest-first onto the least-loaded shard from a committed durations file; each shard is a census subsequence run serially in census order; the deal is deterministic and covers every entry exactly once
- [x] #4 Durations are recorded only from successful UI shards of push or dispatch runs on dev or main, never from a pull request; the census check rejects a file recorded otherwise or one the lane cannot read
- [x] #5 The lane runs fewer shards, all at once, under a cap that fits each shard's recorded worst plus its fixed cost 5 min under; the census checker and its floor keep working; the UI lane's `if` and verdict stay as TASK-43230 set them
- [x] #6 Pull-request pip caches no push can supply are cut where that costs nothing (tool-recovery's 3.14 leg); the ADR's cache counts are the measured ones; the Derived Artifacts PR lanes' restore-only split is deferred with its reason
- [x] #7 ADR-103 records the owner decision of 2026-11-30 in place of the 2026-11-16 "42 shards, 21 at once", with dated notes rather than rewrites of older amendments
- [x] #8 The deal is sticky: the durations file stores each entry's shard, stream or serial shard; recorded entries keep their place through census growth and re-recordings; only new entries are dealt longest-first onto the least-loaded part; a full re-deal happens only on `--redeal` or a count change; a durations or serial-list change runs the UI lane on its PR
- [x] #9 The cap pins count recorded seconds only and keep a 15% growth margin, so a PR adding census entries cannot fail them; the procedure for when the margin runs out is documented
- [x] #10 One serial-only list holds each file with its evidence; preflight rejects a non-census file, a duplicate or a line without evidence; the hybrid deal puts every entry exactly once, serial-only files never in a stream, and each part in census order under its cap at the recorded worst × c
- [x] #11 Each hybrid runner runs four pytest processes at once, each with its own entries, timeout, basetemp and junit, no xdist; it fails if any fails; per-stream log lines are tagged and the replay and recorder read them per stream
- [x] #12 `UI_LANE_MODE` gates the PR mode (unset: 16 serial shards; `hybrid`: the hybrid job); the nightly runs the hybrid job; the UI verdict fails when the job that should run fails, is cancelled or is skipped; a file that fails in a stream and passes alone is reported as a serial-list candidate (annotation, summary), never added or retried to green, and a script drafts the list diff
- [x] #13 Each mode keeps its own measurements: serial `seconds` (estimated from a stream time, and marked so, only when no serial run timed the entry) and raw `stream_seconds`; the serial deal and pin read the first, the hybrid deal and pin the second, else serial seconds times the latest measured contention (1.3 only until one exists)
- [x] #14 Each hybrid recording measures its contention as summed stream over summed measured serial seconds of at least 100 entries, within [1.0, 2.5], stores it with the run, and otherwise refuses and says why; preflight rejects a hybrid run stored without one
- [x] #15 A PR that appends or removes census entries, or adds a serial-list line (as `ui_lane_serial_candidates.py --write` drafts it), passes Tests/CI without touching the durations file
- [x] #16 Each hybrid stream runs in its own session with its own TMPDIR and config root and no cache provider; a stream past its deadline is killed with its process group and reported; candidates are annotated as each re-run passes, name the run's event and branch, and stop at the runner's deadline; every lane index is range-checked
- [x] #17 The switch-over (3 consecutive green hybrid nightlies, every stream green, no new candidate; flip only with no UI run in flight) and the owner's other answers are in ADR-103; the serial lane runs 17 shards for headroom; follow-ups TASK-43517 and TASK-43518 are filed
- [x] #18 Every pin passes on the file a healthy hybrid recording writes (the c of about 1.56 is asserted only until stream times are recorded); the recorder refuses to write a file timing under 90% of the census, and Tests/CI measures the committed file against its own rows
- [x] #19 A stopped stream gets SIGINT, then SIGTERM, then SIGKILL to its whole group, keeps its junit and FAILED lines, and has been stopped and read by its deadline, counted from the job's stamped start (a stamp older than the job's cap is ignored); no re-run starts within the 50-s stop budget of the runner's deadline; recorded times name their runs and the provenance keeps only runs that still supply one; a hybrid run whose c moved more than 25% from the previous one refuses unless accepted; ADR-103 says how to refresh the serial times
- [x] #20 No Tests/CI pin freezes today's state: an append, a removal, a serial-list addition, a 200-entry append and a re-record that times every entry each pass Tests/CI in a scratch export
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR: amends ADR-103 (UI lane capacity amendments).

1. Read the UI shard jobs' step timings and logs (5 full PR runs, 3 nightlies); fit collection time against files per shard; replay entry costs.
2. Model 6 to 42 shards, serial and with k census-order streams per runner; try 4 streams locally on one real shard.
3. Add `balanced_shards` and the durations file to the census checker, and `scripts/ui_lane_durations.py` to record it. Record from the 3 nightlies.
4. Set the matrix, `max-parallel` and cap; update the shard-count statements, the census header and the replay.
5. Find the PR-scoped caches and drop the ones no PR can reuse.
6. Pins: the deal, the recording rule and the committed file; run `Tests/CI`, the checkers, the ruff gate and actionlint.
7. Hybrid (owner decision, later 2026-11-30): the serial-only list, `hybrid_deal`, `scripts/ui_lane_hybrid_runner.py`, the `ui-fast-lane-hybrid` job and verdict behind `UI_LANE_MODE`, the candidates script, local 4-stream trials of the deal's own streams.
8. Review fixes: sticky layouts in the durations file and the tier trigger (I1), recorded-only caps with a margin (I2), cache corrections (I3), strict duration parsing (M1), dated ADR notes (M3), stale reorder text (M4, M5), recorder cleanups (M6), more tests (M7).
9. Owner answers and the second review: per-mode measurements with self-calibrated contention (I-1), no JSON change for append PRs (I-2), runner deadlines and isolation, early candidate annotation, index checks, the replay's log formats, 17 serial shards, rollout notes, follow-up tasks.
10. Third review: pins after a hybrid recording, coverage at recording time, the stream stop sequence and job-start deadlines, provenance pruning, the contention-shift guard and the serial refresh procedure, ADR nits.
11. Fourth review: three new tests that froze today's state, the stop budget in both deadlines, stale stamps, the periodic refresh; then a mutation pass in scratch exports.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Measured** (2026-11-27..29, 377 green shard jobs; the details and table are in ADR-103's 2026-11-30 amendment).
- Each shard pays about 1.75 min whatever it holds: 51 s of setup (checkout 26, install 19, setup-python 4), 48 s of collection (47.8 s + 0.02 s a file) and about 6 s after the tests.
- The census is about 450 test-minutes a run, 525 at each entry's recorded worst. A 42-shard run cost about 526 runner-minutes.
- With the fixed share at 14%, fewer serial shards cut jobs and peak runners but at most about 10% of runner-minutes.
- Only parallel processes on each runner cut those substantially: about 60-75% at 4 per 4-vCPU runner.

**Local trial of in-shard parallelism.** One real shard: 42-way shard 7, 71 entries, 130 tests.
- Serial in one process: all 130 passed, 545 s.
- As 4 duration-balanced, census-ordered processes at once, twice: 235 s and 183 s (2.3x and 3.0x faster), on a host other sessions kept at load 28-50.
- Both parallel runs failed paint-frame tests that passed serially, both in `test_console_character_section_collapsed_render.py`:
  - `test_opening_after_a_collapsed_refresh_shows_its_chats_without_refreshing` (line 370) failed both times;
  - `test_send_with_the_character_section_collapsed_renders_nothing_there` also failed in the second run.
- That is the kind of red concurrency adds to a gate verified serially, so it was reported for the owner's decision before anything was built. The owner chose the hybrid (below), with that file as the first serial-only entry.

**Built.**
- `balanced_shards` deals each entry, slowest first (census order breaks ties), onto the least-loaded shard (lowest index breaks ties), and sorts each shard back into census order. `--shard` uses it. Round-robin `shard` stays for the replay's census-reordering tools, which model only that old deal.
- `scripts/ui_lane_durations.py` records `scripts/ui_lane_durations.json`. It refuses any run that is not a Derived Artifacts `push` or `workflow_dispatch` on dev or main, reads only successful UI shard jobs, and keeps each entry's slowest run.
- The first file is from the 3 nightlies (46248510745, 46130124918, 45973810353; 41 of 42 shards green each night, a different red one each time): 2,832 of 2,988 entries. The 156 entries added on 2026-11-29 are charged `UNTIMED_SECONDS` (6 s since review I2, the median) until the next recording.
- 16 shards, `max-parallel: 16`, a 45-min cap since review I2 (40 before). The heaviest shard records 30.9 worst-case test-min plus 1.75 fixed, 81% of the budget. The replay also prints the duration deal.
- Caches: see review I3 below.

**Before and after, one UI run (full tier or a UI-source dev PR).**

| | Jobs | Peak runners | Runner-min | Wall (no queueing) |
|---|---|---|---|---|
| Before | 42 | 21 | about 524 | about 25 min, two waves |
| After | 16 | 16 | about 479 | about 30 min, one wave |

Files: `scripts/check_ui_pr_gate_census.py`, `scripts/ui_lane_durations.py` (new), `scripts/ui_lane_durations.json` (new), `scripts/ui_lane_shard_replay.py`, `scripts/ui_pr_gate_census.txt`, `.github/workflows/derived-artifacts.yml`, `.github/workflows/tool-recovery.yml`, `.github/workflows/task-598-platform-evidence.yml`, `.github/workflows/task-601-platform-evidence.yml`, ADR-103, and the Tests/CI pins (`test_ui_lane_durations.py` new).

**Review fixes** (review of `d7bab8ee25..7ae1da2630`).
- I1, a sticky deal. A full LPT re-deal moved 1,953 of 2,988 entries for one appended entry. Now each entry's row in `scripts/ui_lane_durations.json` stores its `seconds`, its serial `shard`, and its hybrid `stream` or `serial_shard`. `sticky_shards` keeps every stored place and deals only entries without one, longest first, onto the least-loaded part. `scripts/ui_lane_durations.py` keeps the committed places when it records (`--redeal` re-deals; `--layout-only` places new entries without re-recording). A count change re-deals. `tier_policy.UI_DEAL_FILES` makes a change to the durations file or the serial-only list run the UI lane ("UI lane deal: ..."). The ADR's "as under round-robin" now states this property.
- I2, headroom. Untimed entries cost 6 s in the deal and nothing in the cap pins, which count recorded seconds only and keep `GROWTH_MARGIN` (15%) of each job's test budget free. Serial heaviest shard: 81% of a 45-min cap's budget. Hybrid heaviest stream × 1.3: 70%. When a re-recording eats into the margin, that PR re-deals, then adds a shard or runner leg (ADR-103).
- I3, caches. From the cache list (59 caches, 5.93 GB; 54 PR-scoped, 28 of those read again by later pushes of the same PR):
  - tool-recovery's 43 PR caches (3.12 GB, 17 read again) are all its 3.14 leg's key. Only the 3.12 leg now caches (`cache: ${{ matrix.python-version == '3.12' && 'pip' || '' }}`).
  - task-598 and task-601 are reverted to `cache: pip`. They have been skipped since 2026-09-27, and their Windows legs would restore dev's 630 MB cache.
  - Deferred: restore-only Derived Artifacts PR lanes. Their 10 PR caches (0.74 GB, all read again) are the Ubuntu 24.04 key same-repo PRs run on (`vars.CI_TEST_RUNNER`), which no dev or main push saves. A restore-only split would restore nothing until a push on that image saved the key, and would touch all 18 `setup-python` caches in the workflow (a restore and a push-only save each), well over 15 small edits. A follow-up needs a push job on that image first.
- M1: `durations_problems` refuses NaN and Infinity at parse (`parse_constant`), and values outside 0-2,400 s (`math.isfinite`, `MAX_ENTRY_SECONDS`), and checks each place is a non-negative integer.
- M2: the repo has no CODEOWNERS file, so the durations file and the serial-only list get no owner entry. Their guard is the census check in preflight plus the UI lane run their changes now trigger.
- M3: ADR-103's 2026-10-28 amendment keeps its wording, with a dated 2026-11-30 note and a dated parenthetical. Only the counts that Tests/CI pins to the matrix move.
- M4: the workflow comment no longer says to re-order the census. `ui_lane_shard_replay.py --tail/--rebalance/--write` warn that census order no longer moves the deal.
- M5: the census header says the recording reads the green shards of nightlies.
- M6: the recorder uses the replay's public `log_seconds`, pages through the jobs list, and leaves a selector untimed when no green log timed its own nodes, instead of charging it a share of its file.
- M7: tests for the real census with stale, empty and partial durations; for `--shard`, `--hybrid-stream` and the census check on an unreadable file, and for an out-of-range index; and that every real shard and stream is non-empty.

**Hybrid** (owner decision, later 2026-11-30; ADR-103's last amendment has the tables).
- N = 6 runners × 4 streams + M = 1 serial shard. N = 6 is the fewest runners whose worst case at c = 1.3 fits a 25-30 min wall. Runner-minutes barely move with N: 152-160 median for N = 4-8.
- Stream layout on the committed durations: each stream carries 20.7-21.2 serial-equivalent minutes with untimed entries at 6 s (20.6 recorded at most), 122-126 entries each. The serial shard is the two listed files, 1.4 min.
- A runner job takes about 25.6 min median and 29.5 worst, about 156 runner-min a run against about 465 for 16 serial shards and 526 for 42. It is 7 jobs and 7 runners at peak.
- `UI_LANE_MODE`: unset means pull requests run 16 serial shards; `hybrid` means they run the hybrid job. The nightly runs hybrid always.
- `scripts/ui_lane_serial_only.txt` is seeded with two files:
  - `Tests/UI/test_console_character_section_collapsed_render.py`, from the 2026-11-29 shard-7 trials;
  - `Tests/UI/test_settings_console_thinking.py`, from trial C.
- Listing the second moved exactly its one row of the layout (`--layout-only`). The serial shard now carries 1.4 min.

| Trial | Deal | Entries / tests | Serial-eq min | Wall | Result |
|---|---|---|---|---|---|
| Shard 7 of 42, one process (2026-11-29) | round-robin shard | 71 / 130 | - | 545 s | all pass |
| Shard 7 as 4 streams, run 1 (2026-11-29) | that shard, LPT into 4 | 71 / 130 | - | 235 s | 1 fail in `test_console_character_section_collapsed_render.py`; passes serially |
| Shard 7 as 4 streams, run 2 (2026-11-29) | same | 71 / 130 | - | 183 s | 2 fails, same file; pass serially |
| A: runner 0, first 45% of each stream | the hybrid deal before review I1/I2 (untimed at 12 s) | 77 / 247 | 39.5 | 505 s | all pass |
| B: runner 3, last 45% of each stream | same | 294 / 475 | 39.5 | 424 s | all pass |
| C: runner 5, all four streams | the committed sticky layout | 501 / 1,458 | 84.7 | 928 s | 1 fail in stream 2, `test_settings_console_thinking.py::test_reasoning_history_defaults_auto_and_remembers_current_model_override[local_ollama]` (KeyError: the saved override not yet in `app_config`); the file passes serially (3 passed, 20 s) |

- Trials A-C took 31 min of local time.
- They cover about 32% of the parallel set's serial-equivalent minutes (163 of about 509).
- Two files failed beside other streams and passed alone. Both are on the serial-only list, with their evidence.
- The other 68% is untried locally. The nightly's candidate reports cover it.

**Owner answers** (2026-11-30).
- `test_settings_console_thinking.py` stays serial-only; TASK-43517 makes it poll `app_config` for its save and then delists it. This task does not edit the test.
- Contention self-calibrates per recording; the fixed 1.3 converts nothing and plans only until a measurement exists.
- Switch-over: 3 consecutive green hybrid nightlies with every stream green and no new candidate (a candidate gets a reviewed PR first, and the count restarts after it lands), flipped only while no UI run is in flight.
- The serial lane's 45-min cap is accepted as the fallback's; the weekly re-record stays manual (TASK-43518 automates it); five candidate re-runs per runner is fine.

**Second review** (`7ae1da2630..711d020428`, "with fixes").
- I-1: rows keep `seconds` (serial) and `stream_seconds` (raw stream) apart. A hybrid run's c = Σ stream / Σ measured serial over the entries with both (at least `MIN_CALIBRATION_ENTRIES` = 100, within [1.0, 2.5]); it is stored in `recorded_from`, and preflight rejects a hybrid run without it. An entry timed only in a stream gets `seconds` = stream / c, `estimated: true`, until a serial run times it; estimates never calibrate. Recordings merge onto the committed file (provenance accumulates; times no run gave are kept). The hybrid deal and pin charge stream seconds, else serial × latest c (`stored_hybrid_deal`, `stream_costs`, `contention`). At today's layout the hybrid pin breaks above c ≈ 1.56 (pinned), which would mean a 7th runner leg.
- I-2: the committed-layout test checks only that stored places are valid. Rows of removed entries are ignored; unrowed entries are placed at run time; a serial-list file's stream place is ignored. New tests run the runtime deals and pins for an append, a removal and a proposed serial-list addition with the committed JSON unchanged.
- Runner: `start_new_session`, a 39-min stream deadline that TERMs then KILLs the process group and prints `::error::stream N timed out`, bounded pump joins; per-stream TMPDIR, no inherited `TLDW_TEST_CONFIG_ROOT(_OWNER)`, `-p no:cacheprovider`; candidates annotated as each re-run passes, none after the 42-min runner deadline; wording "passes alone; may be a timing race or state leaked from a stream predecessor", with the run's event and branch (also in the machine line and the proposed list line).
- `--hybrid-stream`, `--hybrid-serial`, `--runner` (and `--shard`) refuse negative and out-of-range indexes (`check_index`).
- The replay finds `[stream N]` tags in `gh run view --log` lines too, and says it does not scale by c.
- `ui_lane_serial_candidates.py` uses the recorder's public `run_jobs`.
- 17 serial shards: at 16 the heaviest shard recorded 81% of its budget (room for about 250 entries at 6 s before the 85% pin); at 17 it records 76% (about 570). The serial places were re-dealt by the count change; the hybrid places are unchanged.
- The tool-recovery comment names the run that saves the key its 3.12 leg restores. The `_closed_port()` bind-then-close race in `test_llm_screen_ollama_probe_nonblocking.py` did not show in the trials; if a hybrid run shows it, it is a serial-list candidate.

**Third review** (`711d020428..b46c8d83a0`, "with fixes").
- Important 1: the ADR-threshold test (fits at c = 1.55, not at 1.58) held only while no row had stream seconds; after a hybrid recording the first healthy re-record PR would have failed it. It is asserted only while the file holds no stream times; the stream-minute headroom (about 32 recorded stream-minutes a stream) is pinned instead; the ADR and the workflow say "until stream times are recorded". The pin checks take a durations path, and a new test records a hybrid nightly onto the committed file and runs every pin on the result (reworked in the fourth review, below).
- Important 2: the 90% coverage pin measured the committed file against the live census, so 159 more untimed appended entries would have failed it. `scripts/ui_lane_durations.py` now refuses to write a file timing under `MIN_TIMED_SHARE` (90%) of the census it is writing for, and Tests/CI measures the committed file against its own rows. Tests: a write under 90% is refused and leaves the file alone; a 200-entry append passes.
- Minor 1: a stopped stream's group always gets SIGKILL after its leader exits. The test's grandchild ignores SIGINT and SIGTERM and must be gone afterwards.
- Minor 2: SIGINT first (about 10 s), then SIGTERM, then SIGKILL, so pytest writes its junit and short summary. The stop starts 2 × grace before the deadline, late streams stop together, and the pumps share one join budget, so a deadline is still when every process is gone. A real pytest run stopped at its deadline keeps its junit and its FAILED line.
- Minor 3: the hybrid job's first step stamps `UI_LANE_JOB_START` (epoch seconds) into `GITHUB_ENV`; both deadlines count from it, falling back to the script's start without a valid stamp. The cap pin now assumes only "Set up job" before it.
- Minor 4: ADR-103 says how to refresh the serial times once every nightly is hybrid (unset `UI_LANE_MODE`, dispatch on dev with `release` or `pr`, record the serial run). The recorder refuses a c more than 25% from the previous measured one (`MAX_CONTENTION_SHIFT`), unless `--accept-contention-shift`: refusing rather than warning, because c drives the hybrid deal, its pin and every estimate, and a warning in a manual run is easy to miss.
- Minor 5: each time names its run (`seconds_run`, `stream_run`), and `recorded_from` keeps only the runs that still supply one, with `times`. The first recordings' runs (no `times`) stay until every unnamed time is replaced, so the committed file is unchanged. Preflight rejects a row naming a run the file does not list.
- Minor 6: dated notes on the 16-shard "Cost accepted" bullets; "Measurements per mode" says c is measured against worst-of-3 serial times, so it reads slightly below the true contention.

**Fourth review** (`b46c8d83a0..5d7b0a15f4`, "not ready to arm": three new tests turned healthy future PRs red).
- Critical: the recorder-refusal test asserted that `--layout-only` over the live census wrote the committed file back, which any append, removal or serial-list line breaks. Both halves now use the census entries the file times: the pass half compares with `dump(record(...))` of that census, and the refusal half appends one untimed entry more than a ninth of them.
- Important: the census-relative append test sized its append from today's 2,832 of 2,988; it now derives it from the file (`ceil(timed / 0.9) - len(census) + 1`). The hybrid-recorded test streamed untimed entries at 6 s × c (which the real pins never count), recorded with the shift guard on, and inflated loads to a fixed c = 1.45. Now its nightly runs each timed streamed entry at exactly what the hybrid pin charges it, leaves untimed entries untimed, and records with `max_shift=None`, so it passes whenever the committed file's pins do. A c × 1.05 variant was not kept: it would fail before the real pin once headroom fell under 5%, and a 5% slower real night that crossed the pin is the re-record PR's to fix by the headroom procedure.
- Minor 1: both deadlines now mean "returned by". `run_tagged` stops processes `2 × grace + join_timeout` (50 s) before its deadline and joins the pumps never past it, and no re-run starts in the last `STOP_BUDGET_SECONDS` before the runner's deadline. Tests: a stream that ignores SIGINT and SIGTERM, with a grandchild outside its group holding stdout, returns by the deadline (the old arithmetic returned 2 s late); `main` passes the earlier start limit.
- Minor 2: a stamp older than the job's cap (`JOB_CAP_MINUTES` = 45, pinned to the workflow) is ignored with a warning, so `0` or a stale stamp cannot put every deadline in the past.
- Minor 3: ADR-103 says to refresh the serial times periodically too, since steps of 25% or less can walk c to the clamp.

Files (hybrid and review): `scripts/check_ui_pr_gate_census.py`, `scripts/ui_lane_durations.py`, `scripts/ui_lane_durations.json`, `scripts/ui_lane_serial_only.txt` (new), `scripts/ui_lane_hybrid_runner.py` (new), `scripts/ui_lane_serial_candidates.py` (new), `scripts/ui_lane_shard_replay.py`, `scripts/ui_pr_gate_census.txt`, `scripts/ci/tier_policy.py`, `.github/workflows/derived-artifacts.yml`, `.github/workflows/tool-recovery.yml`, the task-598 and task-601 workflows (reverted), ADR-103, and the Tests/CI pins (`test_ui_lane_hybrid.py` new).
<!-- SECTION:NOTES:END -->
