# ADR-366: Tiered development and release CI

Status: Accepted; activated by the owner on 2026-11-23 (`CI_TIERED_ENABLED=true`), selection amended by TASK-42521, TASK-42626, TASK-43230, TASK-45217 and TASK-60143
Date: 2026-11-13
Task: TASK-41564
Amends: ADR-103
Execution: GitHub-hosted runners; self-hosted CI canceled by the owner on 2026-11-17

## Context

The owner requested a light development gate, nightly regression coverage and full qualification before releases. The previous fast lane grew to dozens of jobs, while the old serial nightly was disabled after repeatedly failing to complete. GitHub schedules only the default branch's workflow. Reducing PR coverage before replacing that nightly would leave an unobserved gap.

## Decision

Keep the stable required context and every existing broad regression command. Add a bounded smoke job and a reviewed subsystem smoke map. Enable selective gating only with `CI_TIERED_ENABLED=true`; default behavior remains broad on dev PRs. Always run artifact/Ruff preflight and the smoke job when selective policy is active. After merging, dev pushes run smoke on the merged tree without repeating PR regression coverage; activation requires PR-only protected dev updates. Unknown subsystems, new source files, deleted/renamed inputs, shared configuration, dependency/CI/test harness changes, migrations, recovery and authority/security changes select broad regression. The map is deliberately finite (Chat, UI, Widgets, Notes and CSS): absence means broad, never no tests. These are representative subsystem checks, not inferred dependency closure or every affected test. Explicit authority/storage-related path names retain broad coverage; review must also identify semantic high-risk changes whose paths do not reveal them. Task bookkeeping is covered by preflight and smoke; it does not by itself force a broad run. This explicitly supersedes ADR-103's rejection of all path-based selection, but never filters the required workflow itself.

A default-branch-owned nightly dispatcher requests the existing broad regression workflow on dev, including the Library shell matrix and Backup_Recovery owner suites previously repeated on every dev push. The dispatched run's immutable GitHub SHA is the checkout source for every job. Skip only an already-successful nightly run at the currently resolved dev SHA; failures retry the next night. A race with a new dev push can select a newer SHA, never mix SHAs within the run. Keep the former deep cross-platform nightly available but disabled; it is not the replacement's coverage claim. Nightly covers the preserved regression census, not every test in the repository.

PRs targeting main require broad regression plus the existing comprehensive Tests workflow and package build/install checks through reusable workflows. Publication also depends on successful comprehensive qualification and package checks on that exact main commit; neither a previous night's result nor another SHA is accepted. Weekly or fortnightly releases remain an owner decision, not automatic publishing on a timer.

Main protection requires both the stable Derived context and the existing nested `Full release qualification` verdict, bound to GitHub Actions. A dev-push smoke run emits the same Derived name; GitHub accepts eligible push checks, so that shared name alone does not explicitly distinguish release evidence. Verify the nested verdict's exact emitted context before configuring protection; the skipped reusable-workflow wrapper is not the verdict. This adds no jobs or runtime.

Use GitHub-hosted runners for smoke, regression and comprehensive qualification. The owner canceled the entire self-hosted CI effort and its benchmark on 2026-11-17. Neither is a prerequisite for this policy. The new smoke job directly selects a hosted runner; existing broad jobs use their hosted defaults with the runner variables unset.

Keep the reader closeout child's containment boundary installed before application imports. ADR-126's Linux native storage identity requires read-only kernel mount metadata: the exact own-process `mountinfo` file and `fdinfo` only for a currently identity-verified, tracked directory inside declared scratch. Treat these as bounded runtime resources, without granting a `/proc` subtree, foreign-process access, directory enumeration, descriptor contents or writes. Retain existing resolved-target checks and profile, checkout, network and process refusals; never bypass native qualification or admit startup before containment to make CI pass.

The installed psutil Linux import probes five capabilities with `stat`: own-process `smaps`, `smaps_rollup` and `io`, and the exact `policy0`/`cpu0/cpufreq` CPU-frequency paths. Resolve those fixed paths before installing the boundary and allow only their real `stat` results or errors on Linux. This grants no file contents, sibling paths, enumeration, other metadata APIs or writes, and does not authorize later process metrics reads.

Prometheus registers and samples its default process collector during import. On Linux, permit contents of only the fixed child's exact canonical `stat` and `limits` files through the existing runtime read-file capture; its other initialization accesses use the existing `/proc/stat` read and canonical `/dev/fd` enumeration. Keep the five psutil capability paths stat-only and deny foreign-process files, sibling files, process-directory enumeration and writes. Later resource sampling through `statm` remains outside this authority. Preserve real collector initialization after containment, without disabling metrics or importing application code before the boundary.

Expose the declared vendored `packages/tldw_profile_core/src` import root only after validating that its canonical path remains within checkout. Keep editable finders removed and application imports after containment; a missing source in a synthetic checkout is harmless. Derive runtime read authority from the original filtered interpreter paths, excluding the added vendor search path: checkout already authorizes its contents, and a later symlink swap must not create a foreign runtime read root. Initial escapes and later foreign reads remain refused by the existing containment receipt.

## Rollout and rollback

Keep the opt-in unset until live qualification finishes. Retain a successful hosted full PR run for the light-CI timing comparison. Merge this policy only after focused contracts and review; install the identical nightly dispatcher on default-branch main independently of unrelated product changes. Qualify one nightly and an exact release candidate through a safe PR or the explicit `release=true` Derived Artifacts dispatch without publishing or merging a product release merely to test. That dispatch calls comprehensive tests and package checks at its immutable event SHA and fails the aggregate unless both succeed. Require the stable context on main with strict protection and admin enforcement. Repeat the live routing, evidence, schedule, protection and runner checks before enabling the opt-in, then verify mapped PR selection, broad fallback and post-merge smoke. Unset it to restore broad dev PR gating. Never weaken protection to qualify the rollout.

## Alternatives and limits

Weekly-only regression delays attribution across many changes; nightly bounds that delay. Running the whole test tree per commit recreates the throughput problem. Automatically inferred import coverage is unsound for plugins, dynamic imports and data fixtures; use an explicit map with conservative fallback. The small initial map limits speedup until more subsystem smoke selections are measured and reviewed. Smoke success is not proof that unselected integrations work; that feedback moves to nightly. Five to ten minutes is a target, not a measured promise.

## Renumbering provenance

Renumbered from ADR-360 on 2026-11-18 after dev908e9840 brought in the older beautifulsoup4 decision (Date2026-10-11); this policy was drafted on 2026-11-13. The current sweep covered1090refs,393decision trees,1143distinct decision blobs and55worktrees. The highest filename/header claim was365, so366 follows the canonical highest-plus-one rule without backfilling. Policy semantics and the older merged decision remain unchanged. Evidence: /tmp/tldw-light-ci-policy-adr-reservation-sweep.json.

## Amendment: sanity-check selection (2026-11-23, TASK-42521)

**Why.** The owner enabled `CI_TIERED_ENABLED` on 2026-11-23. The intent was rapid dev merges after sanity checks, with the nightly full run on dev and the release run into main as the broad gates. The selection above defeated that intent. It treated any path outside a five-entry map as broad: every test file, `Docs/` page and `backlog/docs` file, and every path whose name contained one of 18 sensitive words. Replayed over the last 60 dev merges at b31e3e9241, only 5 would have run light; under this amendment 23 do. Meanwhile a starved runner pool held each 62-job PR run for hours.

**Decision.** A dev PR runs light unless it changes an input that can break CI itself, or the schema. These keep the broad run:
- `.github/`, `scripts/ci/` and `packages/`;
- `pyproject.toml`, `setup.py`, `setup.cfg` and `requirements*.txt`;
- `conftest.py`, `pytest.ini`, `.pytest.ini` and `tox.ini` at any depth;
- schema code: any path under `tldw_chatbook/` inside a `DB`, `db` or `migrations` directory, and any changed application module containing uppercase DDL (`CREATE TABLE/INDEX/TRIGGER/VIEW`, `ALTER TABLE`) or `user_version`;
- any non-`test_*.py` Python file under `Tests/`, such as the profile harness or shared rigs;
- non-Python data under `Tests/Architecture/` or `Tests/Performance/` (allowlists, budget snapshots);
- a test module imported, directly or transitively, by more than 8 other test files, or a deleted one that any test imports;
- the test files no PR lane runs whole (`test_library_shell.py`, `test_response_rules_restore.py`), files only push-to-dev or nightly jobs run, files a PR lane runs with `--deselect`ed nodes, and files whose lane nodes are spread over more than one lane step;
- more than 20 test files of the PR's own (changed, importing or data-reading), which would not fit the light job's 30-minute cap when run one after another;
- a deleted file under `tldw_chatbook/`, a type-changed or unmerged path, an empty change range, or the `ci:full` label.

Everything else runs light:
- preflight, `Tests/CI` and the smoke set;
- the PR's changed `test_*.py` files under `Tests/`, the test files importing them (one-line and parenthesized imports, transitively), and the test files that name a changed or deleted test data file;
- the smoke nodes of any touched subsystem;
- nothing more for docs and backlog changes.

"The PR lanes" are the jobs the required check needs, plus the UI census, never the push or nightly jobs. Census entries are read as whole lines and workflow steps as shell words. A file the PR lanes run only by node id runs exactly those nodes, never whole. As in the full run, a new test in such a file runs only once a lane lists it. A file selected whole is never narrowed to its own smoke nodes, because pytest collapses `f f::node` to `f::node`. `scripts/ci/run_light.py` runs each file in its own pytest process, because bootstrap_profile and sandboxed suites must not share one (TASK-32873). It uses the lanes' plugin autoload and `--timeout=180`, with console-p0-gate's install set. It reports every red file, and warns about a file that collects nothing. The light job's cap is 30 minutes.

Sensitive path names (security, storage, recovery, instructions and the rest) no longer force broad runs on the PR. They rely on review, the PR's own tests, the nightly run and the release run. This supersedes the "absence means broad" and sensitive-name rules above. Adding `ci:full` takes effect on the next push or reopen: the workflow does not run on `labeled`, and re-running jobs reuses the original event's labels. Unset the variable to restore broad dev PR gating.

**Cost accepted.** A regression in an integration the PR's own tests don't reach can land on dev. It is caught the next morning, when the 09:17 UTC nightly runs, or at release, and attributed across one day's merges.

## Amendment: capped samples instead of broad fallback (2026-11-26, TASK-42626)

**Why.** Under the amendment above, a dev PR still ran the full CI (about 63 jobs, 42 of them UI shards) when it touched a widely imported test file. PR #3769's preflight gave `Shared test module (9+ importers): Tests/Chat/test_console_dispatch_recovery.py`. Its full run took 3 h 26 min, because jobs waited up to about 2 h 50 min for runners on the account pool shared with tldw_server. The one-at-a-time merge queue (`scripts/merge_queue.py`) held every armed PR behind it for 4.5 h. A light-tier PR (#3518) went from rebase to merge in 21 minutes. #3769 itself would still run broad under this amendment, because it also changes schema inputs (`tldw_chatbook/DB/assistant_generation_state.py`).

**Decision.** This replaces three bullets in the broad list of the 2026-11-23 amendment above:
- "any non-`test_*.py` Python file under `Tests/`, such as the profile harness or shared rigs";
- "a test module imported, directly or transitively, by more than 8 other test files, or a deleted one that any test imports";
- "more than 20 test files of the PR's own (changed, importing or data-reading) ...".

Those cases now run the light tier. The test files that depend on the change are the ones that import a changed or deleted test module or helper under `Tests/`, directly or through other modules, or that read a changed or deleted data file there (or import a helper that reads it). A helper nothing imports, such as a child process a test runs by path or with `-m`, or a file a conftest loads with `spec_from_file_location`, is read like data: the files that name it, by module name or by file name as a whole word, are its dependents. The same holds for such a helper met during the search, so a test that runs a script importing the change is found. When some files name a helper precisely (a directory-qualified literal, its module name, or its file name from beside it), only those count. Otherwise a file whose name other tracked files under `Tests/` share, such as `LICENSE`, `SKILL.md` or a fixture's `guard.py`, needs its folder right before its name (`age_v1/README.md`, `"age_v1" / "README.md"`), and a longer path before the folder must go through the folder above it: `skills/review/SKILL.md` names no `custom/review/SKILL.md`, and neither do `"skills" / "review" / "SKILL.md"` or `os.path.join("skills", "review", "SKILL.md")`. That quoted component is looked for on the folder's line, or on the line above (less a trailing `#` comment) when the folder opens its line, and a comma separates path parts only inside a `join(` or `joinpath(` call, so `make("plugin", "review/SKILL.md")` and a list item still name the file. A join whose arguments span lines reads like a list and errs toward more tests. Alternatively the folder can appear as a quoted literal of its own (a list of fixture folders) in a file that also names the folder above it, unless that is `Tests` or nothing. A twin the PR deletes under `Tests/` still counts as sharing, for the changed file and for helpers met in the search alike; a deletion elsewhere (`Docs/old/golden_z.json`) does not. The counts come from the tracked files (`git ls-files`, with any inherited `GIT_*` environment removed, since a git hook's `GIT_DIR` would point at another repository's index), taken once per plan, and the search uses the same counts. Outside a git checkout, when git lists no `Tests` files (a root inside another repository), or with no git binary, they come from the files on disk. A `Tests/CI` file counts only when it names the file precisely, since its synthetic fixtures reuse real names. A changed helper or data file that nothing imports or names can still be read by the tests that copy its folder: files that name that folder as a quoted literal (`interop_package("cursor-guard")`). This counts only for a distinctive folder, one with a `-` or a digit in its name, below a top-level folder, that no other tracked folder of any depth shares (a folder holding only subfolders counts). `Tests/CI` files never count. A conftest, or a file a conftest loads, naming such a folder sends the plan broad, like any other conftest-time reader. Wider forms, measured on the tree on 2026-11-27, admitted mostly unrelated readers:

- any folder above the file: 1,124 readers over 156 of the 173 unread files;
- the file's own folder alone: 551 over 137, with `"rules"` alone admitting 36;
- the own folder plus its parent always named: 229 over 133, and it lost `cursor-guard`.

The distinctive form admits 22 readers over 9 files. Most are real, with a known over-match that errs toward running more tests: `Tests/Plugins/test_owned_mcp_tools.py` names `"cursor-guard"` only as a synthetic manifest name, and the `age_v1/README.md` readers use the folder's `official.age`. If nothing imports or names a changed helper or data file, the reason says so (`nothing imports or names <path>`, or `no test file depends on <path>` when only helpers do). A test file nothing imports gets no note, because it runs itself.

- **Under the cap:** with at most 8 dependents the light job can run, all of them run, whether a PR lane runs them or not, as under the amendment above.
- **Over the cap:** the change is sampled. Only dependents that a PR lane runs are eligible, up to 8, which is a subset of what the full run would have run. On 2026-11-26, only 1,131 of the 5,872 `test_*.py` files were in a PR lane. 4,707 were in none, and the nightly run uses the same lanes, so those run only at release and their health on the PR's platform is unknown. A sample drawn from them could fail on a pre-existing red and evict an unrelated PR, so they are skipped, and the reason says how many.
- **Budget:** a PR's sampled files share a budget of 8 in all, handed out in turn. Its own changed test files, then the under-the-cap dependents, take the 20 slots first, and the total never exceeds 20. The light job's limit is 30 minutes. Measured locally, the largest light plan of the last 60 dev merges (merge 1b9e3f8a55: 20 capped files plus 2 subsystem files and the smoke set, 68 targets) ran in 20 min 14 s under `run_light.py`, `Tests/CI` taking 3 min of it. An earlier 37-minute reading of that plan ran alongside other jobs and does not count. On hosted runners, the 33 successful dev-light jobs from 2026-11-24 to 2026-11-26 took 4.4 to 25.0 min (median 8.1). The largest hosted selection was 12 files (90 targets) in 9.9 min; the longest job, 25.0 min, ran 8 files (34 targets). No hosted run has selected 20 files yet, so the 20-file cap is not proven against the limit there, and the 8-file sample budget keeps samples from filling it.

What counts as an importer:
- Imports are resolved by module path with `ast`: `import Tests.a.mod`, `from Tests.a import mod`, `from Tests.a.mod import X`, and relative imports. Imports inside functions count, and so do the imports of a child script that a test embeds as a string; docstrings do not. When such a script is a template that does not parse as a whole, its import lines are parsed one by one.
- A bare `import mod` counts as the module beside the importer. pyproject runs pytest with `--import-mode=importlib`, which puts no test directory on `sys.path`, so this is an over-approximation toward more tests; child scripts that add their own directory to `sys.path` do import that way.
- A file that imports anything in a package, or lives in it, loads the package's `__init__.py`.
- A file that does not parse counts as an importer, which errs toward more tests.
- A data file's readers are the files that name it.

How the sample is drawn:
- The search runs breadth first over the Tests tree in sorted path order, so direct importers come first and the same diff and tree give the same targets on every machine.
- It follows every dependent, but counts only test files the light job can run that a PR lane runs. It stops at the ninth of those, or when there are no more dependents.
- `Tests/CI` runs whole anyway, so it never counts. Neither do files the light job cannot run: a file no PR lane runs whole, one a lane runs with deselected nodes, one split across lane steps, or one only push or nightly jobs run.
- A change with dependents only the full run reaches (below) first gets one slot for its first laned dependent, ahead even of the PR's own files. The cut then names any own file that lost its place. Then the PR's own changed test files take the slots, by path, then the under-the-cap dependents, then the samples within their budget of 8. A lead taken from a sample counts toward the 8, unless it is one of the PR's own changed files. Once 8 are spent, a further blocked sampled change gets no lead, and the check below sends the plan broad, so a PR never samples more than 8 files. A side effect: a PR that changes 9 or more widely imported helpers with dependents only the full run reaches goes broad, because the lead budget is spent. The last two are handed out in turn: the first file of each module, then the second, so no single module takes them all.
- The changes are sorted by path, so their input order does not matter. Every cheap reason for the full run is checked across all of them before any search, so a late `pyproject.toml` or schema file is not found after minutes of searching. The searches use a word index of the Tests tree built once per plan.

The full run is kept only where it reaches what light cannot. A change goes broad when it has a dependent that a PR lane (or a push or nightly job) runs but the light job cannot (heavy, deselected, split or push-only), and nothing laned of it runs once the slots are handed out: `Only the full run reaches the laned dependents of <path>: <files>`. The check runs after the budget and the 20-file cut, so a cut cannot leave such a change light with nothing laned. A `Tests/CI` dependent counts as covered (`Tests/CI covers <path>`). When no PR lane runs any dependent, the plan stays light and says so: `no PR lane runs a dependent of <path>; only the release run covers its N test files`. The full run would not run them either.

The plan's reason says, for each module or data file that was sampled, cut or skipped, how many test files ran of how many were found. Examples:
- `sampled 6 of 9+ importers of <path> a PR lane runs`, where the `+` means the search stopped at the cap;
- `skipping N no PR lane runs`;
- `skipping N the light job cannot run`.

It also says when a cap applied: `8 sampled files in all`, or `cut to 20 test files`, naming the first five of the PR's own test files the cut left out. More than ten notes end with `... and N more notes`.

These stay broad, unchanged:
- `.github/`, `scripts/ci/`, `packages/` and the build files;
- `conftest.py`, `pytest.ini`, `.pytest.ini`, `tox.ini` and `setup.cfg` at any depth;
- schema inputs, and schema code (see the narrowing below);
- guard and budget data under `Tests/Architecture/` and `Tests/Performance/`;
- the PR's own changed test files that no lane runs whole, or that a lane deselects nodes from, splits across steps or runs only on push or nightly;
- removed application files, structural statuses, an empty change range and `ci:full`.

Anything a `conftest.py` loads also stays broad (`Loaded by conftest.py: <path>`). It runs at the start of every suite below that conftest, exactly as an edit to the conftest would. The set is derived, not listed by hand: the imports of every `Tests/**/conftest.py`, resolved as above and followed transitively. It includes the profile isolation harness (`Tests/private_profile.py`, `Tests/real_profile_guard.py`), `Tests/network_guard.py`, the shared doubles and Textual harness, the `__init__.py` of every package with a conftest, and `Tests/Chat/test_console_skill_substitution.py`, a test module a conftest imports. Deleting a path a conftest still loads goes broad too. So does a data file, or a helper nothing imports, that a conftest or a file it loads names precisely: by a quoted literal with a directory that its path ends with (`"fixtures/pack/golden.json"`; a leading `./` or `../` is dropped, but a dot-directory such as `.codex-plugin/` is kept), by module name, or by file name from beside it (`Path(__file__).with_name("boot_budget_ratchet.py")`). A bare common name does not count: `Tests/Chatbooks/conftest.py` writes a zip member called `README.md`, which is not every fixture README. Neither does a partial path: `Tests/Plugins/conftest.py`'s `"skills/review/SKILL.md"` names only `SKILL.md` files under a `skills/review/` directory.

Schema code is narrowed: `user_version` counts only in the `PRAGMA user_version` form, as every real use in `tldw_chatbook/` writes it. A Python name `user_version` no longer sends a module broad. The old pattern did that to `tldw_chatbook/Chat/console_dispatch_repository.py` in #3769, which has no DDL.

Schema inputs are narrowed too (owner decision, 2026-11-27). Every file in a `migrations` directory stays broad. A module in a `DB` or `db` directory is no longer broad for its directory alone: like any application module, it goes broad only when its text holds uppercase DDL, `PRAGMA user_version` or an `UPDATE db_schema_version` (the table ChaChaNotes stamps its version in, written by `DB/chachanotes_sql_steps.py`). #3769 had gone broad on `tldw_chatbook/DB/assistant_generation_state.py`, which holds none of these. 35 of the 63 `DB`/`db` modules outside `migrations` hold none, and now run light.

**Cost accepted.** A break in a dependent the sample did not pick, or in one no PR lane runs, can land on dev. The 09:17 UTC nightly or the release run catches it, attributed across one day's merges. `ci:full` remains the opt-in for a PR that should run everything.

## Amendment: dev PRs are sanity checks, plus the UI lane for UI source (2026-11-29, TASK-43230)

**Why.** The owner's policy, stated on 2026-11-29: CI on PRs into `dev` is a sanity check, and PRs into `main` get the full CI. The one exception is a dev PR that changes UI code, which runs the UI CI too. The selection above still sent a dev PR to the full run, about 63 jobs including 42 UI shards, for every input in the broad lists of the two amendments above. In the 24 hours to 2026-11-29 20:30 UTC, 28 of the 48 dev PR runs that started jobs went full. The five that succeeded each took 812.9-838.6 runner-minutes (median 823.2); the light runs took a median 13.6. The preflight reasons of the 25 full runs whose logs were read:
- CI, build or test configuration, 13 runs: `.github/` files (mostly this workflow), `Tests/conftest.py` and `scripts/ci/README.md`;
- guard or budget data, 4;
- `Tests/UI/test_library_shell.py`, a file no PR lane runs whole, 3;
- a test file only push or nightly jobs run, 3;
- schema code, 2.

The account's hosted-runner pool is shared with tldw_server, which at the same time had 0 jobs running and 101 queued.

**Decision.** A PR into `dev` never selects the full run.
- Every reason in the broad lists of the 2026-11-23 and 2026-11-26 amendments becomes a note in the plan's reason, `broad input: <reason>`. The reason text is the one the broad run used to print. The notes come first, at most five, then `... and N more broad inputs`.
- The plan then runs what the light job can of the change. That is the smoke set, `Tests/CI`, the touched subsystem's smoke nodes (for a removed module too), the PR's own changed test files, and the capped samples of their dependents, as above.
- An own test file the light job cannot run is noted and not run: one no PR lane runs whole, one a lane deselects nodes from, splits across steps or runs only on push or nightly.
- A data file or helper that a conftest names is noted, and its readers are still sampled. So is a change whose laned dependents only the full run reaches: its other dependents still run.
- A changed or deleted `Tests/**/conftest.py` runs at least one test file below its directory, because the conftest starts every suite there (review I1: before this, 10 of the 28 test directories with a conftest ran only the base smoke set). When no selected target sits below it, the plan adds one:
  - a smoke file there first, outside the 20-file cap;
  - otherwise the first file by path that a PR lane runs and the light job can run, within the cap.

  If no PR lane runs a test below it (`Tests/Evals`, `Tests/Internal_Prompts`, `Tests/Plugins` and `Tests/RAG/simplified` today), the full run never covered it either. The plan says so in a plain note: only the release run covers it. A laned test below it that the light job cannot run, or no slot left under the cap, is a broad input.
- A removed application module (a deleted `tldw_chatbook/**/*.py`) runs the Tests files that still import it or name its dotted module, and their importers, as a sample like a test helper's (review M1). So a dangling import fails in the light job as a real `ImportError`. A static "still imported" check that fails preflight was rejected: a required check must not fail on a guess, such as an `ImportError` fallback or a test that asserts the removal.
- An empty change range runs the smoke set and the UI lane.
- Preflight annotates each broad input with a `::warning` titled "Broad input (consider ci:full)", at most five plus a count. It also writes the tier, the plan's reason, the UI lane decision and every broad input to the job summary (review I2). Both come from the plan already computed, at no runner cost.
- `ci:full` stays the explicit opt-in to the full run, with the same next-push rule.
- PRs into `main` are unchanged: every lane, all UI shards and release qualification. So are the nightly run, dev pushes and the manual dispatches.
- Unsetting `CI_TIERED_ENABLED` still restores broad dev PR gating.

This supersedes the approach of TASK-42839 (PR #3817), which ran only the edited PR lanes when a dev PR edited the workflow inside lane jobs. Under this amendment a workflow edit runs the sanity checks, plus the UI lane when the edit is inside that lane's job.

**The UI lane.** A light dev PR also runs the UI Fast Lane when it changes UI source. The one list is `UI_SOURCE_PREFIXES` in `scripts/ci/tier_policy.py`: `tldw_chatbook/UI/`, `tldw_chatbook/Widgets/` and `tldw_chatbook/css/`. An edit inside the `ui-fast-lane` job of `derived-artifacts.yml` counts too.
- The edit is located from the `git diff -U0` hunks. A removed or rewritten line is read in the base version of the file, an added line in the head version. Each line belongs to the last two-space-indented job key under `jobs:`.
- `Tests/UI`, the census (`scripts/ui_pr_gate_census.txt`) and its scripts do not trigger the lane on their own (owner decision, 2026-11-29). Their changed test files run in the light job, and preflight still checks the census.
- What the UI lane installs counts too (review I3). The lane runs `pip install -e .`, so a Textual or Rich bump in the root `pyproject.toml`'s `[project]` dependencies, or any change to a root `requirements*.txt`, runs it. The list is `UI_DEPENDENCY_MANIFESTS`, next to `UI_SOURCE_PREFIXES`. Other `pyproject.toml` edits, optional extras included, do not count, and a version that does not parse fails safe. In the last 60 dev merges two changed `pyproject.toml`, neither its dependencies, so this added no UI lane run there.
- The detection fails safe: an empty change range, or anything it cannot read (a missing object, a malformed hunk), runs the lane, and the reason says why. So does a YAML anchor, alias or merge key on a non-comment line of either version of the workflow, since a line in one job could then change another (review M2); the workflow uses none today. So does a line break other than LF or CRLF in either version: a lone CR, NEL, U+2028 or U+2029. GitHub's YAML parser starts a line there and git does not, so a job header after one would be read as part of the job above it. CRLF line ends are read as LF, which keeps git's line numbers; before, no job header matched in a CRLF file, so every edit was placed outside every job. A version that names a UI lane job (`ui-fast-lane` or `ui-fast-lane-hybrid`) as a key the locator does not read as that job's header fails safe too: GitHub also reads a quoted key, jobs indented by four spaces or a flow mapping, and the locator would give the lane's lines to another job or to none. A version without the job at all, because it predates the job or a PR removes it, does not fail safe: a removal puts the header line into the diff. A line at column 0 that is not one of GitHub's top-level workflow keys (`name`, `run-name`, `on`, `permissions`, `env`, `defaults`, `concurrency`, `jobs`) or a YAML document marker fails safe too, and so does any line at column 0 after the top-level `jobs:` line. Such a line is the continuation of a quoted string or flow collection, even one that starts like a key (`name: b"`), and the locator would read it as leaving `jobs:`. No version of the workflow has a top-level key after `jobs:`. Comment lines never count for these checks (TASK-42839, carried over from PR #3817's review). Known limits:
  - The locator reads a header GitHub does not when a continuation line of a multi-line quoted string inside the lane is indented like a job key.
  - It does not read a header GitHub does read when the job's name is spelled with YAML escapes in a double-quoted key (`"ui-fast-lan\x65":`), or written as an explicit `? ui-fast-lane` key.

  Nobody writes any of these by accident. Preflight runs the selector with the standard library only, so there is no YAML parser to cross-check against.
- Preflight's `ui` output carries the decision. The UI lane's `if` is `(full || ui)` plus the lane's event condition, and its verdict step repeats that `if`. So a lane the tier skips may be `skipped`, and a lane it runs must succeed: a failure, a cancellation or an unexpected skip fails the required check. The tier check also fails on a missing or inconsistent `ui`: it may be `true` only on the light tier.

**Cancellation.** A superseded PR run is still cancelled by `merge-queue.yml`'s `cancel-superseded` job (TASK-38413), not by `cancel-in-progress` on this workflow. The job spares an old run that has reached its aggregate or queue tick, because that tick may be the queue rebasing the PR and approving the new head's held runs. The merge-queue spec's rebase approves the new head's runs before it cancels the old head's (sections 6 and 7).
- The workflow's group is already one per PR, because a pull_request run's `github.ref` is `refs/pull/N/merge`.
- Without `cancel-in-progress`, a newer push's run waits, pending, for the running one. GitHub keeps one pending run per group, so a third run cancels the pending one, never the running one.
- Turning `cancel-in-progress` on for pull_request runs would cancel the approving tick mid-action.

The workflow's TASK-21250 comment now says so. That comment recorded why pull_request runs were left uncancelled: the newest run rarely finished before the next push. A dev PR's run is short again, so the newest one finishes.

**Expected cost.** Medians of the hosted jobs from the same 24 hours, in runner-minutes:

| Run | Jobs | Runner-minutes |
|---|---|---|
| Dev PR, no UI source | preflight 4.3, `dev-light` 7.5, aggregate and queue tick 0.7 | about 12.5 |
| Dev PR, UI source | the above, plus 42 UI shards at 12.5 | about 538 |
| PR into main | every lane, 42 UI shards and release qualification | 1,036 measured on #3246 (2026-11-19, 86 jobs), more with today's lanes |

Replayed over the last 60 merges into dev at 3b7af8cd64, using each merge's own diff against today's tree:
- 32 of the 60 went broad under the selection above, and none do now.
- 16 run the UI lane: 9 of the 32 that went broad, and 7 that ran light.
- The largest selection is 27 test files, the median 11.

At these medians, the last 60 merges cost about 26,700 runner-minutes under the selection above and about 9,200 under this one.

The cost report's warning budget now follows the tier (review M4): light 60, light with the UI lane 750, full 1,000, and nightly or release qualification 1,500 runner-minutes. Each is above that tier's median, so the warning flags an outlier rather than every UI-source PR.

**Cost accepted.** A change to CI itself, a conftest, the profile harness or the schema can land on dev after the sanity checks alone. If it breaks a lane, a migration or a suite under that conftest, the 09:17 UTC nightly or the release run catches it, attributed across one day's merges. A new census entry first runs in the UI lane at nightly or release, unless the PR also changes UI source. Use `ci:full` on a PR that should prove itself on the full run, such as one that restructures the lanes.

## Amendment: the UI-gate tests that import a changed application module (2026-12-04, TASK-45217)

Taken by the owner at 120 s on 2026-12-05 (TASK-45217's pull request); in force from that pull request's merge.

**Why.** Under the amendment above the UI lane runs on a dev PR only when the change holds UI source. The UI census also gates tests that import application code outside those three directories, and nothing ran them on the PR that changed that code.
- PR 3878 (merged 2026-12-03 02:06 UTC) changed `tldw_chatbook/Study_Interop/server_study_service.py`. Its preflight logged `"ui": false`, "No UI source change", and five targets: the smoke set and the PR's two test files. `Tests/UI/test_study_flashcards_real_service_contract.py`, a census file that imports the module, ran nowhere.
- The node was green in the nightly of 2026-12-02 and red in the nightlies of 2026-12-03 and 2026-12-04, in its stream and again in its serial re-run. In those three nightlies it was the only gated node that failed both ways. Eight of their 72 streams stopped at their deadline, so the tests those streams had not reached were not observed.
- Of the 125 pull-request runs whose UI lane ran between the merge and 2026-12-04 21:03 UTC, 55 failed on that node (53 heads). In 21 of them it was the only failed UI node; those 21 runs spent 11,669 UI runner-minutes, re-run attempts included (each job GitHub copies into a re-run attempt counted once).
- Of the 76 PRs merged into dev under the amendment above (2026-11-29 22:35 UTC to 2026-12-04 20:10 UTC), 54 added or modified an application module and 39 of them a module that a census test file imports directly. The run of 24 executed none of those files (a median of 2 files, at most 63), 4 ran some that the selector's samples of the PR's changed test files happened to include, 10 ran them all in the UI lane, and one had a cancelled UI shard. Counted from each PR's own diff (`git diff M^1 M`), an AST pass over the census files at its merge commit, and the plan its "CI preflight" job logged.

**Decision.** A dev PR that adds or modifies `tldw_chatbook/**/*.py` and holds no UI source also runs, in the light job, census test files that import the changed modules.
- A module's files are the census test files that import it or name its dotted module, the rule a removed module already uses (`_module_readers`), searched in the census only.
- They are taken cheapest first, by the UI lane's recorded serial seconds (`scripts/ui_lane_durations.json`) plus 5 s for the file's own pytest process (`GATED_PROCESS_SECONDS`). A file with an entry the recording has not timed is never added. The lane's deal charges such an entry 6 s, but one untimed whole file took about 340 s in a serial UI lane, so a guess is no bound.
- They are dealt in turn across the changed modules, so each module gets its cheapest file before any gets a second.
- A file is added only while it fits what is left of 120 s (`GATED_BUDGET_SECONDS`) and of the 20-file cap. They come after everything else the plan selects, so the PR's own files are never cut for them.
- A census file listed by node runs those nodes. A file the light job cannot run is passed over.
- With UI source in the change the UI lane runs the whole census, so nothing is added. Without a readable recording nothing is added, and the plan says so.
- The plan's reason says how many ran: `ran 1 of 1 UI-gate files that import the changed application modules (120 s budget)`, and how many importers it left out because they are not yet timed, when any are and the deal did not end at the file cap (`, 3 left out as not yet timed in scripts/ui_lane_durations.json`).
- No job, required check, time cap or file cap changes.

**Why a budget in seconds.** The selector's file caps do not bound the cost. One census file records 1,073 s for 143 of its 153 entries (the other 10 are untimed), and the dearest fully timed one 669 s. On dev of 2026-12-04, 559 of the 608 census files had every entry timed, and 74 of those cost more than two minutes; the other 49 had an untimed entry. With the existing caps alone (8 files a module, 20 files a PR), the added files of one of the 76 PRs (PR 3874, 7 files) record 1,777 s. The light job's cap is 40 minutes. Over the same PRs, its 71 jobs that passed or failed took a median 7.5 minutes and at most 35.4. Five more were cancelled at their limit: four under the 30-minute limit that held until 2026-12-02, and PR 3859's at 40 minutes.

**Expected cost.** Replayed with this selector on the merge tree of each of the 76 PRs, against the recording of 2026-11-30, each file charged its recorded seconds plus 5 s:
- it adds files to 23 of the 76: a median of 2 files and 53 s, 116 s at the 90th percentile and at most 120 s, 24 runner-minutes over the 76 PRs. Every file it adds is timed in the recording;
- 11 PRs held UI source and get nothing added, and the other 42 have no census file that imports what they changed, or none that is timed and fits;
- PR 3878 gets exactly the Study contract test (7.9 s recorded);
- of the 24 PRs that ran none of their gated direct importers, 20 now run at least one and 8 run all of them. Of the other four, PR 3833's own files fill the 20-file cap, PR 3868's one gated importer has 10 untimed entries (its timed ones record 1,073 s), and PRs 3867 and 3872 changed modules whose only gated importers were added to the census after the recording, so they have no time;
- the slowest completed light job of the span (PR 3971, 35.4 minutes) gets two entries, 78 s recorded, and PR 3859, whose light job was cancelled at its 40-minute limit, gets 7 files, 71 s recorded (106 s with their processes);
- the selection itself took a median 2.9 s and at most 4.4 s a plan with the tree already read, on a Windows machine running three replays at once.

The same replay on all 225 PRs merged from 2026-11-20 adds files to 56: a median of 5 files and 94 s, at most 120 s, 77 runner-minutes in all. A 60 s budget costs 14 runner-minutes over the 76 PRs, 180 s costs 38 and 300 s costs 51; each still runs PR 3878's test. On these 76 PRs 60 s covers as much as 120 s or more (the same 20 of 24 PRs, and one more changed module). The owner chose 120 s (2026-12-05): 59 of the 559 timed census files cost between 60 and 120 s and could never run under 60 s.

A first version charged an untimed entry the lane's 6 s. Its replay looked similar (25 PRs, 26 runner-minutes), but it picked untimed whole files first, as the cheapest: `Tests/UI/test_console_prompt_queue.py`, charged 11 s with its process, ran from 16:07:02 to 16:12:44 UTC in the serial UI lane of PR run 47536414700 (2026-12-05), about 340 s. The cost the first replay printed was not the cost it would have run.

The first replay was checked against CI (the second uses the same harness and was not compared again): for the 96 light plans whose tested base is the commit the PR merged onto, replaying the tree's own selector gives exactly the targets CI logged (96 of 96; of 11 more where dev had moved before the merge, 8 are equal).

The alternatives, over the same 76 PRs, counting each PR's gated direct importers:

| Alternative | PRs it adds to | Files, median / most | Seconds, median / most | Runner-minutes | Runs PR 3878's test |
|---|---|---|---|---|---|
| No change | 0 | - | - | 0 | no |
| A smoke row for `tldw_chatbook/Study_Interop/` naming that test | 2 | 1 / 1 | 13 / 13 | under 1 | yes, and nothing else |
| This amendment (120 s) | 23 | 2 / 10 | 53 / 120 | 24 | yes |
| The selector's file caps alone (8 a module, 20 a PR) | 25 | 2 / 13 | 125 / 1,812 | 138 | yes |
| Every gated direct importer | 28 | 2 / 63 | 231 / 5,310 | 544 | yes |
| The whole UI lane for such a PR | 28 | the census | a median 543 UI runner-minutes a run | about 15,200 | yes |

The table's other rows charge an untimed entry 6 s, which understates them.

**Cost accepted.** It is a sample, like the other samples of this policy.
- A census file dearer than the budget never runs this way, nor does one with an entry the recording has not timed. The recording is refreshed by hand (last on 2026-11-30), so a test added to the census since is left out until the next refresh.
- A test that reaches the changed module only through another application module is not found: only what test files import or name is.
- When the PR's own files fill the 20-file cap, nothing is added.
- The nightly covers all three.
- A gated file that is red on dev now also fails the light job of a PR that changes a module it imports, as it already fails the UI lane of a PR that changes UI source.

## Amendment: `ci:full` adds the full lanes to the pull request's own selection (2026-12-29, TASK-60143)

**Why.** Under the amendments above, `ci:full` swapped a dev PR's selection for the full lanes. Those lanes run fixed lists of test files, so a changed test file that no lane names, or an unlaned test file that imports a changed one, did not run at all. The label is meant for a PR that should prove itself on the full run, and on this point it gave less than no label.
- PR 3345 (labelled, on dev since 2026-12-24) changed app code and broke `Tests/Backup_Recovery/test_config_companion_missing_record_eligibility.py`, which no lane names. That file imports a test file the PR also changed (`test_config_companion_missing_record_evidence.py`), so a PR's own selection can reach it. The PR's last run skipped the light job, and the test was still red on dev on 2026-12-29 (PR 4606 repairs it).
- Ten labelled PRs were replayed. They changed 829 test files, and no full lane runs 577 of them. Without PR 3345 (637 files) it is 131 of 192.
- A PR that changes the light job itself was not tested by its own full run (TASK-42839).

**Decision.** On a PR into dev, `ci:full` adds every full lane to what the PR runs without the label.
- The selector plans the PR as it does any dev PR. `full` and `light` are then both true, as on the nightly, and the light job gets the same targets and shards as without the label.
- `ui` stays false, because the full tier runs the UI lane itself. The behind-PR rule therefore defers nothing.
- The required check already needs every lane and the light job to pass. Its tier check now accepts both outputs true on any event, not only on the nightly: it is the stricter combination.
- The job summary calls the tier "full, plus the PR's own selection (ci:full)". It also lists the broad inputs, without suggesting the label. The cost report recognises a nightly by its dispatch input, and its warning budget for the full tier goes from 1,000 to 1,100 runner-minutes.
- Unchanged: PRs into main (labelled or not), the nightly run, dev pushes, manual dispatches, dev PRs while `CI_TIERED_ENABLED` is unset, every lane's test list, and every cap and time limit.

**Expected cost.** In runner-minutes of a run's last attempt, without the two control jobs that the cost report leaves out too. The full runs are the 28 green ones of six labelled PRs, 2026-12-02 to 2026-12-24. The light jobs are those of 153 green dev PR runs, 2026-12-26 to 2026-12-29.

| | Runs | Median | Most |
|---|---|---|---|
| Full run | 28 | 948 | 1,028 |
| Light job, 1 shard | 25 | 7.0 | 11.1 |
| Light job, 2 shards | 62 | 12.5 | 47.9 |
| Light job, 3 shards | 35 | 20.6 | 48.3 |
| Light job, 4 shards | 30 | 39.7 | 73.3 |
| Light job, 5 shards | 1 | 58.4 | 58.4 |

- Of the ten replayed PRs, one takes 1 shard, three take 2, one takes 3, four take 4, and PR 3345 takes 5. By the medians, 1 to 4 shards add about 7 to 40 runner-minutes to a labelled run, 1 to 4%.
- It asks for 1 to 5 more runners at once. ADR-103 counts 35 test runners for a full run (36 with perf-guard), and the account may use 40.
- The run rarely gets longer. The light job's shards wait for runners in the same queue as the lanes, which finish a median 87 minutes after preflight. With each shard's wait drawn from the lanes' waits in the same full run, the light job ended after the last lane in at most 0.5% of the draws.
- At the old budget of 1,000, 9 of the 28 full runs drew the cost warning. Four passed it in one attempt. The other five had failed jobs re-run, and the report then counts the jobs GitHub carries over a second time: it gave 1,573 to 1,993 where about 960 to 1,110 were used. This change leaves that alone. With a median light job of four shards, 12 of the 28 would pass 1,000 in their last attempt, and none 1,100.

**Cost accepted.**
- A file both halves name runs twice. Over the ten replays that is 127 of the 223 selected files, and `Tests/CI` each time. Leaving them out would save about half of the light job, going by the number of files, and would free places under the 20-file cap. It would need a second selection mode.
- The label is still not "every test this PR could break". Unless a lane names them, these do not run:
  - Tests that only the PR's app changes affect. The selection follows changed files under `Tests/`; for app code it adds only smoke tests, UI-gate files and, for a deleted module, a sample of the tests that still name it.
  - Test files past the light job's 20-file cap, and those it cannot run (see the 2026-11-29 amendment). On the nine replayed PRs other than PR 3345, 59 of the 131 unlaned test files the PRs changed now run. It would be 82 if files that a lane runs took no place under the cap.
  - Test files that depend on a changed file, when more than eight do. The light job then samples only files that a lane runs too. On the same nine PRs this leaves out at least 397, counting a file once for each changed file it depends on.
  - A new test in a file that a lane lists test by test, until a lane lists it.
- This would not have saved PR 3345 itself. The app change that broke the test does not select it. The change to the test file it imports does, but the whole PR changed 637 test files, and the cap leaves the broken one out, with the label or without.
- A selected test that is already red on dev now fails a labelled PR too, as it fails any other dev PR. So does an error in the selector, which the label used to bypass.
