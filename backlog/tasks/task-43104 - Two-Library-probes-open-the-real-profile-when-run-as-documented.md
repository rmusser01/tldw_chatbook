---
id: TASK-43104
title: Two Library probes open the real profile when run as documented
status: Done
assignee:
  - '@claude'
created_date: '2026-11-29 12:35'
updated_date: '2026-12-03 18:13'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
  - library
dependencies: []
priority: medium
references:
  - Helper_Scripts/library_switch_teardown_probe.py
  - Helper_Scripts/library_restyle_attribution_probe.py
  - Helper_Scripts/library_click_probe.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-41761 made `library_click_probe.py` isolate itself: run as documented, it used to open and write the profile under the caller's HOME. `library_switch_teardown_probe.py` and `library_restyle_attribution_probe.py` have the same shape, by reading; neither was run for this.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Run as documented with only HOME pointing at a decoy, each probe leaves the decoy byte for byte unchanged, shown red first
- [x] #2 Each probe refuses to run on a profile outside its own sandbox
<!-- AC:END -->

## Implementation Plan

1. Show both criteria red at base: run each probe as documented (`python Helper_Scripts/<probe>.py`) with only HOME at a decoy tree, and digest the tree before and after; read the probe for any refusal (there is none at base).
2. Move the click probe's isolation block (TASK-41761) into one module beside it, `Helper_Scripts/library_probe_sandbox.py`, imported by all three probes before any app import, so the three cannot drift apart. The block is unchanged: drop the env names that would hand the suite's bootstrap a root that is not fresh, import `Tests/conftest.py`, send `tempfile` folders into the sandbox, and refuse to start when the home, the config path or the data root resolves outside it.
3. Prove it the way TASK-41761 did: each probe (the click probe too, since its block moved) leaves the decoy unchanged; with HOME put back after the bootstrap (temporary edit), each probe exits with "refusing to run".
4. Probe docstrings and recipe §9's isolation paragraph name the two probes.

## Implementation Notes

**Approach.** The click probe's isolation block (TASK-41761) moved, unchanged, into `Helper_Scripts/library_probe_sandbox.py`. The click probe, the teardown probe and the restyle-attribution probe each import it as `from Helper_Scripts import library_probe_sandbox` after they put the repo root on `sys.path` and before any app import, so the three share one copy. The package form resolves through that repo-root entry alone, so it works run as documented and under `python -I` (no script folder or cwd on the path), both run below; a bare `import library_probe_sandbox` resolved only through the script's own folder and failed under `-I` (fix round 1). Importing it drops the env names that would hand the suite's bootstrap a root that is not fresh, imports `Tests/conftest.py` (sandbox HOME, USERPROFILE, XDG_CONFIG_HOME, XDG_DATA_HOME and TLDW_CONFIG_PATH, null keyring, egress guard, `real_profile_guard`, removal at exit), sends `tempfile` folders into the sandbox, and refuses to start when the home, the effective or default config path, or the data root resolves outside the sandbox. Before any run, `Backup_Recovery/profile_paths.py` was read: every profile path derives from HOME (`Path.home()`, `os.environ["HOME"]`) or TLDW_CONFIG_PATH.

**How the runs were made.** Each probe ran as documented (`python Helper_Scripts/<probe>.py`) through the wrapper, with HOME at a fresh decoy tree (config file, data marker, `tldw-live` marker, data-root lock; 12 entries) and XDG_* and TLDW_CONFIG_PATH unset in the same command. The keyring was pinned to the null backend, so the base runs could not reach the Keychain. TMPDIR pointed at a scratch folder outside the decoy. Every run sat behind a `sandbox-exec` write-deny on the real profile. The digest covered every entry's path, type, mode, size and mtime, plus the bytes of every file.

**Red at base (#1 and #2).** Both probes ran to the end on the decoy profile, with no refusal. Each took the decoy from 12 entries to 28: `recovery-bootstrap/` with the admission registry, `evals.db` with its WAL, `collections_archives/` and `chat_dicts/`. Each also chmodded the decoy's `config.toml` and folders to 600/700. Each left its test-app `mkdtemp` folder behind in TMPDIR.

**Green.** The teardown, restyle and click probes each ran to completion with the decoy unchanged byte for byte (12 entries, identical digest) and nothing left in TMPDIR. Each printed its full report. The teardown rows' mount counts match the base run's within one shape. The click probe was run because its block moved.

**Refusal (#2).** A temporary edit in the helper (reverted, file compared byte for byte with the clean copy) put the caller's HOME back after the bootstrap. All three probes exited 1 with "refusing to run: <decoy> is outside the probe's sandbox". A second edit put a `TLDW_CONFIG_PATH` under the decoy back instead, and all three refused on the config path. In all six runs the decoy was unchanged.

**Fix round 1.** The review found four Minor issues; all four are fixed.
- M1: the run script had been deleted by a cleanup glob, so it was recreated as it ran, and two things were added. It prints the exact command into each log. Before the probe runs, it writes a canary folder that the same `sandbox-exec` profile denies; each log's second line, "wrapper in force: canary write refused", shows the deny rules covered the probe's process tree.
- M2: the import is now the package form above.
- M3: the moved name is `_SANDBOX` again. A diff of the base click probe's block against the helper's is now empty.
- M4: TASK-41761's two extra checks were run for the teardown and restyle probes.
  - Hostile environment: TLDW_CONFIG_PATH, all four XDG names, `TLDW_TEST_CONFIG_ROOT` (and its owner) and an xdist worker id all pointed into the decoy. Each probe ran to completion with the decoy unchanged; its sandbox was fresh under the scratch TMPDIR, not the stale root in the decoy.
  - TMPDIR inside the profile: the decoy was declared the real home (`TLDW_TEST_REAL_HOME`) and TMPDIR sat inside its data profile. The guard refused the temp-dir probe there, `tempfile` fell back to `/private/tmp`, and each probe ran to completion with the decoy unchanged (13 entries). The sandbox was removed at exit.
- Re-run at the round-1 head through the recreated script: each of the three probes ran as documented and under `python -I`, and the decoy was unchanged in all six runs. The two refusal controls were re-run for all three probes: "refusing to run" every time, decoy unchanged, helper restored byte for byte.

**Checks.** Preflight (Python 3.12) passed; `ruff_gate.py` passed; `ruff check tldw_chatbook --select F` is clean; the two suites that sweep `Helper_Scripts/` (`Tests/test_keyring_isolation.py`, `Tests/UI/test_widget_css_consolidation.py`) passed, 133 tests; `Tests/Architecture` run serially had only the five failures dev has at the base (four module-size rows and the backup owner inventory).

**Docs.** The two probes' docstrings say they run in the suite's sandbox. Recipe §9's isolation paragraph names the shared helper.

**Files.** `Helper_Scripts/library_probe_sandbox.py` (new), `Helper_Scripts/library_click_probe.py`, `Helper_Scripts/library_switch_teardown_probe.py`, `Helper_Scripts/library_restyle_attribution_probe.py`, `backlog/docs/library-decomposition-recipe.md`.

