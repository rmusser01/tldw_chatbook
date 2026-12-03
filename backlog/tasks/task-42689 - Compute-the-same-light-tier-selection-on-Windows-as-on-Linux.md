---
id: TASK-42689
title: Compute the same light-tier selection on Windows as on Linux
status: Done
assignee:
  - '@claude'
created_date: '2026-11-27 18:58'
updated_date: '2026-11-27 19:45'
labels:
  - ci
dependencies:
  - TASK-42521
references:
  - scripts/ci/tier_policy.py
  - Tests/CI/test_tiered_ci.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`scripts/ci/tier_policy.py` chooses what the required light job runs for a dev PR. `backlog/docs/lessons-testing-evidence.md` (TASK-33621.197) tells authors to run it locally before arming a PR, and the owner and several parallel sessions work on Windows. There the same call returns, without any error, a plan with no importers and no readers, so an author runs too few files and learns the rest from CI. On dev c0a999302f (2026-11-27, Windows 10, Python 3.12.10) `Tests/CI/test_tiered_ci.py` fails 53 of its 157 nodes on Windows and none on Linux CI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 On a Windows checkout, `select_changes` returns the plan CI's Linux job printed for the same tree and change list, shown on real PR runs
- [x] #2 `Tests/CI/test_tiered_ci.py` passes on Windows with no platform skip
- [x] #3 Tests that supply Windows' path separator and default text encoding themselves, on any host, go red when either reaches a path or a read those tests drive
- [x] #4 For real change lists the plan is unchanged where paths are POSIX and reads are UTF-8, as on CI's Linux
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the 53 failures on dev. Change the two `str(f.relative_to(root))` index keys to `as_posix()` and count again.
2. Diagnose the nodes still red. Fix a separator cause in the policy or the test; skip a node only if it needs something Windows does not have.
3. Check the other platform default the policy takes, the text encoding, against the real tree.
4. Pin the fixes with a Windows stand-in that runs on Linux, since no CI lane runs `Tests/CI` on Windows.
5. Compare Windows plans with the plans CI printed for real PR runs.
6. Run preflight, open a draft PR, and read Linux from the PR's own full run (`scripts/ci/` is a full-run prefix). Since TASK-43230 a dev PR gets no full run, so later Linux evidence is in the notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
On Windows the selector now returns the plan CI's Linux job prints. Two platform defaults had reached it.

**Path separators.** `select_changes` keyed its index of `Tests/` by `str(f.relative_to(root))`, which has backslashes on Windows, while every path it is compared with comes from git. It now uses `.as_posix()`. `_importers` built a package prefix from an f-string of `Path(current).parent` (`Tests\Pkg/` on Windows), so a package `__init__.py` lost its own files as dependents; that node's cause was not known when this task was filed. The untracked-fallback listing had the same `str()`. Its consumers read only file and folder names, so reverting it turns nothing red; it is changed so every path string in the policy has one form.

**Text encoding.** The four reads (workflow, UI census, `Tests/` corpus, changed application sources) used the locale's encoding, cp1252 on Windows. No result differs on today's tree: for all 6,438 tracked `Tests/` paths the importers, readers, precise readers and folder readers are the same under both decodings, and so are the lane tables and the schema verdicts of 3,044 modules. But 281 of the 1,849 test files with non-ASCII bytes gain or lose a plain-ASCII word under cp1252, so a name written next to a smart quote would have diverged with no error. All four reads go through `_read` (UTF-8). This was not part of the original request. It had its own commit until the branch was rebuilt as one code commit and one docs commit for merging (2026-12-03).

**Tests.** `test_diff_preserves_deletions_and_odd_filenames` needed no platform skip. Windows cannot create a file name with a newline, but the diff under test reads commits, so the test now commits its rename as git objects (`git mktree -z`, `git commit-tree`) with its assertion unchanged. `_WindowsCheckout` is a root whose `relative_to` returns a `PureWindowsPath` and whose `read_text` defaults to cp1252. Three tests use it, because no CI lane runs `Tests/CI` on Windows and Linux cannot show either default.

**Evidence** (Windows 10, Python 3.12.10; branch on dev 585d8ab46a, measured 2026-11-27).

- AC 2: `Tests/CI/test_tiered_ci.py` was 53 failed, 104 passed on dev c0a999302f. It is now 159 passed, none skipped (two new nodes). The whole `Tests/CI` folder is 2,067 passed, 16 skipped and 1 failed, the symlink node below.
- AC 1: for PR runs 46048726684, 46042456647, 46067447397, 46079802490 and 46074517470 the merge tree rebuilt with `git merge-tree --write-tree` has the tree id of CI's merge commit, and Windows returns the plan the "CI preflight" job printed (same `full`, `targets` and `reason`). Before the fix the first two got 24 of CI's 51 targets and 9 of its 22.
- AC 3: reverting the corpus keys turns 53 nodes red, the package prefix 2, and any one read `test_a_windows_checkout_reads_the_tree_as_utf8`. The encoding runs used Python's UTF-8 mode, where the default read is UTF-8 as on Linux, so that red comes from the stand-in. The path runs were on a Windows host only; there the stand-in and the host agree, so they do not show the stand-in working alone.
- AC 4: a Linux stand-in on Windows (POSIX path flavour, UTF-8 reads) returns CI's plan for the same five runs with the old policy and with the new one. The real Linux check was the PR's own full run 46105646288 (the merge of 5907d122af into dev 585d8ab46a): "CI preflight" printed `full: true`, and "PR Fast Lane", the job that runs `Tests/CI`, passed with 5,054 passed and 4 skipped, none in `test_tiered_ci.py`.

Not addressed: `Tests/CI/test_canvas_mermaid_asset_checker.py::test_a_symlinked_copied_output_fails_the_pin` still needs the Windows symlink privilege (`WinError 1314`).

Files: `scripts/ci/tier_policy.py`, `Tests/CI/test_tiered_ci.py`, `scripts/ci/README.md`, `backlog/docs/lessons-testing-evidence.md`.

**Merge with dev d7bab8ee25** (2026-11-29; TASK-43230's dev sanity tier). Two conflicts. In `tier_policy.py` dev now records changed schema code as a broad note instead of returning early; that is kept, reading through `_read`. The other was in the CI README. Dev had also added the separator defect again: the folder prefix for a changed `conftest.py` was an f-string of a `Path`, so on Windows no path lay below it. Fixed with `test_a_windows_checkout_runs_a_test_below_a_changed_conftest`, which failed with the line reverted. Two lines of dev's tests built the same backslash strings and now use `.as_posix()`, and the UTF-8 test expects the broad note. The figures above were measured before this merge.

On the merged tree `Tests/CI/test_tiered_ci.py` is 230 passed on Windows and preflight passes 12 of 13 (the Canvas check). For 52 change lists (the diffs of the 24 newest first-parent merges on dev, and a lone edit of each of the 28 `conftest.py` files) the merged policy gives the same plan on Windows as under the Linux stand-in in all 52. Dev's policy differs in 43, all 28 conftest cases among them, and under the stand-in dev's policy and the merged one agree in all 52. CI's own Linux has not yet been compared under the new policy.

**Merge with dev 6d60c2b7b1** (2026-12-03). TASK-43741 moved the read of `Tests/` into a cached `_tree_cache`, still keyed by `str()` and read in the locale's encoding; the two fixes now live there, and all three Windows stand-in tests go red with the `str()` keys back. One new node of dev's failed on Windows: its cache notices a same-size rewrite by `st_ctime`, which on Windows is the creation time. The first answer was a Windows skip, with 234 passed and 1 skipped on that tree.

**Local review** (2026-12-03, a stand-in for the bot reviewer). It found no defect in the selector's Windows fixes, and showed the skip hid a wider gap: 415 of 500 back-to-back same-size rewrites here left every field of the cache stamp unchanged, so a second plan in one process could read stale text on Windows. Where ctime does not show a rewrite, `_tree_cache` now reads the files on every call and keeps the derived index only if the text is the same. Dev's test runs unchanged on Windows again, nothing is skipped, and `test_where_ctime_hides_a_rewrite_the_files_are_read_again` pins the branch on any host. A process that plans once reads the files once, as before. The review's other points corrected claims in these notes, the README and the lesson.

**CI's Linux against Windows under the current policy** (2026-12-03). For 14 dev PR runs (47144195720, 47138066929, 47133592399, 47130103257, 47127100475, 47117270313, 47114988753, 47113154745, 47110295452, 47108306372, 47106189753, 47103617116, 47092819173, 47086878791) the merge tree rebuilt on Windows has the tree id of CI's merge commit, and this policy, run with plain `python` (cp1252 by default), returns the `full`, `targets`, `reason` and `broad` that "CI preflight" printed in all 14. Dev's policy on Windows differs in three of them. On this tree `test_tiered_ci.py` is 235 passed on Windows with none skipped, and preflight passes 12 of 13 (the Canvas check).
<!-- SECTION:NOTES:END -->
