---
id: TASK-44941
title: Run-log writer checks a path before it creates or writes it
status: Done
assignee:
  - '@claude'
created_date: '2026-12-03 21:00'
labels:
  - agents
  - run-log
  - security
priority: low
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`RunLogWriter._bind_under_scope` (`Agents/run_log.py`) checks the base directory and then the run directory with `is_symlink()` and `is_within()`, and only after each check calls `mkdir` and writes `.gitignore` and the segment files by path. Something that can write in the root can swap in a link between a check and the action that follows it, and the writer then creates or writes through the link. The check exists precisely to "never create or write anything through a link", so the gap undoes its purpose. The gap predates TASK-44900, and applies to every run-log root: the tool sandbox, bound workspace folders and the Raw CLI directory.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The writer creates and opens its directories and files relative to a directory it already holds open, refusing links at every step (for example `dir_fd` with `O_NOFOLLOW`/`O_DIRECTORY`)
- [x] #2 A link swapped in between the containment check and the write is never followed, and the writer goes inactive instead
- [x] #3 A test that replaces the base or run directory with a link at that moment shows nothing written outside the root
<!-- AC:END -->

## Implementation Plan

1. Add a small held-directory helper for the writer's `root/base/run` chain (new `Agents/run_log_tree.py`; nothing in `Utils/private_paths.py` fits: its public calls walk from `/` under a trusted-owner policy and its component helpers are bound to backup-recovery descriptor leasing). Where the platform supports it (`dir_fd` for open/mkdir/stat/rename/rmdir, `O_NOFOLLOW`, `O_DIRECTORY`, `listdir(fd)`), every directory and file is created and opened relative to its held parent, never following a link. Elsewhere (Windows) an explicit fallback keeps writing by path with the best available checks (lstat link and reparse-point refusal right before each action, identity pins), and the gap is documented.
2. `RunLogWriter._bind_under_scope`: keep both containment checks, the app-private decision, the fail-closed `app_private` refusal and the 0700/0600 modes exactly. After each check, create/open that directory relative to its held parent; a link (or anything not a directory) leaves the writer inactive. Pin the base and run directory identities. `.gitignore` is created exclusively relative to the held base. The run id must be one path component.
3. `_migrate_legacy_dir`: rename, merge and remove relative to held root/legacy/base directories; a linked legacy or base directory is never moved through.
4. `_write_bytes` (segments, rolls, MANIFEST, close fsync) and the manifest's segment listing: walk root -> base -> run per write without following links, compare each directory with its pin, open the leaf without following it and refuse a non-regular or hard-linked file. Any mismatch deactivates the writer before a byte is written.
5. Tests: deterministic swaps at the containment-check seam (`file_operation_tools.is_within`) for the base and run directory (fresh and existing base; agent root and the Raw CLI app-private root); swaps after bind before an append, a segment roll, the MANIFEST and the close fsync; leaf links and hard links; legacy migration with a swapped legacy or base directory; the fallback branch forced on. Each asserts nothing written outside the root and an inactive writer. Mutation-check every new test.
6. Measure per-append cost before and after.
7. Owner-inventory and diagnostic-inventory rows, ADR/doc text describing this writer, architecture guards, preflight, notes.

## Implementation Notes

**Summary.** The run-log writer now creates and opens everything relative to directories it holds open and refuses a link at every step. Every later write walks the chain again from the root, checked against the directories pinned at bind. A link, a replaced directory, or a hard-linked or non-regular file leaves the writer inactive before a byte is written. This holds wherever the platform has descriptor-relative calls (macOS, Linux). Windows has none, so it keeps a by-path fallback that narrows the window but does not close it. That gap is documented here, in `run_log_tree`'s docstring and in ADR-285, as the dispatch brief asked; the writer keeps working there.

**Approach.**
- New `Agents/run_log_tree.py` (standard library only, no logging). Nothing existing fitted:
  - `Utils/private_paths.py`'s public calls walk from `/` under a trusted-owner and mode policy, which would refuse workspace roots the writer serves today.
  - Its component helpers (`_open_directory_component`, `_native_open`) are private and tied to backup-recovery descriptor leasing.
  - `Notes/sync_paths.py` and `Agents/code_review_source.py` keep their own private helpers.
- Root opened with `O_DIRECTORY|O_NOFOLLOW`, created with its parents if missing, as `mkdir(parents=True)` did.
- Log and run directories: `mkdirat`, then `openat(O_DIRECTORY|O_NOFOLLOW)` relative to the held parent.
- `.gitignore`: `O_CREAT|O_EXCL|O_NOFOLLOW`, so an existing entry of any kind is left alone.
- Segments and `MANIFEST`: `O_APPEND|O_CREAT|O_NOFOLLOW|O_NONBLOCK|O_NOCTTY` relative to the held run directory, then `fstat`; a non-regular file or `st_nlink > 1` is refused. `O_NONBLOCK` keeps a FIFO at a segment name from blocking the writer.
- Legacy migration: `listdir(fd)`, `renameat` and `rmdir(dir_fd)` relative to the held root, legacy and log directories.
- Per-write walk, no long-lived handles: `_write_bytes` (appends, rolls and their fsync, `MANIFEST`, close) and the manifest's segment listing walk root -> log -> run per call and compare `(st_dev, st_ino)` with the bind-time pins. A restore or a move between writes therefore leaves the writer inactive rather than writing into a moved tree.
- The run id must be one path component (`is_single_component`), checked after the unchanged containment check: a descriptor-relative call follows a link in a middle component.
- `no_follow_supported()` names every flag it needs. A missing `O_NOFOLLOW` selects the fallback; it never becomes a zero flag.
- Unchanged, as TASK-44940 requires: both containment checks; the `app_private_run_log_context` decision and the fail-closed `app_private` refusal; owner-only 0700 run directories and 0600 files in the Raw CLI directory (now passed as the `mkdirat`/`openat` modes; `_owner_only_opener` serves the fallback). Also unchanged: `_write_bytes(path, payload, sync=)` (tests patch it), the 12 stock-writer methods `activation._explicit_writer_root` pins, `.gitignore` never overwritten, and `MANIFEST` appended.

**Windows.** `os.supports_dir_fd` is empty there and there is no `O_NOFOLLOW`, so each step goes by path:
- Before each `mkdir` or open, an `lstat` refuses a symlink or any other name-surrogate reparse point (junctions; tag bit `0x20000000`) and compares the pins.
- After opening a file, a non-regular or hard-linked file is refused.
- A swap between that `lstat` and the call after it is still followed, as before this task.
- Plan step 1 said reparse points. The final rule refuses only name surrogates, because OneDrive's cloud-file placeholders are reparse points too, and refusing them would stop the writer in every synced folder.
- Exercised on macOS with the fallback forced; not run on Windows.
- The repo's `Utils/windows_files.WindowsOS` emulates `dir_fd`/`O_NOFOLLOW` through NT calls, which could close the window there. That is reported to the owner as an open question, not done.

**Verification.**
- AC #1: `test_every_create_and_open_in_the_tree_is_relative_to_a_held_directory` (audit hook).
  - Covers bind, a legacy merge, appends, a roll, `MANIFEST` and close.
  - Every open, mkdir, rename and rmdir of a tree name is relative to a directory descriptor, and every open carries `O_NOFOLLOW`.
  - The only open by absolute path is the root, with `O_DIRECTORY|O_NOFOLLOW`.
- AC #2 and #3: `Tests/Agents/test_run_log_no_follow.py`.
  - The swap is made the moment the stock `is_within` returns, through `sys.setprofile`, as `test_run_log_path_preparation` observes it, so the writer keeps its stock callbacks. Each test asserts the check passed before the swap, runs every later write, asserts the directory outside the root is unchanged, then asserts the writer is inactive.
  - At bind: `test_a_link_swapped_in_for_the_log_directory_after_its_check_is_never_followed` and `..._run_directory_...` (fresh and existing x resolved and explicit root).
  - Raw CLI: `test_the_raw_cli_directory_never_follows_a_link_swapped_in_after_its_check[log|run]` (real protected root, owner-only control).
  - Run id: `test_a_run_id_of_more_than_one_component_is_refused`.
  - After bind: `test_a_directory_swapped_for_a_link_after_bind_is_never_written_through[log|run x append|roll|manifest|close]` and `test_a_run_directory_replaced_by_another_directory_after_bind_is_not_written`.
  - Files: `test_a_link_at_the_next_segment_is_never_written_through[symlink|hardlink]`, `test_a_link_at_the_manifest_...[symlink|hardlink]`, `test_a_link_at_gitignore_is_left_alone_and_never_followed`, `test_a_fifo_at_a_segment_never_blocks_the_writer`.
  - Migration (rename and delete through a link): `test_the_legacy_migration_never_moves_through_a_legacy_link[rename|merge]` and `test_the_legacy_merge_never_moves_into_a_log_directory_swapped_for_a_link`.
  - Fallback: the writer still logs, refuses swaps and replacements, treats a junction (and not a cloud placeholder) as a link, and a platform missing `O_NOFOLLOW` or `O_DIRECTORY` still logs.
- Against the original writer (a detached worktree at f2331b4001), 33 of the 38 tests fail at their outside-unchanged or not-written assertion:
  - `.gitignore`, segments and `MANIFEST` were written outside the root;
  - a merge moved outside files in, or legacy runs out;
  - `MANIFEST` was appended to the victim file;
  - the FIFO test hit its 60 s timeout.
  - The other five pin fallback and capability behaviour only the new code has.
- Mutations, each red at its assertion and restored by Edit:
  - M1: writes by path without the walk (10 red); M1b: manifest listing by path (both manifest params red).
  - M2: directories opened following links (14 red).
  - M3: `.gitignore` without `O_EXCL|O_NOFOLLOW`. M4: no hard-link refusal.
  - M5/M7: leaf open without `O_NONBLOCK`/`O_NOFOLLOW` (FIFO timeout, symlinked leaves written).
  - M6: pins ignored (both directory-replacement tests).
  - M8: fallback `lstat` check off. M9a/M9b: junction not a link, or any reparse point a link.
  - M10: capability check ignoring the flags. M11: single-component guards off. M12: migration by path.
  - M13: fallback refusing, i.e. Windows going inactive.
  - M14/M15/M16: Raw CLI run directory, segment and `.gitignore` modes.
- Per-write cost. Temporary probe, deleted; paired runs on base and branch at load 14-23.
  - File I/O with storage admission stubbed: `_write_bytes` went from 55.7/61.3 us to 123.1/119.5 us, and `append` from 64.0/70.2 us to 133.8/131.7 us. That is about +60 us: three directory opens and `fstat`s per write.
  - With real storage admission an append costs 13-26 ms on both trees, and the run-to-run noise is larger than the difference.
- Live, the real app from this worktree in tmux, fully isolated: scratch HOME, XDG config/data/cache, `TLDW_CONFIG_PATH` with `[paths] data_dir`, null keyring. A dummy OpenAI key was used only to unlock the composer, and `[console] raw_cli_permitted = true` was set; Raw CLI was armed through its dialog.
  - Ran `! printf 'live-44941-ok\n'` on a fresh profile: exit 0, no "Raw CLI persistence was incomplete".
  - It was logged under the protected `.local-command-runs/<run>/` through the custody path, which the unit tests do not cover.
  - Modes: run directory `drwx------`; `.gitignore`, `logs.0001.txt` and `MANIFEST` all `-rw-------`.
  - The log holds the command text and its output. The scratch profile was deleted afterwards.
- Suites, with `-n 4`. The branch passes 1,243 tests across run-log, Raw CLI persistence/privacy/send, sensitive paths, activation, storage sources, the terminal privacy boundary, both inventories, fleet runtime, workflow child launch, tool-result cap and ordinary tree. The same set on the base passes 1,167, and 15 nodes are red on both:
  - `test_console_agent_storage_sources.py::test_original_console_mcp_context_reaches_child_model` x6;
  - `test_fleet_runtime.py` x3;
  - six actor-pack nodes in `test_backup_owner_inventory.py`, which pass when that file runs on its own.
- Architecture reds, identical on the base: the `watchlists_collections_screen.py` size row, three app-string census nodes, and the agents/chat boundary (`local_tool_provider`). `run_log.py` has no size row (rows start at 4,000 lines) and is not in the remote worker bundle. `ruff check` is clean; `run_log.py` has the same two format hunks as on the base.
- Inventories:
  - Owner inventory: five `run_log.py` producer rows gone, ten `run_log_tree.py` rows added.
  - Diagnostic inventory, `run_log.py` 21 -> 22 calls, read with `--statements --since 290d5d3dbe` before `--write`:
    - one new constant warning, "a log directory is a link or was replaced";
    - the run-directory warning reflowed, same constant text;
    - three migration calls moved without change;
    - the migration's "skipped" warning is now listed as a path-privacy candidate, with the same text and values, because `entry` is now `legacy / name`.
  - Preflight passes.

**Docs.** ADR-094 (the Raw CLI writer never goes through a link swapped in after its checks), a dated clarification under ADR-285's run-log-root decision, `Docs/Architecture/agent-runtime.md`. Lesson added to `lessons-backlog-hygiene.md` (date-bounded id scan; `awk 'NF==2'` drops task files).

**Follow-up.** TASK-46720: the readers of this tree (`load_records` behind `search_run_log`, `run_log_stats`, `run_log_slice`, cross-run search and the Console viewer; paging; `resolve_existing_log_dir`) still open it by path. Checked: a planted segment link makes `load_records` return a framed record from outside the root.

**Files.** `tldw_chatbook/Agents/run_log.py`, `tldw_chatbook/Agents/run_log_tree.py` (new), `Tests/Agents/test_run_log_no_follow.py` (new), `backlog/docs/backup-recovery-owner-inventory.md`, `Docs/security/production-diagnostic-inventory.json`, `backlog/decisions/094-raw-and-virtual-cli-execution-boundaries.md`, `backlog/decisions/285-native-phased-agent-workflows.md`, `Docs/Architecture/agent-runtime.md`, `backlog/docs/lessons-backlog-hygiene.md`, `backlog/tasks/task-46720 - ...`.
