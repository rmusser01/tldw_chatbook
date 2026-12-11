# TASK-34000.30 polish-2b: Notes sync and Folder files Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make sync Receipts honest, sync comparisons readable, the imported-notes arrival show the import, Session Git show diffs, and unlinked Folder files keep the Library rail in place, plus three Notes source-switch follow-ups found while re-verifying.

**Architecture:** Every change lands in the module that already owns the behaviour. Pure logic sits beside the state it describes (`Library/library_notes_lasting_sync_state.py`, `UI/Library_Modules/library_notes_sync_attention.py`). The two new modules (`Notes/file_notes_git_diff.py` and the diff dialog) are imported only where they are used. Each task writes its regression test first and watches it fail on the dev code for the stated reason. Rows of ratcheted files are raised by their measured growth, never squeezed. The pre-import budget has room for this plan's growth (pre-flight ruling R1).

**Tech Stack:** Python ≥3.12, Textual 8 (Pilot), real SQLite (ChaChaNotes), real `git` in `tmp_path`, pytest + pytest-asyncio + pytest-timeout.

**Spec:** `backlog/tasks/task-34000.30 - Notes-sync-and-Folder-files-honest-receipts-readable-comparisons-imports-shown-Git-diffs.md` (the authority). Current causes, with file:line citations at dev 6d60c2b7b1: `.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/reverify-30.md` (the "dossier").

---

## Global Constraints

Every task's requirements include this section.

**Worktree, inputs, read-only rules**
- Work only in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2` (base: origin/dev 6d60c2b7b1).
- Read the task file and the dossier section for your finding before you start.
- Read the `backlog/docs/lessons-testing-evidence.md` entries this plan cites by title. Search for them with `grep -n "<title words>"`: the file is 27k lines.
- Never open `*-api-key.txt` files.
- Never `git stash`, and never `git add -A` or `git add .`. Stage the exact paths each task lists.

**Commits**
- Use conventional style (`fix(library-notes): …`, `test(…)`, `feat(…)`). Make one or more commits per task.
- The message body names the task and finding, e.g. `TASK-34000.30 N-19`.
- The last line is exactly `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Do not push. The coordinator pushes.

**Test commands**

Paste this block into each shell before running tests (zsh). `PYTHONPATH` must carry this worktree: the shared venv's editable install points elsewhere.

```zsh
W=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-2
S=$W/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/gates
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
mkdir -p $S/cfg $S/xc $S/xd && [ -f $S/cfg/config.toml ] || : > $S/cfg/config.toml
ENVS=(TLDW_CONFIG_PATH=$S/cfg/config.toml XDG_CONFIG_HOME=$S/xc XDG_DATA_HOME=$S/xd PYTHONDONTWRITEBYTECODE=1 PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring)
# t: CI shape, serial, no helper plugin. The ONLY run that may call a new or edited test green.
t()  { (cd $W && env $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$W --basetemp=$S/bt-$$-$RANDOM) }
# tn: the same, 4 workers, for whole large files.
tn() { (cd $W && env $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$S/bt-$$-$RANDOM) }
# tw: comparison aid ONLY, for an EXISTING Tests/UI file that dies at setup with
# RecoveryRequired: raw_source_selection_changed. Never use it to call a test green.
tw() { (cd $W && env $ENVS PYTHONPATH=$HARN/ptplug:$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p w1b_bootstrap_plugin -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$S/bt-$$-$RANDOM) }
# adr: the ADR-097 pre-import payload budget.
adr() { (cd $W && env $ENVS PYTHONPATH=$HARN/ptplug_all:$W:$W/packages/tldw_profile_core/src $PY -m pytest Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget -s -q -p all_bootstrap_plugin -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$W --basetemp=$S/bt-adr-$RANDOM 2>&1 | grep -E "PREIMPORT PAYLOAD CENSUS|passed|failed|Error" | tail -4) }
# rat: size ratchets and the Notes wiring census.
rat() { t Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_library_notes_wiring.py; }
# cen: the UI PR-gate census checker.
cen() { (cd $W && $PY scripts/check_ui_pr_gate_census.py) }
```

**Evidence rules**
- **A RED is real only when it fails on the dev code for the stated reason.** Run the new test before the fix, read the assertion message, and quote it in your report. If it fails for any other reason (fixture error, a timeout on an unrelated wait, an import of something that exists), fix the test until it fails for the stated one.
- **Capability-absent REDs count** (pre-flight ruling R5) when the failure names the missing capability. Examples:
  - a `ModuleNotFoundError` for the new `tldw_chatbook.Notes.file_notes_git_diff` or the new dialog module;
  - a `TypeError`/`AttributeError` for the missing `write_receipts_unreadable` field or a missing function.

  Every such import goes **inside the test body** (or a helper the body calls), never at module top. Then each node fails on its own, and the file still collects.
- A test labelled **guard** passes on dev on purpose: it pins behaviour the fix must keep. Guards never count toward AC#11's "fail on current dev".
- A run that prints "no tests ran", "0 passed" or no count is a **failure**. Pass only on a count you read and that is not zero.
- Use real SQLite (ChaChaNotes) and real `git`. Never mock the code under test. Fakes stand in only for seams the task does not change (a runtime port, a git service in a panel test).
- Focus claims of the form "never lands on X" are proven by recording every `set_focus` write (lesson "A focus test that checks only where focus ends passes a moment on a hidden control", TASK-41601). Checking the final focus alone is not enough.
- After a press whose handler starts a worker, wait for the worker's outcome (painted text, state, or the awaited worker), never a bare `pilot.pause()` (lesson TASK-41513).

**Which test files to run before committing**
- Any **edited existing test file**: run it whole with `t`/`tn` before committing. The light CI tier runs every changed test file whole, plus every file that imports it, and a red shared with dev still fails the PR (lesson TASK-33621.197).
  - If a node there is red on dev for an unrelated reason, stop and report it.
  - If it dies at setup with `RecoveryRequired: raw_source_selection_changed`, compare with `tw` against a detached dev worktree, and report.
- **New Pilot test files** (any test that runs an `App`) that boot the Library screen declare `pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]`.

**UI PR-gate census**
- When to add entries:
  - every new `Tests/UI` test file gets a whole-file entry;
  - every new Pilot test added to an existing `Tests/UI` file that is censused only by node ids gets its node-id entry;
  - an existing file that is not censused at all gets node-id entries for its new Pilot tests;
  - files already censused whole need nothing.
- Entries go at the tail of `scripts/ui_pr_gate_census.txt` under a `# TASK-34000.30 (2026-12-03): …` comment saying what each entry pins.
- In the same commit, add a block after the last `MINIMUM_FILES = …` line of `scripts/check_ui_pr_gate_census.py`:
  ```python
  # 2026-12-03, TASK-34000.30 <finding>: <what was added>. The floor is the measured entry count.
  MINIMUM_FILES = <measured>
  ```
  `<measured>` is the output of `grep -vc '^#\|^$' scripts/ui_pr_gate_census.txt`. The numbers this plan predicts assume no dev rebase in between; always use the measured value.
- Before listing an entry, run it green 3 of 3 serially with `t`. Then run `cen`.

**Size ratchets (owner standing ruling: "expand limits, don't contort code")**
- When a task needs more lines in a ratcheted file, raise that row to the measured `wc -l` in the same commit. Above the row, add a dated comment in the file's existing style:
  ```python
  # 2026-12-03, TASK-34000.30 <finding> (owner decision: expand limits, don't contort code): <what grew>: <old> -> <new> (measured).
  ```
- `test_module_size_ratchet.py` refuses slack above its tolerance, so pin the exact measurement.
- Rows touched by this plan, at dev:

  | File | Row | Ratchet test |
  |---|---|---|
  | `UI/Library_Modules/library_notes_controller.py` | 9316 | `test_library_modules_size_ratchet.py:944` |
  | `UI/Library_Modules/library_notes_sync_controller.py` | 2554 | `test_library_modules_size_ratchet.py:1034` |
  | `UI/Screens/library_screen.py` | lines 33569 / methods 1316 | `test_screen_size_ratchet.py:1765` |
  | `Notes/file_notes_git_service.py` | 11400 | `test_module_size_ratchet.py:1347` |
  | `Widgets/Library/library_file_notes_workspace.py` | 9925 | `test_module_size_ratchet.py:1427` |
  | `Widgets/Library/library_file_notes_git_panel.py` | 4278 | `test_module_size_ratchet.py:1984` |

- `library_screen.py` is at 1316/1316 methods. Prefer controller or pure-module code. Exactly one task here (Task 4) adds one screen method, and it raises the method count in its row with the same dated comment.
- `library_note_import_controller.py` (793/793) is **not** touched by this plan.

**ADR-097 pre-import payload budget**
- Measured on dev 6d60c2b7b1 (2026-12-03, coordinator): pass-added **425,539 LOC** against `MAX_PASS_ADDED_LOC` **427,830**, so headroom is **2,291 LOC**. That covers this plan's estimated ~200 LOC of growth in pre-imported modules.
  - Pre-imported modules this plan grows: `library_screen`, `library_notes_lasting_sync_state`, `library_notes_sync_roots_canvas`, `library_notes_sync_attention`, `library_notes_add_from_files_canvas`, `note_import_execution_models`, `notes_sync_conflicts`.
  - The two controllers, the workspace and the panel are not in the pass.
  - `file_notes_git_service` is boot-imported, not pass-imported.
- Every task runs `adr` once its code is in, whichever modules it touched. The census reports what the pass counts.
- **Stop only if the head fails the constant.** Never raise `MAX_PASS_ADDED_LOC` (or any budget constant in that test). If `adr` fails, stop and report its census lines: owner sign-off is required.
- No lazy-module restructure of existing code (ruling R1). The two **new** modules are still imported where they are used (inside the function, or under `TYPE_CHECKING`), so the pass's module count (`MAX_PASS_ADDED_MODULES`, 558) does not move. A new pre-imported module is a STOP.

**Other guards**
- `Tests/Architecture/test_library_notes_wiring.py` pins `_EXPECTED_NOTES_STATE_FIELD_COUNT` (now 120). This plan adds **no** `LibraryNotesState` field. If you find you need one, stop and report: the bump needs a numbered comment line.
- New logger call sites in `library_screen.py` or `library_notes_controller.py` change the production diagnostic inventory. This plan adds none there; keep it that way.
- Button labels and tooltips that interpolate runtime text use `escape_markup(...)` (CLAUDE.md, TASK-1513). Statics use `markup=False`. Run `$PY scripts/check_markup_interpolation.py` in every task that touches a widget.
- PR #3834 (open, another session) edits `Notes/file_notes_git_service.py:2857-2865` (`FileNotesGitService.__init__`'s git lookup) and `Tests/Notes/test_file_notes_git_commit_integration.py:2472`. Do not edit either region. New N-36 tests go in new files.
- PR #3849 (armed, another session) edits these regions. Do not edit any of them:
  - `library_screen.py` near 9490-9500, 20274-20310 and 32904-32990;
  - `library_notes_controller.py` hunks at `@@ -6163`, `-6188` and `-6198`, which cover `_handle_file_notes_root_changed` (`:6156-6165`) and `_try_switch_retained_library_notes_route` (`:6166-6210`);
  - two census rows plus a `MINIMUM_FILES` bump at the census tail. Expect a trivial rebase there.
- User Guide pages change with the UI, under `Docs/User_Guide/library/`. Do not add "Verified against" stamps.

**Rulings carried from the coordinator (verbatim in substance)**
- Follow-ups are in scope as their own tasks: (c) the 7 dev reds in `Tests/UI/test_library_notes_w4_layout.py` and `Tests/UI/test_library_notes_wave_list.py` (test-only fix; both files added to the UI PR-gate census); (a) operation-origin focus landing in the hidden Database pane; (b) an owed tree reload dropped during a Folder files visit. Each gets a RED that fails on dev first.
- N-36 trust boundary (dossier Q2 default, accepted):
  - unstaged diffs run the repository's clean filters, as Session Git status already does;
  - external diff, textconv, fsmonitor, pager and colour are disabled;
  - paths are literal and come after `--`;
  - AC#8's names that start with `-` or contain shell metacharacters are tested against a real git repository in `tmp_path`.
- N-27: "first imported note" = the first id in the receipt's import order. With no ids, today's landing is kept. N-35 also formats Resolution history row times. TASK-32578's three reason codes stay out of scope.
- N-37: **Owner approval 2026-12-03: scope A (unlinked only).** N-37 is the last implementation task.
- Planner ruling (this plan, flagged to the coordinator): the Session Git diff for a row opens in a read-only dialog. Review commit's staged diff is a "Show staged diff" disclosure beside "Show included notes (N)", collapsed by default, inside the review before **Confirm commit**. This keeps the 40x20 review and footer geometry pins intact.

**Pre-flight rulings 2026-12-03** (coordinator, from `scratch/preflight-2b.md`)
- **R1, ADR-097.**
  - Dev was re-measured at 425,539 / 427,830 (headroom 2,291).
  - No lazy-module restructure.
  - Every task still runs `adr`. Stop only if the head would fail the constant.
- **R2, Task 7.**
  - `_run_status_command` forwards `stdout_limit` only when it is not None, because the existing fake runners do not accept it.
  - `untracked_file_diff` opens with `O_NONBLOCK` and refuses anything that is not `S_ISREG`, so a FIFO never hangs.
  - `start_diff` calls `_observe_commit_rebinding()` as `start_status` does.
  - Tests cover the FIFO and an existing fake runner.
- **R3, Task 9.**
  - Do not edit `_handle_file_notes_root_changed` (it sits inside #3849's hunk). The layout re-sync goes in a new controller helper, reached from the workspace's own root-change path.
  - Escape the "Use {folder}" label with `escape_markup`.
  - Step 7 reruns Task 2's export node and Task 8's diff test file.
  - The stated RED order is corrected.
- **R4, Task 8.**
  - The staged-diff load also starts on the retained-review re-render (`workspace:5451`), so "Loading…" cannot stick.
  - AC#7 ruling: **conflict rows offer View diff** (git shows the unmerged diff). **`nested_repository` and `unsupported` rows show a one-line reason in place of the button.** Both are tested.
- **R5, evidence.**
  - Capability-absent REDs are accepted, with the imports in the test bodies (see Evidence rules).
  - Task 4 schedules `partial(controller.refresh_receipts)`, not a coroutine object, and both fakes match.
  - Task 4 proves "No writes yet never flashes" by recording every roots-canvas composition.
  - Task 5 drops its duplicate of `w4_layout.py:547` and greps for `"migration"` across multi-line sets.
  - Task 1 no longer says Task 5 adds a test to `w4_layout`.

## Review Focus

These are the input classes the spec implies but no AC names. Each has a test in its owning task.

1. **A note time stored without an offset, with `Z`, or unparseable** (N-35, Task 5). Naive text reads as UTC, `Z` parses, and junk reads "update time unknown". Raw text never reaches the screen.
2. **A session file Git does not track yet, or one that is not UTF-8** (N-36, Task 7). The diff shows the whole new file as added lines with U+FFFD for bad bytes. It never shows "no changes", and it never raises.
3. **The imported note sits two folders deep, or the receipt's first note no longer exists** (N-27, Task 6). Both ancestors open. A missing note falls back to today's landing and never leaves "Locating note…" behind.
4. **Retry pressed while the runtime still refuses, and the moment before the first read** (N-19, Task 4). The failure line stays and focus stays on Retry. "No writes yet" is never composed while any history is unread or unreadable, which is proven by recording every roots-canvas composition from opening the list. Before the first read finishes, the section says "Reading sync history…". After a successful Retry, focus lands on the list's ‹ Notes, not on nothing.
5. **A refused folder pick before any folder was ever linked** (N-37, Task 9). The reason shows in the empty state, because the folder row it used to own is hidden pre-link. **Choose folder…** stays focusable.

---

## Task 1: Follow-up (c) — green the Notes wave-4 layout tests and census them

The dossier's §1.8 has the details. #3743 made `_sync_library_notes_reader_layout_from_shell` read `self.focused` unconditionally (`library_screen.py:6460`). The shared `SimpleNamespace` fake `_layout_screen_fake` has no `focused`, so 7 tests raise `AttributeError`:
- `test_library_notes_w4_layout.py` `:200`, `:222`, `:240`;
- `test_library_notes_wave_list.py` `:256`, `:266`, `:283`, `:306`.

Neither file is in the census, which is how they merged red. This task changes tests only. The product is right: a real screen always has `focused`.

**Files:**
- Modify: `Tests/UI/test_library_notes_wave_list.py:228-253` (`_layout_screen_fake`)
- Modify: `scripts/ui_pr_gate_census.txt` (tail)
- Modify: `scripts/check_ui_pr_gate_census.py` (after the `MINIMUM_FILES = 3107` block at `:1581-1582`)

**Interfaces:**
- Produces: `Tests/UI/test_library_notes_w4_layout.py` and `Tests/UI/test_library_notes_wave_list.py` green and censused whole. Task 5 runs `w4_layout` (its `:547`/`:581` pins cover the history-reason line Task 5 changes), so the file must be green first.

- [ ] **Step 1: Watch the 7 reds on dev**

  ```zsh
  t Tests/UI/test_library_notes_w4_layout.py Tests/UI/test_library_notes_wave_list.py
  ```

  Expected: exactly these 7 nodes fail with `AttributeError: 'types.SimpleNamespace' object has no attribute 'focused'`:
  - `test_the_new_note_view_gets_the_width_its_status_needs_at_235x52`
  - `test_the_notes_list_still_keeps_the_freed_width_with_nothing_open`
  - `test_new_at_sixty_columns_gives_the_create_view_the_stage`
  - `test_notes_list_uses_the_freed_width_when_no_note_is_open`
  - `test_notes_list_narrows_again_once_a_note_is_open`
  - `test_notes_list_takes_the_narrow_stage_when_nothing_is_open`
  - `test_notes_reading_split_returns_at_the_narrow_width_once_a_note_opens`

  Record every other failing node. **If any other node fails, stop and report** (id and assertion). This task is scoped to the 7.

- [ ] **Step 2: Give the fake the attribute every screen has**

  In `Tests/UI/test_library_notes_wave_list.py`, inside `_layout_screen_fake`, add one entry to the `fake = SimpleNamespace(` call, right after `_library_selected_row_id="browse-notes",`:

  ```python
        # TASK-34000.30 follow-up (c): every screen has ``focused``; the
        # layout sync reads it to keep a resize from stranding list focus
        # (#3743). Nothing is focused in this fake.
        focused=None,
  ```

- [ ] **Step 3: Run both files green, three times serially**

  ```zsh
  for i in 1 2 3; do t Tests/UI/test_library_notes_w4_layout.py Tests/UI/test_library_notes_wave_list.py; done
  ```

  Expected: three runs, each `N passed` with zero failed, with the same N each time.
  Also run the files that import `test_library_notes_wave_list` (the light tier drags them in):

  ```zsh
  t Tests/UI/test_library_notes_riders_trash.py
  ```

  `grep -ln "test_library_notes_wave_list" Tests -r` lists the others; run each.

- [ ] **Step 4: Census both files**

  Append to `scripts/ui_pr_gate_census.txt`:

  ```text
  # TASK-34000.30 follow-up (c) (2026-12-03): the Notes wave-4 layout and
  # wave-list files. #3743 left 7 of their tests red on dev (a layout fake
  # without ``focused``) because no lane ran either file.
  Tests/UI/test_library_notes_w4_layout.py
  Tests/UI/test_library_notes_wave_list.py
  ```

  Append to `scripts/check_ui_pr_gate_census.py`, after `MINIMUM_FILES = 3107`:

  ```python
  # 2026-12-03, TASK-34000.30 follow-up (c): census the Notes wave-4 layout and
  # wave-list files (7 tests red on dev while no lane ran them). The floor is
  # the measured entry count.
  MINIMUM_FILES = 3109
  ```

  Run `cen`. Expected: exit 0, and its summary names 3109 entries.

- [ ] **Step 5: Commit**

  ```zsh
  cd $W && git add Tests/UI/test_library_notes_wave_list.py scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py
  git commit -m "test(library-notes): give the layout fake a focused slot and census the wave-4 files

  TASK-34000.30 follow-up (c): #3743's layout sync reads screen.focused; the
  shared SimpleNamespace fake had none, so 7 tests in two uncensused files
  were red on dev. Both files now gate PRs.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 2: Follow-up (a) — no Notes operation region while Folder files owns the canvas

Dossier §1.6. `LibraryNotesController._library_notes_active_region` (`library_notes_controller.py:1723-1737`) checks the row and `_library_notes_view`, never the source. #3743 keeps the Database shell mounted and hidden under Folder files with its view untouched.

Here is the failure path:
1. An export finishes while Folder files is shown.
2. `_finish_library_notes_operation` (`:1876-1910`) sees its region still "active".
3. `_return_focus_to_library_notes_operation_origin` (`:1943-1985`) finds the hidden `#library-note-export-md`.
4. Textual's `focusable` ignores an ancestor's `display`, so the method sets focus there.

**Files:**
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_controller.py:1723-1737`
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (the `library_notes_controller.py` row, `:944`)
- Test: `Tests/UI/test_library_note_editor_feedback_is_honest.py` (append; censused whole)
- Test: `Tests/UI/test_library_note_export_responsiveness.py` (append one test; censused by node ids)
- Modify: `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`

**Interfaces:**
- Produces: `LibraryNotesController._library_notes_active_region()` returns `""` whenever `self._file_notes_active()` is true. Unchanged otherwise.

- [ ] **Step 1: Write the unit RED** (append to `Tests/UI/test_library_note_editor_feedback_is_honest.py`)

  ```python
  def test_no_notes_status_region_is_active_while_folder_files_owns_the_canvas() -> None:
      """TASK-34000.30 follow-up (a): the hidden Database view is not "active".

      Folder files keeps the Database shell mounted and hidden with its view
      untouched (#3743), so a transfer that finishes there used to find its
      region "editor" still current and return focus into the hidden pane.
      RED on dev: the region reads "editor" with Folder files shown.
      """
      from types import SimpleNamespace

      from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
      from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
          LibraryNotesController,
      )

      fake = SimpleNamespace(
          _library_selected_row_id=LIBRARY_ROW_BROWSE_NOTES,
          _library_notes_view="editor",
          _library_note_context=False,
          _file_notes_active=lambda: True,
      )
      assert LibraryNotesController._library_notes_active_region(fake) == ""

      fake._file_notes_active = lambda: False
      assert LibraryNotesController._library_notes_active_region(fake) == "editor"
      fake._library_notes_view = "list"
      assert LibraryNotesController._library_notes_active_region(fake) == "navigator"
  ```

- [ ] **Step 2: Write the Pilot guard** (append to `Tests/UI/test_library_note_export_responsiveness.py`, after `test_note_export_accepted_write_preserves_changed_result_owner`; reuses that file's helpers)

  **The unit test in Step 1 is the proof of the cause.** This Pilot is the end-to-end **guard** of the finish path: given the focus-is-nothing window, no focus write may reach the hidden pane.
  - It does not prove the window is reachable. The test creates the window itself (`screen.set_focus(None)`), because in the real app the window is a race between the export worker and the Files focus restore (dossier §1.6, steps 3-5).
  - It does fail on dev for the stated reason, so it is a valid RED. Count Step 1 as AC#11's RED for follow-up (a).

  ```python
  @private_profile_test
  async def test_an_export_finishing_under_folder_files_never_focuses_the_hidden_database_pane(
      tmp_path, monkeypatch, request
  ):
      """TASK-34000.30 follow-up (a): Export Markdown, switch to Folder files,
      let the write finish -- no focus write lands in the hidden Database pane.

      ``_show_library_file_notes`` evacuates focus to nothing before Folder
      files restores its own; an export finishing in that window took the
      origin return. The real window is a race, so this guard creates it on
      purpose (``set_focus(None)``, exactly what the evacuation leaves) and
      records every focus write (TASK-41601): the Files restore can replace a
      wrong landing a moment later, so the end state proves nothing. The
      cause itself is pinned by the unit test in
      ``test_library_note_editor_feedback_is_honest.py``.
      RED on dev: one recorded write to ``#library-note-export-md``.
      """
      from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
      from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
          LibraryFileNotesWorkspace,
      )

      app, host = _note_host(monkeypatch)
      destination = tmp_path / "under-folder-files.md"
      entered, release, finished = (
          threading.Event(),
          threading.Event(),
          threading.Event(),
      )
      real_write = library_file_export.write_export_text

      def held_write(*args, **kwargs):
          entered.set()
          try:
              release.wait()
              return real_write(*args, **kwargs)
          finally:
              finished.set()

      monkeypatch.setattr(library_file_export, "write_export_text", held_write)
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with host.run_test(size=(160, 45)) as pilot:
              try:
                  screen = await _ready_note(host, pilot)
                  screen._notes_state.file_notes_workspace_factory = lambda: workspace
                  dialog, filename = await _open_note_export(host, screen, pilot)
                  await _save_to(host, dialog, filename, pilot, destination)
                  await _wait_for_condition(
                      pilot, entered.is_set, message="accepted writer never started"
                  )
                  operation = screen._notes_controller._library_notes_operation
                  assert operation.running
                  assert operation.origin_control == "library-note-export-md"

                  screen.query_one("#library-notes-source-files", Button).press()
                  await _wait_for_condition(
                      pilot,
                      lambda: screen._file_notes_active()
                      and workspace.is_mounted
                      and screen.focused is not None,
                      message="Folder files never took the canvas and its focus",
                  )
                  await pilot.pause()
                  # The window ``_evacuate_library_notes_authority_focus`` opens.
                  screen.set_focus(None)
                  writes: list = []
                  real_set_focus = screen.set_focus

                  def recording_set_focus(widget, *args, **kwargs):
                      writes.append(widget)
                      return real_set_focus(widget, *args, **kwargs)

                  monkeypatch.setattr(screen, "set_focus", recording_set_focus)
                  release.set()
                  await asyncio.to_thread(finished.wait)
                  await _wait_for_note_exports(host)
                  await pilot.pause()

                  database_shell = screen.query_one(".library-notes-route")
                  hidden = [
                      widget
                      for widget in writes
                      if widget is not None
                      and database_shell in widget.ancestors_with_self
                  ]
                  assert hidden == [], (
                      f"focus was written into the hidden Database pane: {hidden!r}"
                  )
                  assert screen._notes_controller._library_notes_operation is None
                  assert destination.read_bytes() == EXPECTED_MARKDOWN
              finally:
                  release.set()
                  if entered.is_set():
                      await asyncio.to_thread(finished.wait)
                  await _wait_for_note_exports(host)
      finally:
          await workspace.shutdown()
          replica.close()
  ```

- [ ] **Step 3: Run both REDs and read the reasons**

  ```zsh
  t "Tests/UI/test_library_note_editor_feedback_is_honest.py::test_no_notes_status_region_is_active_while_folder_files_owns_the_canvas" \
    "Tests/UI/test_library_note_export_responsiveness.py::test_an_export_finishing_under_folder_files_never_focuses_the_hidden_database_pane"
  ```

  Expected failures:
  - the unit test: `AssertionError: assert 'editor' == ''`;
  - the Pilot: `focus was written into the hidden Database pane: [Button(id='library-note-export-md'…)]`.

  If the Pilot fails anywhere else, fix the test first: for example the source button is not mounted in editor view, or Folder files never focused. Two triage leads:
  - If `#library-notes-source-files` is missing, read `UI/Library_Modules/library_browse_route_swap.py:140-170` for when it mounts.
  - If the write is never recorded, check whether focus was really `None` when the worker finished. Print `screen.focused` right before `release.set()`.

- [ ] **Step 4: Implement**

  In `library_notes_controller.py`, make `_library_notes_active_region` start like this (the existing body stays below the new guard):

  ```python
      def _library_notes_active_region(
          self,
      ) -> Literal["navigator", "editor", "context", ""]:
          """Return the currently visible Notes operation-status region."""
          if self._file_notes_active():
              # TASK-34000.30 (follow-up a): Folder files keeps the Database
              # shell mounted and hidden with its view untouched (#3743), so no
              # Notes status region is on screen -- a transfer finishing here
              # must neither paint nor return focus into the hidden pane.
              return ""
  ```

- [ ] **Step 5: Run the REDs green, then the neighbours**

  ```zsh
  t "Tests/UI/test_library_note_editor_feedback_is_honest.py::test_no_notes_status_region_is_active_while_folder_files_owns_the_canvas" \
    "Tests/UI/test_library_note_export_responsiveness.py::test_an_export_finishing_under_folder_files_never_focuses_the_hidden_database_pane"
  t Tests/UI/test_library_note_editor_feedback_is_honest.py
  tn Tests/UI/test_library_note_export_responsiveness.py Tests/UI/test_library_multiselect_notes.py Tests/UI/test_library_note_import_flow.py
  tn Tests/UI/test_library_file_notes_workspace.py
  ```

  Expected: all pass. Compare any red in the last line with a dev run of the same node before calling it unrelated.

- [ ] **Step 6: Ratchet, ADR, census**

  - Raise the `library_notes_controller.py` row to the measured `wc -l` with the dated comment ("TASK-34000.30 follow-up (a): no Notes status region while Folder files owns the canvas"). Run `rat`; expected pass.
  - Run `adr`; expected `passed`. The controller is not pre-imported, so the number should not move; run it anyway (R1). If it fails, stop and report.
  - Census: run the new Pilot node 3/3 green with `t`. Append its node id under a `# TASK-34000.30 follow-up (a) (2026-12-03): …` comment. Add a `MINIMUM_FILES` block (expected 3110). Run `cen`.

- [ ] **Step 7: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/UI/Library_Modules/library_notes_controller.py \
    Tests/UI/test_library_note_editor_feedback_is_honest.py Tests/UI/test_library_note_export_responsiveness.py \
    Tests/Architecture/test_library_modules_size_ratchet.py scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py
  git commit -m "fix(library-notes): a transfer finishing under Folder files never focuses the hidden Database pane

  TASK-34000.30 follow-up (a): the active Notes status region ignored the
  source, so an export's origin return found the hidden, still-attached
  Export Markdown button and focused it.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 3: Follow-up (b) — keep an owed tree reload across a Folder files visit and pay it on return

Dossier §1.7. In `_run_owed_library_notes_tree_reload` (`library_notes_controller.py:1787-1799`), `self._tree_reload_owed = False` runs before the source check. A debt released while Folder files is shown is therefore erased. Nothing on the return path (`library_screen.py:21472-21546`) reloads either.

**Files:**
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_controller.py:1787-1799`
- Modify: `tldw_chatbook/UI/Screens/library_screen.py`, in `_return_to_library_database_notes` (`:21472-21546`), between the `try/except/else` that shows the Database shell and the line `receipt = self._notes_state.browse_return_receipt`
- Modify: the size-ratchet rows for both files
- Test: `Tests/UI/test_library_notes_riders_trash.py` (append; censused whole)
- Create: `Tests/UI/test_library_notes_folder_files_owed_reload.py`
- Modify: census files

**Interfaces:**
- Consumes: nothing from earlier tasks. Tasks 2 and 3 only share the file and the controller's ratchet row; re-measure the row.
- Produces: `LibraryNotesController._run_owed_library_notes_tree_reload()` keeps the debt unless it can run now (mounted, Notes row, Database source, not fenced). `LibraryScreen._return_to_library_database_notes()` calls it once the Database source is back.

- [ ] **Step 1: Write the unit RED** (append to `Tests/UI/test_library_notes_riders_trash.py`)

  ```python
  def test_an_owed_reload_released_under_folder_files_is_kept_until_library_notes_returns() -> (
      None
  ):
      """TASK-34000.30 follow-up (b): Folder files never erases the debt.

      A visit reload held back by a running Notes mutation is owed to the
      interlock's release; a release that lands while Folder files owns the
      canvas used to clear it without reloading, so the tree kept its
      pre-visit rows. RED on dev: the debt reads False after the first call.
      """
      from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
      from tldw_chatbook.UI.Library_Modules.screen_constants import (
          LIBRARY_NOTES_SOURCE_DATABASE,
          LIBRARY_NOTES_SOURCE_FILES,
      )

      loads: list[int] = []
      fake = SimpleNamespace(
          _tree_reload_owed=True,
          _library_notes_mutation_fenced=lambda: False,
          is_mounted=True,
          _library_selected_row_id=LIBRARY_ROW_BROWSE_NOTES,
          _notes_state=SimpleNamespace(source=LIBRARY_NOTES_SOURCE_FILES),
          _request_library_notes_tree_initial_load=lambda: loads.append(1),
      )

      LibraryNotesController._run_owed_library_notes_tree_reload(fake)
      assert fake._tree_reload_owed is True
      assert loads == []

      fake._notes_state.source = LIBRARY_NOTES_SOURCE_DATABASE
      LibraryNotesController._run_owed_library_notes_tree_reload(fake)
      assert fake._tree_reload_owed is False
      assert loads == [1]
  ```

- [ ] **Step 2: Write the Pilot RED** (create `Tests/UI/test_library_notes_folder_files_owed_reload.py`)

  ```python
  """An owed Notes tree reload survives a Folder files visit (TASK-34000.30).

  Follow-up (b) of the TASK-34000.30 re-verification: a visit refresh that a
  running Notes mutation held back is owed to the interlock's release. When
  that release lands while Folder files owns the canvas, the debt used to be
  cleared without a reload, so returning to Library notes showed the
  pre-visit tree. One boot of the production app on Library (the shared
  Folder files harness), unlinked Folder files, the real release and the real
  "Library notes" switch.
  """

  from __future__ import annotations

  import pytest
  from textual.widgets import Button

  import Tests.UI._optional_module_stubs  # noqa: F401
  from Tests.UI.test_library_file_notes_workspace import (
      _production_workspace_context,
      _wait_until,
  )
  from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
  from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
      LibraryFileNotesWorkspace,
  )

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


  async def test_returning_from_folder_files_pays_an_owed_tree_reload_once(
      monkeypatch,
  ) -> None:
      """RED on dev: the release erased the debt, so no reload ever runs."""
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with _production_workspace_context(workspace, size=(160, 45)) as pilot:
              screen = pilot.app.screen
              controller = screen._notes_controller
              assert screen._file_notes_active()
              # A visit refresh held back by a running Notes mutation ...
              screen._notes_state.mutation_in_flight = True
              controller._tree_reload_owed = True
              # ... and the mutation settles while Folder files owns the canvas.
              screen._release_library_notes_mutation()

              loads: list[int] = []
              real_load = screen._request_library_notes_tree_initial_load

              def counted_load() -> None:
                  loads.append(1)
                  real_load()

              monkeypatch.setattr(
                  screen, "_request_library_notes_tree_initial_load", counted_load
              )
              epoch_before = screen._notes_state.tree_topology_epoch
              screen.query_one("#library-notes-source-database", Button).press()
              await _wait_until(
                  pilot,
                  lambda: screen._notes_state.source == "database" and bool(loads),
                  "returning to Library notes never paid the owed tree reload",
              )
              await pilot.pause()
              assert loads == [1]
              assert controller._tree_reload_owed is False
              assert screen._notes_state.tree_topology_epoch > epoch_before
              # Guard: the reload runs after the Database focus restore, and it
              # must not leave focus pruned to nothing.
              await _wait_until(
                  pilot,
                  lambda: screen.focused is not None
                  and screen.focused in screen.focus_chain,
                  f"the paid reload left focus nowhere: {screen.focused!r}",
              )
      finally:
          await workspace.shutdown()
          replica.close()
  ```

- [ ] **Step 3: Run both REDs**

  ```zsh
  t "Tests/UI/test_library_notes_riders_trash.py::test_an_owed_reload_released_under_folder_files_is_kept_until_library_notes_returns" \
    Tests/UI/test_library_notes_folder_files_owed_reload.py
  ```

  Expected failures:
  - the unit test: `assert False is True`;
  - the Pilot: `AssertionError: returning to Library notes never paid the owed tree reload`.

- [ ] **Step 4: Implement the controller half** (replace the body of `_run_owed_library_notes_tree_reload`)

  ```python
      def _run_owed_library_notes_tree_reload(self) -> None:
          """Run the full tree reload a held-back visit refresh still owes.

          TASK-34000.30 (follow-up b): the debt is kept, never dropped, while
          the reload cannot run here -- Folder files owns the canvas, another
          rail row is selected or the screen is not mounted. Returning to
          Library notes pays it (``LibraryScreen._return_to_library_database_
          notes``); any full reload clears it.
          """
          if not getattr(self, "_tree_reload_owed", False):
              return
          if self._library_notes_mutation_fenced():
              return
          if not (
              self.is_mounted
              and self._library_selected_row_id == LIBRARY_ROW_BROWSE_NOTES
              and self._notes_state.source == LIBRARY_NOTES_SOURCE_DATABASE
          ):
              return
          self._tree_reload_owed = False
          self._request_library_notes_tree_initial_load()
  ```

- [ ] **Step 5: Implement the screen half**

  In `LibraryScreen._return_to_library_database_notes`, insert right before `receipt = self._notes_state.browse_return_receipt`. It goes inside the `try:` block, at the same indent as that line:

  ```python
              # TASK-34000.30 (follow-up b): a reload owed while Folder files
              # had the canvas is paid on the way back; its epoch bump makes the
              # browse receipt below reload its ranges instead of replaying them.
              self._notes_controller._run_owed_library_notes_tree_reload()
  ```

- [ ] **Step 6: Run green, then the neighbours**

  ```zsh
  t "Tests/UI/test_library_notes_riders_trash.py::test_an_owed_reload_released_under_folder_files_is_kept_until_library_notes_returns" \
    Tests/UI/test_library_notes_folder_files_owed_reload.py
  tn Tests/UI/test_library_notes_riders_trash.py Tests/UI/test_library_notes_trash_during_import.py Tests/UI/test_library_notes_deferred_visit_reload.py
  tn Tests/UI/test_library_notes_wave_file_notes.py Tests/UI/test_library_notes_files_sync_journey.py
  ```

  The browse receipt must still land after the reload. `Tests/UI/test_library_file_notes_workspace.py` holds the `test_database_source_return_*` nodes, so run that file whole (`tn`) and compare any red with dev.

- [ ] **Step 7: Ratchets, ADR, census, commit**

  - Raise the `library_notes_controller.py` row and the `library_screen.py` row (lines only; methods unchanged) to the measured values with the dated comment. Run `rat`.
  - Run `adr`.
  - Census the new file whole after a 3/3 green run (expected `MINIMUM_FILES = 3111`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/UI/Library_Modules/library_notes_controller.py tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_library_notes_riders_trash.py Tests/UI/test_library_notes_folder_files_owed_reload.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py \
    scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py
  git commit -m "fix(library-notes): keep an owed tree reload across a Folder files visit and pay it on return

  TASK-34000.30 follow-up (b): the release cleared the debt before checking
  the source, so a reload owed while Folder files owned the canvas was lost.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 4: N-19 — Receipts say when history could not be read, cover every folder, and re-read on activation (AC#1, AC#2)

Dossier §1.1, §2 (AC#1, AC#2), §3 (N-19). `refresh_receipts` (`library_notes_sync_controller.py:978-1016`) has three defects:
- it reads only `self._state.roots` (one page);
- it logs and skips a raising read, then publishes the empty tuple, which the roots canvas paints as "No writes yet." (`library_notes_sync_roots_canvas.py:122-128`);
- nothing re-reads Receipts when a root changes while the list is open.

There is also a fourth defect, found while proving Review Focus 4. `_open_library_notes_sync_roots` (`library_screen.py:26698-26730`) composes the list before it awaits the first read, so "No writes yet." is painted until that read returns. AC#1 forbids that before every history was read. A `write_receipts_read` flag makes the section say "Reading sync history…" until the first read finishes.

Existing tests whose runtime fake has no `write_receipts` now paint the failure line and Retry: the `AttributeError` is caught and counted. These are `test_library_shell.py:34296` and `test_library_notes_add_from_files_reopens_on_chooser.py`. Step 9 runs both.

**Files:**
- Modify: `tldw_chatbook/Library/library_notes_lasting_sync_state.py:668-756` (`LibraryNotesLastingSyncSnapshot`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py:978-1016` (`refresh_receipts`) and `:1081-1087` (the chooser snapshot built in the method that keeps `write_receipts=self._state.write_receipts`)
- Modify: `tldw_chatbook/Widgets/Library/library_notes_sync_roots_canvas.py:22-38` (messages), `:115-134` (Receipts block), `:259-275` (`_button_pressed`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_sync_attention.py:335-363` (+ a new helper)
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_controller.py`: a new handler after `handle_library_notes_lasting_root_page` (`:6771-6777`), and one role row in the `_library_notes_role_target` table (`:2254`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` in three places:
  - a new delegator after `handle_library_notes_lasting_root_page` (`:26828-26832`);
  - one row in `_library_notes_semantic_role`'s `direct_roles` (`:5199`);
  - two lines in `refresh_notes_sync_runtime` (`:9225`)
- Modify: `Tests/UI/Library_Modules/test_library_notes_sync_attention_listener.py:154-197` (that fake gains `run_worker` and `refresh_receipts`)
- Create: `Tests/UI/test_library_notes_sync_receipts_honest.py`
- Modify: ratchet rows (`library_notes_sync_controller.py`, `library_notes_controller.py`, `library_screen.py` lines **and methods 1316 -> 1317**), census files
- Modify: `Docs/User_Guide/library/notes.md` (the "**Receipts**, under the root list, …" paragraph, `:898-902`)

**Interfaces:**
- Produces:
  - `LibraryNotesLastingSyncSnapshot.write_receipts_unreadable: int = 0` and `write_receipts_read: bool = False`;
  - `LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested(Message)` (no fields);
  - `library_notes_sync_attention.schedule_manage_sync_folders_receipts(host: Any) -> bool`. It schedules `partial(controller.refresh_receipts)` (a callable, never a coroutine object) on `host.run_worker(..., exclusive=True, group="library_notes_sync_receipts")`;
  - `LibraryNotesController.handle_library_notes_sync_receipts_retry(event)` and the screen delegator of the same name;
  - semantic role `"lasting-receipts-retry"` ↔ `#notes-sync-receipts-retry`.
- Task 5 also edits `library_notes_sync_controller.py` and the snapshot module. Keep these edits confined to the lines named.

- [ ] **Step 1: Write the REDs** (create `Tests/UI/test_library_notes_sync_receipts_honest.py`)

  ```python
  """Receipts say when sync history could not be read (TASK-34000.30, N-19).

  Review notes-library-ux-review-2026-10-02, N-19: Manage sync folders ▸
  Receipts read "No writes yet." when a folder's write history could not be
  read (the runtime refuses while sync admission is still closed, just after
  launch), read only the roots on the visible page, and were never re-read
  while the list stayed open. Controller cases drive the real
  ``LibraryNotesSyncController`` over the recording runtime port; canvas
  cases paint the real roots canvas with the production stylesheet; the
  Retry case boots the real Library screen.
  """

  from __future__ import annotations

  import asyncio
  from dataclasses import replace
  from types import SimpleNamespace

  import pytest
  from textual.widgets import Button

  from Tests.UI.Library_Modules.test_library_notes_sync_controller import (
      _ImportController,
      _Runtime,
  )
  from Tests.UI.app_factory import _build_test_app
  from Tests.UI.test_library_notes_w4_sync_roots import _Host, _frame
  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _seed_conversations,
      _two_conversations,
      _two_notes,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )
  from tldw_chatbook.Library.library_notes_lasting_sync_state import (
      LastingSyncRootRow,
      initial_lasting_sync_snapshot,
  )
  from tldw_chatbook.Library.library_shell_state import LIBRARY_ROW_BROWSE_NOTES
  from tldw_chatbook.Notes.notes_sync_runtime import (
      NotesSyncRootRuntimeSnapshot,
      NotesSyncRuntimeSnapshot,
      RuntimeWriteReceipt,
  )
  from tldw_chatbook.UI.Library_Modules import library_notes_sync_attention as attention
  from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
      _ROOT_PAGE_SIZE,
      LibraryNotesSyncController,
  )
  from tldw_chatbook.Widgets.Library.library_notes_sync_roots_canvas import (
      LibraryNotesSyncRootsCanvas,
  )

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

  COMPLETED_AT = 1_757_780_000_000_000_000
  NOT_ADMITTED = "notes_sync_cutover_not_admitted"


  def _sam() -> RuntimeWriteReceipt:
      return RuntimeWriteReceipt(
          "operation-1", "update_file", COMPLETED_AT, "People/Sam.md", "Sam"
      )


  def _controller(root_ids, write_receipts) -> LibraryNotesSyncController:
      runtime = _Runtime()
      roots = tuple(
          NotesSyncRootRuntimeSnapshot(root_id, "up_to_date", "sync_now")
          for root_id in root_ids
      )
      runtime.snapshot = lambda: NotesSyncRuntimeSnapshot("active", "sync_now", roots)
      runtime.write_receipts = write_receipts
      return LibraryNotesSyncController(
          runtime=runtime, import_controller=_ImportController()
      )


  def _painted(app) -> str:
      return " ".join(_frame(app).split())


  async def test_an_unreadable_history_never_paints_no_writes_yet() -> None:
      """AC#1. RED on dev: the empty copy paints over the refused read."""

      async def write_receipts(root_id: str, *, limit: int = 20):
          if root_id == "root-1":
              raise RuntimeError(NOT_ADMITTED)
          return ()

      controller = _controller(("root-1", "root-2"), write_receipts)
      await controller.refresh_receipts()
      app = _Host(controller.snapshot)
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          painted = _painted(app)
          assert "No writes yet" not in painted
          assert "Couldn't read sync history for 1 folder." in painted
          retry = app.query_one("#notes-sync-receipts-retry", Button)
          assert retry.display and not retry.disabled and retry.focusable


  async def test_no_writes_yet_only_when_every_history_was_read() -> None:
      """AC#1: the empty copy is the all-read case; before any read the section
      says it is reading; two failures say "folders". RED on dev: TypeError
      for the missing ``write_receipts_read`` field (capability-absent)."""
      row = LastingSyncRootRow(
          "root-1", "Vault", "up_to_date", "sync_now", "✓ Up to date", "Check changes"
      )
      unread = replace(
          initial_lasting_sync_snapshot(lasting_available=True),
          phase="roots",
          roots=(row,),
      )
      read = replace(unread, write_receipts_read=True)
      app = _Host(unread)
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          painted = _painted(app)
          assert "Reading sync history…" in painted
          assert "No writes yet" not in painted
      app = _Host(read)
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          assert "No writes yet" in _painted(app)
          assert not app.query("#notes-sync-receipts-retry")
      app = _Host(replace(read, write_receipts_unreadable=2))
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          painted = _painted(app)
          assert "Couldn't read sync history for 2 folders." in painted
          assert "No writes yet" not in painted


  class _RetryHost(_Host):
      def __init__(self, snapshot) -> None:
          super().__init__(snapshot)
          self.retries = 0

      def on_library_notes_sync_roots_canvas_receipts_retry_requested(
          self, message: LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested
      ) -> None:
          self.retries += 1


  async def test_retry_asks_for_a_receipts_reread() -> None:
      """AC#1: Retry is a real control that posts its own message."""
      snapshot = replace(
          initial_lasting_sync_snapshot(lasting_available=True),
          phase="roots",
          write_receipts_unreadable=1,
      )
      app = _RetryHost(snapshot)
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          app.query_one("#notes-sync-receipts-retry", Button).press()
          await pilot.pause()
          assert app.retries == 1


  async def test_receipts_cover_roots_beyond_the_first_page() -> None:
      """AC#2. RED on dev: only the visible page of roots was read."""
      tail = f"root-{_ROOT_PAGE_SIZE + 4}"

      async def write_receipts(root_id: str, *, limit: int = 20):
          if root_id == tail:
              return (
                  RuntimeWriteReceipt(
                      "operation-tail", "update_file", COMPLETED_AT, "Tail.md", "Tail"
                  ),
              )
          return ()

      controller = _controller(
          tuple(f"root-{index}" for index in range(_ROOT_PAGE_SIZE + 5)),
          write_receipts,
      )
      assert len(controller.snapshot.roots) == _ROOT_PAGE_SIZE
      await controller.refresh_receipts()
      assert controller.snapshot.root_page == 1
      assert [r.relative_path for r in controller.snapshot.write_receipts] == ["Tail.md"]
      assert controller.snapshot.write_receipts_unreadable == 0


  async def test_a_root_turning_active_rereads_receipts_while_the_list_is_open() -> None:
      """AC#2. RED on dev: only the rows were re-projected; no re-read ran."""
      state = {"runtime": "starting", "admitted": False}
      runtime = _Runtime()
      root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
      runtime.snapshot = lambda: NotesSyncRuntimeSnapshot(
          state["runtime"], "sync_now", (root,)
      )

      async def write_receipts(root_id: str, *, limit: int = 20):
          if not state["admitted"]:
              raise RuntimeError(NOT_ADMITTED)
          return (_sam(),)

      runtime.write_receipts = write_receipts
      controller = LibraryNotesSyncController(
          runtime=runtime, import_controller=_ImportController()
      )
      await controller.refresh_receipts()
      assert controller.snapshot.write_receipts_unreadable == 1

      workers: list[tuple[object, dict]] = []
      host = SimpleNamespace(
          _library_notes_view="lasting_roots",
          _library_notes_sync_controller=controller,
          run_worker=lambda work, **kwargs: workers.append((work, kwargs)),
      )
      state.update(runtime="active", admitted=True)
      assert attention.refresh_manage_sync_folders_rows(host) is True
      assert [kwargs for _, kwargs in workers] == [
          {"exclusive": True, "group": "library_notes_sync_receipts"}
      ]
      work = workers[0][0]
      # A callable, never a coroutine object: an exclusive worker superseded
      # before it starts would leave a never-awaited coroutine
      # (``schedule_library_notes_sync_attention``'s own rule).
      assert callable(work) and not asyncio.iscoroutine(work)
      await work()
      assert controller.snapshot.write_receipts_unreadable == 0
      assert [r.relative_path for r in controller.snapshot.write_receipts] == [
          "People/Sam.md"
      ]


  def _shows_no_writes_yet(snapshot) -> bool:
      """Whether a roots-canvas composition of ``snapshot`` paints the empty copy."""
      return bool(
          getattr(snapshot, "write_receipts_read", True)
          and not getattr(snapshot, "write_receipts_unreadable", 0)
          and not snapshot.write_receipts
      )


  async def test_retry_rereads_a_history_that_could_not_be_read(monkeypatch) -> None:
      """AC#1 (+ Review Focus 4) on the real Library screen.

      A Retry while the runtime still refuses keeps the failure line and
      focus on Retry; a Retry after admission opens paints the receipt and
      lands focus on the list's ‹ Notes. "No writes yet" is never composed:
      every composition of the roots canvas -- its first mount and every
      ``sync_state`` recompose -- is recorded from before the list opens, so
      a frame that flashed and was replaced still fails the test (the
      TASK-41601 rule for "never" claims). RED on dev: no Retry mounts.
      """
      composed: list[object] = []
      real_compose = LibraryNotesSyncRootsCanvas.compose

      def recording_compose(canvas):
          composed.append(canvas.snapshot)
          return real_compose(canvas)

      monkeypatch.setattr(LibraryNotesSyncRootsCanvas, "compose", recording_compose)
      state = {"admitted": False, "reads": 0}

      async def write_receipts(root_id: str, *, limit: int = 20):
          state["reads"] += 1
          if not state["admitted"]:
              raise RuntimeError(NOT_ADMITTED)
          return (_sam(),)

      async def abandon_setup(_root_id: str) -> None:
          return None

      app = _build_test_app()
      _seed_conversations(app, _two_conversations(), notes=_two_notes())
      root = NotesSyncRootRuntimeSnapshot("root-1", "up_to_date", "sync_now")
      app.notes_sync_runtime_owner = SimpleNamespace(
          snapshot=lambda: NotesSyncRuntimeSnapshot("active", "sync_now", (root,)),
          abandon_setup=abandon_setup,
          write_receipts=write_receipts,
      )
      host = LibraryProductionCSSHarness(app)
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          screen.query_one(f"#library-row-{LIBRARY_ROW_BROWSE_NOTES}").press()
          await _wait_for_selector(screen, pilot, "#library-notes-manage-sync-folders")
          screen.query_one("#library-notes-manage-sync-folders", Button).press()
          retry = await _wait_for_selector(screen, pilot, "#notes-sync-receipts-retry")
          painted = " ".join(_frame(host).split())
          assert "Couldn't read sync history for 1 folder." in painted
          assert "No writes yet" not in painted

          # Still refused: the line stays and focus stays on Retry.
          retry.focus()
          await pilot.pause()
          reads = state["reads"]
          retry.press()
          await _wait_for_condition(
              pilot,
              lambda: state["reads"] > reads,
              message="Retry never re-read the history",
          )
          await pilot.pause()
          painted = " ".join(_frame(host).split())
          assert "Couldn't read sync history for 1 folder." in painted
          assert "No writes yet" not in painted
          assert getattr(screen.focused, "id", None) == "notes-sync-receipts-retry"

          # Admission opens: the next Retry paints the receipt.
          state["admitted"] = True
          screen.query_one("#notes-sync-receipts-retry", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: "Wrote note to file" in _frame(host)
              and not screen.query("#notes-sync-receipts-retry"),
              message="Retry after admission never painted the receipt",
          )
          await pilot.pause()
          painted = " ".join(_frame(host).split())
          assert "Couldn't read sync history" not in painted
          assert "No writes yet" not in painted
          assert getattr(screen.focused, "id", None) == "notes-sync-roots-back"
          assert composed, "the roots canvas was never composed"
          flashed = [snapshot for snapshot in composed if _shows_no_writes_yet(snapshot)]
          assert flashed == [], (
              f"'No writes yet' was composed {len(flashed)} time(s) "
              f"out of {len(composed)} compositions"
          )
  ```

  `_shows_no_writes_yet` reads the new fields with `getattr` defaults on purpose. On dev the field is absent, so the first composition (before the read) counts as a flash, which is exactly the dev defect. The test fails earlier on dev anyway: no Retry mounts.

- [ ] **Step 2: Run the REDs and read each reason**

  ```zsh
  t Tests/UI/test_library_notes_sync_receipts_honest.py
  ```

  Expected failures:

  | Test | Expected failure |
  |---|---|
  | `test_an_unreadable_history_never_paints_no_writes_yet` | `'No writes yet' not in …` |
  | `test_no_writes_yet_only_when_every_history_was_read` | `TypeError` from `replace(..., write_receipts_read=True)` (capability-absent: the field is missing) |
  | `test_retry_asks_for_a_receipts_reread` | `TypeError` from `replace(..., write_receipts_unreadable=1)` (same) |
  | `test_receipts_cover_roots_beyond_the_first_page` | `[] == ['Tail.md']` |
  | `test_a_root_turning_active_rereads_receipts_while_the_list_is_open` | `AttributeError` on `write_receipts_unreadable` |
  | `test_retry_rereads_a_history_that_could_not_be_read` | the `#notes-sync-receipts-retry` wait times out |

  If the screen test instead dies at setup (`RecoveryRequired`), check the `bootstrap_profile` marker is present.

- [ ] **Step 3: Snapshot field** (`library_notes_lasting_sync_state.py`)

  Add as the **last** field of `LibraryNotesLastingSyncSnapshot` (after `back_label` and its docstring):

  ```python
      write_receipts_unreadable: int = 0
      """TASK-34000.30 (N-19): how many sync folders' write history could not be
      read at the last Receipts refresh. Receipts says so and offers Retry, and
      its "No writes yet" copy is shown only when this is zero."""
      write_receipts_read: bool = False
      """TASK-34000.30 (N-19): whether Receipts has been read at least once.
      Until then the section says it is reading -- "No writes yet" claims a
      read that has not happened (the list composes before its first read)."""
  ```

  In `__post_init__`, after the `len(self.write_receipts) > 20` check:

  ```python
          if (
              type(self.write_receipts_unreadable) is not int
              or self.write_receipts_unreadable < 0
          ):
              raise ValueError("write_receipts_unreadable must be a non-negative integer")
          if type(self.write_receipts_read) is not bool:
              raise TypeError("write_receipts_read must be a boolean")
  ```

- [ ] **Step 4: Controller** (`library_notes_sync_controller.py`)

  Replace `refresh_receipts` with:

  ```python
      async def refresh_receipts(self) -> None:
          """Project the newest completed writes across every sync folder.

          task-32534 AC#3: lasting sync writes to disk and into notes on its
          own schedule; before this the only trace was the file itself.
          TASK-34000.30 (N-19): every root, not the visible page, and a root
          whose history cannot be read is counted -- never shown as "no
          writes" (``write_receipts_unreadable``).
          """

          collected: list[tuple[int, LastingSyncWriteReceipt]] = []
          unreadable = 0
          for row in self._all_roots:
              try:
                  receipts = await self._runtime.write_receipts(row.root_id)
              except Exception as error:  # noqa: BLE001 - bounded, metadata only
                  # Fix round 1: one root that cannot answer used to abort the
                  # loop and blank every other root's receipts.
                  unreadable += 1
                  logger.warning(
                      "notes sync receipts unavailable for one root; error_type={}",
                      type(error).__name__,
                  )
                  continue
              for receipt in receipts:
                  collected.append(
                      (
                          receipt.completed_at,
                          LastingSyncWriteReceipt(
                              datetime.fromtimestamp(
                                  receipt.completed_at / 1e9
                              ).strftime("%Y-%m-%d %H:%M"),
                              _RECEIPT_EFFECTS.get(receipt.kind, "Synced"),
                              receipt.relative_path,
                              receipt.note_title,
                          ),
                      )
                  )
          collected.sort(key=lambda entry: entry[0], reverse=True)
          self._state = replace(
              self._state,
              write_receipts=tuple(receipt for _, receipt in collected[:20]),
              write_receipts_unreadable=unreadable,
              write_receipts_read=True,
          )
          self._publish()
  ```

  In the chooser-reset method (the `replace(initial_lasting_sync_snapshot(...), roots=…, write_receipts=self._state.write_receipts,)` call at `:1081-1087`), add after `write_receipts=self._state.write_receipts,`:

  ```python
              write_receipts_unreadable=self._state.write_receipts_unreadable,
              write_receipts_read=self._state.write_receipts_read,
  ```

- [ ] **Step 5: Canvas** (`library_notes_sync_roots_canvas.py`)

  Add the message after `BackRequested`:

  ```python
      class ReceiptsRetryRequested(Message):
          """TASK-34000.30 (N-19): re-read every sync folder's write history."""
  ```

  Replace the empty-state block (`if not self.snapshot.write_receipts: yield Static("No writes yet. …")`) with:

  ```python
              # TASK-34000.30 (N-19): a history that could not be read is said
              # to be unreadable, with a way to read it again; "No writes yet"
              # is the case where every folder's history WAS read, and before
              # the first read the section says it is reading.
              unreadable = self.snapshot.write_receipts_unreadable
              if unreadable:
                  yield Static(
                      f"Couldn't read sync history for {unreadable} "
                      f"{'folder' if unreadable == 1 else 'folders'}.",
                      id="notes-sync-receipts-unreadable",
                      classes="library-disabled-reason",
                      markup=False,
                  )
                  yield Button(
                      "Retry",
                      id="notes-sync-receipts-retry",
                      classes="library-canvas-action",
                      compact=True,
                  )
              elif not self.snapshot.write_receipts and not self.snapshot.write_receipts_read:
                  yield Static(
                      "Reading sync history…",
                      id="notes-sync-receipts-reading",
                      classes="destination-purpose",
                      markup=False,
                  )
              elif not self.snapshot.write_receipts:
                  yield Static(
                      "No writes yet. Sync writes are listed here when you open this list.",
                      id="notes-sync-receipts-empty",
                      classes="destination-purpose",
                      markup=False,
                  )
  ```

  In `_button_pressed`, after the `notes-sync-roots-page-next` branch:

  ```python
          if button_id == "notes-sync-receipts-retry":
              self.post_message(self.ReceiptsRetryRequested())
              return
  ```

- [ ] **Step 6: The re-read seam** (`library_notes_sync_attention.py`)

  Add this function above `refresh_manage_sync_folders_rows`:

  ```python
  def schedule_manage_sync_folders_receipts(host: Any) -> bool:
      """Re-read Receipts in a worker while Manage sync folders is showing.

      TASK-34000.30 (N-19, AC#2): Receipts were read once, when the list
      opened, so a folder whose history became readable while the list stayed
      open kept its failure (or its silence) until the list was opened again.

      Args:
          host: The Notes controller; it carries the view and the worker seam.

      Returns:
          Whether a re-read was scheduled.
      """

      controller = getattr(host, "_library_notes_sync_controller", None)
      if (
          controller is None
          or getattr(host, "_library_notes_view", "") != "lasting_roots"
      ):
          return False
      # A callable, not a coroutine object -- the rule
      # ``schedule_library_notes_sync_attention`` below already states: an
      # exclusive worker superseded before it starts would otherwise leave a
      # coroutine that is never awaited. Textual unwraps the ``partial``.
      host.run_worker(
          partial(controller.refresh_receipts),
          exclusive=True,
          group="library_notes_sync_receipts",
      )
      return True
  ```

  `partial` is already imported in this module (its `schedule_library_notes_sync_attention`, `:403-420`, uses it).

  In `refresh_manage_sync_folders_rows`, replace the final `controller.refresh_roots()` / `return True` with:

  ```python
      controller.refresh_roots()
      # TASK-34000.30 (N-19, AC#2): a row that changed may be a folder whose
      # history is now readable. Receipts never change the rows, so this
      # re-read's own publication finds them unchanged and stops here.
      schedule_manage_sync_folders_receipts(host)
      return True
  ```

  Add `schedule_manage_sync_folders_receipts` to the module's `__all__` if it has one.

- [ ] **Step 7: Wire Retry, the role, and the runtime-settled re-read**

  Controller (`library_notes_controller.py`), right after `handle_library_notes_lasting_root_page`:

  ```python
      @on(LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested)
      def handle_library_notes_sync_receipts_retry(
          self, event: LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested
      ) -> None:
          """Re-read every sync folder's write history (TASK-34000.30 N-19)."""
          event.stop()
          notes_sync_attention.schedule_manage_sync_folders_receipts(self)
  ```

  Controller role table (`_library_notes_role_target`'s dict, next to `"lasting-roots-back": "#notes-sync-roots-back",`):

  ```python
              "lasting-receipts-retry": "#notes-sync-receipts-retry",  # TASK-34000.30
  ```

  Screen (`library_screen.py`), right after the `handle_library_notes_lasting_root_page` delegator:

  ```python
      @on(LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested)
      def handle_library_notes_sync_receipts_retry(
          self, event: LibraryNotesSyncRootsCanvas.ReceiptsRetryRequested
      ) -> None:
          return self._notes_controller.handle_library_notes_sync_receipts_retry(event)
  ```

  Screen `direct_roles` (next to `"notes-sync-roots-back": "lasting-roots-back",`):

  ```python
              "notes-sync-receipts-retry": "lasting-receipts-retry",  # TASK-34000.30
  ```

  Screen `refresh_notes_sync_runtime`, right after `self._library_notes_sync_controller.refresh_roots()`:

  ```python
          # TASK-34000.30 (N-19, AC#2): a runtime that settles while Manage sync
          # folders is open re-reads Receipts there.
          notes_sync_attention.schedule_manage_sync_folders_receipts(self._notes_controller)
  ```

  (`notes_sync_attention` is already imported in both files: module-level imports at `library_notes_controller.py:634` and `library_screen.py:511`.)

- [ ] **Step 8: Update the attention-listener fake**

  `Tests/UI/Library_Modules/test_library_notes_sync_attention_listener.py::test_manage_sync_folders_rows_follow_a_publication_and_publish_only_a_change` would now raise, because its `SimpleNamespace` host has no `run_worker`. Make two changes:
  - Give `_SyncController` an `async def refresh_receipts(self) -> None: self.receipt_reads += 1` (init `self.receipt_reads = 0`).
  - Give the `changed` host `run_worker=lambda work, **kwargs: scheduled.append((work, kwargs))`, where `scheduled: list = []` is declared before the host.

  Then, for the changed case:
  - assert `[kwargs for _, kwargs in scheduled] == [{"exclusive": True, "group": "library_notes_sync_receipts"}]`;
  - assert `callable(scheduled[0][0]) and not asyncio.iscoroutine(scheduled[0][0])`;
  - `await scheduled[0][0]()` and assert `changed.receipt_reads == 1`. The test is synchronous today; make it `async def` with `@pytest.mark.asyncio` if the file does not set an asyncio `pytestmark`.

  The unchanged and elsewhere cases give their hosts a recording `run_worker` too, and assert nothing was scheduled.

- [ ] **Step 9: Run green and the neighbours**

  ```zsh
  t Tests/UI/test_library_notes_sync_receipts_honest.py
  t Tests/UI/Library_Modules/test_library_notes_sync_attention_listener.py
  tn Tests/UI/Library_Modules/test_library_notes_sync_controller.py Tests/UI/test_library_notes_w4_sync_roots.py \
     Tests/UI/test_library_notes_lasting_sync_flow.py Tests/UI/test_library_notes_sync_attention.py \
     Tests/UI/test_library_notes_add_from_files_reopens_on_chooser.py Tests/UI/test_library_sync_preparation.py
  tn Tests/Library/test_library_notes_lasting_sync_state.py Tests/Widgets/Library
  t "Tests/UI/test_library_shell.py::test_escape_from_create_and_add_from_files_lands_on_the_blank_notes_page"
  ```

  That last node's runtime fake (`test_library_shell.py:34296`) has no `write_receipts`, so its Manage sync folders now paints the failure line and Retry. Its claim (where Escape and ‹ Notes land) must still hold.
  - `test_library_shell.py` is red-heavy locally. Run the node on a detached dev worktree too, and compare by test id before calling any red shared.
  - The same applies to `test_library_notes_add_from_files_reopens_on_chooser.py`, already in the `tn` line above.

  Negative control for the Retry test:
  1. Make the controller handler's body `return` right after `event.stop()`.
  2. Run `test_retry_rereads_a_history_that_could_not_be_read`. It must fail at "Retry never re-read the history".
  3. Restore the body with Edit, never `git checkout`.

  If `refresh_notes_sync_runtime` or the attention listener re-reads in the background before the press, that test would no longer prove Retry. Report that rather than loosening the test.

- [ ] **Step 10: User Guide** (`Docs/User_Guide/library/notes.md`, the Receipts paragraph)

  After "… for a file you edited on disk (task-32534).", add:

  ```markdown
  Receipts read every connected folder, not only the page of folders on
  screen. When a folder's history cannot be read — for example in the moments
  after launch, before sync is ready — the section says "Couldn't read sync
  history for N folder(s)." with a **Retry** button instead of claiming
  nothing was written; "No writes yet." means every folder's history was read
  and none had a write. Until the first read finishes, the section says
  "Reading sync history…". It reads again on its own when a folder becomes
  active while the list is open.
  ```

- [ ] **Step 11: Ratchets, ADR, markup, census, commit**

  - Raise three rows to the measured values with the dated comment:
    - `library_notes_sync_controller.py`;
    - `library_notes_controller.py`;
    - `library_screen.py`, lines **and** methods 1316 -> 1317 ("the Receipts Retry delegator").
  - Run `rat`, `adr`, `$PY scripts/check_markup_interpolation.py`.
  - Census the new file whole after 3/3 green (expected `MINIMUM_FILES = 3112`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_notes_lasting_sync_state.py \
    tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py tldw_chatbook/UI/Library_Modules/library_notes_sync_attention.py \
    tldw_chatbook/UI/Library_Modules/library_notes_controller.py tldw_chatbook/UI/Screens/library_screen.py \
    tldw_chatbook/Widgets/Library/library_notes_sync_roots_canvas.py \
    Tests/UI/test_library_notes_sync_receipts_honest.py Tests/UI/Library_Modules/test_library_notes_sync_attention_listener.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py \
    scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py Docs/User_Guide/library/notes.md
  git commit -m "fix(library-notes-sync): Receipts say when history could not be read, cover every folder, re-read on activation

  TASK-34000.30 N-19 (AC#1, AC#2): a refused history read is counted and
  shown with a Retry; 'No writes yet' only when every read succeeded; every
  root is read, not the visible page; a row change or a settled runtime
  re-reads Receipts while Manage sync folders is open.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 5: N-35 — readable comparison times, plain failure copy, and the activation-gated history line (AC#4, AC#5, AC#6)

Dossier §1.3, §2 (AC#4-#6), §3 (N-35). It must run after Task 4: both touch `library_notes_sync_controller.py` and the lasting-sync state module.

**Files:**
- Modify: `tldw_chatbook/Library/library_notes_lasting_sync_state.py`:
  - imports (`:8`);
  - `LastingSyncReview` (`:350-440`);
  - new helpers near `check_failure_line`;
  - `check_failure_line` (`:1382-1397`) and `check_failure_row` (`:1400-1415`);
  - `__all__` (`:1515`).
- Modify: `tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py`:
  - `_history_disabled_reason` (`:344-357`);
  - the review/receipt history buttons (`:1132-1153`, `:1165-1187`);
  - the in-place update (`:1349-1362`);
  - `_comparison_summary` (`:855-879`);
  - the history row (`:1020-1023`).
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py`, `activate_root`'s state replace (`:2409-2428`)
- Modify pins:
  - `Tests/UI/Library_Modules/test_library_notes_sync_controller.py:981-983`;
  - `Tests/UI/test_library_notes_add_from_files_reopens_on_chooser.py:386` (censused).
- Test: `Tests/Library/test_library_notes_lasting_sync_state.py` (append)
- Create: `Tests/UI/test_library_notes_sync_comparison_copy.py`
- Modify: ratchet row (`library_notes_sync_controller.py`), census, `Docs/User_Guide/library/notes.md` (`:837-843`, `:865-871`, and the comparison sentence near `:806-808`)

**Interfaces:**
- Produces, in `library_notes_lasting_sync_state`:
  - `parse_sync_timestamp(value: str | None) -> datetime | None`;
  - `local_minute_label(moment: datetime, *, tz: tzinfo | None = None) -> str`;
  - `comparison_time_lines(comparison: ConflictComparison, *, tz: tzinfo | None = None) -> tuple[str, str]`;
  - `LastingSyncReview.activated: bool = False`;
  - `LastingSyncReview.history_reachable` (property, `bool`).

- [ ] **Step 1: Write the pure REDs** (append to `Tests/Library/test_library_notes_lasting_sync_state.py`)

  ```python
  # --- TASK-34000.30 (N-35) -------------------------------------------------
  # Imports go with the file's own imports at the top, not here:
  #   from datetime import UTC, datetime, timedelta, timezone
  #   from tldw_chatbook.Notes.notes_sync_conflicts import ConflictComparison

  _PLUS_TWO = timezone(timedelta(hours=2))


  def _comparison(note_updated_at, file_modified_ns) -> ConflictComparison:
      return ConflictComparison(
          binding_id="bind-1",
          note_title="Note",
          relative_path="note.md",
          note_version=2,
          note_updated_at=note_updated_at,
          file_modified_ns=file_modified_ns,
          note_character_count=74,
          note_line_count=8,
          file_character_count=75,
          file_line_count=8,
          diff="",
          input_elided=False,
          output_elided=False,
      )


  def test_comparison_times_read_as_local_minutes_and_name_the_newer_side() -> None:
      """AC#4: one local "YYYY-MM-DD HH:MM" form both sides, the newer marked.

      The review's own pair: 1791012703718513183 ns is
      2026-10-03T07:31:43.718513Z, five seconds after the note's 07:31:38.164
      UTC. Both read 09:31 at +02:00, and the FILE is still named newer --
      the case a minute-only comparison would get wrong.
      """
      note, file = lasting_state.comparison_time_lines(
          _comparison("2026-10-03T07:31:38.164000+00:00", 1791012703718513183),
          tz=_PLUS_TWO,
      )
      assert note == "updated 2026-10-03 09:31"
      assert file == "modified 2026-10-03 09:31 (newer)"


  def test_comparison_times_cover_a_tie_and_an_unknown_note_time() -> None:
      """AC#4: a tie names neither side newer; an unknown time marks nothing."""
      same = datetime(2026, 10, 3, 7, 31, 38, 164000, tzinfo=UTC)
      ns = int(same.timestamp()) * 1_000_000_000 + 164_000_000
      assert lasting_state.comparison_time_lines(
          _comparison(same.isoformat(), ns), tz=_PLUS_TWO
      ) == ("updated 2026-10-03 09:31 (same time)", "modified 2026-10-03 09:31 (same time)")
      assert lasting_state.comparison_time_lines(
          _comparison(None, ns), tz=_PLUS_TWO
      ) == ("update time unknown", "modified 2026-10-03 09:31")


  @pytest.mark.parametrize(
      "stored",
      ["2026-10-03T07:31:38", "2026-10-03T07:31:38Z", "2026-10-03 07:31:38+00:00"],
      ids=["naive-is-utc", "zulu", "space-separator"],
  )
  def test_a_stored_note_time_in_any_shape_never_reaches_the_screen_raw(
      stored,
  ) -> None:
      """Review Focus 1: every shape ``ConflictComparison`` admits reads as the
      same local minute (a file time of 1 ns makes the note the newer side)."""
      note, _file = lasting_state.comparison_time_lines(
          _comparison(stored, 1), tz=_PLUS_TWO
      )
      assert note == "updated 2026-10-03 09:31 (newer)"
      assert "T07" not in note and stored not in note


  def test_an_unparseable_or_missing_time_parses_as_unknown() -> None:
      """Review Focus 1: ``ConflictComparison`` refuses junk, but a history row
      or a future caller may not -- the parser never hands raw text back."""
      assert lasting_state.parse_sync_timestamp("not a time") is None
      assert lasting_state.parse_sync_timestamp("") is None
      assert lasting_state.parse_sync_timestamp(None) is None


  @pytest.mark.parametrize(
      "error",
      [
          RuntimeError("weird"),
          OSError(),
          KeyError("x"),
          type("NoteMissing", (RuntimeError,), {"reason_code": "note_missing"})(
              "note_missing"
          ),
      ],
      ids=["runtime", "os", "key", "uncopied-reason"],
  )
  def test_an_unrecognised_failure_never_names_its_exception_class(error) -> None:
      """AC#5: a plain sentence and a next action naming an on-screen control;
      the class stays in the log. RED on dev: "Check failed — RuntimeError."."""
      from loguru import logger

      messages: list[str] = []
      sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
      try:
          root_line = lasting_state.check_failure_line(error, root_id="root-1")
          setup_line = lasting_state.check_failure_line(error)
          failure, next_action = lasting_state.check_failure_row(
              error, root_id="root-1", verb="Recovery"
          )
      finally:
          logger.remove(sink)
      name = type(error).__name__
      for text in (root_line, setup_line, failure):
          assert name not in text, text
          assert "Error" not in text, text
      assert root_line.endswith("Press Check again to retry.")
      assert setup_line.endswith("then press Check changes.")
      assert failure == "Recovery failed — the cause wasn't recognized"
      assert next_action == "sync_now"
      assert any(f"error_type={name}" in message for message in messages)
  ```

  `lasting_state` and `pytest` are already imported in that file. Merge the commented imports into its import block, keeping only the names it lacks.

- [ ] **Step 2: Write the canvas/controller REDs** (create `Tests/UI/test_library_notes_sync_comparison_copy.py`)

  ```python
  """Sync comparison copy a person can read (TASK-34000.30, N-35).

  The comparison painted "Note v2, updated 2026-10-03T07:31:38.164000+00:00"
  beside "File modified 1791012703718513183 ns", Resolution history rows a
  raw ISO time, and the receipt after a setup activation still said history
  "starts after this root is activated". Painted from the real Add-from-files
  canvas with the production stylesheet; the activation case drives the real
  controller over the recording runtime port.
  """

  from __future__ import annotations

  import re
  from dataclasses import replace

  import pytest
  from textual.widgets import Button, Static

  from Tests.UI.Library_Modules.test_library_notes_sync_controller import (
      TOKEN,
      _ImportController,
      _Runtime,
  )
  from Tests.Widgets.Library.test_library_notes_add_from_files_canvas import (
      _Host,
      _conflict_review,
  )
  from tldw_chatbook.Library.library_notes_lasting_sync_state import (
      LastingSyncHistory,
      LastingSyncHistoryRow,
      initial_lasting_sync_snapshot,
  )
  from tldw_chatbook.Notes.notes_sync_conflicts import (
      ConflictComparison,
      NotesSyncConflictChoice,
  )
  from tldw_chatbook.Notes.notes_sync_reconciler import ReconciliationPlan
  from tldw_chatbook.Notes.notes_sync_runtime import NotesSyncControlResult
  from tldw_chatbook.UI.Library_Modules.library_notes_sync_controller import (
      LibraryNotesSyncController,
  )
  from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
      LibraryNotesAddFromFilesCanvas,
  )

  pytestmark = pytest.mark.asyncio

  RAW_NS = re.compile(r"\d{16,} ns")
  RAW_ISO = re.compile(r"\d{4}-\d\d-\d\dT\d\d:")


  def _frame(app) -> str:
      return "\n".join(strip.text for strip in app.screen._compositor.render_strips())


  async def test_the_comparison_summary_paints_no_raw_ns_or_iso_time() -> None:
      """AC#4. RED on dev: "File modified 1791012703718513183 ns"."""
      comparison = ConflictComparison(
          binding_id="bind-1",
          note_title="Note",
          relative_path="note.md",
          note_version=2,
          note_updated_at="2026-10-03T07:31:38.164000+00:00",
          file_modified_ns=1791012703718513183,
          note_character_count=74,
          note_line_count=8,
          file_character_count=75,
          file_line_count=8,
          diff="-a\n+b",
          input_elided=False,
          output_elided=False,
      )
      text = LibraryNotesAddFromFilesCanvas._comparison_summary(comparison)
      assert not RAW_NS.search(text), text
      assert not RAW_ISO.search(text), text
      assert text.count("(newer)") == 1, text
      assert "Note v2, updated " in text and "File modified " in text


  async def test_a_resolution_history_row_paints_a_local_minute() -> None:
      """N-35 also covers history rows (coordinator ruling). RED on dev: ISO."""
      history = LastingSyncHistory(
          "root-1",
          (
              LastingSyncHistoryRow(
                  "operation-1",
                  "People/Sam.md",
                  NotesSyncConflictChoice.KEEP_FILE,
                  "completed",
                  "2026-08-22T12:00:00+00:00",
                  "2026-08-22T12:00:00+00:00",
                  False,
              ),
          ),
          1,
          False,
          False,
      )
      snapshot = replace(
          initial_lasting_sync_snapshot(lasting_available=True),
          phase="history",
          history=history,
      )
      app = _Host(snapshot)
      async with app.run_test(size=(120, 40)) as pilot:
          await pilot.pause()
          painted = _frame(app)
          assert "People/Sam.md" in painted
          assert not RAW_ISO.search(painted), painted
          assert re.search(r"\d{4}-\d\d-\d\d \d\d:\d\d", painted), painted


  async def test_the_history_line_is_gone_on_the_setup_activation_receipt() -> None:
      """AC#6. RED on dev: the receipt keeps the setup source, so the line
      "it starts after this root is activated" and a disabled opener stay."""
      runtime = _Runtime()

      async def review_setup(_setup) -> ReconciliationPlan:
          return ReconciliationPlan(
              root_id="root-1",
              observation_token=TOKEN,
              safe_actions=(),
              attention=(),
              skips=(),
              managed_placement_effects=(),
              deletion_groups=(),
          )

      async def activate_root(root_id: str, authorization: object):
          runtime.calls.append(("activate_root", root_id, authorization))
          return NotesSyncControlResult(True, "up_to_date", "sync_now", 0)

      runtime.review_setup = review_setup
      runtime.activate_root = activate_root
      controller = LibraryNotesSyncController(
          runtime=runtime, import_controller=_ImportController()
      )
      controller.set_setup("display_name", "Vault")
      controller.set_setup("folder", "/private/vault")
      await controller.check_setup()
      assert controller.snapshot.review.source == "setup"
      assert await controller.activate_root("root-1", TOKEN) is True
      assert controller.snapshot.phase == "receipt"

      app = _Host(controller.snapshot)
      async with app.run_test(size=(60, 24)) as pilot:
          await pilot.pause()
          reason = app.query_one("#notes-sync-history-disabled-reason", Static)
          assert reason.display is False
          opener = app.query_one("#notes-sync-history-open", Button)
          assert not opener.disabled
          assert str(opener.label) == "Resolution history"
          assert "starts after this root is activated" not in _frame(app)

      # The enabled opener really opens the activated root's history.
      assert await controller.open_resolution_history("root-1", TOKEN) is True
      assert controller.snapshot.phase == "history"
  ```

  AC#6's other half (nothing changes **before** activation) is already pinned by `Tests/UI/test_library_notes_w4_layout.py::test_resolution_history_states_its_reason_when_it_is_unreachable` (`:547`). Task 1 made that file green and censused it, and Step 8 runs it. Do not duplicate it here. The import of `_conflict_review` above is then unused; drop it.

- [ ] **Step 3: Run the REDs**

  ```zsh
  t Tests/Library/test_library_notes_lasting_sync_state.py -k "comparison_times or stored_note_time or unparseable or unrecognised_failure"
  t Tests/UI/test_library_notes_sync_comparison_copy.py
  ```

  Expected:
  - the pure time tests fail with `AttributeError: … has no attribute 'comparison_time_lines'`;
  - the class-name test fails with `'RuntimeError' not in 'Check failed — RuntimeError. Check again.'`;
  - the summary test fails on `1791012703718513183 ns`;
  - the history-row test fails on `2026-08-22T`;
  - the activation test fails with `assert True is False` (reason displayed).

  The before-activation guard is `w4_layout.py:547`, which is green on dev and must stay green.

- [ ] **Step 4: Pure helpers and fallbacks** (`library_notes_lasting_sync_state.py`)

  Change the datetime import to `from datetime import UTC, datetime, timedelta, tzinfo`, then add above `_refusal_reason`:

  ```python
  def parse_sync_timestamp(value: str | None) -> datetime | None:
      """Parse a stored ISO-8601 sync time (TASK-34000.30 N-35).

      Naive text is UTC (how the stores write it); ``Z`` is accepted; anything
      unparseable is ``None`` so a caller says "unknown" instead of painting it.
      """

      if not value:
          return None
      try:
          parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
      except ValueError:
          return None
      return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


  def local_minute_label(moment: datetime, *, tz: tzinfo | None = None) -> str:
      """Return ``moment`` as local "YYYY-MM-DD HH:MM", the Receipts form."""

      return moment.astimezone(tz).strftime("%Y-%m-%d %H:%M")


  def comparison_time_lines(
      comparison: ConflictComparison, *, tz: tzinfo | None = None
  ) -> tuple[str, str]:
      """Return the note's and the file's time phrases, the newer one marked.

      TASK-34000.30 (N-35, AC#4): both sides in one local minute form,
      compared at microsecond precision (``ns // 1000``, never floats), so a
      side two seconds newer is still named newer though both read the same
      minute. A tie says so; an unknown side marks nothing.
      """

      note_time = parse_sync_timestamp(comparison.note_updated_at)
      file_time = (
          datetime(1970, 1, 1, tzinfo=UTC)
          + timedelta(microseconds=comparison.file_modified_ns // 1000)
          if comparison.file_modified_ns > 0
          else None
      )
      note_line = (
          f"updated {local_minute_label(note_time, tz=tz)}"
          if note_time is not None
          else "update time unknown"
      )
      file_line = (
          f"modified {local_minute_label(file_time, tz=tz)}"
          if file_time is not None
          else "modification time unknown"
      )
      if note_time is not None and file_time is not None:
          if note_time > file_time:
              note_line += " (newer)"
          elif file_time > note_time:
              file_line += " (newer)"
          else:
              note_line += " (same time)"
              file_line += " (same time)"
      return note_line, file_line
  ```

  In `check_failure_line`, replace the two fallback returns:

  ```python
      if root_id:
          # TASK-34000.30 (N-35, AC#5): was the exception's class name
          # (task-32545). The class stays in the log line above; the user gets
          # a sentence and the control that retries (the stale review's
          # "Check again").
          return (
              "Check failed for a reason Chatbook doesn't recognize. "
              "Press Check again to retry."
          )
      return (
          "Check failed for a reason Chatbook doesn't recognize. "
          "Review the folder and settings, then press Check changes."
      )
  ```

  In `check_failure_row`, replace the `.get(reason, (type(error).__name__, "sync_now"))` fallback:

  ```python
      # TASK-34000.30 (N-35, AC#5): no class name on the row; the class is in
      # the log, and "Check changes" (``sync_now``) is the row's own control.
      phrase, next_action = _CHECK_FAILURE_ROW.get(
          reason, ("the cause wasn't recognized", "sync_now")
      )
  ```

  Update both docstrings. They say an unknown cause names the category; they should now say it reads as a plain sentence. Add `"comparison_time_lines"`, `"local_minute_label"` and `"parse_sync_timestamp"` to `__all__`.

- [ ] **Step 5: The activation flag**

  In `LastingSyncReview`, after `activation_blockers` and its docstring:

  ```python
      activated: bool = False
      """TASK-34000.30 (N-35, AC#6): this review's root was activated from it.
      ``source`` stays "setup" (abandon and recheck read it), so this is what
      lets the receipt reach the now-active root's Resolution history."""

      @property
      def history_reachable(self) -> bool:
          """Whether Resolution history can be opened for this review's root."""

          return self.source in {"root", "migration"} or self.activated
  ```

  The class already defines `can_activate` as a property below. Keep both properties together. In `__post_init__`, extend the bool check:

  ```python
          if (
              type(self.stale) is not bool
              or type(self.activation) is not bool
              or type(self.activated) is not bool
          ):
              raise TypeError("review flags must be booleans")
  ```

  In `LibraryNotesSyncController.activate_root`, inside the `self._state = replace(self._state, phase=…, status_line=…, receipt_line=…)` call, add:

  ```python
                  # TASK-34000.30 (N-35, AC#6): the activated root's history is
                  # reachable from its receipt; ``source`` stays as reviewed.
                  review=(
                      replace(self._state.review, activated=True)
                      if accepted
                      else self._state.review
                  ),
  ```

  In `library_notes_add_from_files_canvas.py`, replace every `…review.source in {"root", "migration"}` with `…review.history_reachable`:
  - `_history_disabled_reason`: `if self.snapshot.review.history_reachable: return ""`;
  - the review-phase opener (`history_reachable = self.snapshot.review.history_reachable`);
  - the receipt-phase opener (same);
  - `_sync_review`'s in-place update (`history_reachable = snapshot.review.history_reachable`).

  Then run `grep -n '"migration"' tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py`. At dev it prints four hits, and all four are history-reachability sets: `:353`, `:1136` and `:1170`, plus the inline one at `:1352`. Two of them are multi-line sets, so a grep for `"root", "migration"` would miss them. After this step it must print nothing.

- [ ] **Step 6: Paint the times**

  In `_comparison_summary`, replace the return with:

  ```python
          # TASK-34000.30 (N-35, AC#4): both times in one local minute form, the
          # newer side marked -- was a raw ISO string beside a nanosecond count.
          note_time, file_time = comparison_time_lines(comparison)
          return (
              f"{comparison.note_title} · {comparison.relative_path}\n"
              f"Note v{comparison.note_version}, {note_time} · "
              f"{comparison.note_line_count} lines/{comparison.note_character_count} chars\n"
              f"File {file_time} · "
              f"{comparison.file_line_count} lines/{comparison.file_character_count} chars"
              f"{omitted}{clipped}"
          )
  ```

  In `_compose_history_row`, replace the middle Static's text with:

  ```python
              when = parse_sync_timestamp(row.completed_at or row.updated_at)
              yield Static(
                  f"{_CHOICE_LABELS[row.choice]} · "
                  f"{local_minute_label(when) if when is not None else 'time unknown'} · "
                  f"{row.state}",
                  markup=False,
              )
  ```

  Import `comparison_time_lines`, `local_minute_label` and `parse_sync_timestamp` from `tldw_chatbook.Library.library_notes_lasting_sync_state` in the canvas module's existing import block.

- [ ] **Step 7: Rewrite the two class-name pins**

  - `Tests/UI/Library_Modules/test_library_notes_sync_controller.py:981-983` becomes:
    ```python
    assert controller.snapshot.status_line == (
        "Action failed — the cause wasn't recognized. Next: Check changes."
    )
    assert controller.snapshot.roots[0].failure == (
        "Action failed — the cause wasn't recognized"
    )
    ```
    Also fix its comment ("names the category" -> "says it plainly").
  - `Tests/UI/test_library_notes_add_from_files_reopens_on_chooser.py:386`: `"Recovery failed — the cause wasn't recognized. Next: Check changes."`.

- [ ] **Step 8: Run green and the neighbours**

  ```zsh
  t Tests/Library/test_library_notes_lasting_sync_state.py Tests/UI/test_library_notes_sync_comparison_copy.py
  tn Tests/UI/Library_Modules/test_library_notes_sync_controller.py Tests/Widgets/Library/test_library_notes_add_from_files_canvas.py \
     Tests/UI/test_library_notes_w4_layout.py Tests/UI/test_library_notes_w4_sync_roots.py \
     Tests/UI/test_library_notes_add_from_files_reopens_on_chooser.py Tests/UI/test_library_notes_lasting_sync_flow.py \
     Tests/UI/test_library_notes_sync_receipts_honest.py
  ```

  Any other existing pin that read a raw ISO history time or a class name must be rewritten to the new copy and listed in your report. Find them with `grep -rn "T12:00:00\|RuntimeError\." Tests/Widgets/Library Tests/UI | grep -i "sync"`.

- [ ] **Step 9: User Guide** (`Docs/User_Guide/library/notes.md`)

  - **View comparison:** in the paragraph that says "choose **View comparison** to inspect their current text and metadata", append:
    > The comparison shows when each side last changed in the same local form — "Note v2, updated 2026-10-03 09:31 (newer)" beside "File modified 2026-10-03 07:31" — and marks the newer side, or says "(same time)".
  - **Resolution history (`:841-843`):** after "… on the line above the action bar.", add:
    > Once that root is activated, its receipt opens **Resolution history** directly and the line is gone. History rows show their time in the same local "YYYY-MM-DD HH:MM" form.
  - **Category sentence (`:870`):** replace "where the cause cannot be named, the row states its category" with:
    > where the cause cannot be named, the row says "the cause wasn't recognized" and offers **Check changes**; the failed Check itself reads "Check failed for a reason Chatbook doesn't recognize. Press Check again to retry."

- [ ] **Step 10: Ratchet, ADR, markup, census, commit**

  - Raise the `library_notes_sync_controller.py` row to the measured value and run `rat`.
  - Run `adr` and `$PY scripts/check_markup_interpolation.py`.
  - Census the new UI file whole after 3/3 green (expected `MINIMUM_FILES = 3113`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_notes_lasting_sync_state.py tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py \
    tldw_chatbook/UI/Library_Modules/library_notes_sync_controller.py \
    Tests/Library/test_library_notes_lasting_sync_state.py Tests/UI/test_library_notes_sync_comparison_copy.py \
    Tests/UI/Library_Modules/test_library_notes_sync_controller.py Tests/UI/test_library_notes_add_from_files_reopens_on_chooser.py \
    Tests/Architecture/test_library_modules_size_ratchet.py scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py \
    Docs/User_Guide/library/notes.md
  git commit -m "fix(library-notes-sync): readable comparison times, plain failure copy, history reachable after activation

  TASK-34000.30 N-35 (AC#4-#6): local minute times with the newer side
  marked (comparison and history rows); no exception class name in a status
  line or row; the setup activation receipt opens Resolution history.
  TASK-32578's three reason codes are untouched.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 6: N-27 — "View N imported notes" opens the destination on the first imported note (AC#3)

Dossier §1.2, §2 (AC#3), §3 (N-27). The handler `handle_library_note_import_view_notes` (`library_notes_controller.py:7057-7075`) only lands on the Notes page. The tree locator from TASK-34000.28 (`LibraryScreen._locate_library_notes_tree_target`, `library_screen.py:17424-17660`) already expands a note's whole path, loads each folder's notes, and focuses and scrolls to the row. The handler needs the receipt's first note id, which lives in `ImportExecutionReceipt._note_ids` (filled in import order).

**Files:**
- Modify: `tldw_chatbook/Notes/note_import_execution_models.py:506-526` (one read-only property)
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_controller.py:7057-7075` (handler + one new async method)
- Create: `Tests/UI/test_library_notes_view_imported_reveals_destination.py`
- Modify: ratchet row, census, `Docs/User_Guide/library/notes.md` (`:1233-1236`)

**Interfaces:**
- Consumes: `LibraryScreen._locate_library_notes_tree_target(*, note_id: str = "", …, focus: bool = True, …) -> bool`, reached from the controller as `self._locate_library_notes_tree_target(...)`; `LibraryNotesController._land_on_library_notes_page()`; and `_is_framework_focus_landing(host, focused)` (module function in the controller).
- Produces: `ImportExecutionReceipt.first_note_id -> str` and `LibraryNotesController._reveal_imported_note(note_id: str) -> Awaitable[None]`.

- [ ] **Step 1: Write the REDs** (create `Tests/UI/test_library_notes_view_imported_reveals_destination.py`)

  ```python
  """"View N imported notes" shows what the import made (TASK-34000.30, N-27).

  After "Import completed. 10 notes created", the receipt's button showed the
  Notes list with "▸ md-folder" collapsed beside the other folders and none of
  the ten notes visible. Boots of the real ``LibraryScreen`` with the
  production stylesheet over a real ChaChaNotes database (the folder-picker
  file's seeded tree, every folder collapsed), a settled import receipt, and
  a real click on the receipt's button. "First imported note" is the
  receipt's import order, not the tree's sort order, so the receipt lists the
  notes newest-title first: the target sorts LAST in its folder.
  """

  from __future__ import annotations

  from dataclasses import replace
  from uuid import uuid4

  import pytest

  from Tests.UI.test_library_notes_folder_picker_lists_every_folder import (
      _mounted,
      _notes_collapsed,
      _painted_list,
      _wait,
  )
  from Tests.UI.test_library_shell import _wait_for_selector
  from tldw_chatbook.Library.library_note_import_state import NoteImportPhase
  from tldw_chatbook.Notes.note_folder_repository import LocalNoteFolderRepository
  from tldw_chatbook.Notes.note_import_execution_models import (
      ImportExecutionReceipt,
      ImportSessionState,
  )
  from tldw_chatbook.UI.Screens import library_screen as library_screen_module

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


  def _seed_import(tree, *, parent: str | None = None) -> tuple[str, list[str]]:
      """Ten notes in md-folder (optionally under ``parent``), in import order."""
      repository = LocalNoteFolderRepository(tree.profile.db)
      folder = repository.create_folder(name="md-folder", parent_id=parent)
      note_ids = []
      for index in range(1, 11):
          note_id = tree.profile.db.add_note(f"Imported {index:02d}", "body")
          repository.attach_manual(folder_id=folder.folder_id, note_id=note_id)
          note_ids.append(note_id)
      return folder.folder_id, note_ids


  async def _view_imported(host, screen, pilot, note_ids, folder_ids) -> None:
      receipt = ImportExecutionReceipt(
          approval_id=str(uuid4()),
          state=ImportSessionState.COMPLETED,
          total=len(note_ids),
          completed=len(note_ids),
          imported=len(note_ids),
          updated=0,
          skipped=0,
          failed=0,
          retryable=0,
          _note_ids=tuple(note_ids),
          _folder_ids=tuple(folder_ids),
      )
      controller = screen._library_note_import_controller
      controller._state = replace(
          controller.snapshot,
          phase=NoteImportPhase.RECEIPT,
          receipt=receipt,
          latest_receipt=receipt,
      )
      controller.publish()
      screen._notes_state.view = "import"
      library_screen_module._sync_library_canvas(screen, "notes")
      view = await _wait_for_selector(screen, pilot, "#note-import-view-notes")
      await pilot.click(view)


  def _focused_note(screen) -> str | None:
      return getattr(screen.focused, "note_id", None)


  def _in_view(host, screen) -> bool:
      focused = screen.focused
      lists = list(screen.query("#library-notes-list"))
      return bool(
          focused is not None
          and lists
          and focused in host.screen._compositor.visible_widgets
          and lists[0].region.contains_region(focused.region)
      )


  async def test_view_imported_notes_opens_the_destination_on_its_first_imported_note(
      tmp_path,
  ) -> None:
      """AC#3. RED on dev: md-folder stays collapsed, focus on the first row."""
      host, tree = _mounted(tmp_path)
      folder_id, note_ids = _seed_import(tree)
      in_import_order = list(reversed(note_ids))  # "Imported 10" first
      async with host.run_test(size=(160, 45)) as pilot:
          screen = await _notes_collapsed(host, pilot)
          await _view_imported(host, screen, pilot, in_import_order, (folder_id,))
          await _wait(
              pilot,
              lambda: folder_id in screen._notes_state.tree_expanded_ids
              and _focused_note(screen) == in_import_order[0]
              and _in_view(host, screen),
              lambda: (
                  "the first imported note was not revealed: "
                  f"expanded={sorted(screen._notes_state.tree_expanded_ids)} "
                  f"focused={screen.focused!r}"
              ),
          )
          assert "Imported 10" in _painted_list(host, screen)
          assert screen._notes_state.navigation_status == ""


  async def test_a_nested_destination_opens_every_ancestor(tmp_path) -> None:
      """Review Focus 3: md-folder two levels deep -- both ancestors open."""
      host, tree = _mounted(tmp_path)
      projects = tree.ids["Projects"]
      folder_id, note_ids = _seed_import(tree, parent=projects)
      async with host.run_test(size=(160, 45)) as pilot:
          screen = await _notes_collapsed(host, pilot)
          await _view_imported(host, screen, pilot, note_ids, (folder_id,))
          await _wait(
              pilot,
              lambda: {projects, folder_id} <= screen._notes_state.tree_expanded_ids
              and _focused_note(screen) == note_ids[0]
              and _in_view(host, screen),
              "the nested destination was not revealed",
          )


  async def test_a_first_note_that_no_longer_exists_lands_on_the_notes_page(
      tmp_path,
  ) -> None:
      """Review Focus 3: a missing note falls back to today's landing."""
      host, tree = _mounted(tmp_path)
      folder_id, note_ids = _seed_import(tree)
      async with host.run_test(size=(160, 45)) as pilot:
          screen = await _notes_collapsed(host, pilot)
          await _view_imported(
              host, screen, pilot, [str(uuid4()), *note_ids], (folder_id,)
          )
          def first_note_row():
              rows = list(screen.query(".library-notes-tree-note-row"))
              return rows[0] if rows else None

          await _wait(
              pilot,
              lambda: screen.focused is not None
              and screen.focused is first_note_row()
              and screen._notes_state.navigation_status == "",
              lambda: f"no fallback landing: focused={screen.focused!r}",
          )
          assert folder_id not in screen._notes_state.tree_expanded_ids
  ```

  Notes on this test:
  - `tree.ids` is keyed by folder path, e.g. `"Projects"`; check `_Tree.ids` in the folder-picker file.
  - Note rows carry `note_id`, and their DOM ids are index-based (`Widgets/Library/library_notes_canvas.py:3567`). That is why the fallback compares against the first `.library-notes-tree-note-row`, the row TASK-41504's landing focuses.
  - If the seeded uuid for the missing note fails `ImportExecutionReceipt`'s private-id validator, read `_valid_private_id` and use a value it accepts that is not a real note.

- [ ] **Step 2: Run the REDs**

  ```zsh
  t Tests/UI/test_library_notes_view_imported_reveals_destination.py
  ```

  Expected:
  - the first two fail at their `_wait` with "was not revealed" (`expanded=[]`, focus on the first row);
  - the third passes on dev, because dev already lands there. It is a **guard** for the fallback, not counted toward AC#11. After Step 4 it must stay green. If it turns red with focus in the filter, the `arrival_focus` check is not doing its job.

- [ ] **Step 3: The receipt's public read** (`note_import_execution_models.py`, inside `ImportExecutionReceipt`, after `__post_init__`)

  ```python
      @property
      def first_note_id(self) -> str:
          """The first note this execution wrote, in import order, or "".

          TASK-34000.30 (N-27): what "View N imported notes" reveals. The ids
          stay private in repr and in the diagnostic; only this one is read.
          """
          return self._note_ids[0] if self._note_ids else ""
  ```

- [ ] **Step 4: The handler** (`library_notes_controller.py`)

  Replace `handle_library_note_import_view_notes`. Delete the docstring's stale "ponytail:" paragraph and keep its first paragraph.

  ```python
      @on(LibraryNoteImportCanvas.ViewImportedNotesRequested)
      def handle_library_note_import_view_notes(
          self, event: LibraryNoteImportCanvas.ViewImportedNotesRequested
      ) -> None:
          """Leave the settled receipt for the list the import just filled.

          task-32622 AC#1. The destination is the same list "‹ Notes" reaches
          (``handle_library_notes_import_back``) -- the import controller
          already reloads Notes when execution settles
          (``_refresh_after_settlement``), so the rows are fresh by the time
          this runs.

          TASK-34000.30 (N-27): with the receipt's first imported note (import
          order), the tree locator opens that note's folder path, loads its
          notes and focuses it in view. It starts once the list has
          recomposed, so the recompose's focus reset cannot fence it. With no
          ids -- or a locator that cannot find the note while nothing else
          has taken focus -- focus lands where Import once's Escape does
          (TASK-41504, TASK-41128).
          """
          event.stop()
          self._library_notes_view = "list"
          snapshot = self._library_note_import_controller.snapshot
          receipt = snapshot.receipt or snapshot.latest_receipt
          note_id = receipt.first_note_id if receipt is not None else ""
          if not note_id:
              _sync_library_canvas(self, "notes", then=self._land_on_library_notes_page)
              return
          _sync_library_canvas(
              self,
              "notes",
              then=lambda: self.run_worker(
                  self._reveal_imported_note(note_id),
                  exclusive=True,
                  group="library_notes_locator",
              ),
          )

      async def _reveal_imported_note(self, note_id: str) -> None:
          """Open, focus and show one imported note (TASK-34000.30 N-27)."""
          # Where the list's own sync left focus (its default restore runs
          # before this ``then=`` worker starts -- the filter, without the
          # page landing). Captured BEFORE the locator, so a failure can tell
          # "nobody moved" from "the user moved on".
          arrival_focus = self.focused
          if await self._locate_library_notes_tree_target(note_id=note_id, focus=True):
              return
          # A locator that could not find the note falls back to the page --
          # unless the user has moved on, which the locator's own supersession
          # also reports as False. Focus still on the arrival target, or parked
          # by a recompose (nothing / the reset landing), means nobody moved.
          focused = self.focused
          if self.is_mounted and (
              focused is arrival_focus or _is_framework_focus_landing(self, focused)
          ):
              self._land_on_library_notes_page()
  ```

  Why `arrival_focus` is needed: without `then=self._land_on_library_notes_page`, the list sync's default focus restore lands on the filter. TASK-41504 fixed exactly that landing. `_is_framework_focus_landing` alone would then read "the user moved" and skip the fallback, leaving focus in the filter when the note is missing (pre-flight §2, T6).

- [ ] **Step 5: Run green and the neighbours**

  ```zsh
  t Tests/UI/test_library_notes_view_imported_reveals_destination.py
  t "Tests/UI/test_library_notes_move_never_false_conflicts.py::test_view_imported_notes_lands_on_the_notes_page"
  tn Tests/UI/test_library_notes_move_never_false_conflicts.py Tests/UI/test_library_notes_folder_picker_lists_every_folder.py \
     Tests/UI/test_library_note_import_flow.py Tests/Notes/test_note_import_execution_models.py
  ```

  The TASK-41504 owner pin (`test_view_imported_notes_lands_on_the_notes_page`, whose receipt has no ids) must stay green. Mutation control: return before the locator call in `_reveal_imported_note`. The first two new tests must fail. Restore with Edit.

- [ ] **Step 6: User Guide** (`Docs/User_Guide/library/notes.md`, the receipt paragraph near `:1233-1236`)

  Replace "The receipt's own action then takes you to the Notes list holding what it created, with the count on its label, and leaves focus where leaving Import once does: on the first note row." with:

  ```markdown
  The receipt's own action, **View N imported notes**, takes you to the Notes
  list with the import's destination folder opened and its first imported
  note focused and in view. If that note can no longer be found, focus lands
  where leaving Import once does: on the first note row.
  ```

- [ ] **Step 7: Ratchet, ADR, census, commit**

  - Raise the `library_notes_controller.py` row to the measured value; run `rat` and `adr`.
  - Census the new file whole after 3/3 green (expected `MINIMUM_FILES = 3114`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/Notes/note_import_execution_models.py tldw_chatbook/UI/Library_Modules/library_notes_controller.py \
    Tests/UI/test_library_notes_view_imported_reveals_destination.py Tests/Architecture/test_library_modules_size_ratchet.py \
    scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py Docs/User_Guide/library/notes.md
  git commit -m "fix(library-notes-import): View imported notes opens the destination on the first imported note

  TASK-34000.30 N-27 (AC#3): the arrival runs the tree locator for the
  receipt's first note (import order); with no ids or a missing note it keeps
  the Notes-page landing.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 7: N-36 (service) — a read-only, bounded Session Git diff that hostile filenames cannot steer (AC#7 service half, AC#8)

Dossier §1.4, §2 (AC#7, AC#8), §3 (N-36). Coordinator ruling: the trust boundary is the dossier's Q2 default. `Notes/file_notes_git_service.py` has no `diff -p` path today.

The new pieces:
- a pure module `Notes/file_notes_git_diff.py`, imported lazily;
- one admission method `FileNotesGitService.start_diff`, which mirrors `start_status`'s `_observe_commit_rebinding()`;
- a private `_run_diff`;
- an optional `stdout_limit` on `_run_status_command`, forwarded only when it is not None (R2).

An unstaged diff of a file Git does not track yet is read from disk, with no git involved.

**Files:**
- Create: `tldw_chatbook/Notes/file_notes_git_diff.py`
- Modify: `tldw_chatbook/Notes/notes_sync_conflicts.py` (promote `_bound_diff_output`, `:421-445`, to the public `bound_diff_output`, and update its one caller at `:320`)
- Modify: `tldw_chatbook/Notes/file_notes_git_service.py`:
  - `_run_status_command` (`:9236-9264`);
  - the new `start_diff` after `start_unstage` (`:5373-5434`), before `start_commit_review`;
  - the new `_run_diff` right after `_run_status_command`;
  - **no edits in `:2850-2870`**.
- Modify: `Tests/Architecture/test_module_size_ratchet.py` (`file_notes_git_service.py` row, `:1347`)
- Create: `Tests/Notes/test_file_notes_git_diff.py` (unit)
- Create: `Tests/Notes/test_file_notes_git_diff_integration.py` (real git)

**Interfaces:**
- Produces (`tldw_chatbook.Notes.file_notes_git_diff`):
  - `SessionGitDiff(staged: bool, state: Literal["ready","empty","unavailable","error"], text: str = "", shortened: bool = False, message: str | None = None)`;
  - `build_diff_argv(git_executable: str, repository_paths: Sequence[bytes], *, staged: bool) -> tuple[str | bytes, ...]`;
  - `build_tracked_paths_argv(git_executable: str, repository_paths: Sequence[bytes]) -> tuple[str | bytes, ...]`;
  - `untracked_file_diff(worktree_root: Path, repository_path: str) -> str`;
  - `bounded_session_diff(chunks: Sequence[bytes | str]) -> tuple[str, bool]`;
  - `session_git_diff_display(diff: SessionGitDiff) -> str`;
  - `DIFF_STDOUT_LIMIT_BYTES: int`.
- Produces (`tldw_chatbook.Notes.notes_sync_conflicts`): `bound_diff_output(diff: str) -> tuple[str, bool]`.
- Produces: `FileNotesGitService.start_diff(binding: SessionBinding, group_ids: Collection[int], *, staged: bool) -> asyncio.Task[SessionGitDiff]`. It raises `GitStatusAdmissionError` ("shutdown" / "stale_binding" / "untrusted") synchronously.
- Task 8 consumes all of the above.

- [ ] **Step 1: Write the unit REDs** (create `Tests/Notes/test_file_notes_git_diff.py`)

  ```python
  """Pure pieces of the Session Git diff (TASK-34000.30, N-36).

  The new module is imported inside each test (``_diff()``), not at the top:
  on dev the module does not exist, and each node must fail on its own with
  the ``ModuleNotFoundError`` that names the missing capability (pre-flight
  ruling R5) while the file still collects.
  """

  from __future__ import annotations

  import os
  import stat
  import sys

  import pytest

  from tldw_chatbook.Notes.notes_sync_conflicts import (
      COMPARISON_MAX_OUTPUT_CHARS,
      COMPARISON_MAX_OUTPUT_LINES,
  )

  HOSTILE = (os.fsencode("-n.md"), os.fsencode("--output=pwned.md"))


  def _diff():
      import tldw_chatbook.Notes.file_notes_git_diff as diff_module

      return diff_module


  @pytest.mark.parametrize("staged", [False, True])
  def test_diff_argv_disables_side_channels_and_keeps_paths_after_double_dash(
      staged,
  ) -> None:
      """AC#8: no pager/ext-diff/textconv/colour/fsmonitor, literal paths last."""
      argv = _diff().build_diff_argv("/usr/bin/git", HOSTILE, staged=staged)
      diff_at = argv.index("diff")
      assert argv[0] == "/usr/bin/git"
      assert argv.index("--no-pager") < diff_at
      assert argv.index("--literal-pathspecs") < diff_at
      pairs = {argv[index : index + 2] for index in range(len(argv) - 1)}
      assert ("-c", "core.fsmonitor=false") in pairs
      for flag in ("--no-ext-diff", "--no-textconv", "--no-color", "--no-renames"):
          assert flag in argv[diff_at:], flag
      assert ("--cached" in argv) is staged
      boundary = argv.index("--")
      assert argv[boundary + 1 :] == HOSTILE
      assert all(isinstance(arg, str) for arg in argv[: boundary + 1])


  def test_tracked_paths_argv_is_literal_and_nul_separated() -> None:
      argv = _diff().build_tracked_paths_argv("/usr/bin/git", HOSTILE)
      assert "--literal-pathspecs" in argv and "-z" in argv and "ls-files" in argv
      assert argv[argv.index("--") + 1 :] == HOSTILE


  def test_a_new_file_shows_as_whole_added_lines(tmp_path) -> None:
      """Review Focus 2: untracked text, and bytes that are not UTF-8."""
      untracked_file_diff = _diff().untracked_file_diff
      (tmp_path / "new.md").write_text("first\nsecond\n", encoding="utf-8")
      text = untracked_file_diff(tmp_path, "new.md")
      assert "+++ b/new.md" in text and "+first" in text and "+second" in text
      (tmp_path / "latin.md").write_bytes(b"caf\xe9\n")
      assert "+caf\ufffd" in untracked_file_diff(tmp_path, "latin.md")
      (tmp_path / "blob.md").write_bytes(b"\x00\x01binary")
      assert "binary" in untracked_file_diff(tmp_path, "blob.md")
      assert untracked_file_diff(tmp_path, "gone.md") == ""


  @pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlinks")
  def test_a_new_file_never_follows_a_link(tmp_path) -> None:
      secret = tmp_path / "secret.txt"
      secret.write_text("private", encoding="utf-8")
      (tmp_path / "link.md").symlink_to(secret)
      assert "private" not in _diff().untracked_file_diff(tmp_path, "link.md")


  @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
  @pytest.mark.timeout(10)
  def test_a_new_file_swapped_for_a_fifo_never_blocks(tmp_path) -> None:
      """Pre-flight R2: a FIFO swapped in after the endpoint check (a TOCTOU)
      must not hang the ``to_thread`` read -- O_NONBLOCK, then S_ISREG."""
      os.mkfifo(tmp_path / "pipe.md")
      assert stat.S_ISFIFO((tmp_path / "pipe.md").stat().st_mode)
      text = _diff().untracked_file_diff(tmp_path, "pipe.md")
      assert "not a regular file" in text


  def test_bounded_output_uses_the_sync_comparison_limits() -> None:
      big = "\n".join(f"+line {index}" for index in range(3_000))
      text, shortened = _diff().bounded_session_diff((big.encode(),))
      assert shortened
      assert len(text) <= COMPARISON_MAX_OUTPUT_CHARS
      assert len(text.splitlines()) <= COMPARISON_MAX_OUTPUT_LINES


  def test_display_copy_never_paints_an_empty_box() -> None:
      module = _diff()
      display, SessionGitDiff = module.session_git_diff_display, module.SessionGitDiff
      assert display(SessionGitDiff(False, "empty")) == "No changes to show."
      assert "Refresh" in display(SessionGitDiff(True, "error"))
      assert display(
          SessionGitDiff(True, "unavailable", message="Repository changed.")
      ) == "Repository changed."
  ```

- [ ] **Step 2: Write the integration REDs** (create `Tests/Notes/test_file_notes_git_diff_integration.py`)

  ```python
  """Session Git diffs against a real repository (TASK-34000.30, N-36).

  Every case runs the real ``FileNotesGitService`` over the real process
  runner and a real ``git`` in ``tmp_path`` (the integration suite's
  disposable repository: private HOME, no global or system config). Paths
  come from the session owner, never from the UI.
  """

  from __future__ import annotations

  import sys
  from pathlib import Path

  import pytest

  from Tests.Notes.test_file_notes_git_integration import (
      _change,
      _disposable_repository,
  )
  from tldw_chatbook.Notes.file_notes_git_service import FileNotesGitService
  from tldw_chatbook.Notes.file_notes_session_owner import FileNotesSessionOwner
  from tldw_chatbook.Notes.notes_sync_conflicts import (
      COMPARISON_MAX_OUTPUT_CHARS,
      COMPARISON_MAX_OUTPUT_LINES,
  )

  pytestmark = pytest.mark.asyncio

  HOSTILE_NAMES = ["-n.md", "--output=pwned.md", "a;b $(touch hacked).md"] + (
      [] if sys.platform == "win32" else ["x|y&z.md"]
  )


  async def _trusted(repository, *changes):
      """A trusted service whose session recorded ``changes`` (ids 1..n)."""
      owner = FileNotesSessionOwner()
      binding = owner.select_root(repository.path)
      for item in changes:
          assert owner.record_change(binding, item.change)
      service = FileNotesGitService(
          owner,
          git_executable=repository.git,
          environment=repository.service_environment,
      )
      discovery = await service.discover(binding)
      assert discovery.repository is not None
      assert owner.publish_trust(binding, discovery.repository)
      return binding, service


  async def test_staged_and_unstaged_rows_each_show_their_own_change(tmp_path) -> None:
      """AC#7. RED on dev: FileNotesGitService has no start_diff."""
      repository = _disposable_repository(tmp_path)
      (repository.path / "b.md").write_text("b one\n", encoding="utf-8")
      repository.run("add", "--", "b.md")
      repository.run("commit", "-m", "b")
      (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
      (repository.path / "b.md").write_text("b two\n", encoding="utf-8")
      repository.run("add", "--", "b.md")
      binding, service = await _trusted(
          repository,
          _change(1, "modified", "tracked.md"),
          _change(2, "modified", "b.md"),
      )
      try:
          unstaged = await service.start_diff(binding, (1,), staged=False)
          staged = await service.start_diff(binding, (2,), staged=True)
          assert unstaged.state == "ready"
          assert "-initial" in unstaged.text and "+edited" in unstaged.text
          assert "b.md" not in unstaged.text
          assert staged.state == "ready"
          assert "-b one" in staged.text and "+b two" in staged.text
          assert "tracked.md" not in staged.text
          assert (await service.start_diff(binding, (1,), staged=True)).state == "empty"
          assert (await service.start_diff(binding, (2,), staged=False)).state == "empty"
      finally:
          await service.shutdown()


  async def test_a_new_untracked_file_shows_its_whole_text(tmp_path) -> None:
      """Review Focus 2: ``git diff`` prints nothing for it; the view must not."""
      repository = _disposable_repository(tmp_path)
      (repository.path / "new.md").write_text("first line\nsecond line\n", encoding="utf-8")
      (repository.path / "latin.md").write_bytes(b"caf\xe9\n")
      binding, service = await _trusted(
          repository,
          _change(1, "created", "new.md"),
          _change(2, "created", "latin.md"),
      )
      try:
          diff = await service.start_diff(binding, (1,), staged=False)
          assert diff.state == "ready"
          assert "+first line" in diff.text and "+second line" in diff.text
          assert "b/new.md" in diff.text
          latin = await service.start_diff(binding, (2,), staged=False)
          assert "+caf\ufffd" in latin.text
      finally:
          await service.shutdown()


  async def test_a_large_edit_is_bounded_to_the_comparison_limits(tmp_path) -> None:
      """AC#7: the same display limits as the sync comparison, flagged."""
      repository = _disposable_repository(tmp_path)
      big = repository.path / "big.md"
      big.write_text("".join(f"line {index}\n" for index in range(3_000)), encoding="utf-8")
      repository.run("add", "--", "big.md")
      repository.run("commit", "-m", "big")
      big.write_text("".join(f"edit {index}\n" for index in range(3_000)), encoding="utf-8")
      binding, service = await _trusted(repository, _change(1, "modified", "big.md"))
      try:
          diff = await service.start_diff(binding, (1,), staged=False)
          assert diff.state == "ready" and diff.shortened
          assert len(diff.text) <= COMPARISON_MAX_OUTPUT_CHARS
          assert len(diff.text.splitlines()) <= COMPARISON_MAX_OUTPUT_LINES
      finally:
          await service.shutdown()


  async def test_a_hostile_filename_diffs_correctly_and_cannot_steer_git(
      tmp_path, monkeypatch
  ) -> None:
      """AC#8: '-'-prefixed and shell-metacharacter names, staged and unstaged."""
      repository = _disposable_repository(tmp_path)
      for name in HOSTILE_NAMES:
          (repository.path / name).write_text("old\n", encoding="utf-8")
          repository.run("add", "--", name)
      repository.run("commit", "-m", "hostile names")
      for name in HOSTILE_NAMES:
          (repository.path / name).write_text("new\n", encoding="utf-8")
      monkeypatch.chdir(tmp_path)
      binding, service = await _trusted(
          repository,
          *(
              _change(sequence, "modified", name)
              for sequence, name in enumerate(HOSTILE_NAMES, start=1)
          ),
      )
      try:
          for group_id, name in enumerate(HOSTILE_NAMES, start=1):
              unstaged = await service.start_diff(binding, (group_id,), staged=False)
              assert f"diff --git a/{name} b/{name}" in unstaged.text, unstaged.text
              assert "-old" in unstaged.text and "+new" in unstaged.text
              repository.run("add", "--", name)
              staged = await service.start_diff(binding, (group_id,), staged=True)
              assert f"diff --git a/{name} b/{name}" in staged.text, staged.text
              assert "-old" in staged.text and "+new" in staged.text
      finally:
          await service.shutdown()
      assert not (repository.path / "pwned.md").exists()
      for place in (repository.path, tmp_path, Path.cwd()):
          assert not (place / "hacked").exists(), place


  @pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell drivers")
  async def test_external_diff_and_textconv_drivers_never_run(tmp_path) -> None:
      """Q2 boundary: a configured ext-diff or textconv driver is never run."""
      repository = _disposable_repository(tmp_path)
      marker = tmp_path / "driver-ran"
      driver = tmp_path / "driver.sh"
      driver.write_text(f"#!/bin/sh\ntouch '{marker}'\necho DRIVER\n", encoding="utf-8")
      driver.chmod(0o755)
      for key in ("diff.external", "diff.evil.textconv", "diff.evil.command"):
          repository.run("config", "--local", key, str(driver))
      (repository.path / ".gitattributes").write_text("*.md diff=evil\n", encoding="utf-8")
      repository.run("add", "--", ".gitattributes")
      repository.run("commit", "-m", "attributes")
      (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
      binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
      try:
          unstaged = await service.start_diff(binding, (1,), staged=False)
          repository.run("add", "--", "tracked.md")
          staged = await service.start_diff(binding, (1,), staged=True)
      finally:
          await service.shutdown()
      for diff in (unstaged, staged):
          assert "+edited" in diff.text and "DRIVER" not in diff.text
      assert not marker.exists()


  async def test_a_conflicted_file_shows_its_unmerged_diff(tmp_path) -> None:
      """Pre-flight R4 (AC#7 ruling): a conflict row OFFERS View diff, and Git
      shows the unmerged (combined) diff with both sides' lines."""
      repository = _disposable_repository(tmp_path)
      repository.run("checkout", "-b", "other")
      (repository.path / "tracked.md").write_text("theirs\n", encoding="utf-8")
      repository.run("commit", "-am", "theirs")
      repository.run("checkout", "main")
      (repository.path / "tracked.md").write_text("ours\n", encoding="utf-8")
      repository.run("commit", "-am", "ours")
      merged = repository.run("merge", "other", check=False)
      assert merged.returncode != 0, "the merge was expected to conflict"
      binding, service = await _trusted(repository, _change(1, "modified", "tracked.md"))
      try:
          diff = await service.start_diff(binding, (1,), staged=False)
      finally:
          await service.shutdown()
      assert diff.state == "ready", diff
      assert "ours" in diff.text and "theirs" in diff.text
      assert "<<<<<<<" in diff.text


  async def test_status_still_runs_on_a_runner_without_stdout_limit(tmp_path) -> None:
      """Pre-flight R2: ``_run_status_command`` forwards ``stdout_limit`` only
      when it is not None. The suite's fake runners (``_RecordingRunner`` here;
      15 more in ``test_file_notes_git_service.py``; ``_PathspecRecordingRunner``
      in the UI suite) take no such keyword, so forwarding ``None`` would turn
      every status read into a TypeError. A guard: green on dev."""
      from Tests.Notes.test_file_notes_git_integration import _RecordingRunner

      repository = _disposable_repository(tmp_path)
      (repository.path / "tracked.md").write_text("edited\n", encoding="utf-8")
      owner = FileNotesSessionOwner()
      binding = owner.select_root(repository.path)
      assert owner.record_change(binding, _change(1, "modified", "tracked.md").change)
      runner = _RecordingRunner()
      service = FileNotesGitService(
          owner,
          runner=runner,
          git_executable=repository.git,
          environment=repository.service_environment,
      )
      try:
          discovery = await service.discover(binding)
          assert discovery.repository is not None
          assert owner.publish_trust(binding, discovery.repository)
          status = await service.start_status(binding, owner.snapshot(binding).changes)
      finally:
          await service.shutdown()
      assert status.state == "ready", status
      assert runner.calls, "the recording runner saw no git call"
  ```

  On names: the macOS precompose trap (lesson TASK-38463) does not apply, because the names are ASCII. Check `git ls-files -z` shows each name byte-exact the first time you run the test.

  About the conflict test:
  - `repository.run("commit", "-am", …)` works because `tracked.md` is already tracked.
  - If `_disposable_repository`'s branch is not `main`, use the branch it created (it runs `git init --initial-branch=main`).
  - If `git diff` on the unmerged path prints a `diff --cc` hunk without the markers on this git version, assert on `"diff --cc tracked.md"` instead, and record which one you saw.

- [ ] **Step 3: Run the REDs**

  ```zsh
  t Tests/Notes/test_file_notes_git_diff.py Tests/Notes/test_file_notes_git_diff_integration.py
  ```

  Expected:
  - The unit file collects, and **every** node fails with `ModuleNotFoundError: No module named 'tldw_chatbook.Notes.file_notes_git_diff'`, raised from `_diff()`. This is a capability-absent RED (ruling R5); record it per node.
  - The integration file fails with `AttributeError: 'FileNotesGitService' object has no attribute 'start_diff'` on every `start_diff` test, including the conflict test.
  - `test_status_still_runs_on_a_runner_without_stdout_limit` **passes** on dev. It is a guard against Step 6 and does not count toward AC#11.

- [ ] **Step 4: Promote the bound** (`notes_sync_conflicts.py`)

  Promote `_bound_diff_output` (`:421-445`) to the public name `bound_diff_output` instead of wrapping it (pre-flight §3.7):
  - rename the `def`;
  - update its one caller (`diff, output_elided = bound_diff_output(full_diff)` at `:320`);
  - add a docstring line: "TASK-34000.30 (N-36): public, so Session Git's diffs shorten at the same limits as the sync comparison."

  `grep -rn "_bound_diff_output" tldw_chatbook Tests` must print nothing afterwards (at dev, the definition and `:320` are its only uses). If the module has an `__all__`, add the new name there.

- [ ] **Step 5: The pure module** (create `tldw_chatbook/Notes/file_notes_git_diff.py`)

  ```python
  """Read-only Session Git diffs for Folder files (TASK-34000.30, N-36).

  Argv builders and output bounding for "View diff". Every command is a
  direct argv, never a shell: ``--no-pager`` before the subcommand, literal
  pathspecs, fsmonitor, external diff drivers, textconv, colour and renames
  off, and every path after ``--``. An unstaged diff still runs the
  repository's clean filters on worktree files, exactly as Session Git status
  already does on a repository the user trusted (owner ruling, 2026-12-03). A
  file Git does not track yet is shown from its bytes on disk, without Git.

  Imported lazily by ``FileNotesGitService._run_diff`` and the Folder files
  workspace, so it never joins the Library route's pre-import pass (ADR-097).
  """

  from __future__ import annotations

  import os
  import stat
  from collections.abc import Sequence
  from dataclasses import dataclass
  from difflib import unified_diff
  from pathlib import Path
  from typing import Literal

  from tldw_chatbook.Notes.notes_sync_conflicts import (
      COMPARISON_MAX_INPUT_CHARS,
      COMPARISON_MAX_OUTPUT_CHARS,
      bound_diff_output,
  )

  #: The git child's stdout cap: four times the display bound, so a diff a few
  #: times over the limit is still read and shortened rather than refused.
  DIFF_STDOUT_LIMIT_BYTES = 4 * COMPARISON_MAX_OUTPUT_CHARS + 1
  #: A new (untracked) file is read up to this many bytes.
  UNTRACKED_READ_LIMIT_BYTES = 4 * COMPARISON_MAX_INPUT_CHARS
  #: Bytes sniffed for a NUL to call a new file binary (git's own heuristic).
  _BINARY_SNIFF_BYTES = 8000

  SessionGitDiffState = Literal["ready", "empty", "unavailable", "error"]


  @dataclass(frozen=True, slots=True)
  class SessionGitDiff:
      """One bounded, read-only diff of exact session groups."""

      staged: bool
      state: SessionGitDiffState
      text: str = ""
      shortened: bool = False
      message: str | None = None


  def build_diff_argv(
      git_executable: str,
      repository_paths: Sequence[bytes],
      *,
      staged: bool,
  ) -> tuple[str | bytes, ...]:
      """Build one literal, side-channel-free ``git diff`` for exact paths."""
      return (
          git_executable,
          "--no-pager",
          "--no-replace-objects",
          "--literal-pathspecs",
          "-c",
          "core.fsmonitor=false",
          "-c",
          "diff.renames=false",
          "diff",
          *(("--cached",) if staged else ()),
          "--no-ext-diff",
          "--no-textconv",
          "--no-color",
          "--no-renames",
          "--src-prefix=a/",
          "--dst-prefix=b/",
          "--unified=3",
          "--",
          *repository_paths,
      )


  def build_tracked_paths_argv(
      git_executable: str,
      repository_paths: Sequence[bytes],
  ) -> tuple[str | bytes, ...]:
      """List which of ``repository_paths`` the index tracks (NUL-separated)."""
      return (
          git_executable,
          "--no-pager",
          "--literal-pathspecs",
          "-c",
          "core.fsmonitor=false",
          "ls-files",
          "-z",
          "--",
          *repository_paths,
      )


  def untracked_file_diff(worktree_root: Path, repository_path: str) -> str:
      """Show a file Git does not track yet as a whole-file addition.

      Opens the file without following a link and without blocking, refuses
      anything that is not a regular file (a FIFO or device swapped in after
      the endpoint check would otherwise hang the reading thread), reads a
      bounded prefix, decodes UTF-8 with replacement, and names a binary file
      instead of painting it. A file that is gone returns "".
      """
      target = worktree_root.joinpath(*repository_path.split("/"))
      flags = (
          os.O_RDONLY
          | getattr(os, "O_NOFOLLOW", 0)
          | getattr(os, "O_NONBLOCK", 0)
          | getattr(os, "O_BINARY", 0)
      )
      try:
          descriptor = os.open(target, flags)
      except FileNotFoundError:
          return ""
      except OSError:
          return f"New file b/{repository_path} — it could not be read.\n"
      try:
          regular = stat.S_ISREG(os.fstat(descriptor).st_mode)
      except OSError:
          regular = False
      if not regular:
          os.close(descriptor)
          return f"New file b/{repository_path} — not a regular file, not shown.\n"
      with os.fdopen(descriptor, "rb") as handle:
          data = handle.read(UNTRACKED_READ_LIMIT_BYTES)
      if b"\0" in data[:_BINARY_SNIFF_BYTES]:
          return f"New file b/{repository_path} — binary, not shown.\n"
      lines = data.decode("utf-8", "replace").splitlines()
      body = "\n".join(
          unified_diff(
              [], lines, fromfile="/dev/null", tofile=f"b/{repository_path}", lineterm=""
          )
      )
      return f"New file, not tracked by Git yet: b/{repository_path}\n{body}\n"


  def bounded_session_diff(chunks: Sequence[bytes | str]) -> tuple[str, bool]:
      """Join diff output and bound it to the sync comparison's display limits."""
      text = "".join(
          chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else chunk
          for chunk in chunks
      )
      return bound_diff_output(text)


  def session_git_diff_display(diff: SessionGitDiff) -> str:
      """The text a read-only diff view shows for one result."""
      if diff.state == "ready":
          return diff.text
      if diff.state == "empty":
          return "No changes to show."
      return diff.message or "Git could not produce this diff. Refresh, then try again."
  ```

- [ ] **Step 6: The service** (`file_notes_git_service.py`)

  Give `_run_status_command` an optional limit (pre-flight R2):
  - Add a keyword-only `stdout_limit: int | None = None` parameter.
  - Forward it **only when it is not None**. The suite's fake runners (`_RecordingRunner`, the 15 runners in `Tests/Notes/test_file_notes_git_service.py`, `_PathspecRecordingRunner` in `Tests/UI/test_library_file_notes_git.py:617`) take no `stdout_limit`, and every status read would raise `TypeError` if `None` were passed:

    ```python
            limits = {} if stdout_limit is None else {"stdout_limit": stdout_limit}
            try:
                result = await self._runner.run(
                    argv,
                    cwd=repository.worktree_root,
                    environment=build_git_environment(
                        self._environment,
                        for_status=True,
                    ),
                    timeout=self._status_timeout,
                    **limits,
                )
    ```

  Nothing else in it changes. Only `_run_diff` passes a limit, and only the real runner reaches `_run_diff` in tests (Task 8's fakes replace `start_diff` itself).

  Add `start_diff` after `start_unstage`:

  ```python
      def start_diff(
          self,
          binding: SessionBinding,
          group_ids: Collection[int],
          *,
          staged: bool,
      ) -> asyncio.Task[SessionGitDiff]:
          """Synchronously admit one read-only diff of exact session groups.

          TASK-34000.30 (N-36). A read like status: it needs a trusted current
          binding and takes no mutation lease; paths come from the session
          owner's own groups, never from the caller.

          Raises:
              GitStatusAdmissionError: shut down, stale binding or untrusted.
          """
          self._maintenance_check_admission(status=True)
          if self._sealed:
              raise GitStatusAdmissionError(
                  "shutdown",
                  "File Notes Git service is shut down",
              )
          # As ``start_status`` does (`:5216`): settle a commit rebinding the
          # owner has published before reading this binding's trust.
          self._observe_commit_rebinding()
          if binding != self._owner.current_binding():
              raise GitStatusAdmissionError(
                  "stale_binding",
                  "File Notes root binding is stale",
              )
          repository = self._owner.snapshot(binding).trusted_repository
          if repository is None:
              raise GitStatusAdmissionError(
                  "untrusted",
                  "Repository trust is required before a diff",
              )
          return self._create_task(  # type: ignore[return-value]
              self._run_diff(
                  binding,
                  tuple(dict.fromkeys(group_ids)),
                  repository,
                  staged=staged,
              )
          )
  ```

  Add `_run_diff` right after `_run_status_command`:

  ```python
      async def _run_diff(
          self,
          binding: SessionBinding,
          group_ids: tuple[int, ...],
          repository: RepositoryIdentity,
          *,
          staged: bool,
      ) -> SessionGitDiff:
          """Run one bounded read-only diff (TASK-34000.30 N-36)."""
          from tldw_chatbook.Notes.file_notes_git_diff import (
              DIFF_STDOUT_LIMIT_BYTES,
              SessionGitDiff,
              bounded_session_diff,
              build_diff_argv,
              build_tracked_paths_argv,
              untracked_file_diff,
          )

          if not await self.revalidate_repository(binding, repository):
              return SessionGitDiff(
                  staged,
                  "unavailable",
                  message="The repository changed. Trust it again, then try again.",
              )
          root = self._safe_root(binding)
          if root is None:
              return SessionGitDiff(
                  staged,
                  "unavailable",
                  message="The Folder files folder is no longer safe to read.",
              )
          groups = {
              group.group_id: group
              for group in coalesce_session_changes(self._owner.snapshot(binding).changes)
          }
          paths: list[str] = []
          for group_id in group_ids:
              group = groups.get(group_id)
              if group is None:
                  return SessionGitDiff(
                      staged,
                      "unavailable",
                      message="This change is no longer in the session. Refresh.",
                  )
              mapped, invalid = self._map_group(root, repository, group)
              if mapped is None:
                  reason = invalid.disabled_reason if invalid is not None else None
                  return SessionGitDiff(
                      staged, "unavailable", message=reason or "This path can't be shown."
                  )
              paths.extend(mapped.endpoints)
          repository_paths = tuple(dict.fromkeys(os.fsencode(path) for path in paths))
          if not repository_paths:
              return SessionGitDiff(staged, "empty")
          git = self._git_executable_or_raise()
          result = await self._run_status_command(
              repository,
              build_diff_argv(git, repository_paths, staged=staged),
              stdout_limit=DIFF_STDOUT_LIMIT_BYTES,
          )
          if result.returncode != 0 and not result.output_overflow:
              return SessionGitDiff(
                  staged,
                  "error",
                  message="Git could not produce this diff. Refresh, then try again.",
              )
          chunks: list[bytes | str] = [result.stdout]
          overflow = result.output_overflow
          if not staged:
              tracked = await self._run_status_command(
                  repository, build_tracked_paths_argv(git, repository_paths)
              )
              if not _command_succeeded(tracked):
                  return SessionGitDiff(
                      staged,
                      "error",
                      message="Git could not list this change. Refresh, then try again.",
                  )
              listed = set(filter(None, tracked.stdout.split(b"\0")))
              worktree = Path(repository.worktree_root)
              for raw_path in repository_paths:
                  if raw_path not in listed:
                      chunks.append(
                          await asyncio.to_thread(
                              untracked_file_diff, worktree, os.fsdecode(raw_path)
                          )
                      )
          text, shortened = bounded_session_diff(chunks)
          return SessionGitDiff(
              staged,
              "ready" if text.strip() else "empty",
              text=text,
              shortened=shortened or overflow,
          )
  ```

  Type annotations: add `SessionGitDiff` under the module's `if TYPE_CHECKING:` block (`from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff`). Create the block if the module has none. The module has `from __future__ import annotations`; check its first lines.

  `Collection`, `Path`, `os` and `asyncio` are already imported; verify with `grep -n "^from\|^import" tldw_chatbook/Notes/file_notes_git_service.py | head -40`.

- [ ] **Step 7: Run green and the neighbours**

  ```zsh
  t Tests/Notes/test_file_notes_git_diff.py Tests/Notes/test_file_notes_git_diff_integration.py
  tn Tests/Notes/test_file_notes_git_service.py Tests/Notes/test_file_notes_git_integration.py Tests/Notes/test_notes_sync_conflicts.py
  ```

  If `Tests/Notes/test_notes_sync_conflicts.py` does not exist, run `grep -rln "notes_sync_conflicts" Tests/Notes` and run those files.

  The `_run_status_command` change reaches every fake runner in the Session Git UI suite too:

  ```zsh
  tn Tests/UI/test_library_file_notes_git.py Tests/UI/test_library_file_notes_git_push.py
  ```

  Compare any red with dev by test id. A `TypeError: … unexpected keyword argument 'stdout_limit'` anywhere means the not-None forwarding is wrong.

  Mutation controls (restore each with Edit):
  - drop `"--"` from `build_diff_argv`: the hostile-name test must fail;
  - drop `--no-ext-diff`: the driver test must fail;
  - forward `stdout_limit` unconditionally: `test_status_still_runs_on_a_runner_without_stdout_limit` must fail with that `TypeError`;
  - drop `O_NONBLOCK`: the FIFO test must fail at its 10 s timeout.

- [ ] **Step 8: Ratchet, ADR, commit**

  - Raise the `file_notes_git_service.py` row to the measured value (dated comment, "TASK-34000.30 N-36: the read-only Session Git diff admission and runner") and run `rat`.
  - Run `adr`.
    - `notes_sync_conflicts` is pre-imported, so the promote counts. It is a rename plus a docstring line, inside R1's headroom.
    - `file_notes_git_service` is boot-imported, not pass-imported.
    - `file_notes_git_diff` is imported only inside `_run_diff` and under `TYPE_CHECKING`, so the pass's module count must not change. If `adr` reports a new module, the lazy import leaked: fix it, do not re-pin.
    - Stop only if the head fails `MAX_PASS_ADDED_LOC`.

  ```zsh
  cd $W && git add tldw_chatbook/Notes/file_notes_git_diff.py tldw_chatbook/Notes/notes_sync_conflicts.py tldw_chatbook/Notes/file_notes_git_service.py \
    Tests/Notes/test_file_notes_git_diff.py Tests/Notes/test_file_notes_git_diff_integration.py Tests/Architecture/test_module_size_ratchet.py
  git commit -m "feat(file-notes-git): a read-only, bounded Session Git diff that filenames cannot steer

  TASK-34000.30 N-36 (AC#7 service half, AC#8): start_diff admits a trusted
  read of exact session groups; git runs with no pager, ext-diff, textconv,
  colour or fsmonitor and literal paths after --; an untracked file is read
  from disk; output is bounded to the sync comparison's limits.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 8: N-36 (UI) — View diff from Session Git, and the staged diff in Review commit (AC#7 UI half)

This task depends on Task 7's service API. It makes three changes:
- the panel gains a **View diff** button for every row with a staged or unstaged change, conflict rows included, and a message. `nested_repository` and `unsupported` rows show a one-line reason in its place (pre-flight ruling R4);
- the workspace runs the diff and shows it in a read-only dialog (lazily imported new module);
- Review commit gains a "Show staged diff" disclosure, filled from `start_diff(staged=True)` for the reviewed groups when the review lands.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_file_notes_git_panel.py`:
  - messages (`:1102-1200`);
  - compose (`:1316-1326`, after `:1516-1521`);
  - `__init__` state (`:1228-1231`);
  - `_update_actions` (`:3313-3405`);
  - `render_commit_review` (`:2427-2436`);
  - the review-phase visibility block (`:2725-2737`);
  - handlers (after `:3647`, after `:3918`).
- Create: `tldw_chatbook/Widgets/Library/library_file_notes_git_diff_dialog.py`
- Modify: `tldw_chatbook/Widgets/Library/library_file_notes_workspace.py`:
  - the `_SessionGitService` Protocol (`:597-660`);
  - handlers next to `_session_git_stage` (`:8812-8826`);
  - the commit-review landing (`:8447-8451`) and the retained-review re-render (`_rehydrate_commit_presentation`, `:5429-5452`).
- Create: `Tests/UI/test_library_file_notes_git_diff.py`
- Modify: ratchet rows (panel, workspace), census, `Docs/User_Guide/library/file-notes.md` (Session Git section `:326-400`)

**Interfaces:**
- Consumes (Task 7): `FileNotesGitService.start_diff(binding, group_ids, *, staged) -> asyncio.Task[SessionGitDiff]`; `SessionGitDiff`; `session_git_diff_display(diff) -> str`.
- Produces:
  - `LibraryFileNotesGitPanel.DiffRequested(group_id: int, sides: tuple[bool, ...], label: str)`;
  - `LibraryFileNotesGitPanel.render_commit_review_diff(text: str) -> None`;
  - `SessionGitDiffDialog(label: str, diffs: tuple[SessionGitDiff, ...])` (ids: `#file-notes-git-diff-dialog`, `#file-notes-git-diff-title`, `#file-notes-git-diff-text`, `#file-notes-git-diff-close`);
  - panel ids `#file-notes-git-view-diff-selected`, `#file-notes-git-commit-review-diff-toggle`, `#file-notes-git-commit-review-diff`.

- [ ] **Step 1: Write the REDs** (create `Tests/UI/test_library_file_notes_git_diff.py`)

  ```python
  """Session Git shows what changed (TASK-34000.30, N-36 UI).

  Session Git listed "EDITED README.md · READY TO STAGE" and offered Stage,
  bulk actions and Confirm commit with no way to see a diff. The panel cases
  mount the real panel with the production stylesheet; the workspace cases
  mount the real Folder files workspace over the suite's real-signature git
  service fake, whose ``start_diff`` returns fixed diffs (the diff itself is
  pinned against real git in Tests/Notes/test_file_notes_git_diff_integration.py).
  """

  from __future__ import annotations

  import asyncio
  from pathlib import Path

  import pytest
  from textual.widgets import Button, ListView, TextArea

  from Tests.UI.test_library_file_notes_git import (
      _PanelHarness,
      _WorkspaceHarness,
      _open_guarded_commit_form,
      _review_guarded_commit,
      _row,
      _show_manage,
      _status,
      _wait_for_current_git_row_projection,
      _wait_until,
      _workspace_fixture,
  )
  from tldw_chatbook.Widgets.Library.library_file_notes_git_panel import (
      LibraryFileNotesGitPanel,
  )

  pytestmark = pytest.mark.asyncio


  class _DiffPanelHarness(_PanelHarness):
      def on_library_file_notes_git_panel_diff_requested(
          self, message: LibraryFileNotesGitPanel.DiffRequested
      ) -> None:
          self.messages.append(message)


  async def test_view_diff_asks_for_each_side_the_selected_row_has() -> None:
      """AC#7 (+ pre-flight R4 ruling): unstaged rows ask for the worktree side,
      mixed rows for both, a conflict row for the worktree side (Git shows the
      unmerged diff). RED on dev: NoMatches."""
      panel = LibraryFileNotesGitPanel()
      panel.styles.display = "block"
      app = _DiffPanelHarness(panel)
      async with app.run_test(size=(120, 40)) as pilot:
          panel.render_status(
              _status(
                  _row("unstaged", group_id=4, stage_action="stage"),
                  _row("owned_newer_edits", group_id=8, stage_action="stage_update"),
                  _row("conflict", group_id=9, disabled_reason="Git conflict"),
              )
          )
          await pilot.pause()
          view = panel.query_one("#file-notes-git-view-diff-selected", Button)
          assert view.display and not view.disabled
          view.press()
          await _wait_until(pilot, lambda: bool(app.messages), "no DiffRequested")
          assert (app.messages[-1].group_id, app.messages[-1].sides) == (4, (False,))

          rows = panel.query_one("#file-notes-git-rows", ListView)
          rows.focus()
          await pilot.press("down")
          assert panel.selected_group_id == 8
          view.press()
          await _wait_until(pilot, lambda: len(app.messages) == 2, "no second request")
          assert (app.messages[-1].group_id, app.messages[-1].sides) == (8, (True, False))

          await pilot.press("down")
          await pilot.pause()
          assert panel.selected_group_id == 9
          assert view.display and not view.disabled
          view.press()
          await _wait_until(pilot, lambda: len(app.messages) == 3, "no conflict request")
          assert (app.messages[-1].group_id, app.messages[-1].sides) == (9, (False,))


  @pytest.mark.parametrize(
      ("state", "reason"),
      [
          ("nested_repository", "Nested repository unsupported"),
          ("unsupported", "Symlink endpoints are unsupported"),
      ],
  )
  async def test_a_row_git_cannot_diff_says_why_in_place_of_view_diff(state, reason) -> None:
      """Pre-flight R4 ruling: ``nested_repository`` and ``unsupported`` rows
      show a one-line reason where View diff would be. RED on dev: NoMatches."""
      panel = LibraryFileNotesGitPanel()
      panel.styles.display = "block"
      app = _DiffPanelHarness(panel)
      async with app.run_test(size=(120, 40)) as pilot:
          panel.render_status(_status(_row(state, group_id=5, disabled_reason=reason)))
          await pilot.pause()
          assert panel.selected_group_id == 5
          assert not panel.query_one("#file-notes-git-view-diff-selected", Button).display
          line = panel.query_one("#file-notes-git-view-diff-reason")
          assert line.display
          assert str(line.render()) == f"Diff unavailable — {reason}"


  def _diff_service(git_service) -> list[tuple[tuple[int, ...], bool]]:
      # Imported here, not at the top: the module is Task 7's, and on a tree
      # without it each node must fail on its own (pre-flight ruling R5).
      from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff

      calls: list[tuple[tuple[int, ...], bool]] = []

      async def produce(group_ids, staged):
          side = "staged" if staged else "worktree"
          return SessionGitDiff(
              staged,
              "ready",
              text=f"diff --git a/two.md b/two.md\n-old {side}\n+new {side}\n",
          )

      def start_diff(binding, group_ids, *, staged):
          calls.append((tuple(group_ids), staged))
          return asyncio.get_running_loop().create_task(produce(group_ids, staged))

      git_service.start_diff = start_diff
      return calls


  async def test_view_diff_opens_a_read_only_diff_and_escape_returns(tmp_path: Path) -> None:
      """AC#7: the workspace runs the row's diff and shows it read-only."""
      from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
          SessionGitDiffDialog,
      )

      root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
      calls = _diff_service(git_service)
      async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
          await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
          await _show_manage(workspace, pilot)
          workspace.query_one("#file-notes-session-changes", Button).press()
          await _wait_until(
              pilot, lambda: len(git_service.status_calls) == 1, "no status"
          )
          await _wait_for_current_git_row_projection(workspace)
          view = workspace.query_one("#file-notes-git-view-diff-selected", Button)
          view.focus()
          view.press()
          await _wait_until(
              pilot,
              lambda: isinstance(pilot.app.screen, SessionGitDiffDialog),
              "View diff never opened the dialog",
          )
          dialog = pilot.app.screen
          text = dialog.query_one("#file-notes-git-diff-text", TextArea)
          assert text.read_only
          assert "+new worktree" in text.text and "Unstaged changes" in text.text
          assert calls == [((1,), False)]
          await pilot.press("escape")
          await _wait_until(
              pilot,
              lambda: not isinstance(pilot.app.screen, SessionGitDiffDialog),
              "Escape did not close the diff",
          )
          await pilot.pause()
          assert pilot.app.focused is view
      await workspace.shutdown()
      replica.close()


  async def test_review_commit_shows_the_staged_diff_before_confirm(tmp_path: Path) -> None:
      """AC#7: Review commit discloses the staged diff of the reviewed notes
      while Confirm commit is on screen."""
      root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
      calls = _diff_service(git_service)
      async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
          await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
          await _open_guarded_commit_form(workspace, git_service, pilot)
          await _review_guarded_commit(workspace, pilot, "Reviewed subject")
          diff = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
          await _wait_until(
              pilot, lambda: "+new staged" in diff.text, "staged diff never loaded"
          )
          assert calls[-1] == ((1, 2), True)
          toggle = workspace.query_one("#file-notes-git-commit-review-diff-toggle", Button)
          assert toggle.display and not diff.display
          toggle.press()
          await pilot.pause()
          assert diff.display and diff.read_only
          assert workspace.query_one("#file-notes-git-commit-confirm", Button).display
      await workspace.shutdown()
      replica.close()


  async def test_a_re_rendered_review_reloads_its_staged_diff(tmp_path: Path) -> None:
      """Pre-flight R4: the retained review re-render (``_rehydrate_commit_
      presentation``, workspace :5451) resets the disclosure to "Loading…" and
      must start the load again, or "Loading the staged diff…" sticks."""
      root, owner, binding, replica, git_service, workspace = _workspace_fixture(tmp_path)
      calls = _diff_service(git_service)
      async with _WorkspaceHarness(workspace).run_test(size=(120, 40)) as pilot:
          await _wait_until(pilot, lambda: workspace.initialized, "scan did not finish")
          await _open_guarded_commit_form(workspace, git_service, pilot)
          await _review_guarded_commit(workspace, pilot, "Reviewed subject")
          diff = workspace.query_one("#file-notes-git-commit-review-diff", TextArea)
          await _wait_until(
              pilot, lambda: "+new staged" in diff.text, "staged diff never loaded"
          )
          loads = len(calls)
          service = workspace._session_git_service()
          assert workspace._rehydrate_commit_presentation(service, binding) is True
          await _wait_until(
              pilot,
              lambda: len(calls) > loads and "+new staged" in diff.text,
              f"the re-rendered review stuck on: {diff.text!r}",
          )
          assert "Loading the staged diff" not in diff.text
      await workspace.shutdown()
      replica.close()
  ```

  This test calls `_rehydrate_commit_presentation` directly, as the remount path does (`workspace:5429-5452`). Before relying on that, confirm by reading its callers that this is the retained-review entry. If its guards (`_commit_key_is_current`) refuse in this harness, drive the real remount path instead: Back to Files, then Review session changes again. Record which one you used.

- [ ] **Step 2: Run the REDs**

  ```zsh
  t Tests/UI/test_library_file_notes_git_diff.py
  ```

  Expected (on the tree after Task 7, which is where this task starts):
  - both panel tests fail with `NoMatches` for `#file-notes-git-view-diff-selected` / `#file-notes-git-view-diff-reason`;
  - the dialog test fails with `ModuleNotFoundError: … library_file_notes_git_diff_dialog`. Its import is inside the test body, so this is a capability-absent RED (R5);
  - the review and re-render tests fail with `NoMatches` for `#file-notes-git-commit-review-diff`.

- [ ] **Step 3: Panel** (`library_file_notes_git_panel.py`)

  Module level, near `_group_path_for_display`:

  ```python
  #: TASK-34000.30 (N-36): which sides of a row "View diff" reads -- staged
  #: (True) then unstaged (False). A conflict row offers its worktree side:
  #: Git shows the unmerged diff (pre-flight ruling R4, 2026-12-03).
  _DIFF_SIDES_BY_ROW_STATE: dict[str, tuple[bool, ...]] = {
      "unstaged": (False,),
      "owned": (True,),
      "external_staged": (True,),
      "owned_newer_edits": (True, False),
      "owned_topology_changed": (True, False),
      "external_partial": (True, False),
      "conflict": (False,),
  }
  #: Rows Git cannot be asked to diff safely: a one-line reason takes View
  #: diff's place (ruling R4). Other rows without a diff (clean, ignored,
  #: unsafe_closure, ambiguous_lineage, unavailable, error) already state
  #: their blocker on the row's own line and show neither.
  _DIFF_UNAVAILABLE_ROW_STATES = frozenset({"nested_repository", "unsupported"})
  ```

  Message (after `UnstageRequested`):

  ```python
      class DiffRequested(Message):
          """Request a read-only diff of one session group (TASK-34000.30 N-36)."""

          def __init__(self, group_id: int, sides: tuple[bool, ...], label: str) -> None:
              self.group_id = group_id
              self.sides = sides
              self.label = label
              super().__init__()
  ```

  Compose: inside `#file-notes-git-selected-actions`, after the Unstage button:

  ```python
                  yield Button(
                      "View diff",
                      id="file-notes-git-view-diff-selected",
                      compact=True,
                  )
  ```

  Right after the `#file-notes-git-selected-actions` block closes (before the bulk toggle), add the reason line on its own row, so it never competes with the buttons for width:

  ```python
              view_diff_reason = _FixedRegionLine("", id="file-notes-git-view-diff-reason")
              view_diff_reason.display = False
              yield view_diff_reason
  ```

  `_FixedRegionLine(copy, *, id)` (`:629-653`) is the panel's own fitted single-line Static, the one `#file-notes-git-selected-note` uses.

  And in the review surface, right after the `#file-notes-git-commit-included-selected` Static:

  ```python
                      yield Button(
                          "Show staged diff",
                          id="file-notes-git-commit-review-diff-toggle",
                          compact=True,
                      )
                      yield TextArea(
                          "Loading the staged diff…",
                          id="file-notes-git-commit-review-diff",
                          read_only=True,
                          soft_wrap=False,
                          show_line_numbers=False,
                      )
  ```

  `__init__`, next to `self._commit_included_expanded = False`: `self._commit_diff_expanded = False`.

  `render_commit_review`, next to `self._commit_included_expanded = False`: `self._commit_diff_expanded = False`. After the early `_going_away()` return, add:

  ```python
          self.query_one(
              "#file-notes-git-commit-review-diff", TextArea
          ).load_text("Loading the staged diff…")
          self.query_one(
              "#file-notes-git-commit-review-diff-toggle", Button
          ).label = "Show staged diff"
  ```

  Review-phase visibility block (where `disclosure.display = phase == "review"` is set):

  ```python
          diff_toggle = self.query_one(
              "#file-notes-git-commit-review-diff-toggle", Button
          )
          diff_view = self.query_one("#file-notes-git-commit-review-diff", TextArea)
          diff_toggle.display = phase == "review"
          diff_view.display = phase == "review" and self._commit_diff_expanded
  ```

  `_update_actions`:
  - query `view_diff = self.query_one("#file-notes-git-view-diff-selected", Button)` and `view_diff_reason = self.query_one("#file-notes-git-view-diff-reason", _FixedRegionLine)` next to the other selected actions;
  - after the `show_unstage` block:

    ```python
            show_diff = (
                self._trusted
                and selected is not None
                and selected.state in _DIFF_SIDES_BY_ROW_STATE
            )
            view_diff.display = show_diff
            view_diff.disabled = not self._status_ready or self._replacing_rows
            selected_actions.display = show_stage or show_unstage or show_diff
            # TASK-34000.30 (N-36, ruling R4): a row Git cannot diff says why
            # where View diff would be.
            diff_blocked = (
                self._trusted
                and selected is not None
                and selected.state in _DIFF_UNAVAILABLE_ROW_STATES
            )
            view_diff_reason.show_copy(
                f"Diff unavailable — {selected.disabled_reason or 'Git cannot show this path safely'}"
                if diff_blocked
                else "",
                complete=False,
                fallback_width=self.content_region.width,
            )
            view_diff_reason.display = diff_blocked
    ```

    `_FixedRegionLine` is a `markup=False` Static (`:629-653`), so the reason renders literally. `show_copy(..., complete=False)` fits it to the line's width and refits on resize, like `#file-notes-git-selected-note`. The panel test reads it at 120 columns, where it is whole.

  - replace the old `selected_actions.display = show_stage or show_unstage` line with the one above;
  - in the focus-repair condition, add `or (not show_diff and focused is view_diff)` to the first disjunct.

  Handlers:

  ```python
      @on(Button.Pressed, "#file-notes-git-view-diff-selected")
      def _view_diff_selected_pressed(self, event: Button.Pressed) -> None:
          event.stop()
          row = self._selected_row()
          sides = _DIFF_SIDES_BY_ROW_STATE.get(row.state, ()) if row is not None else ()
          if row is not None and sides:
              self.post_message(
                  self.DiffRequested(row.group_id, sides, _group_path_for_display(row))
              )

      @on(Button.Pressed, "#file-notes-git-commit-review-diff-toggle")
      def _commit_review_diff_toggled(self, event: Button.Pressed) -> None:
          event.stop()
          if self._commit_phase != "review":
              return
          self._commit_diff_expanded = not self._commit_diff_expanded
          event.button.label = (
              "Hide staged diff" if self._commit_diff_expanded else "Show staged diff"
          )
          self.query_one(
              "#file-notes-git-commit-review-diff", TextArea
          ).display = self._commit_diff_expanded

      def render_commit_review_diff(self, text: str) -> None:
          """Show the reviewed commit's staged diff (TASK-34000.30 N-36)."""
          if self._going_away() or self._commit_phase != "review":
              return
          self.query_one("#file-notes-git-commit-review-diff", TextArea).load_text(text)
  ```

- [ ] **Step 4: Dialog** (create `tldw_chatbook/Widgets/Library/library_file_notes_git_diff_dialog.py`; it mirrors `FileNotesConflictCompareDialog`, `library_file_notes_workspace.py:985-1114`)

  ```python
  """A read-only Session Git diff dialog (TASK-34000.30, N-36).

  Imported lazily by the Folder files workspace when View diff is pressed,
  so it never joins the Library route's pre-import pass (ADR-097).
  """

  from __future__ import annotations

  from textual import on
  from textual.app import ComposeResult
  from textual.containers import Vertical
  from textual.screen import ModalScreen
  from textual.widgets import Button, Static, TextArea

  from tldw_chatbook.Notes.file_notes_git_diff import (
      SessionGitDiff,
      session_git_diff_display,
  )
  from tldw_chatbook.Widgets.modal_dismissal import SafeModalDismissMixin


  class SessionGitDiffDialog(SafeModalDismissMixin, ModalScreen[None]):
      """Show one session group's staged and/or unstaged diff, read-only."""

      BINDINGS = [("escape", "request_safe_cancel", "Close")]
      SAFE_MODAL_CONTENT = "#file-notes-git-diff-dialog"

      DEFAULT_CSS = """
      SessionGitDiffDialog {
          align: center middle;
      }

      #file-notes-git-diff-dialog {
          width: 110;
          max-width: 95%;
          height: 90%;
          min-height: 12;
          max-height: 95%;
          border: round $primary;
          background: $surface;
          padding: 1 2;
      }

      #file-notes-git-diff-title {
          height: auto;
          text-style: bold;
      }

      #file-notes-git-diff-text {
          height: 1fr;
          min-height: 4;
          margin-top: 1;
      }

      #file-notes-git-diff-close {
          width: auto;
          height: 1;
          min-height: 1;
          margin-top: 1;
      }
      """

      def __init__(self, label: str, diffs: tuple[SessionGitDiff, ...]) -> None:
          """Hold one row's display label and its bounded diffs.

          Args:
              label: The row's display-only path copy.
              diffs: One result per side, staged first.
          """
          super().__init__(id="file-notes-git-diff-dialog-screen")
          self._label = label
          self._diffs = diffs

      def _text(self) -> str:
          sections = []
          for diff in self._diffs:
              heading = "Staged changes" if diff.staged else "Unstaged changes"
              sections.append(f"{heading}\n{session_git_diff_display(diff)}")
          return "\n\n".join(sections)

      def compose(self) -> ComposeResult:
          with Vertical(id="file-notes-git-diff-dialog"):
              yield Static(
                  f"Diff · {self._label}", id="file-notes-git-diff-title", markup=False
              )
              yield TextArea(
                  self._text(),
                  id="file-notes-git-diff-text",
                  read_only=True,
                  soft_wrap=False,
              )
              yield Button("Close", id="file-notes-git-diff-close", compact=True)

      def on_mount(self) -> None:
          """Focus the diff for immediate keyboard reading."""
          self.query_one("#file-notes-git-diff-text", TextArea).focus()

      @on(Button.Pressed, "#file-notes-git-diff-close")
      def _close(self, event: Button.Pressed) -> None:
          event.stop()
          self.dismiss_safe_once(None)
  ```

- [ ] **Step 5: Workspace** (`library_file_notes_workspace.py`)

  Protocol `_SessionGitService`, after `start_unstage`:

  ```python
      def start_diff(
          self,
          binding: SessionBinding,
          group_ids: Collection[int],
          *,
          staged: bool,
      ) -> asyncio.Task[SessionGitDiff]: ...
  ```

  Add `SessionGitDiff` under the module's `TYPE_CHECKING` block (`from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff`). Create the block if absent; the module has `from __future__ import annotations`.

  Handlers, after `_session_git_unstage`:

  ```python
      @on(LibraryFileNotesGitPanel.DiffRequested)
      def _session_git_view_diff(
          self,
          event: LibraryFileNotesGitPanel.DiffRequested,
      ) -> None:
          """Run the selected row's read-only diff (TASK-34000.30 N-36)."""
          event.stop()
          binding = self._session_binding
          service = self._session_git_service()
          if binding is None or service is None or self._navigator_mode != "git":
              return
          self.run_worker(
              self._show_session_git_diff(
                  service, binding, event.group_id, event.sides, event.label
              ),
              exclusive=True,
              group="file-notes-git-diff",
          )

      async def _show_session_git_diff(
          self,
          service: _SessionGitService,
          binding: SessionBinding,
          group_id: int,
          sides: tuple[bool, ...],
          label: str,
      ) -> None:
          from tldw_chatbook.Notes.file_notes_git_diff import SessionGitDiff
          from tldw_chatbook.Widgets.Library.library_file_notes_git_diff_dialog import (
              SessionGitDiffDialog,
          )

          diffs = []
          for staged in sides:
              try:
                  diffs.append(await service.start_diff(binding, (group_id,), staged=staged))
              except Exception:  # noqa: BLE001 - admission refusal; the view says so
                  diffs.append(
                      SessionGitDiff(
                          staged,
                          "unavailable",
                          message="Git is busy or unavailable. Refresh, then try again.",
                      )
                  )
          if self.is_mounted and self._session_binding == binding:
              self.app.push_screen(SessionGitDiffDialog(label, tuple(diffs)))

      def _start_commit_review_diff(
          self,
          binding: SessionBinding,
          projection: CommitPanelReviewProjection,
      ) -> None:
          """Load the staged diff the reviewed commit records (TASK-34000.30 N-36)."""
          service = self._session_git_service()
          group_ids = tuple(note.group_id for note in projection.included_notes)
          if service is None or not group_ids:
              return
          self.run_worker(
              self._load_commit_review_diff(service, binding, group_ids, projection),
              exclusive=True,
              group="file-notes-git-review-diff",
          )

      async def _load_commit_review_diff(
          self,
          service: _SessionGitService,
          binding: SessionBinding,
          group_ids: tuple[int, ...],
          projection: CommitPanelReviewProjection,
      ) -> None:
          from tldw_chatbook.Notes.file_notes_git_diff import session_git_diff_display

          try:
              diff = await service.start_diff(binding, group_ids, staged=True)
          except Exception:  # noqa: BLE001 - admission refusal; the view says so
              text = (
                  "The staged diff isn't available right now. "
                  "Cancel commit, Refresh, then review again."
              )
          else:
              text = session_git_diff_display(diff)
          if self.is_mounted and self._commit_review_projection is projection:
              self._git_panel_widget.render_commit_review_diff(text)
  ```

  Commit-review landing: right after `self._git_panel_widget.render_commit_review(projection)` at `:8449`, add:

  ```python
              self._start_commit_review_diff(key.binding, projection)
  ```

  Retained-review re-render (pre-flight R4): `render_commit_review` also runs from `_rehydrate_commit_presentation` (`:5429-5452`, the call at `:5451`). That call resets the disclosure to "Loading the staged diff…", so it must start the load too, or the text sticks:

  ```python
              self._git_panel_widget.render_commit_review(self._commit_review_projection)
              # TASK-34000.30 (N-36): the re-render resets the staged-diff
              # disclosure to "Loading…"; load it again for this review.
              self._start_commit_review_diff(binding, self._commit_review_projection)
              return True
  ```

  (`binding` is that method's own parameter.) `grep -n "render_commit_review(" tldw_chatbook/Widgets/Library/library_file_notes_workspace.py` must show exactly these two calls, each followed by `_start_commit_review_diff`.

  If `CommitPanelReviewProjection` is not already imported there, import it from the panel module, which already imports into this file.

- [ ] **Step 6: Run green, then the whole Session Git suites**

  ```zsh
  t Tests/UI/test_library_file_notes_git_diff.py
  tn Tests/UI/test_library_file_notes_git.py
  tn Tests/UI/test_library_file_notes_git_push.py Tests/UI/test_library_file_notes_workspace.py
  ```

  The fit and geometry pins are the risk. Watch these:
  - `test_action_controls_fit_from_visible_label_cells_and_recompute`;
  - `test_focused_controls_keep_complete_labels_and_fit`;
  - `test_session_git_actions_reveal_only_the_current_next_steps`;
  - the 40x20 prepare and commit-footer tests;
  - `test_commit_footer_keeps_disclosure_edit_cancel_confirm_order_and_geometry`.

  Every red there must be compared against dev by test id. A new red caused by View diff (for example a pin listing exactly which actions show) is updated only when the pin's claim is about the old action set, and you list each one in your report. A fit failure is a product bug: fix the layout, not the pin.

- [ ] **Step 7: User Guide** (`Docs/User_Guide/library/file-notes.md`, Session Git section)

  - In the paragraph ending "… rather than at the floor of the pane.", change "— **Stage** / **Unstage**, then bulk actions, then **Commit staged (N)** —" to "— **Stage** / **Unstage** and **View diff**, then bulk actions, then **Commit staged (N)** —".
  - Add after the Rows table:

    ```markdown
    **Seeing what changed.** **View diff** opens a read-only diff of the
    selected row: its staged changes, its unstaged changes, or both, under
    their own headings. A file Git does not track yet is shown whole, as added
    lines; a file in a Git conflict shows Git's unmerged diff. A row in a nested
    repository, or one Chatbook cannot map safely, says "Diff unavailable —
    \<reason\>" where the button would be. Long diffs are shortened at the same
    limit as the sync comparison and say so. Git runs with external diff tools, textconv, the pager and colour
    switched off, and the file's name is passed as a literal path, so no name
    can change the command. Showing unstaged changes still runs the
    repository's clean filters, as **Refresh** does. Escape or **Close**
    returns to the row.
    ```

  - In the Review commit paragraph, after "**Show included notes (N)** remains a separate disclosure for every file going in.", add:

    > **Show staged diff** discloses the staged diff of exactly those notes, so you can read what will be recorded before **Confirm commit**.

- [ ] **Step 8: Ratchets, ADR, markup, census, commit**

  - Raise the panel row and the workspace row to the measured values (dated comment "TASK-34000.30 N-36 (UI): View diff, its dialog seam and the staged-diff disclosure") and run `rat`.
  - Run `adr`. The dialog module and `file_notes_git_diff` must be imported only inside the handlers or under `TYPE_CHECKING`, so the module count is unchanged.
  - Run `$PY scripts/check_markup_interpolation.py`.
  - Census the new file whole after 3/3 green (expected `MINIMUM_FILES = 3115`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_file_notes_git_panel.py tldw_chatbook/Widgets/Library/library_file_notes_git_diff_dialog.py \
    tldw_chatbook/Widgets/Library/library_file_notes_workspace.py Tests/UI/test_library_file_notes_git_diff.py \
    Tests/Architecture/test_module_size_ratchet.py scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py \
    Docs/User_Guide/library/file-notes.md
  git commit -m "feat(file-notes-git): View diff from Session Git and the staged diff in Review commit

  TASK-34000.30 N-36 (AC#7 UI half): every row with a staged or unstaged
  change offers a read-only View diff; Review commit discloses the staged diff
  of the reviewed notes before Confirm commit.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 9: N-37 — unlinked Folder files keeps the Library rail in place with one centred empty state (AC#9, AC#10)

**Owner approval 2026-12-03: scope A (unlinked only).** As approved:
- **Before a folder is linked:**
  - the Library rail sits on the canvas's first row, exactly where it sits on Database Notes, and is open at 120x36;
  - at 60x24 there is no rail (and no grip), and the block is centred across the full width;
  - the work column shows one centred empty state: "No folder linked", the existing purpose sentence, primary **Choose folder…** (focused on arrival), and **Use \<folder\>** only when one is configured;
  - the authority line, folder row and purpose line above the body are hidden, except during a folder change, which keeps the folder row's wait controls.
- **Linked layout is unchanged**, so the rail moves down 2 rows on link.

Dossier §1.5, §3 (N-37) and the §6 Q1 mock.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_file_notes_workspace.py`:
  - imports;
  - `DEFAULT_CSS` (`:1117-1214`);
  - `_build_reader_work_pane` (`:2046`, its `return Vertical(editor_pane, id="file-notes-work")`);
  - `compose` (remove `#file-notes-empty-purpose`, `:2652-2663`);
  - `_sync_body_panes` (`:3477-3509`);
  - `_update_root_surface` (`:3511-3620`);
  - the root-change path in `set_root` (`:3245-3248`, where `FileNotesRootChanged` is posted);
  - the two `@on(Button.Pressed, …)` handlers (`:7573`, `:7609`).
- Modify: `tldw_chatbook/UI/Library_Modules/library_notes_controller.py`:
  - `_restore_library_notes_authority_focus` (`:2093-2101`);
  - `_sync_library_file_notes_reader_layout_from_shell` (`:3048-3097`);
  - a new helper next to it, plus one class attribute beside `_tree_reload_owed` (`:766`).
  - **Do not edit `_handle_file_notes_root_changed` (`:6156-6165`).** It sits inside open PR #3849's hunk `@@ -6163` (pre-flight ruling R3).
- Create: `Tests/UI/test_library_folder_files_unlinked_layout.py`
- Modify pins:
  - `Tests/UI/test_library_notes_riders_r_file_notes.py:80-115` (the two TASK-32173 pins);
  - every pre-link use of `#file-notes-choose-root`, `#file-notes-empty-purpose` or `#file-notes-use-sync-folder` in `test_library_crit8_waits.py`, `test_library_file_notes_git.py`, `test_library_file_notes_workspace.py`, `test_library_notes_import_escape_keeps_running.py`, `test_library_notes_move_never_false_conflicts.py`, `test_library_notes_riders_r_file_notes.py`, `test_library_notes_w5_picker_keyboard.py` and `test_library_notes_wave_file_notes.py`. Find them with `grep -rn -e file-notes-choose-root -e file-notes-empty-purpose -e file-notes-use-sync-folder Tests`.
- Modify: ratchet rows (workspace, controller), census, `Docs/User_Guide/library/file-notes.md:62-79`

**Interfaces:**
- Produces:
  - workspace ids `#file-notes-unlinked-empty`, `#file-notes-unlinked-title`, `#file-notes-unlinked-copy`, `#file-notes-unlinked-reason`, `#file-notes-unlinked-actions`, `#file-notes-empty-choose` and `#file-notes-empty-use-sync-folder`;
  - `LibraryNotesController._library_file_notes_layout_previous(previous, *, unlinked: bool) -> AdaptiveReaderEffectiveLayout | None`, and the class attribute `_file_notes_layout_was_unlinked: bool = False`.
- Removes: `#file-notes-empty-purpose`. Its copy moves to `#file-notes-unlinked-copy`.

- [ ] **Step 1: Write the REDs** (create `Tests/UI/test_library_folder_files_unlinked_layout.py`)

  ```python
  """Unlinked Folder files keeps the Library rail where Notes keeps it (TASK-34000.30, N-37).

  Owner approval 2026-12-03: scope A (unlinked only). With no folder linked,
  120x36 painted three full-width lines and ~25 blank rows with no Library
  rail at all; where the rail did paint it started 3-4 rows lower than on
  every other Library route. Boots of the production app on Library with the
  real Folder files workspace (no folder linked), measured against the same
  boot's Database Notes route.
  """

  from __future__ import annotations

  import pytest
  from textual.widgets import Button

  import Tests.UI._optional_module_stubs  # noqa: F401
  from Tests.UI.test_library_file_notes_workspace import (
      _production_workspace_context,
      _wait_until,
  )
  from tldw_chatbook.Notes.file_notes_replica import FileNotesReplica
  from tldw_chatbook.Widgets.Library.library_file_notes_workspace import (
      ROOT_CHANGE_CANCELLED_COPY,
      LibraryFileNotesWorkspace,
  )

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

  SIZES = [(60, 24), (80, 24), (100, 30), (120, 36), (160, 45), (235, 52)]


  def _anchor(shell) -> tuple[int, int] | None:
      """Top-left of the rail, else of its grip, else None."""
      for pane in (shell.library, shell.library_grip):
          if pane.display and pane.region.width > 0:
              return pane.region.x, pane.region.y
      return None


  def _painted_centre(app, widget, needle: str) -> float:
      strips = list(app.screen._compositor.render_strips())
      row = strips[widget.region.y].text
      start = row.index(needle)
      return start + len(needle) / 2


  async def _switch(screen, pilot, source: str) -> None:
      screen.query_one(f"#library-notes-source-{source}", Button).press()
      await _wait_until(
          pilot,
          lambda: screen._notes_state.source == source,
          f"the {source} source never took the canvas",
      )
      await pilot.pause()
      await pilot.pause()


  @pytest.mark.parametrize("size", SIZES, ids=[f"{w}x{h}" for w, h in SIZES])
  async def test_unlinked_folder_files_rail_sits_where_the_notes_rail_sits(size) -> None:
      """AC#10. RED on dev: no rail at 120x36, and y +3/+4 at 160x45."""
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with _production_workspace_context(workspace, size=size) as pilot:
              app = pilot.app
              screen = app.screen
              await _switch(screen, pilot, "database")
              database_anchor = _anchor(screen.query_one(".library-notes-route"))
              await _switch(screen, pilot, "files")
              shell = workspace._reader_shell
              assert shell is not None
              files_anchor = _anchor(shell)
              width = size[0]
              if width < 64:
                  # Owner ruling: no rail at 60x24; the block takes the width.
                  assert files_anchor is None
                  assert shell.work.region.width >= workspace.region.width - 1
              else:
                  assert files_anchor == database_anchor, (files_anchor, database_anchor)
              if width >= 120:
                  assert shell.library.display and shell.library.region.width > 0

              empties = [
                  widget
                  for widget in workspace.query("#file-notes-unlinked-empty")
                  if widget.display
              ]
              assert len(empties) == 1
              for selector in (
                  "#file-notes-recovery-review",
                  "#file-notes-authority",
                  "#file-notes-root-row",
              ):
                  assert not workspace.query_one(selector).display, selector
              title = workspace.query_one("#file-notes-unlinked-title")
              work = shell.work.region
              centre = _painted_centre(app, title, "No folder linked")
              assert abs(centre - (work.x + work.width / 2)) <= 1, (centre, work)
              await _wait_until(
                  pilot,
                  lambda: getattr(screen.focused, "id", None) == "file-notes-empty-choose",
                  f"Choose folder… is not focused on arrival: {screen.focused!r}",
              )
      finally:
          await workspace.shutdown()
          replica.close()


  async def test_a_refused_pick_before_any_link_says_why_in_the_empty_state() -> None:
      """Review Focus 5: the reason the hidden folder row used to carry."""
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
              workspace._report_root_change_reason(ROOT_CHANGE_CANCELLED_COPY)
              await pilot.pause()
              reason = workspace.query_one("#file-notes-unlinked-reason")
              assert reason.display
              assert ROOT_CHANGE_CANCELLED_COPY in str(reason.render())
              choose = workspace.query_one("#file-notes-empty-choose", Button)
              assert choose.display and not choose.disabled and choose.focusable
      finally:
          await workspace.shutdown()
          replica.close()


  async def test_linking_after_the_empty_state_opens_the_file_list(tmp_path) -> None:
      """Scope A: the linked layout is unchanged -- the list opens at 100x30
      (the unlinked layout is never hysteresis for the first linked one)."""
      vault = tmp_path / "vault"
      vault.mkdir()
      (vault / "note.md").write_text("note", encoding="utf-8")
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with _production_workspace_context(workspace, size=(100, 30)) as pilot:
              workspace._root_selected(vault)
              await _wait_until(
                  pilot,
                  lambda: workspace.root is not None
                  and workspace._reader_shell.items.display,
                  "the file list never opened after linking",
              )
              assert workspace.query_one("#file-notes-root-row").display
              assert not workspace.query_one("#file-notes-unlinked-empty").display
      finally:
          await workspace.shutdown()
          replica.close()
  ```

- [ ] **Step 2: Run the REDs**

  ```zsh
  t Tests/UI/test_library_folder_files_unlinked_layout.py
  ```

  Expected, in the order the assertions run (pre-flight §2, T9):
  - **60x24:** fails first at `shell.work.region.width >= workspace.region.width - 1`, because dev hides the work column before a link (width 0).
  - **80x24, 100x30, 120x36:** fails at the anchor equality. Dev shows no Folder files rail or grip there (`files_anchor` is `None`) while Database Notes shows its rail or grip. If Database Notes also shows neither at one of these sizes, that node passes the anchor and fails at `len(empties) == 1` instead. Record which.
  - **160x45, 235x52:** fails at the anchor equality too. The y is +3/+4 rows, below the three top rows.
  - Every one of these is a valid AC#10 reason.
  - The refused-pick test fails with `NoMatches` for `#file-notes-unlinked-reason`.
  - The link test passes on dev. It is a **guard** for the hysteresis handling (not counted toward AC#11).

  Record the dev anchors you see for Database Notes at each size. The implementation must match them.

- [ ] **Step 3: Workspace — the empty state in the work column**

  In `_build_reader_work_pane`, replace `return Vertical(editor_pane, id="file-notes-work")` with:

  ```python
          # TASK-34000.30 (N-37, owner approval 2026-12-03, scope A): before a
          # folder is linked the work column holds one centred empty state in
          # place of the editor, beside the Library rail.
          self._unlinked_choose = Button(
              "Choose folder…",
              id="file-notes-empty-choose",
              classes="console-action-primary",
              compact=True,
          )
          use_configured = Button(
              "Use folder", id="file-notes-empty-use-sync-folder", compact=True
          )
          use_configured.display = False
          reason = Static("", id="file-notes-unlinked-reason", markup=False)
          reason.display = False
          unlinked = Vertical(
              Static("No folder linked", id="file-notes-unlinked-title", markup=False),
              Static(
                  FOLDER_FILES_EMPTY_COPY,
                  id="file-notes-unlinked-copy",
                  classes="destination-purpose",
                  markup=False,
              ),
              reason,
              Horizontal(
                  self._unlinked_choose,
                  use_configured,
                  id="file-notes-unlinked-actions",
              ),
              id="file-notes-unlinked-empty",
          )
          unlinked.display = self._root is None
          return Vertical(editor_pane, unlinked, id="file-notes-work")
  ```

  `self._root` must be set before the first `_build_reader_work_pane` call. Check `__init__`: if it is not set yet, default `unlinked.display = True` and let `_sync_body_panes` correct it.

  In `compose`, delete the `purpose = Static(FOLDER_FILES_EMPTY_COPY, id="file-notes-empty-purpose", …)` block (and its `purpose.display = …` / `yield purpose`). Then delete the `#file-notes-empty-purpose` display update in `_update_root_surface`.

  In `DEFAULT_CSS`, add:

  ```css
      /* TASK-34000.30 (N-37): the one unlinked empty state, centred in the
         work column (the whole width where the rail is closed). */
      #file-notes-unlinked-empty {
          height: 1fr;
          width: 100%;
          align: center middle;
      }

      #file-notes-unlinked-empty > Static {
          width: 100%;
          height: auto;
          text-align: center;
      }

      #file-notes-unlinked-title {
          text-style: bold;
          margin-bottom: 1;
      }

      #file-notes-unlinked-reason {
          color: $warning;
          margin-top: 1;
      }

      #file-notes-unlinked-actions {
          width: 100%;
          height: auto;
          align: center middle;
          margin-top: 1;
      }

      #file-notes-empty-choose,
      #file-notes-empty-use-sync-folder {
          width: auto;
          min-width: 0;
          margin: 0 1;
      }
  ```

  Keep the CSS in this `DEFAULT_CSS`. **Do not** edit `css/features/_library.tcss`: that forces a bundle regeneration.

- [ ] **Step 4: Workspace — panes, top rows, buttons, reason**

  Replace `_sync_body_panes`'s pane block. Update its docstring: TASK-32173 kept the rail; TASK-34000.30 shows the work column with the empty state and the grip whenever the rail can open.

  ```python
          linked = self._root is not None
          shell = self._reader_shell
          if shell is not None:
              # ``library`` is deliberately absent: the resolver owns it.
              shell.items.display = linked and shell.effective_layout.items_open
              shell.items_grip.display = linked
              # TASK-34000.30 (N-37): the rail's grip belongs to every width
              # that can seat a rail; below that the block takes the width.
              shell.library_grip.display = (
                  linked or self.size.width >= LIBRARY_EMERGENCY_WIDTH
              )
              hides_work = linked and self._navigator_hides_work(shell.effective_layout)
              shell.work.display = not hides_work
              self._navigator_manage.display = linked and hides_work
          for selector, shown in (
              ("#file-notes-editor-pane", linked),
              ("#file-notes-unlinked-empty", not linked),
          ):
              try:
                  self.query_one(selector).display = shown
              except NoMatches:
                  pass
  ```

  Then keep the existing `#file-notes-body` `-no-root` class lines. Import `LIBRARY_EMERGENCY_WIDTH` from `tldw_chatbook.Utils.library_rail_width`.

  If the parity test shows Database Notes hides or shows its grip differently at some width ≥ 64, read how the Database shell decides there and mirror that decision. Record it in your report. Never weaken the assertion.

  In `_update_root_surface`, right after `choose.disabled = (…)`:

  ```python
          # TASK-34000.30 (N-37): pre-link, the empty state's Choose folder…
          # follows the row's own gate, and the rows above the body are hidden
          # -- except during a folder change, whose wait controls live there.
          self._unlinked_choose.disabled = choose.disabled
          unlinked = self._root is None and self._structural_wait is None
          for selector in ("#file-notes-authority", "#file-notes-root-row"):
              try:
                  self.query_one(selector).display = not unlinked
              except NoMatches:
                  pass
  ```

  Where `sync_folder` and the `#file-notes-use-sync-folder` call are computed, mirror the same visibility and label onto the empty state:

  ```python
          # TASK-34000.30 (N-37, ruling R3): a Button label parses Rich markup,
          # and the folder name is the user's (CLAUDE.md, TASK-1513) -- escaped
          # once here for both buttons, which also closes the root row's own gap.
          use_label = (
              None
              if sync_folder is None
              else f"Use {escape_markup(_folder_label(sync_folder))}"
          )
          self._show_root_row_button(
              "#file-notes-use-sync-folder",
              wait is None and sync_folder is not None,
              label=use_label,
          )
          self._show_root_row_button(
              "#file-notes-empty-use-sync-folder",
              wait is None and sync_folder is not None,
              label=use_label,
          )
  ```

  Import `escape_markup` beside the module's existing `validate_text_input` import: `from tldw_chatbook.Utils.input_validation import escape_markup, validate_text_input` (`:120`). Existing tests that read the label (`"Use synced-notes"`, `"Use /"` in `test_library_notes_wave_file_notes.py`) are unchanged, because those names carry no markup. Add this test to `Tests/UI/test_library_folder_files_unlinked_layout.py` (Step 1's file):

  ```python
  async def test_a_configured_folder_name_with_markup_labels_use_literally(
      tmp_path, monkeypatch
  ) -> None:
      """R3: the Use <folder> label escapes the user's folder name."""
      import tldw_chatbook.Widgets.Library.library_file_notes_workspace as workspace_module

      configured = tmp_path / "[b]vault"
      configured.mkdir()

      def sync_directory_setting(section, key=None, default=None):
          if (section, key) == ("notes", "sync_directory"):
              return str(configured)
          return default

      monkeypatch.setattr(workspace_module, "get_cli_setting", sync_directory_setting)
      replica = FileNotesReplica(":memory:")
      workspace = LibraryFileNotesWorkspace(root=None, replica=replica)
      try:
          async with _production_workspace_context(workspace, size=(120, 36)) as pilot:
              await pilot.pause()
              use = workspace.query_one("#file-notes-empty-use-sync-folder", Button)
              assert use.display
              assert str(use.label) == "Use [b]vault"
      finally:
          await workspace.shutdown()
          replica.close()
  ```

  In the `if self._root is None:` branch, after `status.update(self._root_status_summary)`:

  ```python
              try:
                  unlinked_reason = self.query_one("#file-notes-unlinked-reason", Static)
              except NoMatches:
                  pass
              else:
                  unlinked_reason.update(reason)
                  unlinked_reason.display = bool(reason)
  ```

  Handlers: add a second decorator to each existing one, so both ids reach the same body:

  ```python
      @on(Button.Pressed, "#file-notes-choose-root")
      @on(Button.Pressed, "#file-notes-empty-choose")
      async def _choose_root(self, event: Button.Pressed) -> None:
  ```

  ```python
      @on(Button.Pressed, "#file-notes-use-sync-folder")
      @on(Button.Pressed, "#file-notes-empty-use-sync-folder")
      def _use_configured_sync_folder(self, event: Button.Pressed) -> None:
  ```

  Then run `grep -n "_root_row_has_focus\|#file-notes-root-row\|file-notes-choose-root" tldw_chatbook/Widgets/Library/library_file_notes_workspace.py`. For every focus helper, F6/Tab target or footer hint that lands on the folder row pre-link, give it the empty state's **Choose folder…** instead (lesson "Hiding a control silently kills every route that lands on it", TASK-33622.5). List each one in your report.

- [ ] **Step 5: Controller — focus, layout budget, re-sync on link**

  `_restore_library_notes_authority_focus`, the `files` selectors:

  ```python
                  # TASK-41601: the Files search box when its pane is open.
                  # TASK-34000.30 (N-37): before a folder is linked, the empty
                  # state's Choose folder…; the folder row's control last.
                  workspace = self._library_file_notes_workspace
                  linked = workspace is not None and workspace.root is not None
                  selectors = (
                      ("#file-notes-search",) if linked else ("#file-notes-empty-choose",)
                  )
                  selectors += ("#file-notes-choose-root",)
  ```

  New class attribute, next to `_tree_reload_owed` (`:766`), with the class's comment style:

  ```python
      #: TASK-34000.30 (N-37): whether the last Folder files layout was resolved
      #: with no folder linked. The first linked resolve after it drops the
      #: unlinked layout as hysteresis (``_library_file_notes_layout_previous``).
      _file_notes_layout_was_unlinked: bool = False
  ```

  New helper, right before `_sync_library_file_notes_reader_layout_from_shell`:

  ```python
      def _library_file_notes_layout_previous(
          self,
          previous: AdaptiveReaderEffectiveLayout | None,
          *,
          unlinked: bool,
      ) -> AdaptiveReaderEffectiveLayout | None:
          """The layout to use as hysteresis for this resolve, or None.

          TASK-34000.30 (N-37): an unlinked layout budgets no file list, so as
          the previous layout it would keep the list shut near a breakpoint on
          the first linked resolve. That resolve is a fresh visit instead.
          """
          crossed_to_linked = self._file_notes_layout_was_unlinked and not unlinked
          self._file_notes_layout_was_unlinked = unlinked
          return None if crossed_to_linked else previous
  ```

  `AdaptiveReaderEffectiveLayout` is imported in this module already (`grep -n "AdaptiveReaderEffectiveLayout" tldw_chatbook/UI/Library_Modules/library_notes_controller.py`). If it is not, import it from `tldw_chatbook.Utils.adaptive_reader_state`.

  `_sync_library_file_notes_reader_layout_from_shell`:
  - after the `previous = None` normalisation, add `previous = self._library_file_notes_layout_previous(previous, unlinked=workspace.root is None)`;
  - replace the automatic-priority and preferences lines with:

  ```python
          unlinked = workspace.root is None
          if priority is None and automatic_priority and not unlinked:
              if workspace.narrow and workspace._narrow_view == "navigator":
                  priority = "items"
              elif previous is not None and previous.priority_pane == "items":
                  previous = dataclasses.replace(previous, priority_pane=None)
          preferences = self._library_notes_work_first_preferences(
              self._library_file_notes_reader_preferences
          )
          if unlinked:
              # TASK-34000.30 (N-37): no file list or editor before a folder is
              # linked, so the rail is budgeted against the empty state alone
              # (open at 120x36). Not persisted.
              preferences = dataclasses.replace(preferences, items_open=False)
          elif workspace.narrow and workspace._narrow_view == "editor":
              preferences = dataclasses.replace(preferences, items_open=False)
  ```

  **The re-sync on link comes from the workspace's own root-change path, never from `_handle_file_notes_root_changed`** (that function is inside PR #3849's hunk, ruling R3). A re-sync is required:
  - The unlinked layout has the file list closed, so after a link nothing else re-resolves the layout, and the list would stay shut.
  - On dev the unlinked layout already budgeted the list, so dev never needed one.

  In the workspace's `set_root`, right after `self.post_message(FileNotesRootChanged(root).set_sender(self))` (`:3247-3248`), inside the same `if previous_root != self._root:`:

  ```python
                  # TASK-34000.30 (N-37): ask the screen to re-resolve the shared
                  # shell -- the unlinked layout had no file list to open. The
                  # controller drops the unlinked layout as hysteresis
                  # (``_library_file_notes_layout_previous``).
                  if self._reader_shell_external:
                      self.post_message(AdaptiveReaderShellResized())
  ```

  `AdaptiveReaderShellResized` is already imported here (`:125`), and the workspace already posts it at `:2146` and `:3788`. The screen routes it to `_sync_library_file_notes_reader_layout_from_shell` (`library_screen.py:7410-7425`), and that method calls the new helper. **Do not edit `library_screen.py` or `_handle_file_notes_root_changed` in this task.**

  Unit pin for the helper (append to `Tests/UI/test_library_folder_files_unlinked_layout.py`):

  ```python
  async def test_the_first_linked_layout_after_an_unlinked_one_drops_hysteresis() -> None:
      """R3: the helper, without a boot -- unlinked, then linked once, then linked.

      ``async`` only because the module's ``pytestmark`` marks every test
      asyncio; it awaits nothing."""
      from types import SimpleNamespace

      from tldw_chatbook.UI.Library_Modules.library_notes_controller import (
          LibraryNotesController,
      )

      previous = object()
      fake = SimpleNamespace(_file_notes_layout_was_unlinked=False)
      helper = LibraryNotesController._library_file_notes_layout_previous
      assert helper(fake, previous, unlinked=True) is previous
      assert helper(fake, previous, unlinked=False) is None
      assert helper(fake, previous, unlinked=False) is previous
  ```

  On dev this test fails with `AttributeError: … '_library_file_notes_layout_previous'` (capability-absent, R5). It pins the helper only; the boot-level guard is `test_linking_after_the_empty_state_opens_the_file_list`.

- [ ] **Step 6: Rewrite the pins**

  In `Tests/UI/test_library_notes_riders_r_file_notes.py`:
  - `test_folder_files_keeps_the_rail_before_a_folder_is_linked`: keep the rail assertion and items/items-grip hidden. Replace `assert not work.display` with `assert work.display`, then assert `#file-notes-unlinked-empty` is displayed and `#file-notes-editor-pane` is not. Update the docstring to cite TASK-34000.30 and the 2026-12-03 approval.
  - `test_compact_folder_files_paints_no_shell_before_linking`: rename it to `test_compact_folder_files_centres_the_empty_state_before_linking`. Assert at 60x24:
    - `not _library.display` and `not _library_grip.display`;
    - `work.display`;
    - `#file-notes-unlinked-empty` displayed;
    - `#file-notes-empty-choose` displayed;
    - `#file-notes-root-row` hidden.

  Every other pre-link use of the three old ids (grep in the Files list) follows these rules:
  - a press of `#file-notes-choose-root` before link becomes `#file-notes-empty-choose`;
  - a press of `#file-notes-use-sync-folder` before link becomes `#file-notes-empty-use-sync-folder`;
  - reads of `#file-notes-empty-purpose` become `#file-notes-unlinked-copy`;
  - post-link uses ("Change…") stay as they are.

  Keep every assertion's claim. Only the control's identity changes. List each edited node in your report.

- [ ] **Step 7: Run green, then every Folder files suite**

  ```zsh
  t Tests/UI/test_library_folder_files_unlinked_layout.py
  tn Tests/UI/test_library_notes_riders_r_file_notes.py Tests/UI/test_library_notes_wave_file_notes.py Tests/UI/test_library_crit8_waits.py \
     Tests/UI/test_library_notes_import_escape_keeps_running.py Tests/UI/test_library_notes_w5_picker_keyboard.py \
     Tests/UI/test_library_notes_move_never_false_conflicts.py
  tn Tests/UI/test_library_file_notes_workspace.py Tests/UI/test_library_file_notes_git.py Tests/UI/test_library_notes_folder_files_owed_reload.py
  t "Tests/UI/test_library_note_export_responsiveness.py::test_an_export_finishing_under_folder_files_never_focuses_the_hidden_database_pane"
  t Tests/UI/test_library_file_notes_git_diff.py
  ```

  Why the last two lines (pre-flight §1, pairs 2-9 and 8-9):
  - Task 2's export guard waits for focus under **unlinked** Folder files, and this task moves that arrival focus to `#file-notes-empty-choose`.
  - Task 8's diff file imports `_workspace_fixture` from `test_library_file_notes_git.py`, whose pre-link pins this task rewrites.

  `test_the_slow_wait_row_keeps_every_control_on_pane_at_60_columns[unlinked]` must stay green. It proves the wait controls stay reachable pre-link. Compare every red with dev by test id.

- [ ] **Step 8: User Guide** (`Docs/User_Guide/library/file-notes.md:62-79`)

  Replace the Library navigation bullet's text from "The rail is there before a folder is linked too …" to "… takes the full canvas width there." with:

  ```markdown
  Before a folder is linked, the rail
  sits where it sits on every other Library route — on the canvas's first row
  — and opens down to about 80 columns (120x36 included); at 60 columns it
  closes and the empty state takes the whole width. Its collapse grip is there
  from the start. Once a folder is linked, the folder row appears above the
  body, so the rail starts two rows lower.
  ```

  In the Folder link row bullet, replace "before setup the status reads "Choose a notes folder." … offers that folder directly." with:

  ```markdown
  before setup this row is hidden, and the work area shows one centred empty
  state instead: "No folder linked", the sentence "Folder files edits Markdown
  files in a folder on disk, in place. Nothing is copied into the Library.",
  and **Choose folder…** (focused when you arrive). When a notes folder is
  already configured, **Use \<folder\>** sits beside it. If a folder change
  ends without linking one, its reason shows in the empty state. While a
  folder change runs, the row reappears with its wait controls.
  ```

- [ ] **Step 9: Ratchets, ADR, markup, census, commit**

  - Raise the workspace row and the `library_notes_controller.py` row to the measured values (dated comment "TASK-34000.30 N-37 (owner approval 2026-12-03, scope A): the unlinked Folder files empty state and rail budget") and run `rat`.
  - Run `adr` and `$PY scripts/check_markup_interpolation.py`.
  - Census the new file whole after 3/3 green (expected `MINIMUM_FILES = 3116`). Run `cen`.

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_file_notes_workspace.py tldw_chatbook/UI/Library_Modules/library_notes_controller.py \
    Tests/UI/test_library_folder_files_unlinked_layout.py Tests/UI/test_library_notes_riders_r_file_notes.py \
    Tests/UI/test_library_crit8_waits.py Tests/UI/test_library_file_notes_git.py Tests/UI/test_library_file_notes_workspace.py \
    Tests/UI/test_library_notes_import_escape_keeps_running.py Tests/UI/test_library_notes_move_never_false_conflicts.py \
    Tests/UI/test_library_notes_w5_picker_keyboard.py Tests/UI/test_library_notes_wave_file_notes.py \
    Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py \
    scripts/ui_pr_gate_census.txt scripts/check_ui_pr_gate_census.py Docs/User_Guide/library/file-notes.md
  git commit -m "fix(file-notes): unlinked Folder files keeps the Library rail in place with one centred empty state

  TASK-34000.30 N-37 (AC#10; owner approval 2026-12-03, scope A, unlinked
  only): the rail sits on the canvas's first row and opens at 120x36; the work
  column shows 'No folder linked' with Choose folder… focused; the linked
  layout is unchanged.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  These are the eight files the Step 6 grep finds at dev. Staging one Step 6 left untouched is harmless. If the grep found a file not listed here, add it by name. Never use `git add -A`.

---

## Final verification checklist (run by the coordinator, not an implementer)

- [ ] **1. Rebase state and range.**
  - Fetch and check how far behind origin/dev the branch is:
    ```zsh
    cd $W && git fetch origin && git log --oneline origin/dev..HEAD | cat
    git rev-list --count HEAD..origin/dev
    ```
  - If #3849 or #3834 landed, rebase (`git rebase origin/dev`) and re-run the ratchet rows (dev's rows plus this PR's growth, measured).

- [ ] **2. Light-tier selection, then run every selected file.**
  ```zsh
  cd $W && BASE=$(git merge-base origin/dev HEAD) && HEAD_SHA=$(git rev-parse HEAD) && \
  $PY -c "import json,sys; from pathlib import Path; sys.path.insert(0,'scripts/ci'); import tier_policy as t; print(json.dumps(t.select_changes(t.changed_paths('$BASE','$HEAD_SHA'), Path.cwd()), indent=1))" > $S/light.json
  $PY -c "import json; print('\n'.join(json.load(open('$S/light.json'))['targets']))" > $S/light.txt
  tn $(cat $S/light.txt)
  ```
  Every red is fixed on the branch or proven shared with dev and reported. A shared red still fails the PR (lesson TASK-33621.197).

- [ ] **3. Guards.**
  ```zsh
  rat; adr; cen
  t Tests/Architecture
  (cd $W && $PY scripts/check_markup_interpolation.py)
  (cd $W && $PY scripts/check_persistent_diagnostic_inventory.py)   # read every drift row before any --write
  (cd $W && env PYTHON=$PY ./scripts/preflight.sh)
  uvx ruff@0.16.6 check tldw_chatbook --select F
  env $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest Tests --collect-only -q -p no:cacheprovider --rootdir=$W 2>&1 | tail -3
  ```
  Every check exits 0. Collection shows `N tests collected` with zero errors.

- [ ] **4. Census re-run.**
  - Every new census entry runs 3/3 green serially: `for i in 1 2 3; do t <entries from this PR>; done`.
  - `MINIMUM_FILES` equals `grep -vc '^#\|^$' scripts/ui_pr_gate_census.txt`.

- [ ] **5. Live verification (AC#12).** Run at 160x45, 120x36 and 60x24 in an isolated profile with a synced folder and a git-backed vault. Follow the `verify` skill and `backlog/docs/lessons-live-verification.md`.
  - Profile setup:
    ```zsh
    L=$W/.superpowers/sdd/2026-12-03-task-34000-polish-2/scratch/live
    mkdir -p $L/cfg $L/xc $L/xd $L/synced $L/vault
    : > $L/cfg/config.toml   # then add [notes] sync_directory = "$L/synced" (absolute), nothing else
    git -C $L/vault init --initial-branch=main && printf 'old\n' > $L/vault/README.md && printf 'x\n' > "$L/vault/-n.md" \
      && git -C $L/vault add -- README.md -n.md && git -C $L/vault -c user.name=t -c user.email=t@t commit -m init
    export TLDW_CONFIG_PATH=$L/cfg/config.toml XDG_CONFIG_HOME=$L/xc XDG_DATA_HOME=$L/xd PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
    ```
  - Launch per size, from `$W`, with `PYTHONPATH=$W:$W/packages/tldw_profile_core/src`, in a tmux pane sized to the terminal size: `$PY -m tldw_chatbook.app`. Capture each step as a `.txt` frame under `$L/captures/`.

  | AC | What to do and capture |
  |---|---|
  | #1/#2 | Library ▸ Notes ▸ Add from files… ▸ Keep a folder synced on `$L/synced`, then activate. Open Manage sync folders right after a relaunch, before sync settles. Capture "Reading sync history…" if the first frame catches it, then "Couldn't read sync history for N folder(s)." with **Retry**. If the window is missed, capture the receipt row instead; "No writes yet." must never sit beside a failure. Press **Retry**. |
  | #6 | The activation receipt shows no "starts after this root is activated" line, and **Resolution history** opens. |
  | #4/#5 | Make a conflict (edit the note and its file), then **View comparison**. Both times read "YYYY-MM-DD HH:MM" with one "(newer)", and no "ns" and no "T". |
  | #3 | Import once a folder of 10 `.md` files into a new folder, then **View 10 imported notes**. The destination is expanded, the first imported note is focused and visible. |
  | #7/#8 | Folder files ▸ link `$L/vault`. Edit README.md and `-n.md`, Manage ▸ Review session changes ▸ Trust. **View diff** on each row (unstaged), **Stage**, **View diff** again (staged), **Commit staged** ▸ **Review commit** ▸ **Show staged diff** before **Confirm commit**. Leave Session Git and come back while in review: the disclosure must reload, not stay on "Loading the staged diff…". Optionally make a merge conflict in a copy of the vault: its row offers **View diff** with the unmerged diff. |
  | #10 | With no folder linked (fresh profile, or unlink by a new `XDG_DATA_HOME`), Folder files at each size: the rail on row 1 (open at 120x36, absent at 60x24), one centred "No folder linked", **Choose folder…** focused. |

- [ ] **6. Task file.**
  - Record the owner approval under AC#9, then tick AC#1-#12:
    ```zsh
    backlog task edit TASK-34000.30 --check-ac 9 --notes "Owner approval 2026-12-03: scope A (unlinked only) — rail on the canvas's first row, open at 120x36, one centred 'No folder linked' empty state with Choose folder… focused and Use <folder> only when configured; 60x24 no rail, block full-width; linked layout unchanged (rail moves down 2 rows on link)."
    ```
    Check how `backlog task edit` takes `--check-ac` with `backlog task edit --help`, and see `backlog/docs/lessons-backlog-hygiene.md`.
  - Add `## Implementation Notes` covering:
    - each finding's approach and files;
    - the ratchet raises and census entries with their measured numbers;
    - the planner rulings (diff dialog; staged diff collapsed by default);
    - the follow-ups (a)/(b)/(c);
    - the live-capture paths and the branch/date verified.
  - Mention the out-of-scope observation from dossier §1.3: `abandon_setup` still treats an activated setup review as provisional. File it if it is not already filed (step 7).

- [ ] **7. Follow-up tasks.** Create them with IDs swept against origin/dev and all worktrees (`backlog/docs/lessons-backlog-hygiene.md`).
  - **Folder files linked-layout rail parity (scope B):** move the authority and folder rows into the work column in both states so the rail never moves on link. It touches the TASK-36513 linked-row fit pins, and needs its own owner approval.
  - **`abandon_setup` treats an activated setup review as provisional:** dossier §1.3 side observation. It calls `runtime.abandon_setup` on a now-active root and swallows the error. Note that `LastingSyncReview.activated` (Task 5) is the fact that fix needs.
  - **TASK-32578:** add a note that N-35 replaced only the fallback branches. Its three reason codes and its table pin are still open.

- [ ] **8. Lessons.** Add an entry to `backlog/docs/lessons-*.md` only if a task surfaced a generalisable trap. State the incident.
