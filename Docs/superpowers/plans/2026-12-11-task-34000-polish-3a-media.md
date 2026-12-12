# TASK-34000.32 polish-3a: Media reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In the Library Media reader, the analysis and metadata forms take keyboard focus and give it back, no row says "loaded" beside an empty Reader, a local file's original can be revealed (and no More item does nothing), the mode strip fits at 80 columns, Library labels that do not fit say so, and a Media selection becomes a cross-page basket with a bulk Keywords… action.

**Architecture:** Each change lands in the module that already owns the behaviour. The Media controller (`UI/Library_Modules/library_media_controller.py`) owns focus, the loaded marker, the reveal press, the basket and the keyword worker. The pure state modules (`Library/library_media_viewer_state.py`, `Library/library_media_state.py`, `Library/row_selection.py`) own the decisions a test can make without an app. The widgets (`library_media_viewer.py`, `library_media_canvas.py`) only compose what the state says. One new module, `Utils/file_manager_reveal.py`, is imported lazily by both its callers (ADR-097). The ADR-067 amendment lands in the same task as the basket.

**Tech Stack:** Python ≥3.12, Textual 8.2.8 (Pilot, `_compositor.render_strips()`), real SQLite (`MediaDatabase` + `LocalMediaReadingService`) for the keyword writes, pytest + pytest-asyncio (`asyncio_mode = "auto"`) + pytest-timeout.

**Spec:** `backlog/tasks/task-34000.32 - Media-reader-analysis-editor-gets-focus-honest-loaded-marker-cross-page-selection-labels.md` (the authority). Current causes with file:line citations on this exact tree (origin/dev d8e6e3b175): `.superpowers/sdd/2026-12-11-task-34000-polish-3/scratch/reverify-32.md` (the "dossier"). Read both before your task.

---

## Global Constraints

Every task's requirements include this section.

**Worktree and read-only rules**
- Work only in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-3` (branch `fix/task-34000-polish-3a`, base d8e6e3b175).
- Read the task file, the dossier section for your finding, and the `backlog/docs/lessons-testing-evidence.md` entries this plan cites. That file is 27k lines; find an entry with `grep -n "^## <title words>"`.
- Never open `*-api-key.txt`. Never `git stash`, never `git add -A` / `git add .`: stage the exact paths each task lists. Do not push; the coordinator pushes.
- Commits: conventional style (`fix(library-media): …`, `feat(…)`, `test(…)`, `docs(…)`). The body names the finding (`TASK-34000.32 L-07`). The last line is exactly `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**Files this PR must NOT edit** (they conflicted on every dev merge while the last two PRs sat queued; the final checklist files their changes as follow-up PRs):
- `scripts/ui_pr_gate_census.txt`
- `scripts/check_ui_pr_gate_census.py`
- `backlog/docs/lessons-*.md`

Because the census cannot change here, **never rename or delete an existing test that the census names**: run `grep -n "<test name>" scripts/ui_pr_gate_census.txt` before renaming or deleting any test, and change only its docstring and asserts if it is listed. (Task 3 deletes one test, `test_library_shell_media_viewer_open_posts_navigate_to_screen`; it is not listed.)

**Test-file budget (dev-light lane cap: ≤ 20 changed test files; its job times out at 40 minutes)**
- Prefer the three new small files this plan creates over growing big ones. Never add a test to a file over ~3,000 lines unless this plan names it.
- The planned set is 15 files. Every task reports the running count (`tcount` below) in its report. If a task would push it past 20, STOP and report before committing.

  | Task | Files (new **bold**) |
  |---|---|
  | 1 | `Tests/UI/test_library_media_editor_dirty_escape.py`, `Tests/Architecture/test_library_media_wiring.py`, `Tests/Architecture/test_library_modules_size_ratchet.py` |
  | 2 | `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py` |
  | 3 | **`Tests/UI/test_library_media_reveal_original.py`**, `Tests/UI/test_library_phase_c_region_ownership.py`, `Tests/UI/test_library_shell.py`, `Tests/UI/test_library_media_render_fixes.py`, `Tests/Architecture/test_screen_size_ratchet.py` |
  | 4 | **`Tests/UI/test_library_label_census_80x24.py`** (Task 5 extends it) |
  | 6 | `Tests/Library/test_row_selection.py`, **`Tests/UI/test_library_media_cross_page_selection.py`** (Tasks 6b and 7 extend it), `Tests/UI/test_library_multiselect_media.py`, `Tests/UI/test_review_set_walker.py`, `Tests/Architecture/test_module_size_ratchet.py` (the `canvas_sync.py` row; Task 7 raises it again) |
  | 6b | none new (edits the cross-page file, `test_library_shell.py` and `test_library_multiselect_media.py`, all already counted) |

**Test commands.** Paste this block into each zsh before running anything. `PYTHONPATH` must carry this worktree: the shared venv's editable install points elsewhere.

```zsh
W=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-3
WB=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-3-base   # detached base, for paired adr
S=$W/.superpowers/sdd/2026-12-11-task-34000-polish-3/scratch/gates                        # logs only
CI=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.polish3-ci                # HOME/XDG/basetemp, OUTSIDE the worktree
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
BASE=d8e6e3b175
mkdir -p $S $CI/home $CI/xc $CI/xd $CI/xcache
[ -d $WB ] || git -C $W worktree add --detach $WB $BASE
ENVS=(HOME=$CI/home XDG_CONFIG_HOME=$CI/xc XDG_DATA_HOME=$CI/xd XDG_CACHE_HOME=$CI/xcache PYTHONDONTWRITEBYTECODE=1 PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring)
# t: CI shape -- TLDW_CONFIG_PATH unset, scratch HOME/XDG outside the worktree, null keyring,
# no helper plugin, serial. The ONLY run that may call a new or edited test green.
t()  { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tn: the same with 4 workers, for whole large files.
tn() { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tb: the CI-shaped run against the detached BASE tree (to prove a red is shared with dev).
tb() { (cd $WB && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$WB:$WB/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=600 --rootdir=$WB --basetemp=$CI/bt-$$-$RANDOM) }
# tw: comparison aid ONLY, for an existing Tests/UI file that dies at setup with
# RecoveryRequired: raw_source_selection_changed. Never use it to call a test green.
tw() { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug:$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p w1b_bootstrap_plugin -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# adr / adrb: the ADR-097 pre-import payload budget on HEAD / on BASE. Run both, quote both census lines.
_adr() { (cd $1 && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug_all:$1:$1/packages/tldw_profile_core/src $PY -m pytest Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget -s -q -p all_bootstrap_plugin -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$1 --basetemp=$CI/bt-adr-$RANDOM 2>&1 | grep -E "PREIMPORT PAYLOAD CENSUS|passed|failed|Error" | tail -4) }
adr()  { _adr $W; }
adrb() { _adr $WB; }
# rat: size ratchets and the Media wiring census.
rat() { t Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_library_media_wiring.py; }
# css: rebuild the generated sheets, then the governance and boot-bytes gates.
css() { (cd $W && $PY tldw_chatbook/css/build_css.py) && t Tests/UI/test_component_pattern_governance.py Tests/UI/test_design_token_governance.py Tests/Performance/test_boot_css_byte_budget.py; }
# tcount: changed test files so far (tracked edits + new untracked), against the 20 cap.
tcount() { (cd $W && { git diff --name-only $BASE -- Tests; git ls-files --others --exclude-standard -- Tests; } | sort -u | wc -l) }
# mk: markup-interpolation guard (TASK-1513).
mk() { (cd $W && $PY scripts/check_markup_interpolation.py) }
```

**Evidence rules**
- **A RED is real only when it fails on the base code for the stated reason.** Run each new test before the fix, read the assertion message, and quote it in your report. A fixture error, a timeout on an unrelated wait, or an `ImportError` of something that exists is not a RED: fix the test until it fails for the stated reason.
- **Capability-absent REDs count** when the failure names the missing capability (a `ModuleNotFoundError` for `tldw_chatbook.Utils.file_manager_reveal`, an `AttributeError` for `_mode_toolbar_labels`, an `ImportError` for a new name). Put every such import **inside the test body**, never at module top, so each node fails alone and the file still collects.
- A test labelled **guard** passes on the base on purpose: it pins behaviour the fix must keep. Guards never count as AC#9's "fail on current dev".
- A run that prints "no tests ran", "0 passed" or no count is a **failure**. Pass only on a nonzero count you read.
- **Focus claims** ("never lands on X") are proven by recording every `set_focus` write, not by the end state (lesson "A focus test that checks only where focus ends passes a moment on a hidden control", TASK-41601).
- **User input is driven as input.** A key press is `pilot.press(...)` on a focused control; a programmatic `.press()` or `.focus()` is not the user's move (lessons "A programmatic `.focus()` is not the user's keystroke…" and "A focus test that never makes the user's move…", TASK-38981). A click during updates is posted **terminal-shaped** (MouseDown then MouseUp through the driver, helper `_terminal_click` below); `pilot.click` proved unreliable on recomposing controls (lesson "Pilot click identity is not the result of a recomposing action").
- After a press whose handler starts a worker, wait for the worker's outcome (state, painted text, a recorded call), never a bare `pilot.pause()`.
- Held service calls use `threading.Event` (the detail and save reads run `isolate_in_worker=True`, so an asyncio hold does not hold them), and every test releases them in a `finally` before leaving `run_test` (lesson "Release held responses before leaving run_test", TASK-36729).
- Painted claims read `_compositor.render_strips()` with the app stylesheet loaded (`LibraryProductionCSSHarness`), at the size the claim names (lesson "A long button label passed every headless test and was cut off at 80x24", TASK-34100.7).

**Which existing test files to run before committing**
- Every **edited existing test file**: run it whole with `t`/`tn` before committing. The light tier runs each changed test file whole plus every file that imports it, and a red shared with dev still fails the PR (lesson "Under the light tier, a red shared with dev still fails your PR…", TASK-33621.197). For a red you did not cause, run the same node with `tb`: if it is red on base too, stop and report it (do not fix unrelated reds here).
- Before editing an existing `Tests/UI` file that has no `bootstrap_profile` marker, run it once with `t`. If any node dies with `RecoveryRequired: raw_source_selection_changed`, add `pytestmark = pytest.mark.bootstrap_profile` (test-only) in its own first commit and say so. The dossier names `Tests/UI/test_library_phase_c_region_ownership.py` as one (Task 3 does this first). `Tests/UI/test_library_media_characterization.py` is the other; this plan does not edit it.
- `Tests/UI/test_library_shell.py` is a HEAVY file (`scripts/ci/tier_policy.py:110`): no PR lane runs it whole, only push-to-dev does. Run every node you edit there, and its neighbours by `-k`, with `t` on the branch and with `tb` on base, and quote both.
- New Pilot test files that boot the Library screen declare `pytestmark = pytest.mark.bootstrap_profile` (async tests need no `asyncio` mark: `asyncio_mode = "auto"`).

**Size ratchets** (owner standing ruling: "expand limits, don't contort code")
- When a task grows a ratcheted file, raise that row to the measured size in the same commit, under a dated comment in the file's existing style, e.g.
  `# 2026-12-11, TASK-34000.32 L-07 (owner decision: expand limits, don't contort code): <what grew>: 11257 -> <N> (measured).`
  When a task shrinks one (Task 3 on `library_screen.py`), lower it the same way. Pin the exact measurement; `test_module_size_ratchet.py` refuses slack.
- Rows touched, at base:

  | File | Row | Where |
  |---|---|---|
  | `UI/Library_Modules/library_media_controller.py` | 11260 (file 11257: 3 lines of slack) | `Tests/Architecture/test_library_modules_size_ratchet.py:634` |
  | `UI/Screens/library_screen.py` | `("LibraryScreen", 33648, 1318)` (0 / 0 slack) | `Tests/Architecture/test_screen_size_ratchet.py:1795` |
  | `UI/Library_Modules/canvas_sync.py` | 1338 (file 1332; slack tolerance at `:2325`) | `Tests/Architecture/test_module_size_ratchet.py:124` — Tasks 6 and 7 raise it to the measured size |

- `library_screen.py` changes only where a task names it (Task 3: −1 delegator; Task 6: the review order, +lines; Task 7: +2 delegators). Prefer controller, canvas and pure-module code.
- `library_media_viewer.py` (1788), `library_media_canvas.py` (2060), `Library/*_state.py`, `row_selection.py`, `local_files_screen.py` and the label-fix widgets have no row (the 4,000-line row rule in `test_module_size_ratchet.py` does not reach them). Before raising or relying on "no row", `grep -n "<file name>" Tests/Architecture/test_*size_ratchet.py`.

**Wiring census** (`Tests/Architecture/test_library_media_wiring.py`): a new `LibraryMediaState` field bumps `_EXPECTED_MEDIA_STATE_FIELD_COUNT` (90 at base) with a dated comment in the list above it; a new screen-delegated handler joins `_MEDIA_CLUSTER_METHOD_NAMES` (count 289 at base, pinned in `test_media_cluster_method_names_are_genuinely_media_named` with a dated comment). That tuple is grouped by task, not alphabetical: append new names at the end of the tuple under a `# TASK-34000.32 …` comment line. The phase-C census (`Tests/UI/test_library_phase_c_region_ownership.py`) must classify every media `@on` row on the screen (sets of 16 / 20 / 48 at base).

**ADR-097 (pre-import payload)**
- "library" is a priority pre-import route. Module-level LOC added to its closure (the screen, the controller, the viewer, the canvas, `canvas_sync`, `Library/*_state`, `row_selection`) counts toward `MAX_PASS_ADDED_LOC`. Headroom on this base is unmeasured: the first task records it with `adrb`.
- Every task runs `adrb` and `adr` once its code is in and quotes both census lines. **Stop only if `adr` fails.** Never raise a budget constant in that test. A LOC-only re-pin is pre-authorised (owner, 2026-11-05).
- **A new pre-imported module is a STOP.** `Utils/file_manager_reveal.py` and `LibraryNoteKeywordDialog` are imported inside the functions that use them, never at module top of a pre-imported module.

**CSS**
- Edit CSS sources only (`tldw_chatbook/css/features/*.tcss`); never hand-edit a generated sheet. After any `.tcss` change run `css` (rebuilds, then `test_component_pattern_governance.py`, `test_design_token_governance.py` and the boot CSS byte budget).
- ADR-161: no raw dimension literals in rules; use `$ds-*` tokens.
- Boot CSS bytes must not grow: every new selector token is Library-owned (`.library-…` / `#library-…`), so the splitter moves the rule into `screen_agentic_library.tcss` (bbc7c2c6d2: the splitter moves a rule only when every `#id` and `.class` in it has one owner). Do **not** put `.is-active` on a Media button: the bundle's global `.is-active { border: round … }` would draw a border and a generic token keeps a rule in the boot CSS.

**Markup (CLAUDE.md, TASK-1513).** `notify()` that interpolates runtime text passes `markup=False`. Button labels and tooltips that interpolate runtime text wrap it in `escape_markup(...)`. Run `mk` in every task that touches a widget or a `notify`.

**Open PRs that overlap (expect rebase conflicts; keep hunks minimal there)**
- #4026 (TASK-45400 P1): the controller (highlight confirm, Find key), the canvas (filter placeholder, Sets, Clear display), the screen, Ctrl+S across Media editors.
- #4028 (stacked on #4026): the canvas bulk-reason row, `Library/library_media_state.py` ("analysed" → "analyzed"), `library_note_folder_dialog.py`, `library_entry_canvases.py`, `library_notes_add_from_files_canvas.py`.
- #3993 (TASK-43528): the controller, `UI/Library_Modules/library_media_state.py`, the screen; a late Media page's first-row request can take focus (relevant to Task 1).
- #4085 (polish-2a): keeps the Import "Defaults to source name" placeholder pinned at `Tests/UI/test_library_shell.py` (Task 5).
- #4097, #4051, #4059, #3636, #3610: the screen and the ratchet rows only.

**User Guide.** Update `Docs/User_Guide/library/media-and-conversations.md` where a task changes behaviour. No "Verified against" stamps.

**Rulings this plan carries**
- Owner, 2026-12-11 (binding): the ADR-067 amendment as drafted in the dossier §3, dated 2026-12-11, lands in the same task as the basket (Task 6). Conversations selection is unchanged.
- Owner, 2026-12-11 (binding): the active mode reads with the unpadded `"✓ "` of TASK-45400.7 (S-16 / S-12 parity). AC#5 is reworded: "Keywords…" sits on the select toolbar's Analyze row, with no overflow menu. Task 7 edits the AC text in the task file.
- Planner ruling R1 (L-07): AC#2 names Save and Cancel. A clean Escape out of a form keeps today's focus; it is listed as a follow-up in the final checklist (CLAUDE.md §5: no behaviour beyond the AC without amending it first).
- Planner ruling R2 (L-16): the dossier predicts the residual path from code. If Task 2's Pilot is green on base, STOP and report; do not build the fix.
- Planner ruling R3 (L-19, amendment point 3, "says before it writes"): Review, Analyze and Export act on one press, so the statement is an always-visible line under the selection summary while any selected item is off the page ("Actions include K not on this page."). Delete's confirm copy and the Keywords dialog title also name K.
- Planner ruling R4 (L-19, amendment point 3, "in selection order"): Review, which today orders its set by the browse sort, follows the amendment's selection order. This is one screen helper (`_order_selected_review_pairs`) and one pin in `Tests/UI/test_review_set_walker.py`.
- Planner ruling R5 (S-16, AC#8 scope): "the Library routes in the review" are the ones its evidence names: the landing (Get started), Media list, reader (every mode, More open) and select mode, Notes list, Folder files, the Notes sync setup (configure phase), Import, and the recovery dialog (the review caught it at 60x24, so the census checks it at 60x24).
- Planner ruling R6 (L-22): the reveal fact (path and host label) is attached to the fetched local detail by the controller's detail worker, off the event loop; the viewer state stays pure and reads it. The press re-checks the file before revealing.

**Pre-flight rulings 2026-12-11** (coordinator, from `scratch/preflight-3a.md`; binding, and the tasks below already carry them)
- **P1 (Task 7, C2).** `canvas_sync.py`'s `_apply_library_row_toggle` flips `#library-media-keywords-selected` in place with the count, beside Delete, Review and Analyze. A test pins it: Keywords… is enabled after one in-place row toggle, before any recompose.
- **P2 (Tasks 6 and 7, C1).** `canvas_sync.py` has a size row (`Tests/Architecture/test_module_size_ratchet.py:124` = 1338). Both tasks raise it by measured growth under dated comments. The planned test-file count is 15.
- **P3 (Task 1, C7 and M2).** The Save path's focus target must not outlive its rebuild. The plan meets this by construction: a Save no longer arms a target across the re-fetch await. After the await, one synchronous viewer sync on the saved detail lands the opener (the deferred arrival rebuild then finds the detail composed and skips), and `_sync_library_media_viewer_focusing` clears any target no rebuild captured. Viewer exit and a Reader reset also clear it, and a capture for another item drops it. The stale case is pinned (a later Reader-tab rebuild restores focus normally). The metadata RED's reason is corrected: on dev, Edit metadata's open lands focus back on the Edit metadata button (still composed in the More strip), not on an Items row.
- **P4 (Task 2, C3).** The marker gets its own input: `build_library_media_browse_state(…, marked_loaded_id=…)` feeds only `loaded=`; `loaded_id` keeps feeding TASK-34000.18's highlight hold unchanged. The .18 pins run. Fixed pauses become event and condition waits.
- **P5 (Task 3, C8).** The reveal path validates through `Utils/path_validation.validate_browsing_path` (NUL and absolute-path checks) in the lazily imported reveal module, and the press re-validates. Commands are argv lists; no shell.
- **P6 (Task 6, C4).** A bulk delete drops the ids the service refused, as well as those it trashed (amendment point 4; "service unavailable" refuses nothing, so it keeps the selection). A single "Move to trash" removes that item from the selection. Both are pinned.
- **P7 (Task 7, C6).** `keyword_choices_visible` resets when select mode exits and when a Media write is claimed.
- **P8 (Task 5, C5).** The Import placeholder change is dropped (open PR #4085 owns the Import view). If the 80x24 census flags an Import string, it is recorded in the test as a named follow-up and in the final checklist, not fixed here.
- **P9 (Task 6b; coordinator, 2026-12-11).** ADR-067 amendment point 4 binds this PR: Review and Export resolve the basket before acting, name what no longer resolves (trashed or deleted elsewhere, or refused) with the same sentence, drop it from the selection, and act on the rest in selection order. Both are pinned. It is not a follow-up.
- **P10 (Task 6; coordinator, 2026-12-11).** `LibraryMediaState.selection_notice` loses its only writer in Task 6, so Task 6 deletes the field (wiring count 91 → 90) and the test fake line that mirrored it, with a test that the field is gone and a grep that nothing else reads it.
- Also from the scan: `_terminal_click` checks the click lands on its widget (`get_widget_at`) and scrolls it into view first; fixed `pilot.pause()` loops used as proof become condition waits; the label census proves each route examined something (D9) and waits for a stable frame; the phase-C file has three mounted tests, not two; Task 4's painted RED fails at the tab wait, not at the painted assert.

## Review Focus

Input classes the spec implies but no AC names, most likely to bite first. Each has a test in its owning task.

1. **A local import's source with spaces, or percent-encoded, or `file://localhost/…`** (L-22, Task 3). Local ingestion stores `file://` + the absolute path unencoded, other tools encode it. Both spellings reveal the same file; `local://` and `http(s)` never offer reveal.
2. **The original is deleted after the Reader opened it** (L-22, Task 3). The press says "The original file is no longer there." and nothing is revealed. It never passes silently.
3. **A selected item the service refuses during a bulk action** (L-19 amendment point 4, Task 7). The receipt names the count, that item leaves the selection, and the others still change.
4. **A page turn or filter change while a bulk delete confirmation is armed** (L-19, Task 6). The confirmation is withdrawn, the basket and select mode stay, and a later Delete re-arms over the whole basket with the off-page count named.
5. **A keyword typed with a comma, or only spaces** (L-19, Task 7). One toast ("Enter one keyword at a time — a comma separates keywords."), nothing written, the selection unchanged.

---

## Task 1: L-07 — the analysis and metadata forms take focus, and Cancel/Save give it back (AC#1, AC#2)

Dossier §1 row L-07 and §3 "L-07". The four handlers (`library_media_controller.py:4048-4064` Edit metadata, `:4066-4079` its Cancel, `:5405-5419` Add/Edit analysis, `:5421-5436` its Cancel) flip a flag and call `_sync_library_media_viewer_or_recompose()`. That sync's task-31567 restore (`_capture_library_media_focus_identity`, `:4999`, queued at `:4823-4829`) captures the pressed button.
- Add analysis and both Cancels: the rebuild removes the pressed button, so the restore (`UI/Library_Modules/canvas_sync.py:68-121`) falls back to the list entry, the first Items row. Typing "i" there opens Import.
- Edit metadata: `#library-media-edit` stays composed in the More strip while the form is open (`library_media_viewer.py:661-689` has no `editing` gate), so the restore lands back on the **Edit metadata button** (pre-flight M2). The Title field never gets focus either way.
- Both Saves (`:7215-7219` metadata, `:8879-8889` analysis) re-fetch the detail; its rebuild is deferred (`call_next(_recompose_library_media_detail_if_unrendered)`, `:9853`) and lands the same way.

The fix names the target. A small `LibraryMediaFormFocusTarget` on `LibraryMediaState` carries `(item, selector)`. The capture returns that selector (and remembers what it would have captured, as a fallback), and the restore wrapper (`_restore_library_media_focus`, `:5013`, which every restore route reaches: `canvas_sync.py:1099`, `library_screen.py:8287` and `:31523` all go through it) lands it directly, so focus never passes through a list row.

**The target never outlives one synchronous call** (pre-flight ruling P3). It is set only inside `_sync_library_media_viewer_focusing`, which clears it in its `finally` unless a rebuild captured it, and a captured target is consumed by that rebuild's restore. A Save does **not** arm a target across the re-fetch await: after the await, if focus is still the form's (or nowhere, or a parked grip), one synchronous viewer sync on the saved detail lands the opener. That sync is the arrival rebuild; the deferred one then finds `composed_detail is detail` and skips (task-15458's identity guard, `:2939-2944`). A user who clicked elsewhere while the write ran keeps that focus, because nothing is synced for them. Viewer exit and a Reader reset clear any target, and a capture while the Reader shows another item drops it.

**Files:**
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_state.py` (new frozen dataclass above `LibraryMediaState`; one field after `saving_analysis`, `:559`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`:4048-4079`, `:4999-5013`, `:5405-5436`, `:5590` `_exit_library_media_viewer`, `:6473` `_reset_library_media_reader_to_no_selection`, `:7215-7219`, `:8879-8889`; new methods after `_restore_library_media_focus`)
- Modify: `Tests/Architecture/test_library_media_wiring.py:115` (field count 90 → 91)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py:634`
- Test: `Tests/UI/test_library_media_editor_dirty_escape.py` (append; censused whole)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (the "Add analysis" / Edit metadata lines near `:457` and `:728-737`)

**Interfaces:**
- Produces:
  - `LibraryMediaFormFocusTarget(item_id: str, selector: str, captured: bool = False, fallback: str | None = None)`, frozen, in `UI/Library_Modules/library_media_state.py`; field `LibraryMediaState.form_focus_target: LibraryMediaFormFocusTarget | None = None` (controller shim `_library_media_form_focus_target`).
  - `LibraryMediaController._library_media_form_opener(kind: Literal["analysis", "edit"]) -> str`
  - `LibraryMediaController._library_media_form_focus_selector(fallback: str | None) -> str | None`
  - `LibraryMediaController._sync_library_media_viewer_focusing(selector: str) -> None`
  - `LibraryMediaController._library_media_form_holds_focus() -> bool`
  - `LibraryMediaController._return_library_media_form_focus_after_save(kind: Literal["analysis", "edit"], item_id: str) -> None`
  - `LibraryMediaController._land_library_media_form_focus(selector: str, *, fallback: str | None) -> None`
  - Module constant `_MEDIA_FORM_FIRST_FIELD: dict[str, str]` in the controller.

- [ ] **Step 1: Write the REDs** (append to `Tests/UI/test_library_media_editor_dirty_escape.py`)

  Add these imports at the top of the file, beside the existing ones:

  ```python
  import asyncio
  import threading

  from textual import events
  from textual.pilot import _get_mouse_message_arguments

  from Tests.UI.test_library_shell import StaticLibraryMediaScopeService
  ```

  Then append:

  ```python
  # --- TASK-34000.32 (L-07): the forms take focus, and give it back -----------


  def _record_focus_writes(monkeypatch, screen) -> list:
      """Every ``set_focus`` write from now on.

      The end state alone can hide a moment on the wrong control (lesson
      TASK-41601). ``Widget.focus`` and Textual's own focus reset both end in
      ``screen.set_focus``, read off the instance at call time, so this sees
      them all.
      """
      writes: list = []
      real = screen.set_focus

      def recording(widget, *args, **kwargs):
          writes.append(widget)
          return real(widget, *args, **kwargs)

      monkeypatch.setattr(screen, "set_focus", recording)
      return writes


  def _row_writes(writes) -> list:
      return [w for w in writes if w is not None and w.has_class("library-media-row")]


  async def _terminal_click(host, pilot, widget) -> None:
      """Left-click ``widget`` the way the terminal driver does.

      ``pilot.click`` captures its target before its own pauses and loses it
      to a recompose (lesson "Pilot click identity is not the result of a
      recomposing action"); the driver's MouseDown/MouseUp is the user's
      click. At 80x24 a form button can sit below the body's viewport, so
      it is scrolled into view first and the hit is checked: a click that
      would land on another widget fails here, not as a flake later.
      """
      widget.scroll_visible(animate=False)
      await pilot.pause()
      x, y = widget.region.x + 2, widget.region.y
      hit, _region = host.screen.get_widget_at(x, y)
      assert hit is widget, f"a click at ({x}, {y}) would land on {hit!r}, not {widget!r}"
      arguments = _get_mouse_message_arguments(widget, (2, 0), button=1)
      for event_type in (events.MouseDown, events.MouseUp):
          event = event_type(**arguments)
          event.set_sender(host)
          host._driver.send_message(event)


  async def _press_by_key(screen, pilot, selector: str) -> Button:
      """Focus ``selector``, then the user's Enter (a programmatic ``press()``
      is not the user's input: lessons TASK-38981 and 16426)."""
      opener = await _wait_for_selector(screen, pilot, selector)
      opener.focus()
      await _wait_for_condition(
          pilot,
          lambda: screen.focused is opener,
          message=lambda: f"{selector} never took focus: {screen.focused!r}",
      )
      await pilot.press("enter")
      return opener


  async def _show_analysis_tab(screen, pilot) -> None:
      screen.query_one("#library-media-reader-select-analysis", Button).press()
      await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")


  async def _show_more(screen, pilot) -> None:
      if not screen.query("#library-media-edit"):
          screen.query_one("#library-media-reader-more", Button).press()
      await _wait_for_selector(screen, pilot, "#library-media-edit")


  def _settled(screen) -> bool:
      """No Reader detail request and no Media page request in flight."""
      browse = screen._library_media_browse_controller
      return (
          screen._media_state.reader_session.pending_request is None
          and not browse.loading
          and browse.applied_scope == browse.requested_scope
      )


  class _HeldAnalysisSaveService(StaticLibraryMediaScopeService):
      """Hold the analysis write in its worker thread until released."""

      def __init__(self, media_items):
          super().__init__(media_items)
          self.save_entered = threading.Event()
          self.save_release = threading.Event()

      async def save_analysis_version(self, *, media_id, **kwargs):
          self.save_entered.set()
          await asyncio.to_thread(self.save_release.wait, 15)
          return await super().save_analysis_version(media_id=media_id, **kwargs)


  @pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
  async def test_add_analysis_by_keyboard_puts_focus_in_the_editor_and_letters_type(
      monkeypatch, size
  ):
      """AC#1 (L-07): Enter on "Add analysis" lands focus in the text box with
      no stop on an Items row, and "istcl" types -- no Import, no select mode.

      RED on d8e6e3b175: the sync's restore fell back to the first Items row,
      so the TextArea never took focus (and "i" ran the Import row switch).
      """
      host, _app, _service = _host()
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_row_1(screen, pilot)
          await _show_analysis_tab(screen, pilot)
          opener = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit")
          opener.focus()
          await _wait_for_condition(
              pilot, lambda: screen.focused is opener, message="opener never focused"
          )
          writes = _record_focus_writes(monkeypatch, screen)
          stack = len(host.screen_stack)

          await pilot.press("enter")
          area = await _wait_for_selector(
              screen, pilot, "#library-media-analysis-edit-text"
          )
          await _wait_for_condition(
              pilot,
              lambda: screen.focused is area,
              message=lambda: (
                  f"the analysis TextArea never took focus: {screen.focused!r}"
              ),
          )
          assert _row_writes(writes) == [], writes
          await _type(pilot, "istcl")
          await _wait_for_text(screen, pilot, "istcl")

          assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
          assert len(host.screen_stack) == stack
          assert screen._media_state.select_mode is False
          assert screen._media_state.editing_analysis is True
          assert screen._media_state.form_focus_target is None


  async def test_edit_metadata_by_keyboard_puts_focus_in_the_title(monkeypatch):
      """AC#1 (L-07): Enter on More ▸ "Edit metadata" lands focus in Title.

      RED on d8e6e3b175: focus went back to the Edit metadata button (still
      composed in the More strip), so the Title input never took focus.
      """
      host, _app, _service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_row_1(screen, pilot)
          await _show_more(screen, pilot)
          opener = screen.query_one("#library-media-edit", Button)
          opener.focus()
          await _wait_for_condition(
              pilot, lambda: screen.focused is opener, message="opener never focused"
          )
          writes = _record_focus_writes(monkeypatch, screen)

          await pilot.press("enter")
          title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
          await _wait_for_condition(
              pilot,
              lambda: screen.focused is title,
              message=lambda: f"the Title input never took focus: {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes
          await pilot.press("end")
          await _type(pilot, "istcl")
          await _wait_for_condition(
              pilot,
              lambda: title.value.endswith("istcl"),
              message=lambda: f"typed letters never landed: {title.value!r}",
          )
          assert screen._library_selected_row_id == LIBRARY_ROW_BROWSE_MEDIA
          assert screen._media_state.select_mode is False


  @pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
  async def test_cancel_and_save_return_focus_to_the_opener(monkeypatch, size):
      """AC#2 (L-07): Cancel (a click) and Save (Ctrl+S from the field) in both
      forms return focus to the button that opened the form, with no stop on
      an Items row; no form target survives the save.

      RED on d8e6e3b175: after the analysis Cancel, focus was on
      ``.library-media-row``.
      """
      host, _app, service = _host()
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_row_1(screen, pilot)

          def focused_id() -> str | None:
              return getattr(screen.focused, "id", None)

          # Analysis ▸ Cancel.
          await _show_analysis_tab(screen, pilot)
          await _press_by_key(screen, pilot, "#library-media-analysis-edit")
          area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
          await _wait_for_condition(pilot, lambda: screen.focused is area, message="no editor focus")
          writes = _record_focus_writes(monkeypatch, screen)
          await _terminal_click(
              host, pilot, screen.query_one("#library-media-analysis-cancel", Button)
          )
          await _wait_for_condition(
              pilot,
              lambda: not screen._media_state.editing_analysis
              and focused_id() == "library-media-analysis-edit",
              message=lambda: f"analysis Cancel left focus on {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes

          # Analysis ▸ Save.
          await _press_by_key(screen, pilot, "#library-media-analysis-edit")
          area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
          await _wait_for_condition(pilot, lambda: screen.focused is area, message="no editor focus")
          await _type(pilot, "Key points")
          await _wait_for_text(screen, pilot, "Key points")
          writes.clear()
          await pilot.press("ctrl+s")
          await _wait_for_condition(
              pilot,
              lambda: bool(service.analysis_calls)
              and not screen._media_state.editing_analysis
              and _settled(screen)
              and focused_id() == "library-media-analysis-edit",
              message=lambda: f"analysis Save left focus on {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes
          assert screen._media_state.form_focus_target is None

          # Edit metadata ▸ Cancel, then Save.
          await _show_more(screen, pilot)
          await _press_by_key(screen, pilot, "#library-media-edit")
          title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
          await _wait_for_condition(pilot, lambda: screen.focused is title, message="no Title focus")
          writes.clear()
          await _terminal_click(
              host, pilot, screen.query_one("#library-media-edit-cancel", Button)
          )
          await _wait_for_condition(
              pilot,
              lambda: not screen._media_state.editing and focused_id() == "library-media-edit",
              message=lambda: f"metadata Cancel left focus on {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes

          await _press_by_key(screen, pilot, "#library-media-edit")
          title = await _wait_for_selector(screen, pilot, "#library-media-edit-title")
          await _wait_for_condition(pilot, lambda: screen.focused is title, message="no Title focus")
          await pilot.press("end")
          await pilot.press("exclamation_mark")
          writes.clear()
          await pilot.press("ctrl+s")
          await _wait_for_condition(
              pilot,
              lambda: bool(service.update_calls)
              and not screen._media_state.editing
              and _settled(screen)
              and focused_id() == "library-media-edit",
              message=lambda: f"metadata Save left focus on {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes
          assert screen._media_state.form_focus_target is None


  async def test_after_a_save_the_next_reader_rebuild_restores_focus_normally(monkeypatch):
      """Guard (pre-flight P3, the stale-target case): once a Save has landed
      its opener, no form target is left behind -- the next Reader rebuild
      (a Read tab press by key) keeps focus on the pressed tab and never
      falls to an Items row."""
      host, _app, service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_row_1(screen, pilot)
          await _show_analysis_tab(screen, pilot)
          await _press_by_key(screen, pilot, "#library-media-analysis-edit")
          area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
          await _wait_for_condition(pilot, lambda: screen.focused is area, message="no editor focus")
          await _type(pilot, "Key points")
          await _wait_for_text(screen, pilot, "Key points")
          await pilot.press("ctrl+s")
          await _wait_for_condition(
              pilot,
              lambda: bool(service.analysis_calls)
              and not screen._media_state.editing_analysis
              and _settled(screen),
              message="the save never settled",
          )
          assert screen._media_state.form_focus_target is None

          writes = _record_focus_writes(monkeypatch, screen)
          await _press_by_key(screen, pilot, "#library-media-reader-select-read")
          await _wait_for_condition(
              pilot,
              lambda: screen._media_state.reader_session.mode == "read"
              and getattr(screen.focused, "id", None) == "library-media-reader-select-read",
              message=lambda: f"the Read tab press left focus on {screen.focused!r}",
          )
          assert _row_writes(writes) == [], writes


  async def test_a_save_that_lands_after_the_user_moved_leaves_their_focus(monkeypatch):
      """Guard (AC#2's other half): a Save whose write finishes after the user
      clicked the rail search box never yanks focus back to the opener."""
      host, app, _ = _host()
      service = _HeldAnalysisSaveService(_media_items())
      app.media_reading_scope_service = service
      try:
          async with host.run_test(size=SIZE) as pilot:
              screen = _active_library_screen(host)
              await _wait_for_library_shell(screen, pilot)
              await _open_row_1(screen, pilot)
              await _show_analysis_tab(screen, pilot)
              await _press_by_key(screen, pilot, "#library-media-analysis-edit")
              area = await _wait_for_selector(screen, pilot, "#library-media-analysis-edit-text")
              await _wait_for_condition(pilot, lambda: screen.focused is area, message="no editor focus")
              await _type(pilot, "Key points")
              await _wait_for_text(screen, pilot, "Key points")

              await pilot.press("ctrl+s")
              assert await asyncio.to_thread(service.save_entered.wait, 15)
              search = screen.query_one("#library-search-input", Input)
              await _terminal_click(host, pilot, search)
              await _wait_for_condition(
                  pilot, lambda: screen.focused is search, message="the click never focused search"
              )
              writes = _record_focus_writes(monkeypatch, screen)
              service.save_release.set()
              await _wait_for_condition(
                  pilot,
                  lambda: not screen._media_state.editing_analysis
                  and bool(screen.query("#library-media-analysis-edit"))
                  and _settled(screen),
                  message="the held save never completed",
              )
              assert screen.focused is search, screen.focused
              assert [w for w in writes if w is not None and w is not search] == [], writes
      finally:
          service.save_release.set()
  ```

- [ ] **Step 2: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_media_editor_dirty_escape.py -k "by_keyboard or return_focus or rebuild_restores or lands_after"
  ```

  Expected:
  - `test_add_analysis_by_keyboard…[160x45]` and `[80x24]`: FAIL, `the analysis TextArea never took focus: <a .library-media-row Button>` (at 80x24, whatever non-editor widget the restore landed; quote it).
  - `test_edit_metadata_by_keyboard…`: FAIL, `the Title input never took focus: Button(id='library-media-edit'…)` (pre-flight M2: dev returns focus to the Edit metadata button).
  - `test_cancel_and_save_return_focus_to_the_opener[…]`: FAIL at `analysis Cancel left focus on …library-media-row…`.
  - `test_after_a_save_the_next_reader_rebuild_restores_focus_normally`: FAIL at `form_focus_target is None` with `AttributeError` (the field does not exist yet; capability-absent). After the fix it is a guard against a stale target.
  - `test_a_save_that_lands_after_the_user_moved…`: PASS (guard).

  If a node fails elsewhere (opener never focused, the `_terminal_click` hit check, a helper timeout), fix the test first.

- [ ] **Step 3: Add the state**

  In `tldw_chatbook/UI/Library_Modules/library_media_state.py`, above `class LibraryMediaState` (after `LibraryMediaLinkReceipt`), add:

  ```python
  @dataclass(frozen=True)
  class LibraryMediaFormFocusTarget:
      """Where the next Media focus restore lands after a form opens or closes.

      TASK-34000.32 (L-07). Opening, cancelling or saving an authoring form
      rebuilds the Reader and removes the control that held focus, and the
      generic restore then fell back to the first Items row -- where a typed
      "i" opened Import. The restore lands this target instead.

      It never outlives one synchronous viewer sync: set by
      ``LibraryMediaController._sync_library_media_viewer_focusing``, captured
      by that sync's rebuild, consumed by the rebuild's restore, and cleared
      by the setter when no rebuild captured it.

      Attributes:
          item_id: The Reader item the form belongs to. A capture while the
              Reader shows another item drops the target.
          selector: The control to focus: the form's first field, or the
              button that opened it.
          captured: Set when a restore captured the target, so the setter
              knows a rebuild now owns it.
          fallback: What the capture would have returned without the target,
              restored instead when the rebuild did not compose ``selector``.
      """

      item_id: str
      selector: str
      captured: bool = False
      fallback: str | None = None
  ```

  In `LibraryMediaState`, right after the `saving_analysis: object | None = None` field, add:

  ```python
      # TASK-34000.32 (L-07): see ``LibraryMediaFormFocusTarget``. Lives only
      # inside one synchronous viewer sync (a form's open, Cancel, or the
      # Save's closing sync) and until that sync's rebuild restores focus.
      form_focus_target: LibraryMediaFormFocusTarget | None = None
  ```

  In `Tests/Architecture/test_library_media_wiring.py`, append to the comment list above `_EXPECTED_MEDIA_STATE_FIELD_COUNT` and change the value:

  ```python
  #: 2026-12-11, TASK-34000.32 L-07: 90 -> 91, ``form_focus_target`` beside
  #: ``saving_analysis`` (where the next focus restore lands after an
  #: authoring form opens or closes; shim ``_library_media_form_focus_target``).
  _EXPECTED_MEDIA_STATE_FIELD_COUNT = 91
  ```

- [ ] **Step 4: Implement the controller half**

  1. Import the dataclass: add `LibraryMediaFormFocusTarget` to the existing `from .library_media_state import (` block (`library_media_controller.py:765`).

  2. Immediately above `class LibraryShellServices(Protocol):` (`:815`), add:

     ```python
     #: TASK-34000.32 (L-07): the field each Reader authoring form opens into.
     _MEDIA_FORM_FIRST_FIELD: dict[str, str] = {
         "analysis": "#library-media-analysis-edit-text",
         "edit": "#library-media-edit-title",
     }
     ```

  3. Replace the last line (`self._sync_library_media_viewer_or_recompose()`) of each handler:
     - `handle_library_media_edit` → `self._sync_library_media_viewer_focusing(_MEDIA_FORM_FIRST_FIELD["edit"])`
     - `handle_library_media_edit_cancel` → `self._sync_library_media_viewer_focusing(self._library_media_form_opener("edit"))`
     - `handle_library_media_analysis_edit` → `self._sync_library_media_viewer_focusing(_MEDIA_FORM_FIRST_FIELD["analysis"])`
     - `handle_library_media_analysis_cancel` → `self._sync_library_media_viewer_focusing(self._library_media_form_opener("analysis"))`

  4. In `_save_library_media_edit`, replace the line `await self._refresh_library_media_detail(media_id)` (`:7219`, right after `self._media_state.edit_draft = None`) with:

     ```python
                 # TASK-34000.32 (L-07, AC#2): the item the form belongs to,
                 # read before the re-fetch can move the Reader.
                 item_id = self._media_state.reader_session.loaded_id or ""
                 await self._refresh_library_media_detail(media_id)
                 self._return_library_media_form_focus_after_save("edit", item_id)
     ```

     In `_save_library_media_analysis`, replace the block from `if viewer_owned:` (`:8879`) through the refresh call (`:8889`) with:

     ```python
             item_id = ""
             if viewer_owned:
                 self._media_state.editing_analysis = False
                 # TASK-34000.22: the Reader's form closes on every outcome.
                 self._media_state.analysis_draft = None
                 # TASK-34000.32 (L-07, AC#2): see the metadata twin.
                 item_id = self._media_state.reader_session.loaded_id or ""
             if viewer_owned or media_id == self._media_state.selected_media_id:
                 # A bulk item nobody is reading needs no detail re-fetch (that
                 # call pulls the whole document and then discards it for any id
                 # that is not the open selection); the OPEN item still refreshes
                 # so the Reader never shows a stale analysis.
                 await self._refresh_library_media_detail(media_id)
             if viewer_owned:
                 self._return_library_media_form_focus_after_save("analysis", item_id)
     ```

     (Keep `return saved` after it.)

  5. Rewrite `_capture_library_media_focus_identity`'s body (keep its docstring; add one line to it: "TASK-34000.32 (L-07): a pending form target wins; see ``_library_media_form_focus_selector``."):

     ```python
             focused = self.focused
             widget_id = getattr(focused, "id", None)
             identity = (
                 None
                 if not widget_id or focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS)
                 else f"#{widget_id}"
             )
             named = self._library_media_form_focus_selector(identity)
             return named if named is not None else identity
     ```

  6. Replace the body of `_restore_library_media_focus` (`:5013`; keep its docstring and add the paragraph below before `Args:`) with:

     ```python
             pending = self._media_state.form_focus_target
             if (
                 pending is not None
                 and pending.captured
                 and previous == pending.selector
             ):
                 self._media_state.form_focus_target = None
                 self._land_library_media_form_focus(
                     pending.selector, fallback=pending.fallback
                 )
                 return None
             from .canvas_sync import _restore_library_media_focus

             return _restore_library_media_focus(self, previous, globals())
     ```

     ```text
             TASK-34000.32 (L-07): a captured form target
             (``LibraryMediaFormFocusTarget``) is landed by
             ``_land_library_media_form_focus`` instead, so it is not lost to
             the "focus is not a grip" early return below.
     ```

  7. Add these methods right after `_restore_library_media_focus`:

     ```python
         def _library_media_form_opener(self, kind: Literal["analysis", "edit"]) -> str:
             """The control that opened ``kind``'s form (TASK-34000.32 L-07, AC#2).

             "Edit metadata" lives in the More strip; when the strip is closed
             at close time, More itself is the way back to it.
             """
             if kind == "analysis":
                 return "#library-media-analysis-edit"
             if self._media_state.reader_session.more_open:
                 return "#library-media-edit"
             return "#library-media-reader-more"

         def _library_media_form_focus_selector(self, fallback: str | None) -> str | None:
             """The pending form target a capture should return, marked captured.

             A target for another item (the Reader moved on) is dropped.

             Args:
                 fallback: What the capture would return without the target;
                     restored instead if the rebuild does not compose it.
             """
             pending = self._media_state.form_focus_target
             if pending is None:
                 return None
             if pending.item_id != (self._media_state.reader_session.loaded_id or ""):
                 self._media_state.form_focus_target = None
                 return None
             self._media_state.form_focus_target = dataclasses.replace(
                 pending, captured=True, fallback=fallback
             )
             return pending.selector

         def _sync_library_media_viewer_focusing(self, selector: str) -> None:
             """Sync the viewer and land focus on ``selector`` (TASK-34000.32 L-07).

             A form's open, Cancel or Save removes the control that held focus;
             the sync's own restore would land the first Items row, where typed
             letters ran list commands. The named target is captured by that
             restore and landed directly, so focus never passes through a row.
             If no rebuild captured it, it is cleared here: nothing would land
             it, and it must never wait for an unrelated later restore.

             Args:
                 selector: The form's first field, or the button that opened it.
             """
             self._media_state.form_focus_target = LibraryMediaFormFocusTarget(
                 item_id=self._media_state.reader_session.loaded_id or "",
                 selector=selector,
             )
             try:
                 self._sync_library_media_viewer_or_recompose()
             finally:
                 pending = self._media_state.form_focus_target
                 if pending is not None and not pending.captured:
                     self._media_state.form_focus_target = None

         def _library_media_form_holds_focus(self) -> bool:
             """Whether focus is still the form's: inside the Reader, on a parked
             pane grip, or nowhere -- not a control the user moved to."""
             focused = self.focused
             if focused is None or not focused.is_attached:
                 return True
             if focused.has_class(LIBRARY_ADAPTIVE_READER_GRIP_CLASS):
                 return True
             viewer = self._mounted_library_media_viewer()
             return viewer is not None and viewer in focused.ancestors_with_self

         def _return_library_media_form_focus_after_save(
             self, kind: Literal["analysis", "edit"], item_id: str
         ) -> None:
             """After a Save's re-fetch, rebuild on the saved detail and land the opener.

             TASK-34000.32 (L-07, AC#2; pre-flight P3). The re-fetch's own
             rebuild is deferred (``call_next``) and would land the first Items
             row. This synchronous sync IS that rebuild: the deferred one then
             finds the detail already composed and skips (task-15458's identity
             guard), so no target outlives this call. Skipped when the user
             moved focus while the write ran, or the Reader moved to another
             item or left the viewer meanwhile.
             """
             session = self._media_state.reader_session
             if (
                 self._library_selected_row_id != LIBRARY_ROW_BROWSE_MEDIA
                 or self._media_state.view != "viewer"
                 or (session.loaded_id or "") != item_id
                 or not isinstance(self._media_state.detail, Mapping)
                 or not self._library_media_form_holds_focus()
             ):
                 return
             self._sync_library_media_viewer_focusing(self._library_media_form_opener(kind))

         def _land_library_media_form_focus(
             self, selector: str, *, fallback: str | None
         ) -> None:
             """Focus a form's named target after the Reader rebuild (L-07).

             The press (or Save) that asked for it is the user's last input, so
             the target wins over wherever Textual parked focus when the rebuild
             removed the control. The two one-shot channels (an armed list
             entry, the Find token) still win. A target the rebuild did not
             compose falls back to the generic restore of what the capture
             would otherwise have returned.

             Args:
                 selector: The control to focus.
                 fallback: The identity the generic restore lands instead.
             """
             if (
                 self._library_pending_list_entry_focus
                 or self._library_media_find_focus_pending
             ):
                 return
             try:
                 target = self.query_one(selector, Widget)
             except (NoMatches, QueryError):
                 target = None
             if target is None or not target.focusable:
                 from .canvas_sync import _restore_library_media_focus

                 _restore_library_media_focus(self, fallback, globals())
                 return
             if target is self.focused:
                 return
             self._library_notes_programmatic_focus_target = target
             try:
                 self.set_focus(target)
             finally:
                 if (
                     self.focused is not target
                     and self._library_notes_programmatic_focus_target is target
                 ):
                     self._library_notes_programmatic_focus_target = None
     ```

     `set_focus(target)` keeps Textual's default `scroll_visible=True`: a field the user is about to type in must be on screen. (The generic restore passes `False` to protect the list's scroll position; that does not apply to a form.)

  8. Belt and braces for viewer exit and Reader reset (pre-flight P3): add as the first statement of `_exit_library_media_viewer` (`:5590`) and of `_reset_library_media_reader_to_no_selection` (`:6473`), after their docstrings:

     ```python
             # TASK-34000.32 (L-07): no form focus target survives the Reader.
             self._media_state.form_focus_target = None
     ```

- [ ] **Step 5: Run the REDs green, then the neighbours**

  ```zsh
  t Tests/UI/test_library_media_editor_dirty_escape.py -k "by_keyboard or return_focus or rebuild_restores or lands_after"
  t Tests/UI/test_library_media_editor_dirty_escape.py --durations=0 2>&1 | tail -30
  tn Tests/UI/test_library_media_editor_dirty_escape_extended.py Tests/UI/test_library_media_reader_flow.py Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
  t Tests/Architecture/test_library_media_wiring.py
  ```

  Expected: all pass, with nonzero counts.
  - The file's docstring promises it "stays inside the 35 s lane budget" (it is censused whole, `scripts/ui_pr_gate_census.txt:225`). Read the `--durations` total: if it is now above 35 s, change that sentence to the measured figure and say so in your report (the census lane owner decides in the follow-up census PR).
  - If the metadata Save's focus is moved to a row only after the page refresh applies (`_complete_library_media_mutation`'s re-request): that is the late-page landing TASK-43528 / PR #3993 owns. STOP and report with the recorded writes; do not patch the browse controller here.

- [ ] **Step 6: Ratchet, ADR, guide**
  - Raise the controller row to the measured `wc -l` with the dated comment ("TASK-34000.32 L-07: forms name their focus target"). Run `rat`; expected pass.
  - Run `adrb` then `adr`; quote both census lines. The controller and the state module are pre-imported; expect a small LOC rise only.
  - User Guide: where the Analysis tab's "Add analysis" / "Edit analysis" is described (near `:457`) and the Edit metadata form (near `:728-737`), add one sentence each: the press puts the cursor in the text box (Title for Edit metadata), and Save or Cancel returns focus to the button that opened the form.
  - `tcount`; expected 3.

- [ ] **Step 7: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/UI/Library_Modules/library_media_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    Tests/UI/test_library_media_editor_dirty_escape.py \
    Tests/Architecture/test_library_media_wiring.py \
    Tests/Architecture/test_library_modules_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-media): the analysis and metadata forms take focus and give it back

  TASK-34000.32 L-07: opening a form rebuilt the Reader and the focus
  restore fell back to the first Items row (or, for Edit metadata, its
  own button), so typed letters ran list commands (\"i\" opened Import).
  Open, Cancel and Save now name their target and the rebuild's restore
  lands it directly. The target never outlives one synchronous sync; a
  Save that finishes after the user moved leaves their focus alone.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 2: L-16 — no row is marked "loaded" unless the Reader shows that item (AC#3)

Dossier §1 row L-16 and §3 "L-16". TASK-34000.25 fixed the reported path; the residual is a rail press while the next row is still loading (pre-flight confirmed it from code). `_cancel_library_media_selection_settlement` (`library_media_controller.py:2424-2441`) keeps `loaded_id` = row 1 while `selected_media_id` = row 0 (`:2512`), so `_rail_switch_keeps_media_reader()` (`:11090-11112`) is false and the else-branch (`library_screen.py:21983-21991`) sets `view="list"` and `detail=None` but keeps `reader_session.loaded_id`. The marker reads that id (`library_media_controller.py:2217` → `Library/library_media_state.py:1214`), so row 1 says "loaded" beside "Select a media item to read it here.".

**Pre-flight ruling P4:** `loaded_id` feeds two things in `build_library_media_browse_state`: the `loaded=` marker (`:1214`) and TASK-34000.18's highlight hold (`held_id = (loading_id or loaded_id) if hold_reader_item else ""`, `:1192`). Only the marker changes. A new `marked_loaded_id` keyword (default: `loaded_id`) feeds `loaded=` alone; the controller passes the id only while a detail is held. The highlight hold keeps reading `loaded_id`, so an open-on-deleted failure (`settle_failure` keeps `loaded_id`, `:9799`) still holds the highlight where it was.

**Files:**
- Modify: `tldw_chatbook/Library/library_media_state.py` (`build_library_media_browse_state`, `:1106-1214`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py:2217` (plus one new method after `_build_library_media_state`)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py:634`
- Test: `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py` (append; censused whole)

**Interfaces:**
- Produces:
  - `build_library_media_browse_state(..., marked_loaded_id: str | None = None)`: `None` means "same as `loaded_id`" (every existing caller unchanged); only `LibraryMediaRow.loaded` reads it.
  - `LibraryMediaController._library_media_loaded_marker_id() -> str` ("" whenever `detail` is not a Mapping).

- [ ] **Step 1: Write the REDs** (append to `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`)

  Add `import threading` to the stdlib imports and `StaticLibraryMediaScopeService` to the `from Tests.UI.test_library_shell import (` list, then append:

  ```python
  # --- TASK-34000.32 (L-16): the marker and the Reader agree -------------------


  class _HeldDetailService(StaticLibraryMediaScopeService):
      """Hold ONE item's detail read in its worker thread until released.

      Synchronous on purpose: the Reader reads detail with
      ``isolate_in_worker=True``, so this blocks a worker thread, never the
      event loop (``ControlledDetailMediaService``'s shape in
      ``test_library_media_reader_flow.py``). ``returned`` is set when the
      held read has handed its result back, so the test waits for the stale
      worker instead of counting pauses.
      """

      def __init__(self, media_items, *, held_backing_id: int) -> None:
          super().__init__(media_items)
          self.held_backing_id = held_backing_id
          self.entered = threading.Event()
          self.release = threading.Event()
          self.returned = threading.Event()

      def get_media_item(self, *, media_id, **kwargs):
          self.detail_calls.append({"media_id": media_id, **kwargs})
          held = media_id == self.held_backing_id
          try:
              if held:
                  self.entered.set()
                  if not self.release.wait(timeout=15):
                      raise RuntimeError("the held detail was never released")
              for index, item in enumerate(self.media_items):
                  if self._backing_id(item, index) == media_id:
                      return dict(item)
              return None
          finally:
              if held:
                  self.returned.set()


  def _marker_matches_the_reader(screen) -> bool:
      """AC#3: a row says "loaded" only for the item the Reader is showing."""
      loaded = _loaded_rows(screen)
      if screen._media_state.detail is None or not screen.query(VIEWER_TITLE):
          return loaded == []
      shown = screen._media_state.reader_session.loaded_id
      rows = {
          str(row.id): str(row.media_id)
          for row in screen.query(".library-media-row").results(Button)
      }
      return [rows[row_id] for row_id in loaded] == [shown]


  @pytest.mark.asyncio
  async def test_a_rail_press_while_the_next_item_loads_leaves_no_false_loaded_marker(
      tmp_path,
  ):
      """AC#3 (L-16): open item 1, press item 2 (its detail held), rail to
      Notes and back, then let item 2's read finish. No row may say "loaded"
      unless the Reader shows that item.

      RED on d8e6e3b175: the rail reset left ``detail=None`` and the old
      ``loaded_id``, so row 1 read "· loaded" beside the empty Reader.
      """
      app = _build_test_app()
      _seed_conversations(app, [], media=_media_items())
      service = _HeldDetailService(_media_items(), held_backing_id=2)
      app.media_reading_scope_service = service
      profile = _NotesProfile(tmp_path)
      app.chachanotes_db = profile.db
      app.notes_scope_service = profile.scope_service
      app.notes_service = profile.interop
      host = LibraryHarness(app)
      try:
          async with host.run_test(size=SIZE) as pilot:
              screen = await _library(host, pilot)
              await _open_media_item(screen, pilot)
              assert _loaded_rows(screen) == [MEDIA_ROW.lstrip("#")]

              # Row 0 is "Product Demo Video" (backing id 2, newest first).
              screen.query_one("#library-media-row-0", Button).press()
              assert await asyncio.to_thread(service.entered.wait, 15), (
                  "item 2's detail read never started"
              )
              assert screen._media_state.reader_session.pending_request is not None

              await _rail(screen, pilot, "notes")
              await _wait_for_selector(screen, pilot, ".library-notes-tree-note-row")
              await _rail(screen, pilot, "media")
              await _wait_for_selector(screen, pilot, "#library-media-row-0")
              service.release.set()
              assert await asyncio.to_thread(service.returned.wait, 15), (
                  "the held read never returned"
              )
              browse = screen._library_media_browse_controller
              await _until(
                  pilot,
                  lambda: screen._media_state.reader_session.pending_request is None
                  and not browse.loading,
                  "the Media surface to settle after the held read",
              )
              await _wait_for_condition(
                  pilot,
                  lambda: _marker_matches_the_reader(screen),
                  message=lambda: (
                      "the loaded marker does not match the Reader: loaded rows "
                      f"{_loaded_rows(screen)}, view {screen._media_state.view!r}, "
                      "detail "
                      f"{'set' if screen._media_state.detail is not None else 'None'}"
                  ),
              )
      finally:
          service.release.set()
          profile.db.close_connection()


  def test_the_loaded_marker_needs_the_detail_the_reader_is_built_from():
      """AC#3, the unit half: a session id without a detail marks no row."""
      from types import SimpleNamespace

      from tldw_chatbook.UI.Library_Modules.library_media_controller import (
          LibraryMediaController,
      )

      fake = SimpleNamespace(
          _library_media_detail=None,
          _library_media_reader_session=SimpleNamespace(loaded_id="local:media:1"),
      )
      assert LibraryMediaController._library_media_loaded_marker_id(fake) == ""
      fake._library_media_detail = {"id": 1, "title": "t"}
      assert LibraryMediaController._library_media_loaded_marker_id(fake) == "local:media:1"


  def test_the_marker_input_leaves_the_reader_highlight_hold_alone():
      """Pre-flight P4: ``marked_loaded_id`` moves only the marker; the
      TASK-34000.18 highlight hold still follows ``loaded_id``."""
      from Tests.UI.library_media_rows import summary_row
      from tldw_chatbook.Library.library_media_state import (
          MediaBrowseScope,
          build_library_media_browse_state,
          build_media_browse_result,
      )

      result = build_media_browse_result(
          MediaBrowseScope(),
          {
              "items": [
                  summary_row(id=1, title="A", media_type="audio", updated_at=None),
                  summary_row(id=2, title="B", media_type="video", updated_at=None),
              ],
              "total": 2,
              "limit": 20,
              "offset": 0,
          },
      )
      state = build_library_media_browse_state(
          result,
          type_options=(),
          selected_id="local:media:1",
          loaded_id="local:media:2",
          marked_loaded_id="",
          hold_reader_item=True,
      )
      assert [row.loaded for row in state.rows] == [False, False]
      assert state.selected_id == "local:media:2"
  ```

  `summary_row` (`Tests/UI/library_media_rows.py`) is what `test_library_media_reader_flow.py:796-816` uses; check that the canonical ids it produces are `local:media:<id>` (that test's `loaded_id="local:media:1"` says so) before relying on the last assert.

- [ ] **Step 2: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_rail_switch_keeps_reader_and_note.py -k "false_loaded_marker or needs_the_detail or highlight_hold_alone"
  ```

  Expected on base:
  - the Pilot: FAIL at the last wait, `the loaded marker does not match the Reader: loaded rows ['library-media-row-1'], view 'list', detail None`;
  - `…needs_the_detail…`: FAIL, `AttributeError: … has no attribute '_library_media_loaded_marker_id'` (capability-absent);
  - `…highlight_hold_alone`: FAIL, `TypeError: … unexpected keyword argument 'marked_loaded_id'` (capability-absent).

  **If the Pilot PASSES on base, STOP** (ruling R2). Report the session and view after the round trip; do not build the fix on the unit tests alone.

- [ ] **Step 3: Implement**

  In `tldw_chatbook/Library/library_media_state.py`, `build_library_media_browse_state`:
  - add the keyword after `loaded_id: str = "",`:

    ```python
        marked_loaded_id: str | None = None,
    ```

  - document it in the docstring's `Args:`:

    ```text
            marked_loaded_id: The id the row marker may call "loaded"
                (TASK-34000.32, L-16). ``None`` means ``loaded_id``. The
                Reader passes "" while it holds no detail; the highlight hold
                below still reads ``loaded_id`` (TASK-34000.18).
    ```

  - before the rows are built (next to `held_id = …`), add
    `marked = loaded_id if marked_loaded_id is None else marked_loaded_id`
    and change the row's `loaded=item["id"] == loaded_id,` (`:1214`) to `loaded=item["id"] == marked,`.

  In the controller's `_build_library_media_state`, keep `loaded_id=self._library_media_reader_session.loaded_id or "",` and add right after it:

  ```python
              # TASK-34000.32 (L-16): the marker reads the fact the Reader is
              # built from; the highlight hold above keeps ``loaded_id``.
              marked_loaded_id=self._library_media_loaded_marker_id(),
  ```

  and add, right after `_build_library_media_state`:

  ```python
      def _library_media_loaded_marker_id(self) -> str:
          """The Items row that may say "loaded": only the Reader's (L-16).

          TASK-34000.32: the marker read ``reader_session.loaded_id``, which
          outlives the detail it names. A rail press while the next row was
          still loading reset the Reader to its empty copy (``detail`` None)
          and left that id behind, so the previous row said "loaded" beside
          "Select a media item to read it here.". The Reader is built from
          ``detail``; so is the marker. While another row loads, the old
          detail is still on screen under the pending banner, so its row
          keeps the marker. Only the marker reads this; TASK-34000.18's
          highlight hold keeps reading ``loaded_id``.

          Returns:
              The loaded canonical id while a detail is held, else "".
          """
          if not isinstance(self._library_media_detail, Mapping):
              return ""
          return self._library_media_reader_session.loaded_id or ""
  ```

- [ ] **Step 4: Run green, then the `· loaded` consumers and the TASK-34000.18 pins**

  ```zsh
  t Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
  tn Tests/UI/test_library_media_reader_shell.py Tests/UI/test_library_media_reader_flow.py Tests/UI/test_library_rail_switch_keeps_reader_and_note_extended.py
  tn Tests/UI/test_library_media_render_fixes.py
  tn Tests/UI/test_library_media_actions_target_opened_item.py Tests/UI/test_library_media_actions_target_opened_item_extended.py Tests/UI/test_library_open_in_library_items_t31797.py Tests/UI/test_library_media_reader_controls_in_list_view.py Tests/UI/test_library_media_trash.py
  tn Tests/Library/test_library_media_state.py Tests/Library/test_library_media_reader_state.py
  t Tests/UI/test_library_shell.py -k "loaded"
  tb Tests/UI/test_library_shell.py -k "loaded"
  ```

  Expected: all pass. The fourth and fifth lines are the TASK-34000.18 pins (`grep -rln "TASK-34000.18" Tests`); they must be untouched by this change. Any file that is red, run with `tb`: a red shared with base is reported, not fixed. A red that is new means a pin expects a marker with no detail (the dossier names `test_library_media_reader_shell.py:281`, `test_library_shell.py:9978`, `test_library_media_render_fixes.py:3726`/`:4243`): read it, then STOP and report rather than edit it (this task does not budget those files).

- [ ] **Step 5: Ratchet, ADR**
  - Raise the controller row ("TASK-34000.32 L-16: the loaded marker reads the Reader's detail"). Run `rat`.
  - Run `adrb` then `adr`; quote both.
  - `tcount`; expected 4.

- [ ] **Step 6: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_media_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    Tests/UI/test_library_rail_switch_keeps_reader_and_note.py \
    Tests/Architecture/test_library_modules_size_ratchet.py
  git commit -m "fix(library-media): no row says loaded beside an empty Reader

  TASK-34000.32 L-16: a rail press while the next row was loading reset
  the Reader to its empty copy and kept the old loaded id, so the previous
  row still read \"loaded\". The marker now has its own input, the detail
  the Reader is built from; the TASK-34000.18 highlight hold is unchanged.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 3: L-22 — reveal a local original, no silent "Open original", no "Open manager" (AC#6)

Dossier §1 row L-22 and §3 "L-22". `handle_library_media_open_original` (`library_media_controller.py:4984-4996`) opens only http(s) URLs and otherwise does nothing, yet the viewer composes the button for every stored URL (`library_media_viewer.py:684-687`), including `file://…` (local imports store `f"file://{file_path.absolute()}"` unencoded, `Local_Ingestion/local_file_ingestion.py:1098`) and the synthetic `local://` URL (`DB/Client_Media_DB_v2.py:4553`). "Open manager" (`library_media_viewer.py:688-689`) posts `NavigateToScreen("media")`, which aliases to Library: Library to Library.

Ruling R6: the detail worker attaches the reveal fact (path and host label) to a local detail after a `stat` off the event loop. The pure viewer state turns it into the action; the viewer composes one button for it; the press re-checks the file and says why when it cannot act. `_reveal_file` moves from `local_files_screen.py` into `Utils/file_manager_reveal.py`, imported lazily by both callers; `local_files_screen._reveal_file` stays as that screen's own thin seam so its test's patch keeps working.

**Files:**
- Create: `tldw_chatbook/Utils/file_manager_reveal.py`
- Modify: `tldw_chatbook/UI/Screens/local_files_screen.py:1-104` (`_reveal_file` becomes a lazy wrapper; drop the `os`, `shutil`, `sys` imports only if nothing else uses them)
- Modify: `tldw_chatbook/Library/library_media_viewer_state.py` (two keys, two pure functions, three state fields, the builder)
- Modify: `tldw_chatbook/Widgets/Library/library_media_viewer.py:610`, `:661`, `:684-689`
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`:704` import, `:757` import, `:4984-4996`, `:5556-5578`, `_refresh_library_media_detail` near `:9715`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py:31625-31627` (delete the delegator)
- Modify: `Tests/Architecture/test_library_media_wiring.py:431` and the count pin; `Tests/Architecture/test_screen_size_ratchet.py:1795`; `Tests/Architecture/test_library_modules_size_ratchet.py:634`
- Modify: `Tests/UI/test_library_phase_c_region_ownership.py` (marker first; `:185`; counts)
- Modify: `Tests/UI/test_library_shell.py:9767-9789` and `:10076-10095`
- Modify: `Tests/UI/test_library_media_render_fixes.py:2544-2549`, `:4357-4413`
- Test: `Tests/UI/test_library_media_reveal_original.py` (new)
- Modify: `Docs/User_Guide/library/media-and-conversations.md:501`

**Interfaces:**
- Produces:
  - `tldw_chatbook.Utils.file_manager_reveal`: `file_manager_reveal_label() -> str`, `existing_regular_file(candidates: Iterable[str]) -> str`, `reveal_in_file_manager(path: Path) -> bool`.
  - `tldw_chatbook.Library.library_media_viewer_state`: `MEDIA_ORIGINAL_REVEAL_PATH_KEY = "_library_original_reveal_path"`, `MEDIA_ORIGINAL_REVEAL_LABEL_KEY = "_library_original_reveal_label"`, `media_original_file_candidates(url: str) -> tuple[str, ...]`, `media_original_action(detail: Mapping[str, Any]) -> tuple[str, str, str]` (`(kind, target, label)`, kind in `"open" | "reveal" | ""`), and new `LibraryMediaViewerState` fields `original_action: str = ""`, `original_target: str = ""`, `original_label: str = ""`.
  - `LibraryMediaController._annotate_library_media_original_file(detail) -> Mapping[str, Any]` (async), `_reveal_library_media_original(path: str) -> None` (worker thread).
  - Removed: `handle_library_media_open` (controller and screen) and the `#library-media-open` button.

- [ ] **Step 1: Mark the phase-C file first (test-only commit)**

  ```zsh
  t Tests/UI/test_library_phase_c_region_ownership.py
  ```

  If any node dies with `RecoveryRequired: raw_source_selection_changed` (pre-flight M4: the three mounted tests at `:421`, `:452` and `:486` build the app through `_build_test_app()`), add after its imports:

  ```python
  # TASK-34000.32: the three mounted tests build the app through
  # ``_build_test_app``, which reads config (fail-closed without the profile).
  pytestmark = pytest.mark.bootstrap_profile
  ```

  Run it again with `t`; expected all pass. Commit alone:

  ```zsh
  cd $W && git add Tests/UI/test_library_phase_c_region_ownership.py
  git commit -m "test(library-media): run the phase-C region census under the bootstrap profile

  TASK-34000.32: its mounted tests read config and died CI-shaped with
  RecoveryRequired; this PR edits the file next.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

  If it passes without the marker, skip the marker and say so.

- [ ] **Step 2: Write the REDs** (new file `Tests/UI/test_library_media_reveal_original.py`)

  ```python
  """TASK-34000.32 (L-22): the Reader reveals a local original, offers nothing
  it cannot do, and no longer offers "Open manager".

  A local PDF import stores ``file://…/paper.pdf``. More offered "Open
  original" (which opened only http(s) URLs and otherwise did nothing) and
  "Open manager" (which navigated from Library to Library). Real app
  stylesheet, the production-shaped static Media service, the file manager
  and the browser patched at their modules (the code under test is the
  Reader, not the host's Finder).
  """

  from __future__ import annotations

  import webbrowser
  from pathlib import Path

  import pytest
  from textual.widgets import Button

  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _build_test_app,
      _seed_conversations,
      _two_media_items,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )

  pytestmark = pytest.mark.bootstrap_profile

  SIZE = (160, 45)


  # --- pure: what a stored source names --------------------------------------


  def test_a_file_source_names_its_path_as_written_and_decoded():
      from tldw_chatbook.Library.library_media_viewer_state import (
          media_original_file_candidates as candidates,
      )

      assert candidates("file:///Users/r/My Paper.pdf") == ("/Users/r/My Paper.pdf",)
      assert candidates("file:///Users/r/My%20Paper.pdf") == (
          "/Users/r/My%20Paper.pdf",
          "/Users/r/My Paper.pdf",
      )
      assert candidates("FILE://localhost/tmp/a.md") == ("/tmp/a.md",)
      for url in (
          "",
          "https://example.test/a",
          "local://media/1",
          "file://relative/a.md",
          "file:///tmp/a\x00b.md",
      ):
          assert candidates(url) == (), url


  def test_original_action_reveals_only_what_the_loader_found():
      from tldw_chatbook.Library.library_media_viewer_state import (
          MEDIA_ORIGINAL_REVEAL_LABEL_KEY,
          MEDIA_ORIGINAL_REVEAL_PATH_KEY,
          build_library_media_viewer_state,
          media_original_action,
      )

      assert media_original_action({"url": "https://x.test/a"}) == (
          "open",
          "https://x.test/a",
          "Open original",
      )
      assert media_original_action({"url": "file:///tmp/a.pdf"}) == ("", "", "")
      assert media_original_action({"url": "local://media/1"}) == ("", "", "")
      found = {
          "url": "file:///tmp/a.pdf",
          MEDIA_ORIGINAL_REVEAL_PATH_KEY: "/tmp/a.pdf",
          MEDIA_ORIGINAL_REVEAL_LABEL_KEY: "Show in folder",
      }
      assert media_original_action(found) == ("reveal", "/tmp/a.pdf", "Show in folder")
      state = build_library_media_viewer_state(
          {"id": 1, "title": "t", "type": "pdf", **found}
      )
      assert (state.original_action, state.original_target, state.original_label) == (
          "reveal",
          "/tmp/a.pdf",
          "Show in folder",
      )


  # --- the reveal module ------------------------------------------------------


  def test_reveal_label_and_command_follow_the_host(monkeypatch, tmp_path):
      from tldw_chatbook.Utils import file_manager_reveal as reveal

      calls: list[list[str]] = []
      monkeypatch.setattr(reveal.subprocess, "Popen", lambda argv, **_k: calls.append(argv))
      target = tmp_path / "a b.pdf"

      monkeypatch.setattr(reveal.sys, "platform", "darwin")
      assert reveal.file_manager_reveal_label() == "Show in Finder"
      assert reveal.reveal_in_file_manager(target) is True
      assert calls == [["/usr/bin/open", "-R", str(target)]]

      monkeypatch.setattr(reveal.sys, "platform", "linux")
      monkeypatch.setattr(reveal.shutil, "which", lambda _name: None)
      assert reveal.file_manager_reveal_label() == ""
      assert reveal.reveal_in_file_manager(target) is False
      assert len(calls) == 1


  def test_only_an_existing_regular_file_qualifies(tmp_path):
      from tldw_chatbook.Utils.file_manager_reveal import existing_regular_file

      present = tmp_path / "present.pdf"
      present.write_bytes(b"%PDF-1.4\n")
      folder = tmp_path / "folder"
      folder.mkdir()
      assert existing_regular_file((str(folder), str(tmp_path / "gone"), str(present))) == str(present)
      assert existing_regular_file((str(folder),)) == ""
      assert existing_regular_file(()) == ""
      # Pre-flight P5: path_validation refuses these before any stat.
      assert existing_regular_file(("present.pdf",)) == ""
      assert existing_regular_file((str(present) + "\x00",)) == ""


  def test_reveal_refuses_a_path_path_validation_refuses(monkeypatch, tmp_path):
      """Pre-flight P5: a relative or NUL-bearing path never reaches argv."""
      from tldw_chatbook.Utils import file_manager_reveal as reveal

      calls: list[list[str]] = []
      monkeypatch.setattr(reveal.subprocess, "Popen", lambda argv, **_k: calls.append(argv))
      monkeypatch.setattr(reveal.sys, "platform", "darwin")
      for bad in (Path("relative.pdf"), Path(str(tmp_path / "a.pdf") + "\x00")):
          with pytest.raises(ValueError):
              reveal.reveal_in_file_manager(bad)
      assert calls == []


  # --- the Reader ---------------------------------------------------------------


  def _items_with_url(url: str) -> list[dict[str, object]]:
      """Row 1 ("Interview Recording", backing id 1) carries ``url``."""
      items = _two_media_items()
      items[0]["url"] = url
      return items


  def _patch_host(monkeypatch, *, label="Show in folder", reveals=True):
      """Patch the browser, and the reveal module when it exists.

      The reveal module is new in this task. On the base it does not import,
      so the Reader tests run unpatched there and fail on the labels More
      composes -- the behaviour RED AC#9 asks for -- not on this import.
      """
      revealed: list[Path] = []
      opened: list[str] = []
      monkeypatch.setattr(webbrowser, "open", lambda url, *_a, **_k: opened.append(url))
      try:
          from tldw_chatbook.Utils import file_manager_reveal
      except ImportError:
          return revealed, opened
      monkeypatch.setattr(file_manager_reveal, "file_manager_reveal_label", lambda: label)
      monkeypatch.setattr(
          file_manager_reveal,
          "reveal_in_file_manager",
          lambda path: revealed.append(Path(path)) or reveals,
      )
      return revealed, opened


  def _host(url: str):
      app = _build_test_app()
      app.library_new_profile_admission = False
      _seed_conversations(app, [], media=_items_with_url(url))
      toasts: list[str] = []
      app.notify = lambda message, **_kwargs: toasts.append(str(message))
      return LibraryProductionCSSHarness(app), toasts


  async def _open_more(screen, pilot) -> list[str]:
      screen.query_one("#library-row-browse-media", Button).press()
      row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
      row.press()
      await _wait_for_condition(
          pilot,
          lambda: screen._media_state.reader_session.loaded_id == "local:media:1"
          and screen._media_state.reader_session.pending_request is None
          and screen._media_state.detail is not None,
          message="row 1 never loaded",
      )
      screen.query_one("#library-media-reader-more", Button).press()
      grid = await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
      # "Move to trash" is the strip's last action for a local item: once it
      # is mounted, the strip's buttons are all there to read.
      await _wait_for_condition(
          pilot,
          lambda: bool(grid.query("#library-media-delete")),
          message="the More strip never finished composing",
      )
      return [str(button.label) for button in grid.query(Button)]


  async def test_a_present_local_original_offers_reveal_and_reveals_it(
      monkeypatch, tmp_path
  ):
      """RED on d8e6e3b175: More read Edit metadata / Open original / Open
      manager / Move to trash, and Open original did nothing."""
      original = tmp_path / "paper retrieval practice.pdf"
      original.write_bytes(b"%PDF-1.4\n")
      revealed, opened = _patch_host(monkeypatch)
      host, _toasts = _host(f"file://{original}")
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          labels = await _open_more(screen, pilot)
          assert labels == ["Edit metadata", "Show in folder", "Move to trash"], labels
          assert not screen.query("#library-media-open")

          screen.query_one("#library-media-open-original", Button).press()
          await _wait_for_condition(
              pilot, lambda: bool(revealed), message="the reveal never ran"
          )
          assert revealed == [original]
          assert opened == []


  @pytest.mark.parametrize(
      "url",
      ["file:///nowhere/at/all/gone.pdf", "local://media/1"],
      ids=["missing-file", "local-scheme"],
  )
  async def test_a_source_with_no_reachable_original_offers_nothing(monkeypatch, url):
      """AC#6: no reveal, no "Open original", no "Open manager"."""
      _patch_host(monkeypatch)
      host, _toasts = _host(url)
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          labels = await _open_more(screen, pilot)
          assert labels == ["Edit metadata", "Move to trash"], labels


  async def test_a_reveal_that_cannot_act_says_so(monkeypatch, tmp_path):
      """Review Focus 2 and AC#6's "nothing does nothing silently": the file
      deleted after the Reader opened, then a file manager that refuses."""
      original = tmp_path / "paper.pdf"
      original.write_bytes(b"%PDF-1.4\n")
      revealed, _opened = _patch_host(monkeypatch, reveals=False)
      host, toasts = _host(f"file://{original}")
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_more(screen, pilot)
          reveal = screen.query_one("#library-media-open-original", Button)

          reveal.press()
          await _wait_for_condition(
              pilot,
              lambda: "Couldn't open your file manager." in toasts,
              message=lambda: f"no refusal toast: {toasts!r}",
          )
          assert revealed == [original]

          original.unlink()
          reveal.press()
          await _wait_for_condition(
              pilot,
              lambda: "The original file is no longer there." in toasts,
              message=lambda: f"no missing-file toast: {toasts!r}",
          )
          assert revealed == [original]


  async def test_an_http_original_still_opens_in_the_browser(monkeypatch):
      """Guard: http(s) keeps "Open original" and the browser hand-off."""
      revealed, opened = _patch_host(monkeypatch)
      host, _toasts = _host("https://example.test/paper")
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          labels = await _open_more(screen, pilot)
          assert labels == ["Edit metadata", "Open original", "Move to trash"], labels
          screen.query_one("#library-media-open-original", Button).press()
          await _wait_for_condition(pilot, lambda: bool(opened), message="never opened")
          assert opened == ["https://example.test/paper"]
          assert revealed == []
  ```

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_media_reveal_original.py
  ```

  Expected on base:
  - the five pure/module tests: FAIL with `ImportError` / `ModuleNotFoundError` naming `media_original_file_candidates`, `media_original_action` or `tldw_chatbook.Utils.file_manager_reveal` (capability-absent REDs);
  - `…offers_reveal_and_reveals_it`: FAIL on behaviour, `['Edit metadata', 'Open original', 'Open manager', 'Move to trash']` (`_patch_host` skips the missing module);
  - `…offers_nothing[missing-file]` and `[local-scheme]`: FAIL on behaviour, the same four labels;
  - `…cannot_act_says_so`: FAIL waiting for the refusal toast (the press did nothing);
  - `…http_original_still_opens…`: FAIL on the labels only (it lists "Open manager"); its browser half is a guard.

- [ ] **Step 4: Create the reveal module**

  `tldw_chatbook/Utils/file_manager_reveal.py`:

  ```python
  """Reveal a local file in the host's file manager (TASK-34000.32, L-22).

  Moved from ``UI/Screens/local_files_screen.py`` (``_reveal_file``) so the
  Library Media reader can offer the same action without importing a screen.
  Both callers import it inside the function that uses it (ADR-097: no new
  pre-imported module).

  Every path goes through ``Utils/path_validation.validate_browsing_path``
  (NUL and absolute-path checks; CLAUDE.md's rule for file paths) before a
  ``stat`` or a command sees it (TASK-34000.32 pre-flight P5). Commands are
  argv lists and no shell runs: an absolute path cannot start with ``-``, so
  it cannot pass as an option to ``open``; ``as_uri`` percent-encodes the
  quote the ``gdbus`` argument wraps it in. Known limit, unchanged from the
  moved code: Windows ``explorer /select,`` can misparse a path containing a
  comma.
  """

  from __future__ import annotations

  import os
  import shutil
  import stat
  import subprocess
  import sys
  from collections.abc import Iterable
  from pathlib import Path

  from .path_validation import validate_browsing_path


  def file_manager_reveal_label() -> str:
      """The reveal action's label on this host, or "" when it has none.

      Returns:
          "Show in Finder" on macOS, "Show in folder" on Windows and on Linux
          with ``gdbus`` (the FileManager1 D-Bus call), "" otherwise.
      """
      if sys.platform == "darwin":
          return "Show in Finder"
      if sys.platform == "win32":
          return "Show in folder"
      if sys.platform.startswith("linux") and shutil.which("gdbus"):
          return "Show in folder"
      return ""


  def existing_regular_file(candidates: Iterable[str]) -> str:
      """The first candidate naming an existing regular file, or "".

      Blocking (``stat``): call it off the event loop. A directory, a FIFO or
      a broken link never qualifies.

      Args:
          candidates: Absolute paths, in preference order.

      Returns:
          The first qualifying path, or "".
      """
      for candidate in candidates:
          try:
              path = validate_browsing_path(candidate)
              if stat.S_ISREG(os.stat(path).st_mode):
                  return str(path)
          except (OSError, ValueError):
              continue
      return ""


  def reveal_in_file_manager(path: Path) -> bool:
      """Ask the host file manager to select ``path``.

      Args:
          path: An absolute path the caller already checked.

      Returns:
          False when this host has no reveal command or it reported failure.

      Raises:
          ValueError: ``validate_browsing_path`` refused the path (relative,
              or carrying a NUL).
      """
      path = validate_browsing_path(path)
      if sys.platform == "win32":
          explorer = Path(os.environ.get("SystemRoot", "C:/Windows")) / "explorer.exe"
          subprocess.Popen(
              [str(explorer), "/select,", str(path)],
              stdout=subprocess.DEVNULL,
              stderr=subprocess.DEVNULL,
          )
      elif sys.platform == "darwin":
          subprocess.Popen(
              ["/usr/bin/open", "-R", str(path)],
              stdout=subprocess.DEVNULL,
              stderr=subprocess.DEVNULL,
          )
      elif sys.platform.startswith("linux") and (gdbus := shutil.which("gdbus")):
          return (
              subprocess.run(
                  [
                      gdbus,
                      "call",
                      "--session",
                      "--dest",
                      "org.freedesktop.FileManager1",
                      "--object-path",
                      "/org/freedesktop/FileManager1",
                      "--method",
                      "org.freedesktop.FileManager1.ShowItems",
                      f"['{path.as_uri()}']",
                      "",
                  ],
                  stdout=subprocess.DEVNULL,
                  stderr=subprocess.DEVNULL,
                  timeout=5,
                  check=False,
              ).returncode
              == 0
          )
      else:
          return False
      return True
  ```

  In `tldw_chatbook/UI/Screens/local_files_screen.py`, replace the whole `_reveal_file` function (`:66-104`) with:

  ```python
  def _reveal_file(path: Path) -> bool:
      """Ask the host file manager to select an already validated original.

      TASK-34000.32: the body moved to ``Utils/file_manager_reveal.py`` so the
      Library Media reader shares it. Imported here, not at module top
      (ADR-097); kept as this screen's own seam, which its tests patch.
      """
      from ...Utils.file_manager_reveal import reveal_in_file_manager

      try:
          return reveal_in_file_manager(path)
      except ValueError:
          # path_validation refused it; the caller reports "unavailable".
          return False
  ```

  Then `grep -n "\bos\.\|\bshutil\.\|\bsys\." tldw_chatbook/UI/Screens/local_files_screen.py`; remove each of `import os`, `import shutil`, `import sys` only if the grep finds no other use. `subprocess` stays (`except (OSError, subprocess.SubprocessError)` at `:777`).

- [ ] **Step 5: The pure state**

  In `tldw_chatbook/Library/library_media_viewer_state.py`:

  - Add `import os` to the stdlib imports and `from urllib.parse import unquote` (both modules are already loaded by the app before the pre-import pass; confirm with `adr` in Step 9).
  - After `_EMPTY_EDIT_FIELDS`, add:

    ```python
    #: TASK-34000.32 (L-22): keys the Reader's detail loader attaches to a local
    #: detail whose ``file://`` source names a regular file that exists on this
    #: host -- the path to reveal, and the host's label for doing so. Set only
    #: by ``LibraryMediaController._annotate_library_media_original_file``.
    MEDIA_ORIGINAL_REVEAL_PATH_KEY = "_library_original_reveal_path"
    MEDIA_ORIGINAL_REVEAL_LABEL_KEY = "_library_original_reveal_label"
    _WINDOWS_DRIVE_URL_PATH_RE = re.compile(r"^/[A-Za-z]:[/\\]")
    ```

  - Append three fields at the END of `LibraryMediaViewerState` (after `speaker_legend_rows`), and document them in its docstring:

    ```python
        # TASK-34000.32 (L-22): what the More strip's original-source action
        # does -- see ``media_original_action``. "" composes no button.
        original_action: str = ""
        original_target: str = ""
        original_label: str = ""
    ```

  - Add the two functions (after `_text`):

    ```python
    def media_original_file_candidates(url: str) -> tuple[str, ...]:
        """Absolute local paths a ``file://`` source may name -- pure, no I/O.

        TASK-34000.32 (L-22). Local imports store ``f"file://{path.absolute()}"``
        without percent-encoding, so the text after the scheme is tried as
        written first, then percent-decoded for a URL another tool encoded.
        ``file://localhost/...`` names the same file as ``file:///...``, and
        ``file:///C:/...`` drops its leading slash on Windows. Anything else --
        ``http(s)``, the synthetic ``local://`` URL, a relative or NUL-bearing
        path -- names no local file.

        Args:
            url: The detail's stored ``url``.

        Returns:
            The distinct absolute candidates, in preference order.
        """
        text = str(url or "").strip()
        if text[:7].lower() != "file://":
            return ()
        rest = text[7:]
        if rest[:10].lower() == "localhost/":
            rest = rest[9:]
        candidates: list[str] = []
        for candidate in (rest, unquote(rest)):
            if _WINDOWS_DRIVE_URL_PATH_RE.match(candidate) and os.name == "nt":
                candidate = candidate[1:]
            if (
                candidate
                and "\x00" not in candidate
                and os.path.isabs(candidate)
                and candidate not in candidates
            ):
                candidates.append(candidate)
        return tuple(candidates)


    def media_original_action(detail: Mapping[str, Any]) -> tuple[str, str, str]:
        """What the Reader's original-source action does (TASK-34000.32 L-22).

        Args:
            detail: A detail mapping, possibly carrying the loader's reveal keys.

        Returns:
            ``("open", url, "Open original")`` for an http(s) source;
            ``("reveal", path, label)`` when the loader attached a present file
            and this host can reveal it; ``("", "", "")`` otherwise.
        """
        url = _text(detail.get("url"))
        if url.lower().startswith(("http://", "https://")):
            return ("open", url, "Open original")
        path = _text(detail.get(MEDIA_ORIGINAL_REVEAL_PATH_KEY))
        label = _text(detail.get(MEDIA_ORIGINAL_REVEAL_LABEL_KEY))
        if path and label:
            return ("reveal", path, label)
        return ("", "", "")
    ```

  - In `build_library_media_viewer_state`, just before `return LibraryMediaViewerState(`, add
    `original_action, original_target, original_label = media_original_action(detail)`
    and pass `original_action=original_action, original_target=original_target, original_label=original_label,` after `stored_representation=…`. Leave `original_source=url` as it is (Info's "Original source:" line reads it).

- [ ] **Step 6: The viewer**

  In `tldw_chatbook/Widgets/Library/library_media_viewer.py`:
  - `:610` and `:661`: change `self.viewer.original_source` to `self.viewer.original_action` in both conditions. (An external detail with a `file://` source otherwise opened an empty More strip.) Add a one-line comment at `:661`: `# TASK-34000.32: the action, not the raw URL -- a server file:// source has none.`
  - Replace `:684-689` (the "Open original" and "Open manager" yields) with:

    ```python
                    if self.viewer.original_action:
                        # TASK-34000.32 (L-22): the label says what the press
                        # does -- "Open original" for an http(s) source, the
                        # host's reveal wording for a local file that exists.
                        # A source with no reachable original composes nothing.
                        original = Button(
                            self.viewer.original_label,
                            id="library-media-open-original",
                            compact=True,
                        )
                        if self.viewer.original_action == "reveal":
                            original.tooltip = (
                                "Show this item's original file in your file manager."
                            )
                        yield original
                    if not self.external_detail:
                        # TASK-34000.32 (L-22): "Open manager" is gone -- it
                        # navigated from Library to Library.
    ```

    Keep the existing comment block and the "Move to trash" yield under that `if`. The label is our own constant, so it needs no `escape_markup`.

- [ ] **Step 7: The controller and the screen**

  In `library_media_controller.py`:
  - Extend the `from ...Library.library_media_viewer_state import (` block (`:704`) with `MEDIA_ORIGINAL_REVEAL_LABEL_KEY`, `MEDIA_ORIGINAL_REVEAL_PATH_KEY`, `media_original_action`, `media_original_file_candidates`.
  - Delete `handle_library_media_open` (`:5556-5578`). Then `grep -n NavigateToScreen` in the file: if no other use is left, delete its import (`:757`), or ruff F401 fails.
  - Replace `handle_library_media_open_original` (`:4984-4996`) with:

    ```python
        @on(Button.Pressed, "#library-media-open-original")
        def handle_library_media_open_original(self, event: Button.Pressed) -> None:
            """Open an http(s) original, or reveal a local original file.

            TASK-34000.32 (L-22): a ``file://`` source composed "Open original"
            and then did nothing. The press follows ``media_original_action``;
            one that cannot act says why instead of passing silently.
            """
            event.stop()
            detail = self._library_media_detail
            kind, target, _label = (
                media_original_action(detail)
                if isinstance(detail, Mapping)
                else ("", "", "")
            )
            if kind == "open":
                # TASK-34937: OS spawn off the UI thread.
                self.run_worker(
                    partial(webbrowser.open, target),
                    thread=True,
                    exit_on_error=False,
                    name="open-link",
                )
                return
            if kind == "reveal":
                self.run_worker(
                    partial(self._reveal_library_media_original, target),
                    thread=True,
                    exit_on_error=False,
                    name="reveal-original",
                )
                return
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify("This item has no original to open.", severity="warning")

        def _reveal_library_media_original(self, path: str) -> None:
            """Worker thread: reveal ``path``, or say why not (TASK-34000.32 L-22).

            Re-checks the file first: it may have been deleted since the Reader
            loaded (Review Focus 2).
            """
            from pathlib import Path

            # Imported here (ADR-097): no new pre-imported module.
            from ...Utils.file_manager_reveal import (
                existing_regular_file,
                reveal_in_file_manager,
            )

            message = ""
            if not existing_regular_file((path,)):
                message = "The original file is no longer there."
            else:
                try:
                    if not reveal_in_file_manager(Path(path)):
                        message = "Couldn't open your file manager."
                except Exception:
                    logger.opt(exception=True).warning(
                        "Revealing a Library media original failed."
                    )
                    message = "Couldn't open your file manager."
            notify = getattr(self.app_instance, "notify", None)
            if message and callable(notify):
                self.app.call_from_thread(notify, message, severity="warning")
    ```

    The two messages are constants, so `notify` needs no `markup=False`.
  - Add, right after `_fetch_library_media_analysis_detail`:

    ```python
        async def _annotate_library_media_original_file(
            self, detail: Mapping[str, Any]
        ) -> Mapping[str, Any]:
            """Attach the reveal fact a present ``file://`` original earns (L-22).

            TASK-34000.32 (ruling R6): the check is a ``stat``, so it runs off
            the event loop (a dead network mount can block for seconds), once
            per detail arrival. The pure viewer state reads the two keys this
            attaches; nothing else does.

            Args:
                detail: A local detail mapping, as the service returned it.

            Returns:
                ``detail`` unchanged, or a copy carrying the reveal path and the
                host's label.
            """
            candidates = media_original_file_candidates(
                self._safe_text(detail.get("url"))
            )
            if not candidates:
                return detail
            # Imported here (ADR-097): no new pre-imported module.
            from ...Utils.file_manager_reveal import (
                existing_regular_file,
                file_manager_reveal_label,
            )

            def resolve() -> tuple[str, str]:
                path = existing_regular_file(candidates)
                return (path, file_manager_reveal_label() if path else "")

            path, label = await asyncio.to_thread(resolve)
            if not path or not label:
                return detail
            return {
                **detail,
                MEDIA_ORIGINAL_REVEAL_PATH_KEY: path,
                MEDIA_ORIGINAL_REVEAL_LABEL_KEY: label,
            }
    ```

  - In `_refresh_library_media_detail`, right after the first `request_is_current` early return (the one before `highlights = (`), add:

    ```python
            if isinstance(detail, Mapping) and not external_detail:
                # TASK-34000.32 (L-22): the reveal fact, off the event loop.
                detail = await self._annotate_library_media_original_file(detail)
    ```

    The second currency check after the highlights and progress reads already covers this await.

  In `library_screen.py`, delete the `handle_library_media_open` delegator (`:31625-31627`) and its blank line.

- [ ] **Step 8: Re-pin the tests that named "Open manager"**

  - `Tests/Architecture/test_library_media_wiring.py`: remove `"handle_library_media_open",` (`:431`) from `_MEDIA_CLUSTER_METHOD_NAMES`; change the count pin to 288 with the comment
    `# 2026-12-11, TASK-34000.32 L-22: 289 -> 288, ``handle_library_media_open`` ("Open manager", which navigated from Library to Library) removed with its delegator.`
  - `Tests/UI/test_library_phase_c_region_ownership.py`: remove `"handle_library_media_open",` from `_MEDIA_PERMANENT_SCREEN_ROWS`; `assert len(_MEDIA_PERMANENT_SCREEN_ROWS) == 48` → `47`; in the comments, "48" → "47" and "30 posted by the Reader (``LibraryMediaViewer``, 29 controls" → "29 posted by the Reader (``LibraryMediaViewer``, 28 controls", plus a line `TASK-34000.32 removed "Open manager" (47).`
  - `Tests/UI/test_library_shell.py`:
    - `test_library_shell_media_viewer_uses_destination_honest_labels` (`:9767-9789`): docstring → `"""The retained reader names its Console destination; More offers no "Open manager" (TASK-34000.32 L-22)."""`; replace the last two lines with
      ```python
              await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
              assert not screen.query("#library-media-open")
      ```
    - Delete `test_library_shell_media_viewer_open_posts_navigate_to_screen` (`:10076-10095`) entirely: the control is gone, and the new file pins its absence.
  - `Tests/UI/test_library_media_render_fixes.py`:
    - `_MORE_ACTION_LABELS` (`:2544-2549`): drop `"Open manager",`; in `_four_action_host`'s docstring and `test_more_opens_one_row_and_moves_the_reader_body_by_one`'s, "four" → "three" (keep the names; renaming tests churns the census).
    - `test_more_row_actions_share_one_grid_column_grammar` (`:4357-4413`): remove `"library-media-open"` from the expected id list and from `expected_margins`; the painted loop reads `("Edit metadata", "Move to trash")`; the comment "One pitch for the whole row: "Open manager" starts exactly one column after…" becomes "One pitch for the whole row: every action starts on a grid column origin…".
  - Screen ratchet (`test_screen_size_ratchet.py:1795`): **lower** the row to the measured lines and methods (expect about −4 / −1) with `#: 2026-12-11, TASK-34000.32 L-22 (owner decision: expand limits, don't contort code): the "Open manager" delegator removed: 33648 -> <N> lines, 1318 -> <M> methods (measured).`
  - Controller row: set it to the measured size with the dated comment.

- [ ] **Step 9: Run green, then the neighbours**

  ```zsh
  t Tests/UI/test_library_media_reveal_original.py
  t Tests/UI/test_library_phase_c_region_ownership.py
  tn Tests/UI/test_library_media_render_fixes.py
  t Tests/UI/test_library_shell.py -k "honest_labels or open_original or media_viewer"
  tb Tests/UI/test_library_shell.py -k "honest_labels or open_original or media_viewer"
  tn Tests/UI/test_library_media_characterization.py Tests/UI/test_external_action_workers.py Tests/UI/test_local_files_screen.py Tests/Library/test_library_media_viewer_state.py
  rat; mk
  ```

  Expected: all pass, except possibly `test_library_media_characterization.py`; the `tb` run shows the two re-pinned `test_library_shell` nodes are the only ones whose outcome differs. `test_library_media_characterization.py` and `test_external_action_workers.py` are unchanged guards of the http path (the worker keeps the name `open-link`). The characterization file has no `bootstrap_profile` marker and three `_build_test_app()` boots, so it may be red on base under `tn`: run it with `tb` too and record both results. This PR does not edit it, so its marker rule does not apply; a red shared with base is reported, not fixed.
  - Run `adrb` then `adr` and quote both. `file_manager_reveal` must not appear among the pre-imported modules; if it does, an import escaped to module top: STOP.
  - Run `uvx ruff@0.16.6 check tldw_chatbook/UI/Library_Modules/library_media_controller.py tldw_chatbook/UI/Screens/local_files_screen.py tldw_chatbook/Utils/file_manager_reveal.py --select F`.
  - User Guide `:501`: "More" now reads: "Keeps secondary actions reachable: Edit metadata, Open original for a web source — or **Show in Finder** (macOS) / **Show in folder** (Windows, Linux) for a local import whose file still exists — and Move to trash. …" (keep the rest of the row).
  - `tcount`; expected 9.

- [ ] **Step 10: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Utils/file_manager_reveal.py \
    tldw_chatbook/UI/Screens/local_files_screen.py \
    tldw_chatbook/Library/library_media_viewer_state.py \
    tldw_chatbook/Widgets/Library/library_media_viewer.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_library_media_reveal_original.py \
    Tests/UI/test_library_phase_c_region_ownership.py \
    Tests/UI/test_library_shell.py Tests/UI/test_library_media_render_fixes.py \
    Tests/Architecture/test_library_media_wiring.py \
    Tests/Architecture/test_screen_size_ratchet.py \
    Tests/Architecture/test_library_modules_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "feat(library-media): reveal a local original; drop the actions that did nothing

  TASK-34000.32 L-22: More offered \"Open original\" for a local import's
  file:// source (it opened only http) and \"Open manager\" (Library to
  Library). A local original that exists now offers Show in Finder / Show
  in folder, checked off the event loop and re-checked on press; a source
  with no reachable original offers nothing; Open manager is gone.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 4: S-16 (modes) — "✓ Read", and every reader mode and action whole at 80x24 (AC#7)

Dossier §1 row S-16. The action row already stacks (8b9041834f). The mode row is still `f"{label} (selected)"` in a `Horizontal` (`library_media_viewer.py:701-718`): 47 cells with the gutter, one more than the narrowest Reader (46 at 100x30). The owner ruling is the unpadded `"✓ "` of TASK-45400.7 (`Widgets/Library/library_conversation_reader.py:258-278`). Styling uses a Library-prefixed class, not `.is-active` (Global Constraints, CSS).

This task creates `Tests/UI/test_library_label_census_80x24.py`; Task 5 adds the census to it.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_media_viewer.py:474-527` (twin methods), `:701-718` (compose), `:724-727` (comment)
- Modify: `tldw_chatbook/css/features/_library_panels.tcss` (one rule after the `.library-media-reader-primary-group > Button` block, `:483-488`)
- Modify: `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py:170-194` (`_select_reader_mode` waits on "✓ ")
- Test: `Tests/UI/test_library_label_census_80x24.py` (new)

**Interfaces:**
- Produces: module constant `_READER_MODES: tuple[tuple[str, str], ...]` in `library_media_viewer.py`; `LibraryMediaViewer._mode_toolbar_labels() -> tuple[str, ...]`; `LibraryMediaViewer._mode_toolbar_one_row_min_width() -> int`; CSS class `library-media-reader-mode-active` on the active mode button.
- Produces (test helpers Task 5 reuses, in the new file): `MODES`, `_open_reader(screen, pilot) -> None`, `_settle_paint(screen, pilot) -> None`.

- [ ] **Step 1: Write the REDs** (new file `Tests/UI/test_library_label_census_80x24.py`)

  ```python
  """TASK-34000.32 (S-16): Library labels fit at 80x24, or say they do not.

  At 80x24 the review read the Reader's rows as "Find  Read later  Use in
  Console  M" and "Read (selected)  Analysis  Highligh": Info and More off
  the pane with nothing saying so. The action row now stacks (8b9041834f);
  this file pins the mode row ("✓ Read", TASK-45400.7's unpadded mark) and,
  from Task 5, a painted label census over the Library routes the review
  named. Real app stylesheet throughout: a headless label test without it
  passed while the label was cut (lesson TASK-34100.7).
  """

  from __future__ import annotations

  import pytest
  from textual.widgets import Button

  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _build_test_app,
      _seed_conversations,
      _two_media_items,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )

  pytestmark = pytest.mark.bootstrap_profile

  MODES = (("read", "Read"), ("analysis", "Analysis"), ("highlights", "Highlights"), ("info", "Info"))


  def _painted(host, region) -> str:
      strips = list(host.screen._compositor.render_strips())
      return "\n".join(
          strips[y].crop(region.x, region.right).text
          for y in range(region.y, min(region.bottom, len(strips)))
      )


  async def _settle_paint(screen, pilot, *, passes: int = 20) -> None:
      """Wait for two identical consecutive frames.

      The Reader's primary row stacks on its first ``Resize`` (the viewer's
      ``on_resize``), so a frame painted after a single pause can be the
      pre-stack one (pre-flight D9).
      """
      previous = None
      for _ in range(passes):
          await pilot.pause()
          frame = "\n".join(strip.text for strip in screen._compositor.render_strips())
          if frame == previous:
              return
          previous = frame
      pytest.fail("the screen never painted two identical frames")


  def _reader_host():
      app = _build_test_app()
      app.library_new_profile_admission = False
      _seed_conversations(app, [], media=_two_media_items())
      return LibraryProductionCSSHarness(app)


  async def _open_reader(screen, pilot) -> None:
      """Setup, not the subject: Browse ▸ Media, open row 1, wait for its detail."""
      screen.query_one("#library-row-browse-media", Button).press()
      row = await _wait_for_selector(screen, pilot, "#library-media-row-1")
      row.press()
      await _wait_for_condition(
          pilot,
          lambda: screen._media_state.reader_session.loaded_id is not None
          and screen._media_state.reader_session.pending_request is None
          and screen._media_state.detail is not None,
          message="the Reader never loaded row 1",
      )
      await _wait_for_selector(screen, pilot, "#library-media-reader-mode-toolbar")
      await _settle_paint(screen, pilot)


  def test_the_active_mode_reads_check_and_the_row_fits_the_narrowest_reader():
      """AC#7: "✓ Read" (never "(selected)"), and every mode's row fits the
      narrowest pinned Reader (46 content cells at 100x30).

      RED on d8e6e3b175: ``_mode_toolbar_labels`` does not exist; the composed
      label was "Read (selected)" and the row needed 47 cells.
      """
      from tldw_chatbook.Library.library_media_viewer_state import (
          build_library_media_viewer_state,
      )
      from tldw_chatbook.Widgets.Library.library_media_viewer import LibraryMediaViewer

      state = build_library_media_viewer_state(
          {"id": 1, "title": "t", "type": "article", "content": "x"}
      )
      assert LibraryMediaViewer(state, reader_mode="read")._mode_toolbar_labels() == (
          "✓ Read",
          "Analysis",
          "Highlights",
          "Info",
      )
      for mode, _label in MODES:
          viewer = LibraryMediaViewer(state, reader_mode=mode)
          labels = viewer._mode_toolbar_labels()
          assert sum(label.startswith("✓ ") for label in labels) == 1, labels
          assert not any("(selected)" in label for label in labels), labels
          assert viewer._mode_toolbar_one_row_min_width() <= 46, (mode, labels)


  @pytest.mark.parametrize("size", [(80, 24), (100, 30)], ids=["80x24", "100x30"])
  async def test_every_reader_mode_and_action_is_painted_whole(size):
      """AC#7: at 80x24 (and the narrowest Reader, 100x30) every mode and
      every primary action is painted whole, and the active mode wears "✓ ".

      RED on d8e6e3b175: the label was "Read (selected)", so the wait for
      "✓ " times out ("the read tab never became the active one"). The
      whole-label half is a guard there (the Reader is ~66 cells at 80x24);
      Step 2 proves it can fail.
      """
      host = _reader_host()
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_reader(screen, pilot)
          for mode, label in MODES:
              button = screen.query_one(f"#library-media-reader-select-{mode}", Button)
              button.press()
              await _wait_for_condition(
                  pilot,
                  lambda: str(
                      screen.query_one(f"#library-media-reader-select-{mode}", Button).label
                  ).startswith("✓ "),
                  message=f"the {mode} tab never became the active one",
              )
              await _settle_paint(screen, pilot)
              modes = _painted(
                  host, screen.query_one("#library-media-reader-mode-toolbar").region
              )
              for other_mode, other in MODES:
                  expected = f"✓ {other}" if other_mode == mode else other
                  assert expected in modes, (mode, modes)
              actions = _painted(
                  host, screen.query_one("#library-media-reader-primary-toolbar").region
              )
              for action in ("Find", "Note", "Read later", "Use in Console", "More"):
                  assert action in actions, (mode, actions)
  ```

- [ ] **Step 2: Run the REDs, then prove the painted guard can fail**

  ```zsh
  t Tests/UI/test_library_label_census_80x24.py
  ```

  Expected: the pure test FAILS with `AttributeError: 'LibraryMediaViewer' object has no attribute '_mode_toolbar_labels'`; both painted nodes FAIL at the tab wait, `the read tab never became the active one` (pre-flight M5: on base the label is "Read (selected)", so the `startswith("✓ ")` wait times out before the painted assert runs).

  Negative control (not committed): after Step 3 is in, temporarily change `"Info"` in `_READER_MODES` to `"Information about this item"` with the Edit tool, run `t Tests/UI/test_library_label_census_80x24.py -k "painted_whole and 100x30"` and see it FAIL on the cut label, then restore it with the Edit tool (never `git checkout`). Quote both results.

- [ ] **Step 3: Implement**

  In `library_media_viewer.py`, at module level after the imports:

  ```python
  #: TASK-34000.32 (S-16): the Reader's four modes, in strip order. The active
  #: one reads "✓ Read" -- the unpadded mark TASK-45400.7 gave the
  #: Conversations, Skills, Prompts and Artifacts strips -- not
  #: "Read (selected)", whose eleven extra cells pushed the row past the
  #: narrowest Reader.
  _READER_MODES: tuple[tuple[str, str], ...] = (
      ("read", "Read"),
      ("analysis", "Analysis"),
      ("highlights", "Highlights"),
      ("info", "Info"),
  )
  ```

  After `_primary_toolbar_stacked`, add:

  ```python
      def _mode_toolbar_labels(self) -> tuple[str, ...]:
          """The mode row's labels as composed (TASK-34000.32 S-16)."""
          return tuple(
              f"✓ {label}" if self.reader_mode == mode else label
              for mode, label in _READER_MODES
          )

      def _mode_toolbar_one_row_min_width(self) -> int:
          """Content cells the mode row needs, counted like the primary row's."""
          return sum(len(label) + 2 for label in self._mode_toolbar_labels()) + 2
  ```

  Replace the body of `_compose_mode_toolbar`'s `with` block with:

  ```python
          with Horizontal(classes="ds-toolbar", id="library-media-reader-mode-toolbar"):
              for (mode, _label), label in zip(_READER_MODES, self._mode_toolbar_labels()):
                  button = Button(
                      label,
                      id=f"library-media-reader-select-{mode}",
                      classes="library-media-reader-mode",
                      compact=True,
                  )
                  # Library-prefixed, not ``is-active``: the bundle's global
                  # ``.is-active`` draws a round border (and its token would keep
                  # the rule in the boot CSS).
                  button.set_class(self.reader_mode == mode, "library-media-reader-mode-active")
                  yield button
  ```

  In `_compose_active_body`'s comment (`:724-727`), "already reads "Read (selected)"" → "already reads "✓ Read"".

  In `css/features/_library_panels.tcss`, after the `.library-media-reader-primary-group > Button { … }` block:

  ```css
  /* TASK-34000.32 (S-16): the active Reader mode carries "✓ " in its label
     (non-colour, so it survives monochrome) and reads bold-underlined in the
     active ink -- TASK-45400.7's emphasis without its border and padding,
     which would widen the row. Both tokens are Library-owned, so the rule
     rides the Library sheet, not the boot CSS. */
  .library-media-reader-mode.library-media-reader-mode-active {
      color: $ds-active-fg;
      text-style: bold underline;
  }
  ```

  In `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py`, `_select_reader_mode`: the predicate becomes
  `lambda: str(screen.query_one(selector, Button).label).startswith("✓ "),`
  and the docstring's "The "(selected)" label exists only on the rebuilt children" becomes "The "✓ " mark exists only on the rebuilt children (TASK-34000.32)".

- [ ] **Step 4: Run green, CSS gates, neighbours**

  ```zsh
  t Tests/UI/test_library_label_census_80x24.py
  css
  (cd $W && $PY tldw_chatbook/css/check_bundle_sync.py)
  t Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
  tn Tests/UI/test_library_media_toolbar_adapt.py Tests/UI/test_library_media_side_by_side.py Tests/UI/test_library_crit10_viewer.py Tests/UI/test_library_crit9_media_reader.py
  tn Tests/UI/test_library_media_render_fixes.py
  ```

  Expected: all pass; the boot CSS byte budget unchanged (the rule landed in `screen_agentic_library.tcss`; confirm with `git diff --stat -- tldw_chatbook/css/tldw_cli_modular.tcss` showing no change). `grep -rn "Read (selected)\|(selected)" Docs/User_Guide/library/media-and-conversations.md`: update any line that describes the **Reader mode strip** to "✓ Read" (the "Rendered (selected) | Raw" content toggle at `:425` is not this strip; leave it).
  - `adrb` and `adr`; quote both. `tcount`; expected 10.

- [ ] **Step 5: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_media_viewer.py \
    tldw_chatbook/css/features/_library_panels.tcss tldw_chatbook/css/screen_agentic_library.tcss \
    Tests/UI/test_library_label_census_80x24.py Tests/UI/test_library_rail_switch_keeps_reader_and_note.py \
    Docs/User_Guide/library/media-and-conversations.md
  git status --short   # stage any other sheet build_css.py rewrote (never hand-edited)
  git commit -m "fix(library-media): the active Reader mode reads \"✓ Read\" and the row fits

  TASK-34000.32 S-16: \"Read (selected)\" spent eleven cells and pushed the
  mode row past the narrowest Reader. The unpadded check mark matches the
  other Library mode strips (TASK-45400.7); the emphasis rule is
  Library-owned, so the boot CSS does not grow.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 5: S-16 (census) — single-line Library labels end in an ellipsis or fit, at 80x24 (AC#8)

Dossier §1 row S-16 "Other cuts" and §3 "S-16". The review's mid-word cuts ('○ Server n' and '← Notes to folde' in the sync setup, 'Review recovered pa' at 60x24, 'Use it in Consol' on the landing, 'Defaults to source nam' on Import, 'Title/keyw' in the Media list) are unmeasured on this tree. Ruling R5 fixes the census routes. **Fix only what the census finds**, with one of three recipes. The census keys on painted labels, not ids (lesson "A label census misses renamed labels", TASK-33910.4), proves for every route that it examined something (pre-flight D9), and reads a settled frame.

**Pre-flight ruling P8:** the Import view belongs to open PR #4085 (polish-2a). Nothing on Import changes here. A cut the census finds on Import is listed by its exact text in `IMPORT_CUTS_OWNED_BY_PR_4085` (the route test asserts the Import cuts equal that set, so a new one fails and a fixed one asks for its entry to go), and the final checklist files it as a follow-up.

**Files:**
- Test: `Tests/UI/test_library_label_census_80x24.py` (extend)
- Modify, only where the census finds a cut (candidates): `tldw_chatbook/Widgets/Library/library_notes_add_from_files_canvas.py:496-530`, `tldw_chatbook/Widgets/Library/library_entry_canvases.py:395-421`, `tldw_chatbook/Widgets/Library/library_media_canvas.py:1092`, `tldw_chatbook/Widgets/Library/notes_recovery_dialog.py:58-62`, `tldw_chatbook/css/features/_library_panels.tcss`
- Modify (only if the media filter placeholder changes; the file is already in this PR): `Tests/UI/test_library_media_render_fixes.py:1971`
- Not modified: `tldw_chatbook/Widgets/Library/library_ingest_canvas.py` and its pin `Tests/UI/test_library_shell.py:27142` (ruling P8)

**Interfaces:**
- Consumes: `MODES`, `_open_reader`, `_settle_paint`, `_reader_host` (Task 4).
- Produces: test helpers `census(screen, *, roots) -> tuple[list[str], set[str]]` (violations, and the ids and texts it examined), `offpane_buttons(screen, *, roots) -> list[str]`.

**The three recipes** (use exactly these; anything else is a STOP):
- **R-grid (a row of Buttons clipped by its `Horizontal`):** replace the `Horizontal(… classes="ds-toolbar" …)` with `ItemGrid(id=<same>, classes="ds-toolbar", min_column_width=<widest label + 2>, max_column_width=<same>)`, as the Reader's More strip does (`library_media_viewer.py:671-681`). Labels and ids stay; the row reflows instead of clipping. `ItemGrid` lives in `textual.containers`, which every candidate module already imports.
- **R-ellipsis (a single-line, fill-width `Static`):** add a Library-owned class whose rule is `width: $ds-width-fill; min-width: $ds-size-0; text-wrap: nowrap; text-overflow: ellipsis;` (precedent `.library-notes-trash-row-copy`, `_library_panels.tcss:634-640`) and set `tooltip=escape_markup(<full text>)` on the widget.
- **R-placeholder (an `Input` placeholder; Media filter only):** shorten the placeholder and keep the full sentence in `tooltip`. Concretely `#library-media-filter` → `placeholder="Filter…"` (its tooltip already reads "Filter by title, content or keyword"). Open PR #4026 rewrites this same placeholder ("Title or keyword"); keep the hunk to that one argument and its comment.

- [ ] **Step 1: Write the census and its negative controls** (append to `Tests/UI/test_library_label_census_80x24.py`)

  Add to the imports: `from dataclasses import replace`, `from pathlib import Path`, `from textual.app import App, ComposeResult`, `from textual.containers import Horizontal`, `from textual.widgets import Input, Static`, and from `tldw_chatbook.Library.library_shell_state` the names `LIBRARY_ROW_BROWSE_NOTES`, `LIBRARY_ROW_INGEST_MEDIA`. Then append:

  ```python
  # --- TASK-34000.32 (S-16, AC#8): the 80x24 label census ---------------------

  #: The Library surfaces the census reads. The nav bar's clip-ghosts are
  #: intentional (task-3200) and the footer is not a Library label.
  LIBRARY_ROOTS = ("library-rail", "library-canvas")

  #: Pre-flight ruling P8: open PR #4085 owns the Import view. A cut the
  #: census finds there is recorded here by its exact census line (from
  #: Step 2) and filed as a follow-up, not fixed in this PR. The Import route
  #: asserts its cuts EQUAL this set: a new cut fails, and a fixed one asks
  #: for its entry to be removed.
  IMPORT_CUTS_OWNED_BY_PR_4085: frozenset[str] = frozenset()


  def _full_text(widget) -> str:
      if isinstance(widget, Input):
          return "" if widget.value else str(widget.placeholder or "")
      if isinstance(widget, Button):
          return str(widget.label)
      return str(getattr(getattr(widget, "visual", None), "plain", "") or "")


  def _norm(text: str) -> str:
      return " ".join(str(text).split())


  def _in_roots(widget, roots) -> bool:
      if not roots:
          return True
      return any(str(node.id or "") in roots for node in widget.ancestors_with_self)


  def census(screen, *, roots=LIBRARY_ROOTS) -> tuple[list[str], set[str]]:
      """Every single-line label painted short of its text without an ellipsis
      whose tooltip holds the full text (AC#8), plus what was examined.

      Returns:
          ``(cuts, seen)``: one line per cut, and the ``#id`` and the text of
          every label examined -- so a route test can prove the census looked
          at something (a census of nothing passes vacuously).
      """
      from tldw_chatbook.UI.Navigation.main_navigation import MainNavigationBar

      strips = list(screen._compositor.render_strips())
      cuts: list[str] = []
      seen: set[str] = set()
      for widget, (_region, clip) in screen._compositor.visible_widgets.items():
          if not isinstance(widget, (Button, Input, Static)) or not _in_roots(widget, roots):
              continue
          if any(isinstance(node, MainNavigationBar) for node in widget.ancestors_with_self):
              continue
          content = widget.content_region
          if content.height != 1:
              continue  # a wrapping block, not a single-line label
          full = _norm(_full_text(widget))
          box = content.intersection(clip)
          if not full or box.height != 1 or box.width <= 0:
              continue
          seen.add(full)
          if widget.id:
              seen.add(f"#{widget.id}")
          painted = _norm(strips[box.y].crop(box.x, box.right).text)
          if painted == full:
              continue
          if painted.endswith("…") and _norm(str(widget.tooltip or "")) == full:
              continue
          stem = painted.rstrip("…").rstrip()
          if stem and full.startswith(stem):
              cuts.append(
                  f"{type(widget).__name__}#{widget.id or '?'}: {full!r} painted {painted!r}"
              )
      return cuts, seen


  def offpane_buttons(screen, *, roots=LIBRARY_ROOTS) -> list[str]:
      """Buttons laid out wholly past their row's right edge: not painted at
      all, so ``census`` cannot see them (the S-16 "Info and More
      off-screen" shape). A row below the fold is not this; a row is."""
      visible = screen._compositor.visible_widgets
      off: list[str] = []
      for button in screen.query(Button):
          parent = button.parent
          if button in visible or parent not in visible or not _in_roots(button, roots):
              continue
          if not button.display or button.styles.visibility == "hidden":
              continue
          row, pane = button.region, parent.content_region
          if row.y >= pane.y and row.bottom <= pane.bottom and row.x >= pane.right:
              off.append(f"Button#{button.id or '?'}: {str(button.label)!r} off its row")
      return off


  async def _route(screen, pilot, found: dict, name: str, *, must_see: str = "", roots=LIBRARY_ROOTS) -> None:
      """Census one settled route; prove it examined ``must_see`` (or five labels)."""
      await _settle_paint(screen, pilot)
      cuts, seen = census(screen, roots=roots)
      if must_see:
          assert must_see in seen, f"{name}: the census never examined {must_see} ({sorted(seen)[:12]})"
      else:
          assert len(seen) >= 5, f"{name}: the census examined only {sorted(seen)}"
      found[name] = cuts + offpane_buttons(screen, roots=roots)


  class _CutProbe(App[None]):
      """A census that cannot fail proves nothing: these three must read
      cut / ok / cut."""

      CSS = """
      #probe-row { width: 12; height: 1; }
      #probe-row Button { width: auto; min-width: 0; }
      .probe-ellipsis { width: 12; text-wrap: nowrap; text-overflow: ellipsis; }
      """

      def compose(self) -> ComposeResult:
          with Horizontal(id="probe-row"):
              yield Button("Use it in Console", id="probe-cut", compact=True)
          ok = Static("A sentence too long for twelve cells", id="probe-ok", classes="probe-ellipsis")
          ok.tooltip = "A sentence too long for twelve cells"
          yield ok
          yield Static("Another sentence far too long", id="probe-bare", classes="probe-ellipsis")


  async def test_the_census_sees_a_cut_and_accepts_an_honest_ellipsis():
      app = _CutProbe()
      async with app.run_test(size=(40, 8)) as pilot:
          await _settle_paint(app.screen, pilot)
          cuts, seen = census(app.screen, roots=())
          found = "\n".join(cuts + offpane_buttons(app.screen, roots=()))
      assert "#probe-ok" in seen and "#probe-bare" in seen, seen
      assert "probe-cut" in found, found
      assert "probe-bare" in found, found  # an ellipsis with no tooltip is a cut
      assert "probe-ok" not in found, found


  def _census_host(*, media=None):
      app = _build_test_app()
      app.library_new_profile_admission = False
      _seed_conversations(app, [], media=media if media is not None else _two_media_items())
      return LibraryProductionCSSHarness(app)


  async def test_media_list_reader_and_select_have_no_cut_label():
      host = _census_host()
      found: dict[str, list[str]] = {}
      async with host.run_test(size=(80, 24)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          screen.query_one("#library-row-browse-media", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-row-1")
          await _route(screen, pilot, found, "media list", must_see="#library-media-select-toggle")
          await _open_reader(screen, pilot)
          for mode, _label in MODES:
              screen.query_one(f"#library-media-reader-select-{mode}", Button).press()
              await _wait_for_condition(
                  pilot,
                  lambda: screen._media_state.reader_session.mode == mode,
                  message=f"{mode} never selected",
              )
              await _route(screen, pilot, found, f"reader {mode}", must_see="#library-media-reader-find")
          screen.query_one("#library-media-reader-more", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-reader-more-actions")
          await _route(screen, pilot, found, "reader More", must_see="#library-media-edit")
          screen.query_one("#library-media-back", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-select-toggle")
          screen.query_one("#library-media-select-toggle", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-select-all")
          screen.query_one("#library-media-row-0", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: screen._media_state.row_selection.count == 1,
              message="the row never joined the selection",
          )
          await _route(screen, pilot, found, "media select", must_see="#library-media-select-all")
      assert {route: cuts for route, cuts in found.items() if cuts} == {}


  async def test_landing_notes_folder_files_and_import_have_no_cut_label():
      host = _census_host(media=[])
      found: dict[str, list[str]] = {}
      async with host.run_test(size=(80, 24)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _wait_for_selector(screen, pilot, "#library-hub-step-use")
          await _route(screen, pilot, found, "landing", must_see="#library-hub-step-use")
          await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
          await _wait_for_selector(screen, pilot, "#library-notes-source-files")
          await _route(screen, pilot, found, "notes list", must_see="#library-notes-source-files")
          screen.query_one("#library-notes-source-files", Button).press()
          await _wait_for_condition(
              pilot, lambda: screen._file_notes_active(), message="Folder files never opened"
          )
          await _route(screen, pilot, found, "folder files")
          await screen._select_library_rail_row(LIBRARY_ROW_INGEST_MEDIA)
          await _wait_for_selector(screen, pilot, "#library-ingest-title")
          await _route(screen, pilot, found, "import", must_see="#library-ingest-title")
      import_cuts = frozenset(found.pop("import"))
      assert import_cuts == IMPORT_CUTS_OWNED_BY_PR_4085, sorted(import_cuts)
      assert {route: cuts for route, cuts in found.items() if cuts} == {}


  #: The Library canvas's content width on the Notes route at 80x24, measured
  #: in-app by ``test_notes_canvas_width_at_80x24_is_the_hosted_width``. The
  #: sync setup is hosted at this width because the in-app path to its
  #: configure phase needs a live sync runtime. Set from Step 2.
  NOTES_CANVAS_WIDTH_80 = 0


  async def test_notes_canvas_width_at_80x24_is_the_hosted_width():
      host = _census_host()
      async with host.run_test(size=(80, 24)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await screen._select_library_rail_row(LIBRARY_ROW_BROWSE_NOTES)
          await _wait_for_selector(screen, pilot, "#library-notes-source-files")
          await _settle_paint(screen, pilot)
          width = screen.query_one("#library-canvas").content_region.width
      assert width == NOTES_CANVAS_WIDTH_80, width


  async def test_sync_setup_configure_has_no_cut_label_at_the_80x24_canvas_width():
      from tldw_chatbook.Library.library_notes_lasting_sync_state import (
          initial_lasting_sync_snapshot,
      )
      from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
      from tldw_chatbook.Widgets.Library.library_notes_add_from_files_canvas import (
          LibraryNotesAddFromFilesCanvas,
      )
      from tldw_chatbook.app import TldwCli

      snapshot = replace(initial_lasting_sync_snapshot(lasting_available=True), phase="configure")

      class _Host(App[None]):
          CSS_PATH = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

          def compose(self) -> ComposeResult:
              yield LibraryNotesAddFromFilesCanvas(snapshot)

      app = _Host()
      found: dict[str, list[str]] = {}
      async with app.run_test(size=(NOTES_CANVAS_WIDTH_80, 24)) as pilot:
          await _wait_for_condition(
              pilot,
              lambda: bool(app.screen.query("#notes-sync-destination-server")),
              message="the configure phase never composed",
          )
          await _route(app.screen, pilot, found, "sync setup", must_see="#notes-sync-destination-server", roots=())
      assert found == {"sync setup": []}, found


  async def test_the_recovery_dialog_has_no_cut_label_at_60x24():
      """The review caught "Review recovered pa" at 60x24 (Folder files)."""
      from tldw_chatbook.Notes.recovery_review import NotesRecoveryReview
      from tldw_chatbook.UI.Screens.library_screen import LibraryScreen
      from tldw_chatbook.Widgets.Library.notes_recovery_dialog import NotesRecoveryDialog
      from tldw_chatbook.app import TldwCli

      async def approve(_review: object) -> None:
          raise AssertionError("approval was not requested")

      review = NotesRecoveryReview("file_notes", "fixture", Path("/tmp"), (("note.md", "retained"),), (), ())

      class _Host(App[None]):
          CSS_PATH = [*TldwCli.CSS_PATH, *LibraryScreen.CSS_PATH]

          def on_mount(self) -> None:
              self.push_screen(NotesRecoveryDialog(review, current=lambda: True, approve=approve))

      app = _Host()
      found: dict[str, list[str]] = {}
      async with app.run_test(size=(60, 24)) as pilot:
          await _wait_for_condition(
              pilot,
              lambda: bool(app.screen.query("#notes-recovery-dialog")),
              message="the recovery dialog never opened",
          )
          await _route(
              app.screen, pilot, found, "recovery dialog",
              must_see="#notes-recovery-close", roots=("notes-recovery-dialog",),
          )
      assert found == {"recovery dialog": []}, found
  ```

  If the landing wait for `#library-hub-step-use` times out (an empty profile did not reach Get started), reach it the way `Tests/UI/test_library_shell.py:2830-2925` does and keep the wait. If `must_see` fails because an id differs on this tree, read the widget and use its real id; never drop the check.

- [ ] **Step 2: Measure on base (this is the RED, and the scope)**

  ```zsh
  t Tests/UI/test_library_label_census_80x24.py -k "census_sees or have_no_cut or canvas_width" 2>&1 | tee $S/census-base.txt
  ```

  - `test_the_census_sees_a_cut…` must PASS (the census can fail). If it does not, fix the helpers before anything else.
  - `test_notes_canvas_width…` FAILS printing the width (`assert <W> == 0`). Put `<W>` in `NOTES_CANVAS_WIDTH_80`; it then passes.
  - Each route test prints its violations. Copy the full list into your report: this is AC#8's RED and the task's scope.
  - Import (ruling P8): put each Import cut line, verbatim, into `IMPORT_CUTS_OWNED_BY_PR_4085`, and list them in your report for the final checklist's follow-ups. Do not touch the Import widget.
  - **STOP and report before fixing** if (a) any non-Import violation needs something other than the three recipes, (b) there are more than 12 non-Import violations, or (c) a violation sits in a widget this plan does not list under **Files** (open PRs #4026/#4028 rewrite some of them).
  - A route the review caught that is clean now (the recovery dialog wraps since its `height: auto`) is fine: quote it as already fixed on this tree.

- [ ] **Step 3: Fix each non-Import violation with its recipe**

  Expected candidates and their recipes (apply only the ones Step 2 found):
  - Sync setup destination row (`library_notes_add_from_files_canvas.py:496`): R-grid, `min_column_width=max_column_width=32` ("Local Library notes (selected)" is 30 cells). Keep "(selected)" here: active marking outside the Media reader is S-12 (TASK-34000.41).
  - Sync setup direction row (`#notes-sync-directions`, `:518`): R-grid, `min_column_width=max_column_width=21` ("✓ → Folder to Notes" is 19).
  - Landing Get started (`#library-hub-steps`, `library_entry_canvases.py:397`): R-grid, `min_column_width=max_column_width=19` ("Use it in Console" is 17). Keep `strip.add_class("h-auto")`.
  - Media filter (`#library-media-filter`, `library_media_canvas.py:1092`): R-placeholder `"Filter…"`; update the comment above it to say why; update the pin `Tests/UI/test_library_media_render_fixes.py:1971`.
  - Any single-line `Static`: R-ellipsis with a `library-…`-prefixed class.

  Every new CSS selector token is Library-owned. After any `.tcss` change run `css`.

- [ ] **Step 4: Run green, then everything that pins those surfaces**

  ```zsh
  for i in 1 2 3; do t Tests/UI/test_library_label_census_80x24.py; done
  css; mk
  tn Tests/Widgets/Library/test_library_notes_add_from_files_canvas.py Tests/UI/test_library_entry_compose_once.py Tests/UI/test_library_crit8_polish_shell.py
  tn Tests/UI/test_library_media_render_fixes.py
  t Tests/UI/test_library_shell.py -k "hub_step or get_started or landing"
  tb Tests/UI/test_library_shell.py -k "hub_step or get_started or landing"
  tn Tests/UI/test_library_notes_files_sync_journey.py
  ```

  Expected: the census file 3/3 green with the same count; the rest pass. A geometry pin that read the old one-row layout (for example `test_library_shell.py:2846-2923` on the landing steps) is an expected re-pin: update it in a file already in the PR's set, say what moved, and run the node with `t` and `tb`. A red in a file outside the set: STOP and report (test budget).
  - `adrb` and `adr`; quote both. `tcount`; expected 10 (the census file and `test_library_media_render_fixes.py` / `test_library_shell.py` are already counted).

- [ ] **Step 5: Commit**

  The commit body lists the cuts Step 2 measured and the recipe each got, and names the Import cuts left to #4085.

  ```zsh
  cd $W && git status --short
  git add Tests/UI/test_library_label_census_80x24.py \
    <each widget and CSS source Step 3 changed> <each generated sheet build_css.py rewrote> \
    <Tests/UI/test_library_media_render_fixes.py and Tests/UI/test_library_shell.py, if Step 3/4 re-pinned them>
  git commit -m "fix(library): single-line Library labels fit or end in an ellipsis at 80x24

  TASK-34000.32 S-16: a painted 80x24 census over the routes the review
  named (nav bar excluded, task-3200) found these mid-word cuts: <Step 2's
  list, one per line, with its recipe>. Import cuts are left to #4085 and
  recorded in the census: <Step 2's Import list, or none>.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 6: L-19 (basket) — ADR-067 amendment, and a Media selection that survives page turns (AC#4)

Dossier §1 row L-19, §3 "L-19, AC#4" and "ADR-067 today and the amendment needed". `_clear_library_media_selection_for_scope_change` (`library_media_controller.py:7752-7782`) runs on filter (`:2588`), page (`:2672`), sort (`:3073`) and type (`:7787`) changes, exits select mode and toasts "Selection cleared."; `_build_library_media_state` drops off-page ids (`:2226-2227`). The owner approved the amendment as drafted (2026-12-11). It lands first, in its own commit, then the basket.

**Files:**
- Modify: `backlog/decisions/067-library-top-level-pagination-contracts.md` (header line; amendment appended)
- Modify: `tldw_chatbook/Library/row_selection.py`
- Modify: `tldw_chatbook/Library/library_media_state.py` (`LibraryMediaCanvasState`, `:830-860`; both builders, `:1313` and `:1574-1625`; two formatters)
- Modify: `tldw_chatbook/Widgets/Library/library_media_canvas.py:1365-1420` (summary, off-page line, confirm copy)
- Modify: `tldw_chatbook/UI/Library_Modules/canvas_sync.py` (`_apply_library_row_toggle`'s count label, `:421-430`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`:2226-2227`, `:3938-3950`, `:6516-6522`, `:6621`, the bulk delete's per-item loop `:6680-6692` and `:6722-6725`, the single delete's success branch `:7378-7385`, `:7752-7782`, `:9106-9127`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py:30879-30914` (`_order_selected_review_pairs`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_state.py:314` (delete the `selection_notice` field: this task removes its only writer, coordinator ruling P10)
- Modify: `Tests/Architecture/test_screen_size_ratchet.py`, `Tests/Architecture/test_library_modules_size_ratchet.py`, `Tests/Architecture/test_module_size_ratchet.py:124` (the `canvas_sync.py` row, pre-flight P2), `Tests/Architecture/test_library_media_wiring.py` (field count 91 → 90)
- Test: `Tests/Library/test_row_selection.py`, `Tests/UI/test_library_media_cross_page_selection.py` (new)
- Modify (pins of the retired contract): `Tests/UI/test_library_shell.py:13880-13928`, `Tests/UI/test_library_multiselect_media.py:1188-1236` and `:1454-1513`, `Tests/UI/test_review_set_walker.py` (`test_review_selected_worker_orders_via_the_id_allowlist`)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (`:175`, `:204`, `:389`, `:587`, `:682`)

**Interfaces:**
- Produces:
  - `RowSelection.ordered_ids -> tuple[str, ...]`, `RowSelection.count_on(row_ids: Iterable[str]) -> int`, `RowSelection.discard_all(row_ids: Iterable[str]) -> None`. `ids` stays a `frozenset`; `export_scope()` stays sorted (Notes and Conversations unchanged).
  - `LibraryMediaCanvasState.selected_count` = the whole basket; new `LibraryMediaCanvasState.selected_on_page: int = 0`.
  - `library_media_selection_summary(total: int, on_page: int) -> str` and `library_media_offpage_note(total: int, on_page: int) -> str` in `Library/library_media_state.py`.

- [ ] **Step 1: Land the ADR amendment (its own commit, before any code)**

  In `backlog/decisions/067-library-top-level-pagination-contracts.md`, add under `Date: 2026-08-14`:

  ```text
  Amended: 2026-12-11 by TASK-34000.32 (Media cross-page selection)
  ```

  and append after the `## Links` list, verbatim:

  ```markdown

  ## Amendment 2026-12-11 — Media selection is a cross-page basket (TASK-34000.32, finding L-19)

  This replaces the Media half of "Conversation and Media selection remains current-page scoped and clears when their applied scope changes." Conversation selection is unchanged.

  1. Media select mode holds a memory-only, insertion-ordered set of canonical media ids. Paging, sort, type and query changes neither clear it nor add to it, and do not leave select mode. "Select all N shown" adds exactly the rendered page. Clear empties the set. Done leaves select mode and discards it. A completed bulk delete removes the ids it trashed.
  2. The selection summary states both counts, "N selected · M on this page", in the Prompts summary's shape. M is the selected ids on the rendered page.
  3. Every bulk action (Export, Review, Analyze, Keywords, Delete) acts on the whole set, in selection order. When M < N, the action says before it writes how many targets are not on this page. Delete's ADR-055 confirm names that count.
  4. Unlike Prompts, the set holds identities, not version-captured snapshots: no Media bulk action is a versioned overwrite. An id that no longer resolves (trashed or deleted elsewhere, or refused) is reported per item in the action's receipt and dropped from the set. It never fails the batch.
  5. The set is presentation state owned by the Media controller (ADR-003). It is never persisted: ADR-033 snapshots keep only the applied scope. A stale page disables bulk actions as before but does not clear the set.

  Consequence: Media's per-render reconcile of selection to the page, and the "Selection cleared." notice on scope change, are retired.

  Owner approval: 2026-12-11 (TASK-34000.32 polish-3 rulings). Implementation notes: the statement in point 3 is the always-visible line under the summary ("Actions include K not on this page.") for the one-press actions, plus Delete's confirm copy and the Keywords dialog title.
  ```

  ```zsh
  cd $W && git add backlog/decisions/067-library-top-level-pagination-contracts.md
  git commit -m "docs(adr): ADR-067 amendment -- Media selection is a cross-page basket

  TASK-34000.32 L-19, owner approval 2026-12-11. Lands before the basket
  ships (AC#4).

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

- [ ] **Step 2: Write the REDs**

  Append to `Tests/Library/test_row_selection.py`:

  ```python
  def test_selection_keeps_its_order_and_counts_a_page():
      """TASK-34000.32 (ADR-067 amendment): a Media basket runs bulk actions
      in selection order and reports how many sit on the rendered page.

      RED on d8e6e3b175: ``ordered_ids`` / ``count_on`` / ``discard_all`` do not exist.
      """
      s = RowSelection("media")
      for row_id in ("c", "a", "b"):
          s.toggle(row_id)
      assert s.ordered_ids == ("c", "a", "b")
      s.select_all(["a", "d", ""])
      assert s.ordered_ids == ("c", "a", "b", "d")
      assert s.count_on(["a", "x", "d", "a"]) == 2
      s.discard_all(["a", "zz"])
      assert s.ordered_ids == ("c", "b", "d")
      s.toggle("c")
      assert s.ordered_ids == ("b", "d")
      assert s.ids == frozenset({"b", "d"})
      assert s.export_scope().ids == ("b", "d")
  ```

  New file `Tests/UI/test_library_media_cross_page_selection.py`:

  ```python
  """TASK-34000.32 (L-19): a Media selection is a cross-page basket.

  With 23 items the review selected three rows and pressed Next: "Selection
  cleared.", select mode exited. ADR-067's 2026-12-11 amendment makes the
  selection survive paging, sort, type and query changes; the strip reads
  "N selected · M on this page"; every bulk action acts on the whole set in
  selection order and says first how many targets are off the page.
  Production-shaped static Media service (23 rows, page size 20), real keys.
  """

  from __future__ import annotations

  from types import SimpleNamespace

  import pytest
  from textual.widgets import Button, Input

  from Tests.UI.library_quit_guard_support import _record_toasts
  from Tests.UI.test_library_media_side_by_side import _many_media_items
  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _build_test_app,
      _seed_conversations,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )
  from tldw_chatbook.Library.library_media_state import MediaBrowseScope

  pytestmark = pytest.mark.bootstrap_profile

  SIZE = (160, 45)


  def _painted(host, region) -> str:
      strips = list(host.screen._compositor.render_strips())
      return "\n".join(
          strips[y].crop(region.x, region.right).text
          for y in range(region.y, min(region.bottom, len(strips)))
      )


  def _host():
      app = _build_test_app()
      app.library_new_profile_admission = False
      _seed_conversations(app, [], media=_many_media_items(23))
      return LibraryProductionCSSHarness(app), app, app.media_reading_scope_service


  async def _media_list(screen, pilot) -> None:
      screen.query_one("#library-row-browse-media", Button).press()
      await _wait_for_selector(screen, pilot, "#library-media-row-19")
      await pilot.pause()


  async def _applied(screen, pilot, scope: MediaBrowseScope) -> None:
      browse = screen._library_media_browse_controller
      await _wait_for_condition(
          pilot,
          lambda: browse.applied_scope == scope and not browse.loading,
          message=lambda: f"scope {scope} never applied: {browse.applied_scope}",
      )
      await pilot.pause()


  async def _select_first_rows_by_key(screen, pilot, count: int) -> None:
      """``s`` enters select mode (focus lands on a row); Space / Down pick."""
      await pilot.press("s")
      await _wait_for_condition(
          pilot,
          lambda: screen._media_state.select_mode
          and screen.focused is not None
          and screen.focused.has_class("library-media-row"),
          message=lambda: f"select mode never focused a row: {screen.focused!r}",
      )
      for index in range(count):
          await pilot.press("space")
          await _wait_for_condition(
              pilot,
              lambda: screen._media_state.row_selection.count == index + 1,
              message="Space never toggled the focused row",
          )
          if index + 1 < count:
              await pilot.press("down")


  def _summary(host, screen) -> str:
      return _painted(host, screen.query_one("#library-media-selected-count").region)


  async def test_selection_survives_next_and_reports_on_page(monkeypatch):
      """AC#4: three selected, Next: still selecting, "3 selected · 0 on this
      page", the off-page line, no "Selection cleared."; Previous shows the
      three checked again.

      RED on d8e6e3b175: "Selection cleared." and select mode exited.
      """
      host, app, _service = _host()
      toasts = _record_toasts(monkeypatch, app)
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _media_list(screen, pilot)
          await _select_first_rows_by_key(screen, pilot, 3)
          picked = screen._media_state.row_selection.ordered_ids

          screen.query_one("#library-media-next", Button).press()
          await _applied(screen, pilot, MediaBrowseScope(page=2))

          assert "Selection cleared." not in toasts, toasts
          assert screen._media_state.select_mode is True
          assert screen._media_state.row_selection.ordered_ids == picked
          assert "3 selected · 0 on this page" in _summary(host, screen)
          offpage = screen.query_one("#library-media-selection-offpage")
          assert "Actions include 3 not on this page." in _painted(host, offpage.region)

          screen.query_one("#library-media-previous", Button).press()
          await _applied(screen, pilot, MediaBrowseScope(page=1))
          assert "3 selected · 3 on this page" in _summary(host, screen)
          assert not screen.query("#library-media-selection-offpage")
          checked = [
              str(row.media_id)
              for row in screen.query(".library-media-row").results(Button)
              if getattr(row, "_library_media_checked", False)
          ]
          assert sorted(checked) == sorted(picked)


  async def test_a_filter_change_keeps_the_basket():
      """AC#4: a filter that matches nothing keeps the selection and says so."""
      host, _app, _service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _media_list(screen, pilot)
          await _select_first_rows_by_key(screen, pilot, 2)
          screen.query_one("#library-media-filter", Input).value = "zzz-no-match"
          browse = screen._library_media_browse_controller
          await _wait_for_condition(
              pilot,
              lambda: browse.applied_scope is not None
              and browse.applied_scope.query == "zzz-no-match"
              and not browse.loading,
              message="the filter never applied",
          )
          await pilot.pause()
          assert screen._media_state.select_mode is True
          assert screen._media_state.row_selection.count == 2
          assert "2 selected · 0 on this page" in _summary(host, screen)


  async def test_delete_names_off_page_targets_and_runs_in_selection_order():
      """AC#4 / amendment point 3, and Review Focus 4: the confirm names the
      off-page count; a page turn withdraws an armed confirm but keeps the
      basket; the delete runs over the whole set in selection order."""
      host, _app, service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _media_list(screen, pilot)
          await _select_first_rows_by_key(screen, pilot, 3)
          screen.query_one("#library-media-next", Button).press()
          await _applied(screen, pilot, MediaBrowseScope(page=2))
          screen.query_one("#library-media-row-0", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: screen._media_state.row_selection.count == 4,
              message="the page-2 row never joined the basket",
          )
          order = screen._media_state.row_selection.ordered_ids

          screen.query_one("#library-media-delete-selected", Button).press()
          copy = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm-copy")
          await pilot.pause()
          assert "Delete 4 selected items (3 not on this page)?" in _painted(host, copy.region)

          screen.query_one("#library-media-previous", Button).press()
          await _applied(screen, pilot, MediaBrowseScope(page=1))
          assert screen._media_state.confirming_bulk_delete is False
          assert not screen.query("#library-media-bulk-delete-confirm")
          assert screen._media_state.row_selection.ordered_ids == order

          screen.query_one("#library-media-delete-selected", Button).press()
          confirm = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm")
          before = len(service.delete_calls)
          confirm.press()
          await _wait_for_condition(
              pilot,
              lambda: len(service.delete_calls) - before == 4,
              message=lambda: f"deleted {service.delete_calls[before:]!r}",
          )
          deleted = [call["media_id"] for call in service.delete_calls[before:]]
          assert deleted == [int(canonical.rsplit(":", 1)[-1]) for canonical in order]


  def test_analyze_and_export_take_the_whole_basket_in_selection_order():
      """Amendment point 3, unit half: the handlers read the basket, not the
      rendered rows (RED on d8e6e3b175: Analyze read only checked rendered
      rows; Export sent sorted ids)."""
      import asyncio

      from tldw_chatbook.Library.row_selection import RowSelection
      from tldw_chatbook.UI.Library_Modules.library_media_controller import (
          LibraryMediaController,
      )

      selection = RowSelection("media")
      for canonical in ("local:media:9", "local:media:2", "local:media:30"):
          selection.toggle(canonical)
      started: list = []
      exported: list = []

      async def open_export(scope):
          exported.append(scope)

      fake = SimpleNamespace(
          _media_state=SimpleNamespace(row_selection=selection, bulk_delete_in_flight=False),
          _build_library_media_state=lambda: SimpleNamespace(rows=()),
          _start_library_media_analyze=lambda ids, **kwargs: started.append((ids, kwargs)),
          _open_library_export_canvas=open_export,
      )
      press = SimpleNamespace(stop=lambda: None)
      LibraryMediaController.handle_library_media_analyze_selected(fake, press)
      assert started == [(("local:media:9", "local:media:2", "local:media:30"), {"overwrite": False})]
      asyncio.run(LibraryMediaController.handle_library_media_export_selected(fake, press))
      assert exported[0].ids == ("local:media:9", "local:media:2", "local:media:30")


  async def test_a_refused_delete_leaves_the_basket_and_the_rest_are_trashed(monkeypatch):
      """Pre-flight P6 / amendment point 4: an id the service refuses during a
      bulk delete is reported and dropped from the set; the others are
      trashed and dropped too. (RED on d8e6e3b175: the refused id stayed
      selected "for a retry", the task-3020 contract the amendment retires.)"""
      host, _app, service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _media_list(screen, pilot)
          await _select_first_rows_by_key(screen, pilot, 3)
          refused, *rest = screen._media_state.row_selection.ordered_ids
          refused_backing = int(refused.rsplit(":", 1)[-1])
          real_delete = service.delete_media_item

          async def refusing(*, media_id, **kwargs):
              if int(media_id) == refused_backing:
                  raise ValueError("refused")
              return await real_delete(media_id=media_id, **kwargs)

          monkeypatch.setattr(service, "delete_media_item", refusing)
          screen.query_one("#library-media-delete-selected", Button).press()
          confirm = await _wait_for_selector(screen, pilot, "#library-media-bulk-delete-confirm")
          confirm.press()
          await _wait_for_condition(
              pilot,
              lambda: not screen._media_state.bulk_delete_in_flight
              and len(service.delete_calls) >= len(rest),
              message=lambda: f"the delete never finished: {service.delete_calls!r}",
          )
          assert screen._media_state.row_selection.count == 0
          assert screen._media_state.select_mode is True  # a partial failure keeps select mode


  async def test_moving_one_selected_item_to_trash_takes_it_out_of_the_basket():
      """Pre-flight P6: the Reader's single "Move to trash" on an item that is
      also selected removes it from the selection, so a later bulk Delete
      cannot re-trash it and count it as a success.

      RED against Task 6's basket without the single-delete change (Step 3): the trashed id stayed selected.
      """
      host, _app, service = _host()
      async with host.run_test(size=SIZE) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _media_list(screen, pilot)
          screen.query_one("#library-media-row-0", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: screen._media_state.reader_session.loaded_id is not None
              and screen._media_state.reader_session.pending_request is None
              and screen._media_state.detail is not None,
              message="row 0 never opened in the Reader",
          )
          opened = screen._media_state.reader_session.loaded_id
          await _select_first_rows_by_key(screen, pilot, 2)
          assert opened in screen._media_state.row_selection.ids
          screen.query_one("#library-media-reader-more", Button).press()
          trash = await _wait_for_selector(screen, pilot, "#library-media-delete")
          trash.press()
          confirm = await _wait_for_selector(screen, pilot, "#library-media-delete-confirm")
          before = len(service.delete_calls)
          confirm.press()
          await _wait_for_condition(
              pilot,
              lambda: len(service.delete_calls) > before
              and not screen._media_state.bulk_delete_in_flight,
              message="the single delete never finished",
          )
          assert opened not in screen._media_state.row_selection.ids
          assert screen._media_state.row_selection.count == 1
  ```

  If select mode refuses the Reader's "Move to trash" on this tree (the press does nothing, or the confirm never mounts), STOP and report: the pin then needs the unit fake of `test_single_delete_failure_leaves_no_receipt_and_clears_flag` (`Tests/UI/test_library_multiselect_media.py:2404`), which is census-listed by node id and cannot gain a sibling here.

  Also append (coordinator ruling P10: the field this task leaves without a writer goes with it):

  ```python
  def test_the_retired_selection_notice_is_gone_from_media_state():
      """ADR-067 amendment 2026-12-11 retired "Selection cleared." -- the
      notice's only writer. A field nothing writes or reads is removed, not
      left to drift. (RED on d8e6e3b175: the field exists.)"""
      import dataclasses

      from tldw_chatbook.UI.Library_Modules.library_media_state import LibraryMediaState

      assert "selection_notice" not in {f.name for f in dataclasses.fields(LibraryMediaState)}
  ```

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/Library/test_row_selection.py
  t Tests/UI/test_library_media_cross_page_selection.py
  ```

  Expected on base:
  - `test_selection_keeps_its_order…`: FAIL, `AttributeError: 'RowSelection' object has no attribute 'ordered_ids'`;
  - `…survives_next…`: FAIL, `"Selection cleared." not in toasts` (or `select_mode is True`);
  - `…filter_change_keeps…`: FAIL at `select_mode is True`;
  - `…delete_names_off_page…`: FAIL before the confirm (the basket is cleared by Next, so the count never reaches 4);
  - `…analyze_and_export…`: FAIL at `started == [...]` (the handler read `rows`, empty, so it passed `()`).
  - `…refused_delete_leaves_the_basket…`: FAIL at `row_selection.count == 0` (count 1: the refused id stays selected "for a retry").
  - `…retired_selection_notice_is_gone…`: FAIL, `'selection_notice' in {…}`.
  - `…moving_one_selected_item_to_trash…`: likely PASSES on base, because base reconciles the selection to the rendered page and the trashed row leaves the page. Its RED is against Task 6 **without** the single-delete change: once Steps 4-6 are in except that one `discard_all((media_id,))`, run it, quote `opened not in … ids` failing, then add the change. Do the same for the refused-delete test against the refused-drop change.

- [ ] **Step 4: Implement the model and the pure state**

  `tldw_chatbook/Library/row_selection.py`: replace the class body with:

  ```python
  class RowSelection:
      def __init__(self, kind: str) -> None:
          # kind is one of "media" | "conversations" | "notes" — the ExportScope
          # single-source kind these ids belong to.
          self._kind = kind
          # TASK-34000.32 (ADR-067 amendment 2026-12-11): insertion-ordered, so
          # a Media basket's bulk actions run in the order the user selected.
          # ``ids`` stays a frozenset for every existing reader.
          self._ids: dict[str, None] = {}

      @property
      def ids(self) -> frozenset[str]:
          return frozenset(self._ids)

      @property
      def ordered_ids(self) -> tuple[str, ...]:
          """The selected ids, in the order they were first selected."""
          return tuple(self._ids)

      @property
      def count(self) -> int:
          return len(self._ids)

      def is_selected(self, row_id: str) -> bool:
          return row_id in self._ids

      def count_on(self, row_ids: Iterable[str]) -> int:
          """How many of ``row_ids`` (one rendered page) are selected."""
          return sum(1 for row_id in set(row_ids) if row_id in self._ids)

      def toggle(self, row_id: str) -> None:
          if not row_id:
              return
          if row_id in self._ids:
              del self._ids[row_id]
          else:
              self._ids[row_id] = None

      def select_all(self, rendered_ids: Iterable[str]) -> None:
          for row_id in rendered_ids:
              if row_id:
                  self._ids.setdefault(row_id, None)

      def clear(self) -> None:
          self._ids.clear()

      def discard_all(self, row_ids: Iterable[str]) -> None:
          """Drop ``row_ids`` -- a completed action's trashed or refused ids."""
          for row_id in row_ids:
              self._ids.pop(row_id, None)

      def reconcile(self, rendered_ids: Iterable[str]) -> None:
          """Drop any selected id no longer present in the rendered rows."""
          keep = set(rendered_ids)
          self._ids = {row_id: None for row_id in self._ids if row_id in keep}

      def export_scope(self) -> ExportScope:
          return ExportScope(kind=self._kind, ids=tuple(sorted(self._ids)))
  ```

  First `grep -rn "\._ids\b" tldw_chatbook Tests | grep -i select`: nothing may reach into `_ids` directly. If something does, STOP and report.

  `tldw_chatbook/Library/library_media_state.py`:
  - In `LibraryMediaCanvasState`, after `selected_count: int = 0`:

    ```python
        # TASK-34000.32 (ADR-067 amendment 2026-12-11): ``selected_count`` is
        # the whole basket; this is how many of it sit on the rendered page.
        selected_on_page: int = 0
    ```

  - In `build_library_media_browse_state`'s return, `selected_count=sum(row.checked for row in rows),` becomes
    `selected_count=len(selected_ids),` and `selected_on_page=sum(row.checked for row in rows),`. In `build_library_media_state`, `selected_count = sum(1 for r in rows if r.checked)` stays as the on-page count: pass `selected_count=len(selected_ids), selected_on_page=selected_count` in its return.
  - Add, after `LibraryMediaCanvasState`:

    ```python
    def library_media_selection_summary(total: int, on_page: int) -> str:
        """"N selected · M on this page" (ADR-067 amendment 2026-12-11)."""
        return f"{total} selected · {on_page} on this page"


    def library_media_offpage_note(total: int, on_page: int) -> str:
        """The line every bulk action shows first when the basket spans pages.

        Amendment point 3 (planner ruling R3): Review, Analyze and Export act
        on one press, so the statement stands under the summary. "" when every
        selected item is on the page.
        """
        off_page = total - on_page
        return f"Actions include {off_page} not on this page." if off_page > 0 else ""
    ```

- [ ] **Step 5: The canvas and the in-place patch**

  `library_media_canvas.py` (import the two formatters from `tldw_chatbook.Library.library_media_state`):
  - In the confirm copy (`:1381-1385`), name the off-page count:

    ```python
                    off_page = self.canvas.selected_count - self.canvas.selected_on_page
                    where = f" ({off_page} not on this page)" if off_page > 0 else ""
                    confirm_copy = Static(
                        f"Delete {self.canvas.selected_count} selected {item_word}{where}? "
                        "You can undo right away, or restore later from Trash.",
    ```

  - Move the count `Static` out of `action_row` to its own line just above it, with the new text, and add the off-page line after it:

    ```python
                # TASK-34000.32 (ADR-067 amendment): the summary names both
                # counts. Its own line: beside "Select all N shown" the longer
                # text would not fit the Items pane's 36-cell floor.
                yield Static(
                    library_media_selection_summary(
                        self.canvas.selected_count, self.canvas.selected_on_page
                    ),
                    id="library-media-selected-count",
                    classes="library-toolbar-count library-media-selection-count",
                    markup=False,
                )
                offpage_note = library_media_offpage_note(
                    self.canvas.selected_count, self.canvas.selected_on_page
                )
                if offpage_note:
                    yield Static(
                        offpage_note,
                        id="library-media-selection-offpage",
                        classes="library-media-action-reason",
                        markup=False,
                    )
    ```

    `action_row` then holds only the confirm Delete/Cancel or "Select all N shown". Keep the long comment about the unbounded Static with the moved widget.

  `canvas_sync.py` `_apply_library_row_toggle`: replace `count_label = f"{selection.count} selected"` with

  ```python
          if kind == "media":
              # TASK-34000.32: the basket spans pages; a toggle changes both
              # counts (an on-page row joins or leaves), never the off-page one.
              on_page = selection.count_on(
                  str(getattr(row, "media_id", "") or "")
                  for row in screen.query(".library-media-row")
              )
              count_label = library_media_selection_summary(selection.count, on_page)
          else:
              count_label = f"{selection.count} selected"
  ```

  (import `library_media_selection_summary` in that module's style).

- [ ] **Step 6: The controller and the screen**

  In `library_media_controller.py`:
  - Delete `:2226-2227` (`if self._library_media_select_mode: self._library_media_row_selection.reconcile(...)`).
  - Replace `_clear_library_media_selection_for_scope_change`'s body and docstring:

    ```python
        def _clear_library_media_selection_for_scope_change(self) -> None:
            """Retire what a scope change invalidates; the selection stays.

            TASK-34000.32 (ADR-067 amendment 2026-12-11): a Media selection is
            a cross-page basket -- paging, sort, type and query changes neither
            clear it nor leave select mode, and "Selection cleared." is retired.
            (The name predates the amendment; the wiring census pins it.)
            Still retired here: the Reader's hold on the list highlight unless a
            form is dirty (TASK-34000.18 / .22), an armed bulk-delete
            confirmation (its page is gone; re-arming is one press, Review
            Focus 4) and the armed Skip/Overwrite choice (a pending action over
            ids the user can no longer see, final review I-1/M-3).
            """
            if not self._library_media_editor_dirty():
                self._media_state.highlight_held_by_reader = False
            self._media_state.confirming_bulk_delete = False
            self._media_state.analyze_choice = None
    ```

  - `handle_library_media_analyze_selected` (`:9106-9127`): the call becomes
    `self._start_library_media_analyze(self._media_state.row_selection.ordered_ids, overwrite=False)`; drop the `rows = …` line; rewrite the docstring's first paragraph: "The whole basket, in selection order (ADR-067 amendment 2026-12-11) -- not the rendered rows, which hold only this page's part of it."
  - `handle_library_media_review_selected` (`:3943`): `for canonical_id in selection.ids` → `for canonical_id in selection.ordered_ids`.
  - `handle_library_media_export_selected` (`:6520-6522`): `await self._open_library_export_canvas(ExportScope(kind="media", ids=self._media_state.row_selection.ordered_ids))` with a one-line comment `# TASK-34000.32: the whole basket, in selection order.`
  - `handle_library_media_bulk_delete_confirm` (`:6621`): `media_ids = self._media_state.row_selection.ordered_ids`.
  - `_delete_library_media_selection`'s per-item loop (`:6680-6692`): add `refused: list[str] = []` beside `failed`, append to it in the `except` branch next to `failed.append(media_id)`, and right after the loop's `if/else` (before `if succeeded:`) add:

    ```python
                # TASK-34000.32 (ADR-067 amendment point 4, pre-flight P6): an
                # id the service refused is reported (the warning below) and
                # leaves the basket. "Service unavailable" refuses nothing, so
                # that path keeps the selection.
                self._media_state.row_selection.discard_all(refused)
    ```
  - `_delete_library_media_item` (the Reader's single delete), inside `if deleted:` right after the `_local_source_counts` decrement (`:7383`):

    ```python
                    # TASK-34000.32 (pre-flight P6): a trashed item leaves the
                    # basket, so a later bulk Delete cannot re-trash it.
                    self._media_state.row_selection.discard_all((media_id,))
    ```
  - Retire `selection_notice` (ruling P10). The new `_clear_library_media_selection_for_scope_change` body above no longer writes it, and nothing reads it: prove that first with
    `grep -rn "selection_notice" tldw_chatbook Tests | grep -iv "conversation"`
    which, after this step's edits and Step 7's, must list exactly the two absence checks this task adds (`test_the_retired_selection_notice_is_gone_from_media_state` and the re-pinned `test_library_shell.py:13893` `hasattr` assert) and nothing in `tldw_chatbook/`. Delete the field `selection_notice: str = ""` (`UI/Library_Modules/library_media_state.py:314`). In `Tests/Architecture/test_library_media_wiring.py`, add `#: 2026-12-11, TASK-34000.32 L-19: 91 -> 90, ``selection_notice`` removed (ADR-067 amendment: the "Selection cleared." notice was its only writer; nothing read it).` and set `_EXPECTED_MEDIA_STATE_FIELD_COUNT = 90`. The Conversations `selection_notice` (`library_conversations_controller.py:1018`, `library_unavailable_navigation.py:69`) is a different field and stays.
  - `_delete_library_media_selection` (`:6722-6725`): replace the `reconcile(...)` call with

    ```python
                    # TASK-34000.32 (ADR-067 amendment): the basket spans pages
                    # and the snapshot sample is not the list, so reconciling
                    # against it dropped selected items that were never deleted.
                    # A completed delete removes exactly what it trashed.
                    self._media_state.row_selection.discard_all(succeeded)
    ```

  In `library_screen.py` `_order_selected_review_pairs` (`:30879-30914`): replace the docstring's first two sentences with "Resolve the selected backing ids to (id, title) pairs, in selection order (ADR-067 amendment 2026-12-11; TASK-34000.32 ruling R4). The allowlist read resolves titles across every page the basket spans." and replace the final `return` with:

  ```python
          rank = {backing_id: index for index, backing_id in enumerate(ids)}
          pairs = [(int(item["backing_media_id"]), str(item["title"])) for item in items]
          return sorted(pairs, key=lambda pair: rank.get(pair[0], len(rank)))
  ```

- [ ] **Step 7: Re-pin the retired contract** (each pin's change cites the amendment)

  Keep every test's name: `scripts/ui_pr_gate_census.txt` lists some of them by node id (`test_type_filter_change_exits_select_mode_and_notifies_discard` is one), and this PR may not edit the census. Change docstrings and asserts only.
  - `Tests/UI/test_library_shell.py:13880-13893` (`test_library_media_scope_change_clears_page_selection_with_notice`): assertions become `select_mode is True`, `confirming_bulk_delete is False`, `row_selection.count == 1`, and `not hasattr(screen._media_state, "selection_notice")` (the field is gone, ruling P10); add a docstring `"""ADR-067 amendment 2026-12-11 (TASK-34000.32): the basket survives a scope change; the armed confirm and the notice do not. (Name kept from the retired contract.)"""`.
  - `Tests/UI/test_library_shell.py:13896-13928` (`test_library_media_mounted_type_change_clears_page_selection`): the final asserts become `select_mode is True`, `row_selection.count == 1`, `"Selection cleared." not in notified`; same docstring note.
  - `Tests/UI/test_library_multiselect_media.py:1188-1236` (`test_type_filter_change_exits_select_mode_and_notifies_discard`, which starts with `_media_fake(select_mode=True, confirming_bulk_delete=True)` and selects `["9"]`): append to its docstring `ADR-067 amendment 2026-12-11 (TASK-34000.32): the basket now survives a type change; the armed confirm does not. (Name kept: the census lists it.)`, and make the asserts after the pick: `type_filter == "video"`, `type_choices_visible is False`, `select_mode is True`, `confirming_bulk_delete is False`, `row_selection.count == 1`, `fake._notified == []`. Before editing, run the file with `t` (it has no marker); follow the RecoveryRequired rule in Global Constraints.
  - `Tests/UI/test_library_multiselect_media.py:136`: delete the fake's `selection_notice="",` line (it only mirrored the retired field).
  - `Tests/UI/test_library_multiselect_media.py:268-279` (`test_export_selected_builds_ids_scope`, census-listed: name kept): it selects `["3", "1", "2"]`; the expected scope becomes the selection order, `ExportScope(kind="media", ids=("3", "1", "2"))`, with `# TASK-34000.32 (ADR-067 amendment): the whole basket, in selection order.`
  - `Tests/UI/test_library_multiselect_media.py:1454-1513` (`test_delete_selection_partial_failure_keeps_select_mode_and_warns`, census-listed: name kept): the refused `missing_id` now leaves the basket. Change `assert fake._media_state.row_selection.ids == frozenset({missing_id})` to `== frozenset()`; in the docstring replace "with only the failed id still selected so the user can see/retry it" with "and the refused id leaves the selection (ADR-067 amendment 2026-12-11, point 4; TASK-34000.32)"; in the task-3020 comment below, replace "(the failed id is still checked, waiting for a retry)" and "it lands on that still-checked row" with "(ADR-067 amendment: refused ids leave the basket)" and "it lands on the list's entry row". Keep every other assert. `test_delete_selection_service_unavailable_keeps_selection_and_warns` (`:1516`) is unchanged: an unavailable service refuses nothing.
  - `Tests/UI/test_review_set_walker.py` `test_review_selected_worker_orders_via_the_id_allowlist` (`:640-653`): the worker is called with `(20, 30)` and the service answers in browse order `[30, 20]`; the expected set becomes the input order, `assert [item.backing_media_id for item in review_set.items] == [20, 30]  # TASK-34000.32 (ADR-067 amendment, ruling R4): selection order`. The `id_allowlist == [20, 30]` assert stays.

- [ ] **Step 8: Run green, then the select-mode neighbourhood**

  ```zsh
  t Tests/Library/test_row_selection.py
  for i in 1 2 3; do t Tests/UI/test_library_media_cross_page_selection.py; done
  tn Tests/UI/test_library_multiselect_media.py Tests/UI/test_review_set_walker.py Tests/UI/test_library_multiselect_conversations.py Tests/UI/test_library_multiselect_notes.py
  tn Tests/UI/test_library_media_bulk_delete_real_db.py Tests/UI/test_library_media_characterization.py Tests/UI/test_library_media_toolbar_adapt.py
  tn Tests/Library -k "media_state or row_selection or pager"
  t Tests/UI/test_library_shell.py -k "selection or select_mode or bulk"
  tb Tests/UI/test_library_shell.py -k "selection or select_mode or bulk"
  tn Tests/UI/test_library_media_render_fixes.py Tests/UI/test_library_label_census_80x24.py
  rat; mk
  ```

  Expected: all pass. Triage:
  - A pin that read `selected_count` as the on-page count, or the count `Static` inside the Select-all row (geometry): it encodes the retired contract or the old row. If its file is already in the PR's set, re-pin it with an amendment comment and report it; if not, STOP and report (test budget).
  - A Conversations or Notes red: `RowSelection` changed shape for them. STOP; their contract is unchanged.
  - The label census goes red on "media select": the new summary or off-page line cuts at 80x24. Fix with R-ellipsis or by shortening nothing else; report.
  - Ratchets: raise the controller row, set the screen row (lines up, methods unchanged), and raise the `canvas_sync.py` row (`Tests/Architecture/test_module_size_ratchet.py:124`, 1338 at base) to the measured size, each with a dated comment (`# 2026-12-11, TASK-34000.32 L-19 (owner decision: expand limits, don't contort code): the basket's in-place count label: 1338 -> <N> (measured).`). Run `rat`.
  - `adrb` and `adr`; quote both. `tcount`; expected 15.
  - Run the ruling-P10 grep again and quote its output (only the two absence checks; nothing under `tldw_chatbook/`). Review's and Export's per-item reporting (amendment point 4) is Task 6b.

- [ ] **Step 9: User Guide, then commit**

  `Docs/User_Guide/library/media-and-conversations.md`:
  - `:175` and `:204`: the strip shows "N selected · M on this page" and "Select all N shown" on its own row; while some selected items are on other pages, a line says "Actions include K not on this page."
  - `:389` and `:587`: replace "clears current-page selection with a visible "Selection cleared."" / "clears its current-page checkboxes, and shows "Selection cleared."" with: paging, sorting, the type filter and the search keep the selection (and select mode); Done or Clear ends it.
  - `:682`: the steps mention that the selection can span pages, and that Export, Review, Analyze and Delete act on every selected item in the order selected; Delete's confirmation names how many are not on this page.

  ```zsh
  cd $W && git add tldw_chatbook/Library/row_selection.py tldw_chatbook/Library/library_media_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_state.py Tests/Architecture/test_library_media_wiring.py \
    tldw_chatbook/Widgets/Library/library_media_canvas.py tldw_chatbook/UI/Library_Modules/canvas_sync.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py tldw_chatbook/UI/Screens/library_screen.py \
    Tests/Library/test_row_selection.py Tests/UI/test_library_media_cross_page_selection.py \
    Tests/UI/test_library_shell.py Tests/UI/test_library_multiselect_media.py Tests/UI/test_review_set_walker.py \
    Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py \
    Tests/Architecture/test_module_size_ratchet.py Docs/User_Guide/library/media-and-conversations.md
  git commit -m "feat(library-media): a Media selection is a cross-page basket

  TASK-34000.32 L-19 (ADR-067 amendment 2026-12-11): paging, sort, type and
  query changes keep the selection and select mode; the strip reads \"N
  selected · M on this page\"; Export, Review, Analyze and Delete act on
  the whole set in selection order and say first how many targets are off
  the page. A scope change still withdraws an armed delete confirmation.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 6b: L-19 (amendment point 4) — Review and Export report and drop items that no longer resolve (AC#4)

Coordinator ruling P9: the owner approved ADR-067's amendment text, so its point 4 binds this PR: "An id that no longer resolves (trashed or deleted elsewhere, or refused) is reported per item in the action's receipt and dropped from the set." Delete (Task 6), Analyze (its per-item receipt) and Keywords (Task 7) do this. Two actions do not:
- **Review** hands the ids to `_review_selected_worker` (`library_screen.py:30825`), whose allowlist read (`_order_selected_review_pairs`, `:30879`) silently returns only the ids that still exist; the set is just smaller, and nothing is said.
- **Export** builds `ExportScope(ids=…)` without any read (`library_export_scope.py:48-55`: resolvers return the ids directly), so a trashed item is exported blind.

The fix is one controller read both actions share: `_resolve_library_media_basket` asks the scope service for the basket's ids (`search_media(id_allowlist=…)`, which excludes trash, `media_reading_scope_service.py:799-801`), off the event loop. What it does not return is reported with one shared sentence and dropped from the basket; the action then runs on the rest, in selection order. A read that fails reports and drops nothing: an unreadable Library is not a refusal. The screen is not edited.

**Files:**
- Modify: `tldw_chatbook/Library/library_media_state.py` (`library_media_unresolved_notice`, beside Task 6's formatters)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`handle_library_media_review_selected`, `:3925-3955`; `handle_library_media_export_selected`, `:6511-6522`; three new methods after the latter)
- Modify: `Tests/UI/test_library_shell.py` (`StaticLibraryMediaScopeService.search_media`, `:544-590`: honour `id_allowlist`)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py:634`
- Test: `Tests/UI/test_library_media_cross_page_selection.py` (extend; update Task 6's `test_analyze_and_export_take_the_whole_basket_in_selection_order` fake)
- Modify: `Tests/UI/test_library_multiselect_media.py:268-279` (the export unit test's fake gains the resolve seams; file already in the PR's set)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (`:682`)

**Interfaces:**
- Consumes: `RowSelection.ordered_ids`, `discard_all` (Task 6); the bound `_review_selected_worker` and `_open_library_export_canvas`.
- Produces:
  - `library_media_unresolved_notice(action: str, count: int) -> str` in `Library/library_media_state.py`.
  - `LibraryMediaController._resolve_library_media_basket(canonical_ids: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]` (async; `(resolved, unresolved)`, each in selection order; raises when the read fails).
  - `LibraryMediaController._drop_unresolved_library_media_selection(canonical_ids: Sequence[str], *, action: str) -> None`.
  - `LibraryMediaController._review_library_media_basket(canonical_ids: tuple[str, ...]) -> None` (async worker body).
  - Test helpers Task 7 reuses: `_real_host(tmp_path, *, items) -> (host, screen, db, notified)`, `_browse_real(screen, pilot)`.

- [ ] **Step 1: Write the REDs** (append to `Tests/UI/test_library_media_cross_page_selection.py`)

  Add imports: `from Tests.UI.test_library_media_bulk_delete_real_db import _seed, screen_media_ids` and `from tldw_chatbook.Media import LocalMediaReadingService, MediaReadingScopeService`. Then append:

  ```python
  # --- TASK-34000.32 (L-19, amendment point 4): Review and Export -------------


  def _real_host(tmp_path, *, items: int):
      """``_real_media_host``'s shape (``test_library_media_bulk_delete_real_db``)
      on the production stylesheet: a REAL file-backed ``MediaDatabase`` behind
      the real local service (its ``search_media`` honours ``id_allowlist`` and
      excludes trash), toasts recorded."""
      from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
      from tldw_chatbook.UI.Screens.library_screen import LibraryScreen

      db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="task-34000-32")
      _seed(db, items)
      app = _build_test_app()
      app.library_new_profile_admission = False
      _seed_conversations(app, [], media=[])
      app.media_reading_scope_service = MediaReadingScopeService(
          LocalMediaReadingService(db), None
      )
      notified: list[tuple[str, dict]] = []
      app.notify = lambda message, **kwargs: notified.append((str(message), kwargs))
      screen = LibraryScreen(app)
      return LibraryProductionCSSHarness(app, screen=screen), screen, db, notified


  async def _browse_real(screen, pilot) -> None:
      await _wait_for_library_shell(screen, pilot)
      screen.query_one("#library-row-browse-media", Button).press()
      browse = screen._library_media_browse_controller
      await _wait_for_condition(
          pilot, lambda: browse.applied_result is not None, message="no Media page"
      )
      await _wait_for_selector(screen, pilot, "#library-media-row-0")
      await pilot.pause()


  async def _select_real_rows(screen, pilot, count: int) -> tuple[str, ...]:
      screen.query_one("#library-media-select-toggle", Button).press()
      await _wait_for_selector(screen, pilot, "#library-media-select-all")
      for index in range(count):
          screen.query_one(f"#library-media-row-{index}", Button).press()
      await _wait_for_condition(
          pilot,
          lambda: screen._media_state.row_selection.count == count,
          message="the basket never filled",
      )
      return screen._media_state.row_selection.ordered_ids


  def _backing(canonical: str) -> int:
      return int(canonical.rsplit(":", 1)[-1])


  async def test_export_reports_and_drops_an_item_trashed_elsewhere(tmp_path):
      """Amendment point 4 (ruling P9): an item trashed outside this screen is
      named in a notice, leaves the selection, and is not exported; the rest
      export in selection order.

      RED on d8e6e3b175: Export opened over all three ids and said nothing.
      """
      host, screen, db, notified = _real_host(tmp_path, items=3)
      async with host.run_test(size=SIZE) as pilot:
          await _browse_real(screen, pilot)
          gone, *kept = await _select_real_rows(screen, pilot, 3)
          db.mark_as_trash(_backing(gone))  # trashed elsewhere: the screen was not told

          screen.query_one("#library-media-export-selected", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: any("Export skipped 1 selected item" in m for m, _k in notified),
              message=lambda: f"no Export notice: {notified!r}",
          )
          assert gone not in screen._media_state.row_selection.ids
          await _wait_for_condition(
              pilot,
              lambda: bool(screen.query("#library-export-name")),
              message="Export never opened",
          )
          assert screen._export_state.scope.ids == tuple(kept)


  async def test_review_reports_and_drops_an_item_trashed_elsewhere(tmp_path, monkeypatch):
      """Amendment point 4 (ruling P9): Review names the missing item, drops it
      from the selection, and builds its set over the rest only.

      RED on d8e6e3b175: the set was silently one item short.
      """
      host, screen, db, notified = _real_host(tmp_path, items=3)
      service = screen.app_instance.media_reading_scope_service
      real_search = service.search_media
      allowlists: list[list[int]] = []

      async def recording_search(**kwargs):
          if kwargs.get("id_allowlist") is not None:
              allowlists.append(list(kwargs["id_allowlist"]))
          return await real_search(**kwargs)

      # The service instance's read is recorded, not replaced: the code under
      # test (the controller's resolve, the screen's set build) runs as is.
      monkeypatch.setattr(service, "search_media", recording_search)
      async with host.run_test(size=SIZE) as pilot:
          await _browse_real(screen, pilot)
          gone, *kept = await _select_real_rows(screen, pilot, 3)
          db.mark_as_trash(_backing(gone))

          screen.query_one("#library-media-review-selected", Button).press()
          await _wait_for_condition(
              pilot,
              lambda: any("Review skipped 1 selected item" in m for m, _k in notified),
              message=lambda: f"no Review notice: {notified!r}",
          )
          assert gone not in screen._media_state.row_selection.ids
          survivors = [_backing(c) for c in kept]
          await _wait_for_condition(
              pilot,
              lambda: survivors in allowlists,
              message=lambda: f"the set was never built over the survivors: {allowlists!r}",
          )


  def test_the_unresolved_notice_names_the_action_and_agrees_in_number():
      from tldw_chatbook.Library.library_media_state import library_media_unresolved_notice

      assert library_media_unresolved_notice("Review", 1) == (
          "Review skipped 1 selected item that is no longer in the Library; "
          "it left the selection."
      )
      assert library_media_unresolved_notice("Export", 3) == (
          "Export skipped 3 selected items that are no longer in the Library; "
          "they left the selection."
      )
  ```

  Then update Task 6's `test_analyze_and_export_take_the_whole_basket_in_selection_order` fake, so its Export half runs through the new resolve seam. Add before `fake = SimpleNamespace(`:

  ```python
      dropped: list = []

      async def resolve_all(ids):
          return tuple(ids), ()
  ```

  add these two entries to the `SimpleNamespace(...)`:

  ```python
          _resolve_library_media_basket=resolve_all,
          _drop_unresolved_library_media_selection=lambda ids, **kwargs: dropped.append((ids, kwargs)),
  ```

  and after the export assert: `assert dropped == [((), {"action": "Export"})]`.

  `Tests/UI/test_library_multiselect_media.py::test_export_selected_builds_ids_scope` (`:268-279`, census-listed: name kept) drives the same handler on a `SimpleNamespace` fake. Give it the same two seams before the call:

  ```python
      async def _resolve_all(ids):
          return tuple(ids), ()

      fake._resolve_library_media_basket = _resolve_all
      fake._drop_unresolved_library_media_selection = lambda *_a, **_k: None
  ```

  (`test_export_selected_empty_is_noop_not_whole_source` returns before the resolve and needs nothing.)

- [ ] **Step 2: Run the REDs and read the reasons**

  ```zsh
  t Tests/UI/test_library_media_cross_page_selection.py -k "trashed_elsewhere or unresolved_notice or analyze_and_export"
  ```

  Expected (on Task 6's tree):
  - `…export_reports_and_drops…`: FAIL at the notice wait, `no Export notice: []`;
  - `…review_reports_and_drops…`: FAIL at the notice wait, `no Review notice: […]`;
  - `…unresolved_notice…`: FAIL, `ImportError` naming `library_media_unresolved_notice` (capability-absent);
  - `…analyze_and_export…`: FAIL at `dropped == [...]` (`dropped == []`: the handler never resolves).

- [ ] **Step 3: Implement**

  In `tldw_chatbook/Library/library_media_state.py`, beside `library_media_offpage_note`:

  ```python
  def library_media_unresolved_notice(action: str, count: int) -> str:
      """The one sentence a bulk action uses for ids it could not resolve.

      ADR-067 amendment 2026-12-11, point 4 (TASK-34000.32): an id trashed or
      deleted elsewhere, or refused, is reported and leaves the selection.

      Args:
          action: The action's name as its button says it ("Review", "Export").
          count: How many selected ids no longer resolve (> 0).
      """
      noun, verb, pronoun = ("item", "is", "it") if count == 1 else ("items", "are", "they")
      return (
          f"{action} skipped {count} selected {noun} that {verb} no longer in "
          f"the Library; {pronoun} left the selection."
      )
  ```

  In `library_media_controller.py` (import `library_media_unresolved_notice` beside Task 6's formatters; `library_media_int_backing_id` is already imported, `:702`):
  - In `handle_library_media_review_selected`, replace everything from `backing_ids = [` to the end of the `self.run_worker(...)` call with:

    ```python
            # TASK-34000.32 (amendment point 4): resolve the basket first, so
            # what is gone is named and dropped instead of silently missing.
            self.run_worker(
                self._review_library_media_basket(selection.ordered_ids),
                group="library_review_set",
                exclusive=True,
                exit_on_error=False,
            )
    ```

  - Replace the body of `handle_library_media_export_selected` after its `if not self._media_state.row_selection.count: return` guard with:

    ```python
            # TASK-34000.32 (amendment point 4): Export resolves ids without a
            # read, so the basket is checked here; what is gone is named,
            # dropped, and not exported. The rest export in selection order.
            try:
                resolved, unresolved = await self._resolve_library_media_basket(
                    self._media_state.row_selection.ordered_ids
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Resolving the Media selection for Export failed."
                )
                notify = getattr(self.app_instance, "notify", None)
                if callable(notify):
                    notify(
                        "Couldn't check the selected items; nothing was exported.",
                        severity="warning",
                    )
                return
            self._drop_unresolved_library_media_selection(unresolved, action="Export")
            if not resolved:
                return
            await self._open_library_export_canvas(ExportScope(kind="media", ids=resolved))
    ```

  - Add after `handle_library_media_export_selected`:

    ```python
        async def _resolve_library_media_basket(
            self, canonical_ids: Sequence[str]
        ) -> tuple[tuple[str, ...], tuple[str, ...]]:
            """Split basket ids into those the Library still has and those it lost.

            TASK-34000.32 (ADR-067 amendment point 4). One allowlist read per 200
            ids (``search_media(id_allowlist=…)``, trash excluded), off the event
            loop. An id with no backing id, or one the read does not return, is
            unresolved.

            Args:
                canonical_ids: The basket, in selection order.

            Returns:
                ``(resolved, unresolved)``, each in selection order.

            Raises:
                RuntimeError: The scope service has no ``search_media``.
                Exception: Whatever the read raised. The caller reports it and
                    drops nothing: an unreadable Library is not a refusal.
            """
            service = getattr(self.app_instance, "media_reading_scope_service", None)
            search = getattr(service, "search_media", None)
            if not callable(search):
                raise RuntimeError("Media search is unavailable.")
            backing = {
                canonical: library_media_int_backing_id(canonical)
                for canonical in canonical_ids
            }
            wanted = [b for b in dict.fromkeys(backing.values()) if b is not None]
            found: set[int] = set()
            for start in range(0, len(wanted), 200):
                chunk = wanted[start : start + 200]
                payload = await self._run_library_service_call(
                    search,
                    mode="local",
                    query="",
                    library_summary=True,
                    isolate_in_worker=True,
                    id_allowlist=chunk,
                    limit=len(chunk),
                    offset=0,
                )
                items = payload.get("items", []) if isinstance(payload, Mapping) else []
                found.update(int(item["backing_media_id"]) for item in items)
            resolved = tuple(c for c in canonical_ids if backing[c] in found)
            unresolved = tuple(c for c in canonical_ids if backing[c] not in found)
            return resolved, unresolved

        def _drop_unresolved_library_media_selection(
            self, canonical_ids: Sequence[str], *, action: str
        ) -> None:
            """Report ``canonical_ids`` and drop them from the basket (point 4)."""
            if not canonical_ids:
                return
            self._media_state.row_selection.discard_all(canonical_ids)
            notify = getattr(self.app_instance, "notify", None)
            if callable(notify):
                notify(
                    library_media_unresolved_notice(action, len(canonical_ids)),
                    severity="warning",
                )
            _sync_library_canvas(self, "media")

        async def _review_library_media_basket(self, canonical_ids: tuple[str, ...]) -> None:
            """Worker: resolve the basket, report and drop what is gone, review the rest.

            The screen's ``_review_selected_worker`` keeps building the set (its
            own allowlist read orders it in selection order, Task 6). A failed
            resolve reports and drops nothing.
            """
            try:
                resolved, unresolved = await self._resolve_library_media_basket(
                    canonical_ids
                )
            except Exception:
                logger.opt(exception=True).warning(
                    "Resolving the Media selection for Review failed."
                )
                notify = getattr(self.app_instance, "notify", None)
                if callable(notify):
                    notify("Couldn't build the review set.", severity="error")
                return
            self._drop_unresolved_library_media_selection(unresolved, action="Review")
            backing_ids = tuple(
                backing_id
                for backing_id in (library_media_int_backing_id(c) for c in resolved)
                if backing_id is not None
            )
            if backing_ids:
                await self._review_selected_worker(backing_ids)
    ```

  The messages are constants or built from counts, so `notify` needs no `markup=False`. Confirm `Sequence` is imported (`:654` imports it from `collections.abc`).

- [ ] **Step 4: Make the static fake honour `id_allowlist`**

  The production-shaped fake (`Tests/UI/test_library_shell.py`, `StaticLibraryMediaScopeService.search_media`, `:544`) ignores `id_allowlist`, so every resolve over it would read the first rows of the list whatever the basket held. Right after `rows = list(self.media_items)`, add:

  ```python
          # TASK-34000.32 (ADR-067 amendment point 4): honour ``id_allowlist`` as
          # the real service does (``media_ids_filter``), so a basket read sees
          # exactly the rows it named.
          allowlist = kwargs.get("id_allowlist")
          if allowlist is not None:
              wanted = {int(value) for value in allowlist}
              named = {
                  id(row)
                  for index, row in enumerate(self.media_items)
                  if self._backing_id(row, index) in wanted
              }
              rows = [row for row in rows if id(row) in named]
  ```

- [ ] **Step 5: Run green, then the Review and Export neighbours**

  ```zsh
  for i in 1 2 3; do t Tests/UI/test_library_media_cross_page_selection.py; done
  tn Tests/UI/test_review_set_walker.py Tests/UI/test_library_multiselect_media.py Tests/UI/test_library_media_bulk_delete_real_db.py
  tn Tests/UI/test_library_media_characterization.py; tb Tests/UI/test_library_media_characterization.py
  t Tests/UI/test_library_shell.py -k "review or export or search"
  tb Tests/UI/test_library_shell.py -k "review or export or search"
  rat; mk
  ```

  Expected: all pass, 3/3 with the same count; `test_media_review_selected_orders_exactly_the_selected_ids` (characterization) still sees its `id_allowlist` call (now the resolve's read comes first; its `any(...)` wait accepts either). A `test_library_shell` node whose outcome differs from `tb` because the fake now honours `id_allowlist`: read it; if it encoded the fake ignoring the allowlist, re-pin it with a `# TASK-34000.32` comment; otherwise STOP and report.
  - Raise the controller row ("TASK-34000.32 L-19: Review and Export resolve the basket (amendment point 4)"). Run `rat`.
  - `adrb` and `adr`; quote both. `tcount`; expected 15 (no new files).
  - User Guide `:682`: add "If a selected item was trashed or deleted elsewhere, Review and Export say how many they skipped, and those items leave the selection."

- [ ] **Step 6: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_media_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    Tests/UI/test_library_media_cross_page_selection.py Tests/UI/test_library_shell.py \
    Tests/UI/test_library_multiselect_media.py Tests/Architecture/test_library_modules_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-media): Review and Export name and drop selected items that are gone

  TASK-34000.32 L-19 (ADR-067 amendment 2026-12-11, point 4): Review's set
  silently came up short and Export exported ids it never read. Both now
  resolve the basket first, name what is no longer in the Library, drop it
  from the selection, and act on the rest in selection order.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 7: L-19 (Keywords…) — add or remove one keyword on every selected item (AC#5)

Dossier §1 row L-19 and §3 "L-19, AC#5". The select toolbar has Clear·Export·Review, Analyze and Delete rows and no keyword action (`library_media_canvas.py:1440-1545`); tagging means Edit metadata one item at a time. Owner ruling 2026-12-11: "Keywords…" sits on the Analyze row ("○ Analyze" + "○ Keywords…" is 11 + 13 cells plus the gutter, inside the 36-cell Items floor), no overflow menu. It opens a two-choice strip (Add keyword… / Remove keyword…, the Notes select strip's grammar, TASK-34000.29 N-14), then the shared one-keyword dialog (`LibraryNoteKeywordDialog`, lazy as `library_notes_controller.py:7629-7634` imports it). The worker runs under the Media write interlock, per item, over the whole basket.

**Files:**
- Modify: `backlog/tasks/task-34000.32 - …md` (AC#5 text, in place)
- Modify: `tldw_chatbook/Library/library_shell_state.py:98-105` (two tooltip constants)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_state.py` (one field after `type_choices_visible`, `:493`)
- Modify: `tldw_chatbook/Library/library_media_state.py` (canvas field; both builders pass it through)
- Modify: `tldw_chatbook/Widgets/Library/library_media_canvas.py` (`_keywords_selected_button`, the Analyze row, the choice strip)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (two handlers, three helpers; both builder calls pass the field)
- Modify: `tldw_chatbook/UI/Library_Modules/canvas_sync.py` (`_apply_library_row_toggle`'s media branch, `:494-545`: flip Keywords… in place; pre-flight P1)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (two delegators beside `handle_library_media_open_original`'s)
- Modify: `Tests/Architecture/test_library_media_wiring.py` (field count 90 → 91; cluster 288 → 290), `Tests/UI/test_library_phase_c_region_ownership.py` (deferred 20 → 22), the controller and screen ratchet files, and `Tests/Architecture/test_module_size_ratchet.py:124` (the `canvas_sync.py` row, pre-flight P2)
- Test: `Tests/UI/test_library_media_cross_page_selection.py` (extend)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (the select toolbar description)

**Interfaces:**
- Consumes: `RowSelection.ordered_ids`, `count_on`, `discard_all` (Task 6); the test helpers `_real_host`, `_browse_real` (Task 6b); `_claim_library_media_mutation`, `_complete_library_media_mutation` (existing).
- Produces: `LibraryMediaState.keyword_choices_visible: bool = False`; `LibraryMediaCanvasState.keyword_choices_visible: bool = False`; canvas constant `MEDIA_KEYWORD_CHOICES`; controller `handle_library_media_keywords_selected`, `handle_library_media_keyword_choice`, `_ask_library_media_bulk_keyword(media_ids, *, remove)`, `_bulk_keyword_library_media(media_ids, keyword, *, remove) -> bool`, `_run_library_media_bulk_keyword(media_ids, keyword, *, remove)` (async).

- [ ] **Step 1: Amend AC#5 in the task file (in place)**

  Edit the AC line with the Edit tool, not `backlog task edit --ac` (that appends and renumbers, and can rename the file: `lessons-backlog-hygiene.md`, "`backlog task edit --ac` RENAMES the file"). Replace

  `- [ ] #5 (L-19) With Media items selected, the user can add or remove a keyword on all of them in one action, reachable at 80 columns through the overflow below 110 columns`

  with

  `- [ ] #5 (L-19) With Media items selected, the user can add or remove a keyword on all of them in one action. "Keywords…" sits on the select toolbar's Analyze row (no overflow menu) and is reachable at 80 columns (owner ruling 2026-12-11)`

  Then `git status --short backlog/tasks` must show one `M`, no `R`.

- [ ] **Step 2: Write the REDs** (append to `Tests/UI/test_library_media_cross_page_selection.py`)

  `_real_host`, `_browse_real` and the imports they need come from Task 6b in the same file. Append:

  ```python
  # --- TASK-34000.32 (L-19, AC#5): Keywords… on the whole basket -------------


  def _keywords_of(db, canonical: str) -> list[str]:
      """Read back through a fresh service over the same file (the oracle)."""
      backing = int(canonical.rsplit(":", 1)[-1])
      return LocalMediaReadingService(db)._local_keywords_for_media(backing)


  _KEY_NAMES = {" ": "space", ",": "comma"}


  async def _apply_keyword(host, screen, pilot, keyword: str, *, remove: bool) -> None:
      """Keywords… (Enter) ▸ a choice (Enter) ▸ type ▸ Enter, by key. Both
      choices must be painted whole first (the strip is a clipping row)."""
      from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
          LibraryNoteKeywordDialog,
      )

      button = await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
      assert not button.disabled, "Keywords… is still disabled with items selected"
      button.focus()
      await pilot.press("enter")
      await _wait_for_condition(
          pilot,
          lambda: getattr(screen.focused, "id", None) == "library-media-keyword-add",
          message=lambda: f"the choice strip never took focus: {screen.focused!r}",
      )
      strip = _painted(host, screen.query_one("#library-media-keyword-choices").region)
      assert "Add keyword…" in strip and "Remove keyword…" in strip, strip
      if remove:
          remove_button = screen.query_one("#library-media-keyword-remove", Button)
          remove_button.focus()
          await _wait_for_condition(
              pilot, lambda: screen.focused is remove_button, message="no Remove focus"
          )
      await pilot.press("enter")
      await _wait_for_condition(
          pilot,
          lambda: isinstance(screen.app.screen, LibraryNoteKeywordDialog),
          message="the keyword dialog never opened",
      )
      for char in keyword:
          await pilot.press(_KEY_NAMES.get(char, char))
      await pilot.press("enter")


  @pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
  async def test_keywords_adds_and_removes_one_keyword_on_every_selected_item(
      tmp_path, size
  ):
      """AC#5: two selected, Keywords… ▸ Add keyword… ▸ "x" writes "x" to both
      (real MediaDatabase), Remove keyword… ▸ "bulk" removes it from both, the
      receipt names the count, the third item is untouched, and Keywords… is
      painted whole inside the Items pane.

      RED on d8e6e3b175: ``#library-media-keywords-selected`` does not exist.
      """
      host, screen, db, notified = _real_host(tmp_path, items=3)
      async with host.run_test(size=size) as pilot:
          await _browse_real(screen, pilot)
          ids = screen_media_ids(screen)
          screen.query_one("#library-media-select-toggle", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-select-all")
          for row in ("#library-media-row-0", "#library-media-row-1"):
              screen.query_one(row, Button).press()
          await _wait_for_condition(
              pilot, lambda: screen._media_state.row_selection.count == 2, message="no basket"
          )
          picked = screen._media_state.row_selection.ordered_ids
          untouched = next(i for i in ids if i not in picked)

          # Pre-flight P1: the row presses above flip the select strip IN
          # PLACE (``_apply_library_row_toggle``, no recompose); Keywords…
          # must flip with Delete, Review and Analyze.
          button = screen.query_one("#library-media-keywords-selected", Button)
          assert not button.disabled, "Keywords… stayed disabled after the in-place toggle"
          canvas = screen.query_one("#library-media-canvas")
          assert canvas.region.contains_region(button.region), (button.region, canvas.region)
          assert "Keywords…" in _painted(host, button.region)

          await _apply_keyword(host, screen, pilot, "x", remove=False)
          await _wait_for_condition(
              pilot,
              lambda: all("x" in _keywords_of(db, c) for c in picked)
              and not screen._media_state.bulk_delete_in_flight,
              message=lambda: f"keywords {[_keywords_of(db, c) for c in picked]!r}",
          )
          assert "x" not in _keywords_of(db, untouched)
          assert any("to 2 items" in message for message, _k in notified), notified

          await _apply_keyword(host, screen, pilot, "bulk", remove=True)
          await _wait_for_condition(
              pilot,
              lambda: all("bulk" not in _keywords_of(db, c) for c in picked)
              and not screen._media_state.bulk_delete_in_flight,
              message="Remove keyword never landed",
          )
          assert "bulk" in _keywords_of(db, untouched)
          assert screen._media_state.select_mode is True
          assert screen._media_state.row_selection.ordered_ids == picked


  async def test_a_refused_item_is_named_and_leaves_the_basket(tmp_path, monkeypatch):
      """Review Focus 3 / amendment point 4: one item the service refuses is
      counted in the receipt and dropped from the selection; the others change."""
      host, screen, db, notified = _real_host(tmp_path, items=3)
      async with host.run_test(size=SIZE) as pilot:
          await _browse_real(screen, pilot)
          screen.query_one("#library-media-select-toggle", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-select-all")
          for row in ("#library-media-row-0", "#library-media-row-1"):
              screen.query_one(row, Button).press()
          await _wait_for_condition(
              pilot, lambda: screen._media_state.row_selection.count == 2, message="no basket"
          )
          refused, kept = screen._media_state.row_selection.ordered_ids
          service = screen.app_instance.media_reading_scope_service
          real_update = service.update_media_keywords
          refused_backing = int(refused.rsplit(":", 1)[-1])

          async def refusing(*, media_id, **kwargs):
              if int(media_id) == refused_backing:
                  raise ValueError("refused")
              return await real_update(media_id=media_id, **kwargs)

          monkeypatch.setattr(service, "update_media_keywords", refusing)
          await _apply_keyword(host, screen, pilot, "x", remove=False)
          await _wait_for_condition(
              pilot,
              lambda: "x" in _keywords_of(db, kept)
              and not screen._media_state.bulk_delete_in_flight,
              message="the kept item never changed",
          )
          assert "x" not in _keywords_of(db, refused)
          assert screen._media_state.row_selection.ordered_ids == (kept,)
          assert any("Couldn't change 1 item" in message for message, _k in notified), notified


  @pytest.mark.parametrize("typed", ["a, b", "   "], ids=["comma", "blank"])
  async def test_a_keyword_with_a_comma_or_nothing_writes_nothing(tmp_path, typed):
      """Review Focus 5: one toast for a comma, nothing for blank; no write,
      the basket unchanged."""
      host, screen, db, notified = _real_host(tmp_path, items=2)
      async with host.run_test(size=SIZE) as pilot:
          await _browse_real(screen, pilot)
          ids = screen_media_ids(screen)
          screen.query_one("#library-media-select-toggle", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-select-all")
          screen.query_one("#library-media-row-0", Button).press()
          await _wait_for_condition(
              pilot, lambda: screen._media_state.row_selection.count == 1, message="no basket"
          )
          before = {c: _keywords_of(db, c) for c in ids}
          await _apply_keyword(host, screen, pilot, typed, remove=False)
          from tldw_chatbook.Widgets.Library.library_note_folder_dialog import (
              LibraryNoteKeywordDialog,
          )

          if "," in typed:
              await _wait_for_condition(
                  pilot,
                  lambda: any("one keyword at a time" in m for m, _k in notified),
                  message=lambda: f"no comma refusal: {notified!r}",
              )
          elif isinstance(screen.app.screen, LibraryNoteKeywordDialog):
              await pilot.press("escape")  # the dialog refused an empty confirm itself
          await _wait_for_condition(
              pilot,
              lambda: not isinstance(screen.app.screen, LibraryNoteKeywordDialog)
              and not screen._media_state.bulk_delete_in_flight,
              message="the dialog never closed",
          )
          assert {c: _keywords_of(db, c) for c in ids} == before
          assert screen._media_state.row_selection.count == 1
          comma_toasts = [m for m, _k in notified if "one keyword at a time" in m]
          assert len(comma_toasts) == (1 if "," in typed else 0), notified
  ```

  Notes for the implementer:
  - `_seed` (`Tests/UI/test_library_media_bulk_delete_real_db.py:42-53`) gives every item the keyword `"bulk"`; `LibraryProductionCSSHarness` takes `screen=` (`Tests/UI/test_library_shell.py:1164`).
  - The keyword dialog focuses its `Input` (`#library-note-folder-name`, `library_note_folder_dialog.py:68-71`) on open; Enter confirms. If it does not focus the input, focus it in `_apply_keyword` before typing and say so.
  - The blank case: the dialog may refuse an empty confirm by itself (then nothing reaches the controller, which is still "nothing written"); the test presses Escape if it is still open.
  - The refused-item test patches the scope service instance (`monkeypatch.setattr(service, …)`), not the code under test: the controller's per-item loop, receipt and basket drop are what it exercises.

- [ ] **Step 3: Run the REDs**

  ```zsh
  t Tests/UI/test_library_media_cross_page_selection.py -k "keyword or refused"
  ```

  Expected on base (with Task 6 in): every node FAILS waiting for `#library-media-keywords-selected` (`_wait_for_selector` timeout naming it), or at `screen.query_one(...)` with `NoMatches` naming it. That is the stated capability-absent reason.

  The in-place flip (pre-flight P1) gets its own RED: once Steps 4-5 are in except the `canvas_sync.py` change, run `t Tests/UI/test_library_media_cross_page_selection.py -k "adds_and_removes and 160x45"` and quote `Keywords… stayed disabled after the in-place toggle`; then add the flip.

- [ ] **Step 4: Implement the state, the canvas and the constants**

  - `Library/library_shell_state.py`, after `LIBRARY_ANALYZE_SELECTED_TOOLTIP`:

    ```python
    LIBRARY_KEYWORDS_SELECTED_DISABLED_TOOLTIP = (
        "Select one or more items to change their keywords."
    )
    LIBRARY_KEYWORDS_SELECTED_TOOLTIP = "Add or remove one keyword on every selected item."
    ```

  - `UI/Library_Modules/library_media_state.py`, after `type_choices_visible: bool = False`:

    ```python
        # TASK-34000.32 (L-19, AC#5): the select toolbar's Keywords… chooser
        # (Add keyword… / Remove keyword…) is open.
        keyword_choices_visible: bool = False
    ```

    and in the wiring test: `#: 2026-12-11, TASK-34000.32 L-19: 90 -> 91, ``keyword_choices_visible`` beside ``type_choices_visible`` (the Keywords… chooser; shim ``_library_media_keyword_choices_visible``).` then `_EXPECTED_MEDIA_STATE_FIELD_COUNT = 91` (Task 1 took it to 91, Task 6 back to 90 by retiring ``selection_notice``).
  - `Library/library_media_state.py`: `LibraryMediaCanvasState` gains `keyword_choices_visible: bool = False` (after `type_choices_visible`); both builders take a `keyword_choices_visible: bool = False` keyword and pass it through. In the controller's `_build_library_media_state`, pass `keyword_choices_visible=self._media_state.keyword_choices_visible` to both builder calls.
  - `library_media_canvas.py`:
    - Add `compose_library_choice_strip` to the existing `from tldw_chatbook.Widgets.Library.library_choice_strip import (` (`:63`, which today imports only `LibraryChoiceOptionList`); the module is already pre-imported, so no new module joins the pass.
    - Module constant after the imports:

      ```python
      #: TASK-34000.32 (L-19, AC#5): the Keywords… chooser's two choices,
      #: ``(option_id, value, label)`` for ``compose_library_choice_strip``.
      MEDIA_KEYWORD_CHOICES = (
          ("library-media-keyword-add", "add", "Add keyword…"),
          ("library-media-keyword-remove", "remove", "Remove keyword…"),
      )
      ```

    - After `_analyze_selected_button`:

      ```python
          def _keywords_selected_button(self) -> Button:
              """Build the "Keywords…" bulk action (TASK-34000.32, L-19 AC#5).

              On the Analyze row: "○ Analyze" + "○ Keywords…" is 11 + 13 cells
              plus the gutter, inside the Items pane's 36-cell floor, so it
              needs no overflow (owner ruling 2026-12-11).
              """
              return self._bulk_action_button(
                  "Keywords…",
                  "library-media-keywords-selected",
                  LIBRARY_KEYWORDS_SELECTED_DISABLED_TOOLTIP,
                  LIBRARY_KEYWORDS_SELECTED_TOOLTIP,
              )
      ```

    - In the Analyze row (`with analyze_row:`), yield `self._keywords_selected_button()` after `self._analyze_selected_button()`. Right after the `analyze_row` block (before the analysis reason `Static`), add:

      ```python
                      if getattr(self.canvas, "keyword_choices_visible", False):
                          yield from compose_library_choice_strip(
                              strip_id="library-media-keyword-choices",
                              choice_class="library-media-keyword-choice",
                              options=MEDIA_KEYWORD_CHOICES,
                              active_value="",
                          )
      ```

      Import the two tooltip constants beside `LIBRARY_ANALYZE_SELECTED_TOOLTIP`.

- [ ] **Step 5: Implement the controller and the delegators**

  In `library_media_controller.py`, after `handle_library_media_analyze_selected`:

  ```python
      @on(Button.Pressed, "#library-media-keywords-selected")
      def handle_library_media_keywords_selected(self, event: Button.Pressed) -> None:
          """Open or close the Keywords… chooser (TASK-34000.32, L-19 AC#5).

          Two choices in the Notes select strip's grammar (TASK-34000.29 N-14).
          Nothing is written here. Opening lands focus on the first choice;
          closing returns it to Keywords….
          """
          event.stop()
          state = self._media_state
          if (
              state.bulk_delete_in_flight
              or not state.select_mode
              or not state.row_selection.count
          ):
              return
          state.keyword_choices_visible = not state.keyword_choices_visible
          _sync_library_canvas(
              self,
              "media",
              then=partial(
                  self._focus_library_control,
                  "#library-media-keyword-add"
                  if state.keyword_choices_visible
                  else "#library-media-keywords-selected",
              ),
          )

      @on(Button.Pressed, ".library-media-keyword-choice")
      def handle_library_media_keyword_choice(self, event: Button.Pressed) -> None:
          """Ask for the keyword one Keywords… choice adds or removes (AC#5).

          The chooser closes first, so Keywords… is the opener the dialog
          returns focus to. Nothing is written until the dialog's Apply.
          """
          event.stop()
          state = self._media_state
          remove = getattr(event.button, "choice_value", "") == "remove"
          state.keyword_choices_visible = False
          _sync_library_canvas(
              self,
              "media",
              then=partial(self._focus_library_control, "#library-media-keywords-selected"),
          )
          media_ids = state.row_selection.ordered_ids
          if not media_ids or state.bulk_delete_in_flight:
              return
          if self._library_media_editor_dirty():
              self._notify_media_editor_dirty_veto()
              return
          self._ask_library_media_bulk_keyword(media_ids, remove=remove)

      def _ask_library_media_bulk_keyword(
          self, media_ids: tuple[str, ...], *, remove: bool
      ) -> None:
          """Push the one-keyword dialog; its title names the off-page count."""
          # Imported here (ADR-097), as the Notes twin does.
          from ...Widgets.Library.library_note_folder_dialog import (
              LibraryNoteKeywordDialog,
          )

          count = len(media_ids)
          noun = "item" if count == 1 else "items"
          on_page = self._media_state.row_selection.count_on(
              str(item["id"])
              for item in self._library_media_browse_controller.retained_items
          )
          off_page = count - on_page
          where = f" ({off_page} not on this page)" if off_page > 0 else ""
          title = (
              f"Remove a keyword from {count} {noun}{where}"
              if remove
              else f"Add a keyword to {count} {noun}{where}"
          )
          self.app.push_screen(
              LibraryNoteKeywordDialog(title=title),
              lambda keyword: (
                  self._bulk_keyword_library_media(media_ids, keyword, remove=remove)
                  if keyword
                  else None
              ),
          )

      def _bulk_keyword_library_media(
          self, media_ids: tuple[str, ...], keyword: str, *, remove: bool
      ) -> bool:
          """Validate one keyword, then claim the write interlock for the run.

          A comma would smuggle in a second keyword (the Notes rule), so the
          text must parse to exactly one.

          Returns:
              Whether the worker was started.
          """
          parts = [part.strip() for part in str(keyword or "").split(",") if part.strip()]
          if len(parts) != 1:
              if parts:
                  notify = getattr(self.app_instance, "notify", None)
                  if callable(notify):
                      notify(
                          "Enter one keyword at a time — a comma separates keywords.",
                          severity="warning",
                      )
              return False
          if self._media_state.bulk_delete_in_flight:
              return False
          self._claim_library_media_mutation(
              self._run_library_media_bulk_keyword(media_ids, parts[0], remove=remove)
          )
          return True

      async def _run_library_media_bulk_keyword(
          self, media_ids: tuple[str, ...], keyword: str, *, remove: bool
      ) -> None:
          """Add or remove ``keyword`` on every id, then one receipt (AC#5).

          Per item, like the bulk delete: a refusal is counted and the run goes
          on. A refused id is reported and leaves the basket (ADR-067 amendment
          2026-12-11, point 4). An unavailable service refuses nothing: it is
          one warning and the selection stays. The open item's detail is
          re-read so the Reader's keywords match. The interlock is released on
          every path.
          """
          changed: list[str] = []
          failed: list[str] = []
          try:
              service = getattr(self.app_instance, "media_reading_scope_service", None)
              update = getattr(service, "update_media_keywords", None)
              notify = getattr(self.app_instance, "notify", None)
              if not callable(update):
                  if callable(notify):
                      notify("Keyword changes are unavailable.", severity="warning")
                  return
              for media_id in media_ids:
                  try:
                      await self._run_library_service_call(
                          update,
                          mode="local",
                          media_id=self._required_library_media_backing_id(media_id),
                          keywords=[keyword],
                          update_mode="remove" if remove else "add",
                          isolate_in_worker=True,
                      )
                  except Exception:
                      logger.opt(exception=True).warning(
                          "Bulk keyword change failed for one Library media item."
                      )
                      failed.append(media_id)
                  else:
                      changed.append(media_id)
              self._media_state.row_selection.discard_all(failed)

              def items(n: int) -> str:
                  return "item" if n == 1 else "items"

              message = (
                  f'Removed "{keyword}" from {len(changed)} {items(len(changed))}.'
                  if remove
                  else f'Added "{keyword}" to {len(changed)} {items(len(changed))}.'
              )
              if failed:
                  message += (
                      f" Couldn't change {len(failed)} {items(len(failed))};"
                      + (" it left" if len(failed) == 1 else " they left")
                      + " the selection."
                  )
              if callable(notify):
                  notify(
                      message,
                      severity="warning" if failed else "information",
                      markup=False,
                  )
              loaded_id = self._media_state.reader_session.loaded_id
              if (
                  loaded_id
                  and loaded_id in changed
                  and isinstance(self._media_state.detail, Mapping)
              ):
                  await self._refresh_library_media_detail(loaded_id)
          finally:
              self._complete_library_media_mutation(committed=bool(changed))
  ```

  In `library_screen.py`, beside the `handle_library_media_open_original` delegator:

  ```python
      @on(Button.Pressed, "#library-media-keywords-selected")
      def handle_library_media_keywords_selected(self, event: Button.Pressed) -> None:
          return self._media_controller.handle_library_media_keywords_selected(event)

      @on(Button.Pressed, ".library-media-keyword-choice")
      def handle_library_media_keyword_choice(self, event: Button.Pressed) -> None:
          return self._media_controller.handle_library_media_keyword_choice(event)
  ```

  Census rows:
  - `Tests/Architecture/test_library_media_wiring.py`: append both names at the end of `_MEDIA_CLUSTER_METHOD_NAMES` (the tuple is grouped by task, not sorted) under `# TASK-34000.32 L-19: the Keywords… handlers.`; count 288 → 290 with `# 2026-12-11, TASK-34000.32 L-19: 288 -> 290, the Keywords… opener and chooser handlers, born on the controller with their one-line screen delegators.`
  - `Tests/UI/test_library_phase_c_region_ownership.py`: add both to `_MEDIA_DEFERRED_CANVAS_ORIGIN_ROWS` (canvas-origin, screen-delegated, the bulk Analyze precedent); `== 20` → `== 22`; the docstring counts "(20)" → "(22)" and "these 20 bodies" → "these 22 bodies".
  - Raise the controller and screen rows (lines and methods, +2 methods) and the `canvas_sync.py` row (`Tests/Architecture/test_module_size_ratchet.py:124`) to the measured sizes, with dated comments.

  In `canvas_sync.py` `_apply_library_row_toggle`, inside `if kind == "media":` right after the Analyze flip (`_patch_library_disabled_marker_label(analyze_button)`), add (pre-flight P1; import the two tooltip constants beside `LIBRARY_ANALYZE_SELECTED_TOOLTIP`'s import there):

  ```python
              # TASK-34000.32 (L-19, AC#5): Keywords… flips in place with the
              # count too, or it stays disabled after the first row toggle
              # until an unrelated recompose (task-28242's Review lesson). By
              # query: a strip composed before it existed cannot raise.
              for keywords_button in screen.query("#library-media-keywords-selected"):
                  if not isinstance(keywords_button, Button):
                      continue
                  keywords_button.disabled = selection.count == 0
                  keywords_button.tooltip = (
                      LIBRARY_KEYWORDS_SELECTED_DISABLED_TOOLTIP
                      if keywords_button.disabled
                      else LIBRARY_KEYWORDS_SELECTED_TOOLTIP
                  )
                  _patch_library_disabled_marker_label(keywords_button)
  ```

  The chooser's state resets with select mode and with a write (pre-flight P7). In `_exit_library_media_select_mode` (`:8040`), beside `self._media_state.analyze_choice = None`, and in `_begin_library_media_mutation` (`:6379`), beside `self._media_state.type_choices_visible = False`, add:

  ```python
          # TASK-34000.32 (L-19): the Keywords… chooser does not outlive select
          # mode or a Media write.
          self._media_state.keyword_choices_visible = False
  ```

  (In `_begin_library_media_mutation` it sits inside the `if self._media_state.mutation_scope is None:` block, at that block's indent.) Pin it in the test file: after `test_keywords_adds_and_removes…`'s Remove flow, add

  ```python
          await _wait_for_selector(screen, pilot, "#library-media-keywords-selected")
          screen.query_one("#library-media-keywords-selected", Button).press()
          await _wait_for_selector(screen, pilot, "#library-media-keyword-choices")
          await pilot.press("s")  # Done: leave select mode with the chooser open
          await _wait_for_condition(
              pilot, lambda: not screen._media_state.select_mode, message="select mode never ended"
          )
          assert screen._media_state.keyword_choices_visible is False
          await pilot.press("s")
          await _wait_for_selector(screen, pilot, "#library-media-select-all")
          assert not screen.query("#library-media-keyword-choices")
  ```

  (`s` toggles select mode only when focus is not in an `Input`; if the chooser's opening put focus somewhere `s` does not reach the screen binding, press `#library-media-select-toggle` instead and say so.)

- [ ] **Step 6: Run green, then the neighbours**

  ```zsh
  for i in 1 2 3; do t Tests/UI/test_library_media_cross_page_selection.py; done
  t Tests/UI/test_library_phase_c_region_ownership.py
  tn Tests/UI/test_library_multiselect_media.py Tests/UI/test_library_media_toolbar_adapt.py Tests/UI/test_library_media_bulk_delete_real_db.py Tests/UI/test_library_label_census_80x24.py
  tn Tests/UI/test_library_multiselect_notes.py Tests/UI/test_library_modal_dismissal.py
  rat; mk
  ```

  Expected: all pass, 3/3 with the same count. If the label census goes red on "media select" (the Analyze row or the choice strip at 80x24), the row did not fit: report the painted row; do not move Keywords… behind an overflow (owner ruling).
  - `adrb` and `adr`; quote both; `library_note_folder_dialog` must not join the pre-import pass.
  - User Guide: in the select-mode toolbar description (near `:175`/`:204`), add the Analyze row's "Keywords…": Add keyword… / Remove keyword…, one keyword at a time, applied to every selected item; the toast names how many changed and any that could not.
  - `tcount`; expected 15.

- [ ] **Step 7: Commit**

  ```zsh
  cd $W && git add "backlog/tasks/task-34000.32 - Media-reader-analysis-editor-gets-focus-honest-loaded-marker-cross-page-selection-labels.md" \
    tldw_chatbook/Library/library_shell_state.py tldw_chatbook/Library/library_media_state.py \
    tldw_chatbook/UI/Library_Modules/library_media_state.py tldw_chatbook/Widgets/Library/library_media_canvas.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py tldw_chatbook/UI/Screens/library_screen.py \
    tldw_chatbook/UI/Library_Modules/canvas_sync.py \
    Tests/UI/test_library_media_cross_page_selection.py Tests/UI/test_library_phase_c_region_ownership.py \
    Tests/Architecture/test_library_media_wiring.py Tests/Architecture/test_library_modules_size_ratchet.py \
    Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "feat(library-media): Keywords… adds or removes one keyword on every selected item

  TASK-34000.32 L-19 (AC#5, reworded per the owner's 2026-12-11 ruling):
  Keywords… sits on the select toolbar's Analyze row and opens Add
  keyword… / Remove keyword…, then the shared one-keyword dialog. The
  write runs per item over the whole basket under the Media interlock; a
  refused item is named and leaves the selection.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Final verification checklist (run by the coordinator, not an implementer)

- [ ] **1. Rebase state.** `git fetch origin && git rev-list --count HEAD..origin/dev`. If #4026, #4028, #3993 or #4085 landed, rebase (`git rebase origin/dev`), re-measure every ratchet row and wiring count (dev's value plus this PR's measured growth), and re-run Tasks 1, 5 and 6's files.

- [ ] **2. Light-tier selection, then every selected file.**
  ```zsh
  cd $W && HEAD_SHA=$(git rev-parse HEAD) && MB=$(git merge-base origin/dev HEAD) && \
  $PY -c "import json,sys; from pathlib import Path; sys.path.insert(0,'scripts/ci'); import tier_policy as t; print(json.dumps(t.select_changes(t.changed_paths('$MB','$HEAD_SHA'), Path.cwd()), indent=1))" > $S/light.json
  $PY -c "import json; print('\n'.join(json.load(open('$S/light.json'))['targets']))" > $S/light.txt
  tn $(cat $S/light.txt)
  ```
  Every red is fixed or proven shared with dev (`tb`) and reported; a shared red still fails the PR. `tcount` ≤ 20.

- [ ] **3. Guards.**
  ```zsh
  rat; adrb; adr; mk
  t Tests/Architecture
  (cd $W && $PY scripts/check_persistent_diagnostic_inventory.py)   # read every drift row before any --write
  (cd $W && $PY tldw_chatbook/css/check_bundle_sync.py)
  (cd $W && env PYTHON=$PY ./scripts/preflight.sh)
  uvx ruff@0.16.6 check tldw_chatbook --select F
  env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest Tests --collect-only -q -p no:cacheprovider --rootdir=$W 2>&1 | tail -3
  t Tests/UI/test_library_shell.py -k "media"; tb Tests/UI/test_library_shell.py -k "media"   # HEAVY file: compare outcomes node by node
  ```
  Every check exits 0; collection reports zero errors.

- [ ] **4. Live verification (AC#10).** Real app, isolated profile, at **80x24, 120x36 and 160x45**, on a quiet host (`uptime` load average under ~15; wait otherwise). Follow the `verify` skill and `backlog/docs/lessons-live-verification.md`.
  ```zsh
  L=$W/.superpowers/sdd/2026-12-11-task-34000-polish-3/scratch/live
  mkdir -p $L/cfg $L/xc $L/xd $L/docs $L/captures && : > $L/cfg/config.toml
  for i in $(seq -w 1 23); do printf '# Note %s\n\nBody %s.\n' $i $i > $L/docs/note-$i.md; done
  printf '%%PDF-1.4\n' > "$L/docs/paper retrieval practice.pdf"
  export TLDW_CONFIG_PATH=$L/cfg/config.toml XDG_CONFIG_HOME=$L/xc XDG_DATA_HOME=$L/xd PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring
  ```
  Launch per size from `$W` with `PYTHONPATH=$W:$W/packages/tldw_profile_core/src` in a tmux pane of that size: `$PY -m tldw_chatbook.app`. Import `$L/docs` (Import ▸ folder). Capture each step as a `.txt` frame under `$L/captures/<size>-<step>.txt`.

  | AC | What to do and capture |
  |---|---|
  | #1 | Media ▸ open an item ▸ Analysis ▸ Tab/arrows to "Add analysis" ▸ Enter ▸ type `istcl`: the text is in the box, no Import, no select mode. Same for More ▸ Edit metadata (Title). |
  | #2 | Cancel and Ctrl+S in both forms: the focus bar sits on the opener. |
  | #3 | Open item A, press item B and immediately the Notes rail row, then Media: no row says "loaded" unless the Reader shows it. |
  | #6 | The imported PDF ▸ More: "Show in Finder" reveals it in Finder. A `.md` import whose file you then delete (relaunch): no reveal. No "Open manager" anywhere. |
  | #7 | Each Reader mode at each size: "✓ <Mode>" and every mode and action whole. |
  | #8 | The census routes (landing, Media list/reader/select, Notes, Folder files, sync setup, Import): no mid-word cut without "…" — except the Import cuts Task 5 recorded for #4085 (ruling P8). |
  | #4 | 23+ items: `s`, Space ×3, Next: "3 selected · 0 on this page" and "Actions include 3 not on this page."; Delete names "(3 not on this page)"; Cancel. Open an item, select it too, Move to trash from the Reader: the count drops by one. Select 3, trash one of them from another view (or `sqlite3` on the profile's media DB), then Export: "Export skipped 1 selected item…" and the Export view lists 2; repeat with Review. |
  | #5 | Select 2 ▸ Keywords… ▸ Add keyword… ▸ `x` ▸ Enter: toast "Added "x" to 2 items."; Info shows `x`. At 80x24 Keywords… is on screen without scrolling sideways. |

- [ ] **5. Task file.** Tick AC#1–#10 (`backlog task edit TASK-34000.32 --check-ac <n>`, then `git status` for an `R`). Add `## Implementation Notes`: each finding's approach and files; the ADR-067 amendment; rulings R1–R6, the pre-flight rulings P1–P10 and the owner rulings; ratchet and wiring numbers as measured; the census violations found and fixed; `adrb`/`adr` numbers; the live-capture paths and the branch/date verified.

- [ ] **6. Follow-ups** (IDs swept against origin/dev and every worktree, per `lessons-backlog-hygiene.md`):
  - **Census PR:** whole-file entries in `scripts/ui_pr_gate_census.txt` (and the measured `MINIMUM_FILES` block in `scripts/check_ui_pr_gate_census.py`) for `Tests/UI/test_library_media_reveal_original.py`, `Tests/UI/test_library_label_census_80x24.py` and `Tests/UI/test_library_media_cross_page_selection.py`, each run 3/3 green first.
  - **Lessons PR:** only if a task surfaced a generalisable trap; state the incident.
  - **A clean Escape out of a Media form** returns focus to its opener (ruling R1: AC#2 names Save and Cancel only).
  - **TASK-34000.41 AC#3** ("labels must not shift") conflicts with the unpadded "✓ " now on five Library strips: owner to amend its wording.
  - **ASCII glyph mode:** route the Reader's "✓ " through `resolve_glyph()` once #4028's LIB-26 lands (it maps ✓ to "[x]").
  - If Task 1 stopped on its triage branch: the metadata Save's late-page focus (TASK-43528 / #3993).
  - **Import label cuts** (pre-flight P8): every line Task 5 put in `IMPORT_CUTS_OWNED_BY_PR_4085`, filed against #4085's Import view; when it is fixed, its entry leaves that set.
  - **Windows reveal:** `explorer /select,` can misparse a path containing a comma (unchanged from the moved `local_files_screen` code).
