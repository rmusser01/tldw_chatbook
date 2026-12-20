# TASK-34000.35 polish-4a: Library Conversations and Prompts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In Library Conversations, a filter that hides the loaded conversation either loads its first match or freezes every action under "Not in current results"; "Use as source" never leaves a link behind a refused hand-off; the first transcript message starts at reader row 8 or higher at 120x36. In Prompts, the list reaches a content-height pager, the editor and the shared dialog explain `{{name}}`, the dialog and a post-insert receipt say "Instructions not applied", and a prompt insert of up to 6 lines / 400 characters lands as visible text instead of a chip.

**Architecture:** Each change lands in the module that already owns it. Pure decisions (the filter-settle outcome, the "in results" action fence, `{{name}}` detection, notice/receipt/hint copy, the literal-insert cap) live in the Textual-free modules `Library/library_conversation_reader_state.py` and `Prompt_Management/prompt_variables.py`, unit-tested in their existing pure test files. Controllers (`library_conversations_controller.py`, `library_conversation_reader_controller.py`, Console `prompts.py`) act on those decisions; widgets (`library_conversation_reader.py`, `prompt_variables_dialog.py`, `library_prompts_canvas.py`) only render them. The one slice that overlaps open PR #4026 (Find on demand, Task 7) goes last and copies #4026's hunks byte-for-byte.

**Tech Stack:** Python ≥3.12, Textual 8.2.8 (Pilot, `_compositor.render_strips()`), real SQLite (`PromptsDatabase`, the real workspace registry), pytest + pytest-asyncio (`asyncio_mode = "auto"`) + pytest-timeout + xdist.

**Spec:** `backlog/tasks/task-34000.35 - Library-Conversations-and-Prompts-act-on-the-listed-item-give-content-room-explain-prompt.md` (the authority; AC#2, AC#4, AC#5 and AC#7 are reworded by the coordinator pre-step below, per owner and controller rulings). Pre-flight scan: `.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/preflight-4a.md` (its rulings are in Global Constraints). Current causes with file:line on this exact tree (origin/dev 5f89b829c1): `.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/reverify-35.md` (the "dossier"). Rulings: `.superpowers/sdd/2026-12-13-task-34000-polish-4/progress.md` (OWNER ANSWERS and Controller rulings lines). Read the task file, the dossier section for your finding, and the rulings below before your task.

---

## Global Constraints

Every task's requirements include this section.

**Worktree and read-only rules**
- Work only in `/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4` (branch `fix/task-34000-polish-4a`, base 5f89b829c1).
- Line numbers in this plan are at 5f89b829c1 and earlier tasks shift them. Locate code by the quoted text, not the number.
- Read the `backlog/docs/lessons-testing-evidence.md` entries this plan cites by title (27.7k lines: `grep -n "^## <title words>"`).
- Never open `*-api-key.txt`. Never `git stash`, never `git add -A` / `git add .`: stage the exact paths your task lists. Do not push; the coordinator pushes.
- Implementers do not launch the app. Live verification (AC#8) is the coordinator's (final checklist).
- Commits: conventional style (`fix(library-conversations): …`, `feat(prompts): …`, `test(library): …`, `style(library): …`, `docs(…)`). The body names the finding (`TASK-34000.35 L-09`). The last line is exactly `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

**Files this PR must NOT edit** (the final checklist files their changes as follow-up PRs):
- `scripts/ui_pr_gate_census.txt`, `scripts/check_ui_pr_gate_census.py`, `backlog/docs/lessons-*.md`.
- Because the census cannot change, never rename or delete an existing test it names (`grep -n "<test name>" scripts/ui_pr_gate_census.txt` first). Three `test_console_composer_token_enter.py` nodes are named there (Task 5 changes a constant only).
- Do not edit these test files (each would drag reds into the light job; ruling R15/R17): `Tests/UI/test_library_shell.py` (HEAVY, push-only), `Tests/UI/test_library_prompts_canvas.py` (24 importers, 19 non-marker reds), `Tests/UI/test_prompt_variables_dialog.py` (drags `test_library_crit8_polish_media.py`, which keeps one non-marker red), `Tests/UI/test_console_command_composer.py` (51 RecoveryRequired + 4 non-marker reds), `Tests/UI/test_console_prompts_controller.py` (3 unexplained reds), `Tests/UI/test_library_crit9_rail.py`, `Tests/UI/test_library_crit10_notes_details.py`, `Tests/Architecture/test_library_cluster_membership_census.py`, `Tests/UI/focus_edge_shortfall_on_dev.tsv`. Import helpers from them freely. If your task finds it must edit one, **stop and report**.
- No new `LibraryScreen` method whose name contains `library_conversation` or `conversation_reader` (it would force a `test_library_cluster_membership_census.py` edit). Body changes to existing methods are fine.

**Test-file budget (dev-light lane cap: ≤ 20 changed test files; the job times out at 40 minutes)**
- Planned set: **17 files** (controller ruling 2026-12-13: the 17th is `test_console_composer_token_expand_key.py`, pre-flight D5). Every task reports the running count (`tcount` below). If a task would push it past its row's total, STOP and report before committing; past 20 is never allowed.

  | Task | Files (new **bold**; running total) |
  |---|---|
  | 0 | `Tests/UI/test_library_crit10_layout.py`, `Tests/UI/test_library_notes_wave_editor_keys.py`, `Tests/UI/test_library_notes_riders_r_editor.py`, `Tests/UI/test_library_crit8_conversation_handoff.py`, `Tests/UI/test_library_conversations_continuity.py`, `Tests/UI/test_library_prompt_console_journeys.py` (6) |
  | 1 | **`Tests/UI/test_library_prompts_room_and_hint.py`** (7) |
  | 2 | **`Tests/UI/test_library_conversations_listed_item_and_room.py`**, `Tests/Library/test_library_conversation_reader_state.py`, `Tests/Architecture/test_library_modules_size_ratchet.py` (10) |
  | 3 | `Tests/Architecture/test_screen_size_ratchet.py` (11) |
  | 4 | `Tests/Prompt_Management/test_prompt_variables.py`, **`Tests/UI/test_prompt_insertion_feedback.py`** (13) |
  | 5 | `Tests/UI/test_console_composer_token_enter.py`, `Tests/UI/test_console_composer_token_expand_key.py`, `Tests/Architecture/test_module_size_ratchet.py` (16) |
  | 6 | none new (crit8, crit10, the Conversations file, the screen ratchet) (16) |
  | 7 | `Tests/UI/test_library_conversation_reader.py` (17) |

- Importer drag, computed with `scripts/ci/tier_policy.py::select_changes` on this tree: `test_library_crit10_layout.py` drags `test_library_notes_wave_editor_keys.py` and `test_library_notes_riders_r_editor.py` (both RecoveryRequired-red; Task 0 marks them, and fixes the one stale non-marker red in `wave_editor_keys`). `test_screen_size_ratchet.py` drags two fast Architecture boundary tests. `test_library_conversation_reader.py` reaches `test_library_adaptive_reader_closeout.py` only in the full run (55 passed CI-shaped on base). No other planned file has an importer. `test_console_composer_token_enter.py` and `test_console_composer_token_expand_key.py` are node-laned: the light job runs only their lane/census nodes, so Task 5 runs both whole itself (pre-flight §5).

**Test commands.** Paste this block into each zsh before running anything. `PYTHONPATH` must carry this worktree: the shared venv's editable install points elsewhere.

```zsh
W=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4
WB=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/task-34000-polish-4a-base   # detached base
S=$W/.superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/gates-4a                     # logs only (gitignored)
CI=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.polish4a-ci               # HOME/XDG/basetemp, OUTSIDE the worktree
PY=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.venv/bin/python
HARN=/Users/macbook-dev/Documents/GitHub/tldw_chatbook/.worktrees/.nlrev-harness
BASE=5f89b829c1
mkdir -p $S $CI/home $CI/xc $CI/xd $CI/xcache
[ -d $WB ] || git -C $W worktree add --detach $WB $BASE
ENVS=(HOME=$CI/home XDG_CONFIG_HOME=$CI/xc XDG_DATA_HOME=$CI/xd XDG_CACHE_HOME=$CI/xcache PYTHONDONTWRITEBYTECODE=1 PYTHON_KEYRING_BACKEND=keyring.backends.null.Keyring)
# t: CI shape -- TLDW_CONFIG_PATH unset, scratch HOME/XDG, null keyring, no helper
# plugin, serial, the light job's 180 s per test. The ONLY run that may call a test green.
t()  { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -p no:xdist --timeout=180 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tl: the light job's own shape (scripts/ci/run_light.py): each FILE in its own process, timed.
tl() { local f rc=0; for f in "$@"; do print "== $f"; SECONDS=0; t "$f" || rc=1; print "   ${SECONDS}s"; done; return $rc }
# tn: CI shape with 4 workers, for whole large files.
tn() { (cd $W && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=180 --rootdir=$W --basetemp=$CI/bt-$$-$RANDOM) }
# tb: the CI-shaped run against the detached BASE tree (to prove a red is shared with dev).
tb() { (cd $WB && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$WB:$WB/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p no:cacheprovider -n 4 --timeout=180 --rootdir=$WB --basetemp=$CI/bt-$$-$RANDOM) }
# tw / twb: DIAGNOSIS ONLY -- a scratch plugin stamps bootstrap_profile on every Tests/UI item
# (lesson "A scratch plugin that marks every test bootstrap_profile hides missing markers").
tw()  { (cd $W  && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug:$W:$W/packages/tldw_profile_core/src  $PY -m pytest "$@" -q -rfE -p w1b_bootstrap_plugin -p no:cacheprovider -n 4 --timeout=600 --rootdir=$W  --basetemp=$CI/bt-$$-$RANDOM) }
twb() { (cd $WB && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug:$WB:$WB/packages/tldw_profile_core/src $PY -m pytest "$@" -q -rfE -p w1b_bootstrap_plugin -p no:cacheprovider -n 4 --timeout=600 --rootdir=$WB --basetemp=$CI/bt-$$-$RANDOM) }
# adr / adrb: the ADR-097 pre-import payload budget on HEAD / on BASE. Run both, quote both census lines.
_adr() { (cd $1 && env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$HARN/ptplug_all:$1:$1/packages/tldw_profile_core/src $PY -m pytest Tests/Performance/test_screen_preimport_payload_budget.py::test_preimport_pass_payload_stays_within_budget -s -q -p all_bootstrap_plugin -p no:cacheprovider -p no:xdist --timeout=600 --rootdir=$1 --basetemp=$CI/bt-adr-$RANDOM 2>&1 | grep -E "PREIMPORT PAYLOAD CENSUS|passed|failed|Error" | tail -4) }
adr()  { _adr $W; }
adrb() { _adr $WB; }
# rat: size ratchets and the Conversations wiring census.
rat() { t Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_module_size_ratchet.py Tests/Architecture/test_library_conversations_wiring.py Tests/Architecture/test_library_cluster_membership_census.py; }
# css: rebuild the generated sheets, then governance, bundle sync and the boot-bytes gate.
css() { (cd $W && $PY tldw_chatbook/css/build_css.py) && t Tests/UI/test_component_pattern_governance.py Tests/UI/test_design_token_governance.py Tests/UI/test_css_bundle_sync_guard.py Tests/UI/test_css_build_integrity.py Tests/Performance/test_boot_css_byte_budget.py; }
# tcount: changed test files so far (tracked edits + new untracked), against the budget.
tcount() { (cd $W && { git diff --name-only $BASE -- Tests; git ls-files --others --exclude-standard -- Tests; } | sort -u | wc -l) }
# mk: markup-interpolation guard (TASK-1513).
mk() { (cd $W && $PY scripts/check_markup_interpolation.py) }
# reds: failing/erroring test ids from a junit xml.
reds() { $PY -c 'import sys, xml.etree.ElementTree as ET
for c in ET.parse(sys.argv[1]).iter("testcase"):
    if c.find("failure") is not None or c.find("error") is not None:
        print(c.get("classname") + "::" + c.get("name"))' "$1" | sort -u; }
# Families compared by test id against Task 0's base snapshot (diagnosis, forced marker).
CONV_FAM=(Tests/UI/test_library_conversation_reader.py Tests/UI/test_library_conversation_reader_freshness.py Tests/UI/test_library_conversation_recovery_flow.py Tests/UI/test_library_archive_review_v5.py Tests/UI/test_library_conversations_characterization.py Tests/UI/test_library_multiselect_conversations.py Tests/UI/test_library_content_hub.py Tests/UI/test_library_canvas_sync_defects.py Tests/UI/test_library_crit8_conversation_handoff.py Tests/UI/test_library_crit10_layout.py Tests/UI/test_library_conversations_continuity.py Tests/UI/test_library_ux_p0_regressions.py Tests/UI/test_library_conversation_snapshot_failure.py Tests/UI/test_console_conversation_archive_flow.py Tests/UI/test_library_crit9_rail.py Tests/UI/test_library_crit10_notes_details.py Tests/UI/test_library_crit8_polish_media.py Tests/UI/test_library_adaptive_reader_closeout.py Tests/Widgets/Library/test_library_conversations_canvas.py Tests/Architecture/test_library_conversations_wiring.py Tests/Architecture/test_library_cluster_membership_census.py Tests/Library/test_library_conversation_reader_state.py Tests/Library/test_library_conversations_state.py)
PROMPT_FAM=(Tests/UI/test_library_prompts_canvas.py Tests/UI/test_library_prompt_console_journeys.py Tests/UI/test_library_prompt_dirty_escape.py Tests/UI/test_prompt_variables_dialog.py Tests/UI/test_library_prompts_reader.py Tests/UI/test_console_prompts_controller.py Tests/UI/test_console_command_composer.py Tests/UI/test_console_composer_collapse.py Tests/UI/test_console_composer_token_enter.py Tests/UI/test_console_composer_token_expand_key.py Tests/UI/test_console_send_draft_snapshot.py Tests/UI/test_console_composer_improvement_transaction.py Tests/UI/test_console_composer_undo.py Tests/Prompt_Management/test_prompt_variables.py Tests/Library/test_library_prompts_state.py Tests/Console/test_prompt_draft_save.py)
```

**Evidence rules**
- **A RED is real only when it fails on the base code for the stated reason.** Run each new test before the fix, read the assertion message, quote it in your report. A fixture error, a timeout on an unrelated wait, or an `ImportError` of something that exists is not a RED: fix the test until it fails for the stated reason.
- **Capability-absent REDs count** when the failure names the missing capability (an `ImportError` for `conversation_filter_settle`, an `AttributeError` for `instructions_left_out`). Put each such import **inside the test body**, never at module top, so each node fails alone and the file still collects.
- A test labelled **guard** passes on base on purpose: it pins behaviour the fix must keep. Guards never count as AC#7's REDs.
- **Every behaviour change carries a mutation control**: the task names a one-line break of the fix; apply it with Edit, run the named test, read the failure, restore with Edit (never `git checkout HEAD --`; lesson "Mutation restores must be Edit-based"), and quote it.
- A run that prints "no tests ran", "0 passed" or no count is a **failure**. Pass only on a nonzero count you read.
- **Focus claims record every `set_focus` write** (lesson "A focus test that checks only where focus ends passes a moment on a hidden control", TASK-41601): helper `_record_focus_writes` below.
- **User input is driven as input**: a key is `pilot.press(...)` on a focused control (lesson "A programmatic `.focus()` is not the user's keystroke…"). A click during updates is posted **terminal-shaped** (MouseDown/MouseUp through the driver, helper `_terminal_click` below; lesson "Pilot click identity is not the result of a recomposing action").
- **Condition waits, never fixed sleeps.** After a press whose handler starts a worker, wait for the outcome (state, painted text, a recorded call) with `_wait_for_condition` (lessons TASK-41513, TASK-46080 "A count of idle `pilot.pause()` calls is not a time bound").
- **Painted claims** read `_compositor.render_strips()` cropped to the widget's outer `region` (lesson "Crop a padded widget's painted outer region") with the production stylesheet (`LibraryProductionCSSHarness` / `BundledDialogHarness`), at the size the claim names (lesson "A long button label passed every headless test and was cut off at 80x24").

**Which existing test files to run before committing**
- Every **edited existing test file**: run it whole with `tl` before committing. The light tier runs each changed test file whole plus every file that imports it, and a red shared with dev still fails the PR (lesson "Under the light tier, a red shared with dev still fails your PR…", TASK-33621.197). For a red you did not cause, run the node with `tb`; if red on base too, stop and report.
- New Pilot test files declare `pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]` and are called green only by `tl <file>`.
- `Tests/UI/test_library_shell.py` is HEAVY (`scripts/ci/tier_policy.py:113`): only push-to-dev runs it. A task that touches Conversations or Prompts runs its `-k` slice with `tn` on the branch and `tb` on base, and compares failing ids (`--junitxml` + `reds`). Never edit it.
- Family check (diagnosis): run your family with `tw … --junitxml=$S/<task>-fam.xml`, `reds` it, and diff against Task 0's `$S/base-<fam>-reds.txt`. A new id is a regression you caused until shown otherwise.

**Size ratchets** (owner standing ruling: "expand limits, don't contort code")
- Raise a grown row to the measured `wc -l` in the same commit, under a dated comment in the file's own style, e.g. `# 2026-12-13, TASK-34000.35 L-09 (owner decision 2026-10-04: expand limits, don't contort code): <what grew>: <old> -> <new> (measured).` A shrunk row is lowered the same way. `test_module_size_ratchet.py` refuses slack.
- Rows at base:

  | File | Lines / row | Where |
  |---|---|---|
  | `UI/Library_Modules/library_conversations_controller.py` | 1800 / 1800 | `Tests/Architecture/test_library_modules_size_ratchet.py:196` |
  | `UI/Library_Modules/library_conversation_reader_controller.py` | 983 / 983 | same file `:195` |
  | `UI/Library_Modules/library_media_controller.py` | 11257 / 11260 (3 slack) | same file `:634` |
  | `UI/Screens/library_screen.py` | `("LibraryScreen", 33648, 1318)` (0/0) | `Tests/Architecture/test_screen_size_ratchet.py:1795` |
  | `Widgets/Console/console_composer_bar.py` | 7253 / 7253 | `Tests/Architecture/test_module_size_ratchet.py:1802` |

- `library_conversation_reader.py`, `library_prompts_canvas.py`, `prompt_variables_dialog.py`, Console `prompts.py`, `library_conversation_reader_state.py`, `prompt_variables.py` have no row (check with `grep -n "<name>" Tests/Architecture/test_*size_ratchet.py` before relying on that).

**ADR-097 (pre-import payload; `backlog/decisions/097-boot-budget-ratchets.md`)**
- Base: 559/559 modules (headroom **0**), 425383/427830 pass LOC (headroom 2447), library route 129443/135111. Planned growth ≈ +450 LOC. Queued PRs (#4085/#4184/#4187 ≈ 900, #4026 up to ≈ 930 net) bring the total near 0 (pre-flight D16): re-run `adrb`/`adr` paired after every rebase.
- Each task runs `adrb` (first task only, recorded in Task 0) and `adr` after its code; quote the census line. **Stop only if `adr` fails a constant.** Never raise a budget constant.
- **A new pre-imported module is a STOP.** The one new module in this plan, `UI/Library_Modules/library_keyboard_focus.py` (Task 7), is imported only inside functions, exactly as PR #4026 imports it.

**CSS (Tasks 6, 7)**
- Edit `tldw_chatbook/css/features/_library.tcss` only (1000/2000 active lines); never hand-edit a generated sheet; run `css` after any `.tcss` change.
- ADR-161: `$ds-*` tokens only, no raw dimension literals. Boot CSS must not grow, and stays **byte-identical**: every token in every new selector, modifier classes included, must be Library-owned (`.library-…`, `#library-…`). `build_css._unit_owner` (`build_css.py:783-818`) keeps any rule with an unowned token (e.g. a bare `-two-columns`) in the boot bundle, whose headroom is ≈313 B (pre-flight D1). The Prompt variables dialog (`components/_agentic_terminal.tcss`, boot bundle) gets **no** new rule: its new Static is unstyled (Task 4).

**Markup (CLAUDE.md, TASK-1513).** `notify()` that interpolates runtime text passes `markup=False`. Tooltips and Button labels that interpolate runtime text wrap it in `escape_markup(...)` (`tldw_chatbook/Utils/input_validation.py`). Every new `Static` passes `markup=False`. Run `mk` in every task that touches a widget or a `notify`.

**Open PRs that overlap (expect rebase conflicts; keep hunks minimal)**
- **#4026** (TASK-45400 P1, LIB-08, other session; now based on dev, head **2c97daa486**, MERGEABLE; its reader, keyboard-focus and media-find hunks are unchanged since ff19df8d13): Find on demand in `library_conversation_reader.py`, a new `UI/Library_Modules/library_keyboard_focus.py`, a `check_action` arm on the screen and a Conversations branch in `library_media_controller.action_library_media_reader_find`. Its reader and media-controller hunks are based on dev's exact blobs (0daef18c9e7, 53f9bbf21be). Task 7 copies them (or, if #4026 has merged by then, rebases onto it and skips the copy); Tasks 2 and 6 must not disturb their context lines (each says which).
- **#4028** (26de7aacee, stacked on #4026): `library_conversations_controller.py` archive plural; the reader's `_status_text` "Loaded …" return (`msg_word`, the line Task 2 prefixes) and "Try again" → "Retry" (inside the row Task 6 rebuilds); Console `prompts.py` `_apply_guarded_prompt_application` (≈30 lines above Task 5's insert lines).
- **#4031** (other session): rewrites ADR-310's checkbox copy in `prompt_variables_dialog.py`. This PR keeps ADR-310's copy (controller ruling); #4031 gets a note only.
- #4030, #4145, #4059, #3636, #4140, #3345, #4103, #4159, #4051, ours #4085/#4184/#4187: screen, ratchet rows, docstrings; rebase-only.

**User Guide.** Update `Docs/User_Guide/library/media-and-conversations.md`, `Docs/User_Guide/library/prompts.md`, `Docs/User_Guide/console/chat-basics.md` and `Docs/User_Guide/console/context-and-rag.md` where a task changes behaviour (each task names its lines). No "Verified against" stamps.

### Rulings this plan carries

**Owner answers (binding, 2026-12-13)**
- **O1 (L-26 "before Apply").** Hint + receipt. ADR-310's direct path for a variable-free User-only Prompt stays. The Prompts editor shows an authoring hint for `{{name}}`; Console shows a post-insert receipt that states how many placeholders were left unfilled and that the composer shows them; it names no variable (controller ruling 2026-12-13, PF1). AC#4 is reworded (pre-step).
- **O2 (L-26 chip).** All three entry points (`/prompt`, the picker, Library "Use in Console") insert literal text up to a cap, the chip above it. **This partly reverses the paste-semantics presentation of prompt inserts**: Task 12's `insert_text_as_paste` contract ("must behave exactly like a user pasting", `console_composer_bar.py:5480-5493`), described in TASK-33622.1's test docstring (`test_console_composer_token_enter.py:3-4`) and exercised by its and `test_console_composer_token_expand_key.py`'s `prompt` flows. TASK-33622.1's own ruling, Enter always sends (owner 2026-10-30), is unchanged. Task 5 updates both tests, ADR-310 (a presentation-only amendment) and the Console User Guide.
- **O3 (L-31).** All cuts approved: Find on demand, drop the heading, one-line status and reason, one wrapping action row, drop "Link to workspace", one margin. Reason copy: "Adds it to this workspace first — you can undo." PR #4026 overlap handled as polish-3b did (non-overlapping slices first, the overlapping slice last, byte-compatible, rebase notes).

**Controller rulings (binding)**
- **C1 (L-09).** Hybrid: when a settled filter drops the loaded conversation, load the first match if there is one; with none, keep the transcript under "Not in current results" with every action disabled. Update `media-and-conversations.md:613`.
- **C2 (naming).** Keep ADR-310's checkbox copy; add a separate "Instructions not applied" line. #4031 gets a note only.
- **C3 (dossier's controller-decidable list), decided here:**
  - *Dialog title from the Console entry points:* one state-based title for all three: the dialog is shared, so "Use prompt in Console" when the active plan has no variables, else "Prompt variables".
  - *Order of the escape notice and the Instructions line:* the Instructions line sits directly under the System checkbox row it explains; the escape notice sits in the status line above the actions, where blocking reasons ("Select a lane to apply", the limit copy) still take precedence.
  - *"Not in current results" in the status or a tooltip:* both. It leads the reader's status line (visible) and is the sentence on every disabled action's tooltip and the `c` key's toast.
  - *Undo the link on a staging failure, or check-then-link:* both. Every refusal that does not need the link runs first (freshness, the in-results fence, the payload, an opener exists); then link; then the item-eligibility check and the stage; a refusal after the link (eligibility, or the opener returning `False`) takes back the link **this press inserted**, directly, not through the visible-receipt "Undo link" path (pre-flight D8; nothing is taken back when the membership already existed). `None` from the opener counts as staged (a caller that does not report: TASK-34000.24's Media/RAG precedent, `app_destinations.open_chat_with_handoff` docstring).

**Planner rulings (flagged to the coordinator)**
- **R1, the L-09 trigger.** Decided by one pure function per page apply: no loaded conversation → keep; the loaded id is on the result page → clear; the applied query is empty (filter cleared) → clear; a *new* non-empty query (it differs from the last applied one) with the loaded id off its page → first match (matches) or outside (none); otherwise (a page turn inside the same filter) → keep. A pending deep link (`_pending_library_source_open` for conversations) skips the rule. Page turns without a filter keep today's behaviour. The flag resets only when the reader selects a *different* conversation (PF5). An Active/Archived/All scope switch is not covered (pre-flight D11; follow-up).
- **R2, a separate fence.** `ConversationReaderState.outside_results` plus a new property `loaded_actions_in_results` (= `loaded_actions_eligible and not outside_results`). `loaded_actions_eligible` keeps its meaning, because `library_conversation_reader_freshness.py` (4 sites) uses it as the load fence; folding the flag in would make the freshness check reload the hidden conversation and wipe the flag. Action gates (Resume, Use as source, Archive/Restore, Undo link, the link, `c`, the footer chip via `_library_conversation_handoff_ready`) switch to the new property; Find navigation keeps the old one (reading is not acting).
- **R3, the first match does not take the stage or focus.** It loads through `_start_library_conversation_reader_selection(first_id, hand_stage=False)`, so a filter typed while the list holds the narrow stage leaves the list on stage and focus in the filter (TASK-38981's hand-off is for a row the user picks).
- **R4, side-effect-free payload.** `_selected_conversation_handoff_payload` reads the reader's loaded id and `_conversation_reader_record(loaded_id)`; it never calls `_ensure_selected_conversation_id`. A loaded conversation that is not on the current page still refuses ("Select a conversation before using it in Console.", as on dev) but now before any link (follow-up filed: build the payload from the reader's retained metadata).
- **R5, one receipt fact (PF1).** `PromptVariableApplication` gains only `instructions_left_out: bool` (the Prompt had a System lane this application does not apply), as one more of the "lane flags" ADR-310 already lists among an application's contents (ADR-310 l.104), so ADR-310's receipt text does not change. Console derives the placeholder count itself from the inserted User text (the number of unique valid `{name}` placeholders, `compile_prompt_variables(user_text=payload).variables`) and names none of them. `test_prompt_application_contains_only_the_guarded_final_payload` adds the one field.
- **R6, what counts as `{{name}}` (editor hint and dialog notice).** `{{` + a valid variable name + `}` or `}}` (`{{notes}}`, `{{notes}`). JSON-shaped `{{"key": …}}` and `{{ name }}` are not flagged; `{{{name}}}` is a variable inside literal braces, not flagged. (The receipt counts placeholder-shaped spans in the *inserted* text instead, R5.)
- **R7, the cap (O2).** Literal when the payload has at most **6 lines and 400 characters**. The cap is *sized so* a typical prompt plus a typed question fits the composer's `MAX_DRAFT_ROWS = 8` rows (`console_composer_bar.py:696`) without scrolling; it bounds lines and characters separately, so it does not guarantee that (5 short lines plus one 370-character line wrap to ≈11 rows, the composer's content width at 80 columns is below 80, and an append lands under an existing draft). Above the cap the existing paste rule applies unchanged (collapsed above `paste_collapse_threshold`, never when collapsing is off), so nothing that is literal on dev becomes a chip. A literal insert keeps its paste provenance (`origin="paste"`), so it is never parsed as a command (pre-flight D14).
- **R8, the editor hint** lives in Basic mode under the Message template lane, reads both lanes, and updates as the user types. The Advanced block editor is out of scope (follow-up).
- **R9, the rail remedy copy** "Link it from the conversation's header" (`library_screen.py:14980`) stays: the header's "Use as source" still links first and says so before the press. Changing it would add two RecoveryRequired test files (`test_library_crit9_rail.py`, `test_library_crit10_notes_details.py`) and `Docs/User_Guide/library.md:495`; follow-up filed.
- **R10, one wrapping action row.** Textual has no wrapping layout. The reader measures its displayed action labels (`cell_len(label) + 2` for a compact button) against its content width: one row when they fit, a two-column grid (class `library-conversation-actions-two-col`) next, one per row (`library-conversation-actions-stacked`) last. The classes carry the `library-` prefix so the splitter moves their rules out of the boot bundle (PF2). Precedent: `ConsolePromptsModal.-narrow .console-mixins-actions` in `_console_prompts.tcss`.
- **R11, the reason line.** "Adds it to this workspace first — you can undo." for a link-resolvable block; it stays the same sentence as the "Use as source" tooltip (task-32101's one-sentence rule). Blocks a link cannot resolve keep their own sentences. The line sits directly under the action row (it no longer says "Pressing this", so its position is the row, not one button).
- **R12, #4026 byte-compatibility.** Task 7's reader hunks are #4026's hunks (identical at ff19df8d13 and 2c97daa486), applied with `git apply`; if #4026 merges first, Task 7 rebases onto it and skips the copy (PF6). The ctrl+f wiring creates `library_keyboard_focus.py` with only #4026's two functions (byte-identical bodies), and the screen arm and media-controller branch use #4026's import lines. The media-controller hunk keeps the method's docstring (#4026 deletes it). Rebase notes in the final checklist.
- **R13, the status line** is one row with an ellipsis; its tooltip carries the full text (`escape_markup`). "Not in current results" leads it.
- **R14, AC#5 is reworded with AC#4** (owner O2): its chip clause gains the cap. AC#2 and AC#7 are reworded to the link-then-take-back order (PF5).
- **R15, three Console nodes become false or vacuous and are not edited.** `test_console_command_composer.py::test_console_prompt_command_large_user_prompt_collapses_to_paste_token` and `::test_console_consumes_pending_prompt_insert_large_body_appends_as_collapsed_token` insert 200 characters and expect a chip; its `mutate_then_raise(text)` fake (`:2470`) will receive `literal=` and raise a TypeError *before* mutating, so its rollback test passes vacuously (pre-flight D6). All die at setup on dev (RecoveryRequired, measured 2026-12-13), the light lane never selects the file, and editing it would run it whole (51 RR + 4 non-marker reds). Task 5 pins the over-cap chip for both destinations in the new file; the final checklist files the exact edits (`"y" * 200` → `"y" * 401`, `"z" * 200` → `"z" * 401`, `mutate_then_raise(text, **kwargs)` forwarding `**kwargs`) as a follow-up.
- **R16, the Prompts pager** takes `classes="library-source-pager"` only, not `library-source-pager-status` on its two Statics (`#library-prompts-page-status` carries boundary reasons that may need two rows).
- **R17, `test_prompt_variables_dialog.py` stays untouched.** Editing it would drag `test_library_crit8_polish_media.py` (one non-marker Media red). The dialog pins go into the new `test_prompt_insertion_feedback.py`, importing its harness.

**Pre-flight rulings 2026-12-13** (controller, from `scratch/preflight-4a.md`; binding, and the tasks below already carry them)
- **PF1 (§0, R-A): the receipt counts, it names nothing.** Drop `literal_brace_names`, ADR-310 amendment part 1 and both fast-path edits (Library and Console); Task 4 leaves the screen alone. Console counts the unique valid `{name}` placeholders in the inserted User text: "Prompt inserted · 2 placeholders were left unfilled — they're shown in the composer". The only new application field is `instructions_left_out`, an ADR-310 "lane flag". "Use original placeholders" gets the count receipt too (it is truthful).
- **PF2 (D1, R-B): library-prefixed modifiers.** Task 6's grid classes are `library-conversation-actions-two-col` and `library-conversation-actions-stacked`; the boot bundle stays byte-identical (proved with `test_boot_css_byte_budget.py` and the boot census line, base vs head).
- **PF3 (D2, D3, D12, R-C): no stale widgets, no read-before-settle.** Task 2 re-queries `#library-conversations-filter` after every settle (the canvas recomposes on each page apply). Task 4's second `_open_prompt_editor` waits for the new prompt's detail. Every assert on state, geometry or paint that the code reaches asynchronously is a `_wait_for_condition` on the asserted fact (Tasks 1, 2, 5, 6, 7).
- **PF4 (D5, D6, R-D): 17 test files.** Task 5 re-pins `test_console_composer_token_expand_key.py` (its 138-character `/prompt` body would lose its token, first visible in nightly). `test_console_command_composer.py` stays a follow-up (R15) with three nodes.
- **PF5 (D7, D8, D9, R-E).** `outside_results` resets only when the reader selects a different conversation id (a freshness reload of the same hidden id keeps it). Task 3 takes back the link this press inserted directly, without the visible-receipt gate. AC#2 and AC#7 are reworded to "keeps a link only when staging succeeds; a refusal takes it back" by editing the AC lines directly (pre-step).
- **PF6 (R-F): #4026.** At 2c97daa486 its hunks are byte-safe for `git apply`. If it merges before Task 7, rebase onto it and skip the copy.
- **PF7 (anchor 2).** The composer's switch is `composer.collapse_large_pastes` (setter, `console_composer_bar.py:841`); `collapse_large_pastes_enabled` is a read-only property.
- **PF8 (D10).** Task 5 rewords the `insert_text_as_paste` and `_console_command_insert_prompt` docstrings for the cap.
- **PF9 (D14).** Under-cap insert tests assert `composer.has_paste_segments()` (paste provenance kept, so never a command).
- **PF10 (D4).** Task 6 also re-pins crit8 `test_blocked_state_paints_the_action_name_once`.
- **PF11 (D11, D13, D15, D16).** Follow-up for the scope switch; rebase notes for #4028's `_status_text`/"Retry" lines and `library_keyboard_focus.py`'s add/add; paired `adrb`/`adr` after every rebase.

## Review Focus

Input classes the spec implies but no AC names, most likely to bite first. Each has a test in its owning task.

1. **A filter typed while the list holds the narrow stage (80x24)** (L-09, Task 2). The first match loads behind the list; the list keeps the stage and the filter keeps focus, with no focus write into the reader. Pinned by `test_a_filter_that_drops_the_loaded_conversation_loads_its_first_match[80x24]`.
2. **A stage that is refused after the link, versus one that does not report** (L-09, Task 3). An opener returning `False` takes back the link this press inserted (even while a block hides the receipt) and nothing it did not insert; an opener returning `None` (every existing Pilot stub) keeps both link and receipt. Pinned by `test_a_refused_stage_takes_back_the_link_it_wrote`, `test_take_back_removes_only_what_this_press_inserted` and crit10's `test_use_as_source_links_an_unlinked_conversation_and_proceeds` (guard, run in Task 3).
3. **Clearing the filter after "Not in current results"** (L-09, Task 2). The flag clears, the status loses the prefix and Resume is enabled again without re-picking a row. Pinned in `test_a_filter_with_no_match_keeps_the_transcript_and_acts_on_nothing`.
4. **JSON escapes and `{{{name}}}`** (L-26, Tasks 4 and 5). `{{"key": "value"}}` and `{{{name}}}` raise no notice or hint, and their inserted text counts 0 placeholders; `{{name}` raises both and counts 1. `{{{name}}}` rendered with a value X inserts `{X}`, which the receipt counts as a placeholder only when X is itself a valid name. Pinned by `test_escaped_variable_names_follow_the_adr_310_lexer` (Task 4) and `test_the_receipt_counts_placeholder_shaped_spans_only` (Task 5).
5. **A prompt insert at the cap boundary, and the collapse switch** (L-26, Task 5). 400 characters / 6 lines are literal; 401 characters collapse; 7 short lines stay literal (under the paste threshold, as on dev); with `composer.collapse_large_pastes = False` nothing collapses. Pinned by `test_prompt_insert_fits_literal_is_six_lines_and_400_characters` and `test_a_prompt_over_the_cap_still_collapses[...]`.
6. **A conversation title with markup characters in the one-line status tooltip** (L-31, Task 6). `[b]Release[/b] notes [/]` renders literally and the tooltip parses back to the full status. Pinned by `test_the_status_tooltip_carries_a_markup_shaped_title_literally`.

---

## File map

| File | Responsibility | Tasks |
|---|---|---|
| `tldw_chatbook/Library/library_conversation_reader_state.py` | `outside_results`, `loaded_actions_in_results`, `conversation_filter_settle`, `project_conversation_outside_results`, the outside copy | 2 |
| `tldw_chatbook/UI/Library_Modules/library_conversations_controller.py` | filter-settle application; Archive/Resume fences; check-then-link-then-stage | 2, 3 |
| `tldw_chatbook/UI/Library_Modules/library_conversation_reader_controller.py` | `hand_stage` keyword; flag reset on bootstrap | 2 |
| `tldw_chatbook/Widgets/Library/library_conversation_reader.py` | action gates and outside status (2); header density (6); Find on demand (7, #4026's hunks) | 2, 6, 7 |
| `tldw_chatbook/UI/Screens/library_screen.py` | fences (2); Use-as-source orchestration, the link-and-take-back helper, payload (3); drop the Link handler (6); ctrl+f arm (7) | 2, 3, 6, 7 |
| `tldw_chatbook/Widgets/Library/library_prompts_canvas.py` | pager class (1); `{{name}}` hint (4) | 1, 4 |
| `tldw_chatbook/Prompt_Management/prompt_variables.py` | escapes, the `instructions_left_out` lane flag, notice/hint/receipt copy (4); literal cap (5) | 4, 5 |
| `tldw_chatbook/Widgets/Console/prompt_variables_dialog.py` | title, escape notice, Instructions line, the lane flag | 4 |
| `tldw_chatbook/UI/Console_Modules/prompts.py` | receipt notify (count from the inserted text); literal-under-cap insert; the cap in docstrings | 5 |
| `tldw_chatbook/Widgets/Console/console_composer_bar.py` | `literal=` keyword on the two paste entry points | 5 |
| `tldw_chatbook/UI/Library_Modules/library_media_controller.py`, `library_keyboard_focus.py` (new) | ctrl+f routing on Conversations (#4026's) | 7 |
| `tldw_chatbook/css/features/_library.tcss` + generated `screen_agentic_library.tcss` | action row, reason, status, margins | 6 |
| `backlog/decisions/310-prompt-variable-grammar-and-guarded-insertion.md` | dated presentation-only amendment (the literal cap) | 5 |
| User Guide pages | behaviour text | 2, 3, 4, 5, 6, 7 |

---

## Before Task 0 (coordinator)

- [ ] **Put the task in progress, point it at this plan, and reword AC#2, AC#4, AC#5 and AC#7** (owner O1, O2; controller PF1, PF5). The CLI sets only status and plan. The four AC lines are edited **directly in the task file** (in place, numbering and checkboxes kept), never with `--ac`/`--remove-ac`. Read `backlog/docs/lessons-backlog-hygiene.md` ("`backlog task edit --ac` RENAMES the file") first.

  ```zsh
  T="backlog/tasks/task-34000.35 - Library-Conversations-and-Prompts-act-on-the-listed-item-give-content-room-explain-prompt.md"
  cd $W && backlog task edit 34000.35 -s "In Progress" -a @claude \
    --plan "Executed from .superpowers/sdd/2026-12-13-task-34000-polish-4/scratch/plan-4a-conversations-prompts.md: T0 markers + baselines; T1 L-32 pager; T2 L-09 filter-settle + action fence; T3 L-09 link after preflight, take back on refusal; T4 L-26 dialog/editor + Instructions lane flag; T5 L-26 Console count receipt + literal cap; T6 L-31 header density; T7 L-31 Find on demand (PR #4026's hunks, last)."
  git status --short backlog/tasks      # an "R"/"D"+"??" pair means the CLI renamed it: mv the new file back to "$T"
  ```

  Then replace these four lines of `$T` (between `<!-- AC:BEGIN -->` and `<!-- AC:END -->`), each whole line exactly:

  - `- [ ] #2 (L-09) 'Use as source' writes a workspace link only when staging succeeds. A refused hand-off leaves no '✓ linked' line and no new workspace membership.` →
    `- [ ] #2 (L-09) 'Use as source' keeps a workspace link only when staging succeeds: every refusal that does not need the link runs before the link is written, and a refusal after it takes back the link that press inserted. A refused hand-off leaves no '✓ linked' line and no new workspace membership. (Reworded 2026-12-13 per controller ruling: link, then take back on refusal.)`
  - `- [ ] #4 (L-26) Before Apply, using a prompt …` (the whole line) →
    `- [ ] #4 (L-26) The prompt editor shows an authoring hint while a lane contains '{{name}}', saying it is inserted as the literal text '{name}'. When the shared dialog opens for such a prompt it says '{{name}} will be inserted as {name}' before Apply, and it is titled 'Use prompt in Console' when the prompt has no variables. A variable-free User-only prompt keeps ADR-310's direct insertion path; its post-insert receipt says how many placeholders were left unfilled and that the composer shows them, and names no variable (ADR-310: no variable content in notifications). (Reworded 2026-12-13 per owner ruling: hint + receipt; ADR-310's direct path is kept.)`
  - `- [ ] #5 (L-26) When a prompt has Instructions …` (the whole line) →
    `- [ ] #5 (L-26) When a prompt has Instructions that are not applied, the dialog and the post-insert receipt both say so in words that use the name 'Instructions'. An inserted prompt of up to 6 lines and 400 characters is visible in the composer as text, without expanding a pasted-text chip; a longer one still collapses into the chip. The ADR-310 grammar, checkbox copy and default are unchanged. (Chip clause reworded 2026-12-13 per owner ruling: literal text up to a size cap at every entry point, the chip above it.)`
  - `- [ ] #7 Regression tests (Pilot or unit) …` (the whole line) →
    `- [ ] #7 Regression tests (Pilot or unit) fail on 2d34cbf80d and pass after the fix. They pin: the hidden-conversation action gate and that a link is kept only when staging succeeds (L-09), the first-message row at 120x36 (L-31), the '{{name}}' notice and 'Instructions not applied' line (L-26), and the Prompts pager height (L-32). (Reworded 2026-12-13 per controller ruling: link, then take back on refusal.)`

  ```zsh
  git status --short backlog/tasks      # one "M" on "$T", nothing else
  git diff -- backlog/tasks             # status/assignee/plan, and exactly lines #2, #4, #5, #7 changed; #1, #3, #6, #8 untouched
  git add "$T"
  git commit -m "docs(backlog): start TASK-34000.35; reword AC#2, #4, #5, #7 per rulings

  Owner 2026-12-13: L-26 'before Apply' is met by an editor hint plus a
  post-insert receipt that counts what was left unfilled (ADR-310's direct
  path stays), and prompt inserts are literal up to a size cap with the
  chip above it. Controller 2026-12-13: Use as source links after every
  refusal that needs no link, and takes the link back if the stage refuses.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 0: S0, a CI-green test ground, plus baselines

Test-only. Tasks 2–7 edit `test_library_crit10_layout.py`, `test_library_crit8_conversation_handoff.py`, `test_library_conversations_continuity.py` and `test_library_prompt_console_journeys.py`; none carries a module marker and each dies at setup CI-shaped (`RecoveryRequired: raw_source_selection_changed`; dossier §4: 24/28, 10/16, 10/10, 7/7). Editing crit10 makes the light job run its importers `test_library_notes_wave_editor_keys.py` (36 failed / 45 CI-shaped, measured 2026-12-13) and `test_library_notes_riders_r_editor.py` (6/8). With the forced marker all six pass except one stale non-marker red in `wave_editor_keys`: `test_preview_title_css_class_is_no_longer_dead` reads its selector from `css/components/_agentic_terminal.tcss`, but the rule now lives in `css/features/_library.tcss:1217`. This task marks the six and fixes that path, so the PR inherits no reds.

**Files:**
- Modify (marker block after the last top-level import): the six files in the budget table's Task 0 row.
- Modify: `Tests/UI/test_library_notes_wave_editor_keys.py` (`test_preview_title_css_class_is_no_longer_dead`, the `css_source` path only).

**Interfaces:**
- Produces: the six files green under `tl`; `$S/adr-base.txt`; `$S/base-conv-reds.txt`, `$S/base-prompt-reds.txt` (forced-marker reds on base, by id); `$S/base-shell-conv-reds.txt`, `$S/base-shell-prompt-reds.txt` (the `test_library_shell.py` slices on base).

- [ ] **Step 1: ADR-097 baseline**

  ```zsh
  adrb | tee $S/adr-base.txt
  ```
  Expected: one `PREIMPORT PAYLOAD CENSUS` line (559/559 modules, 425383/427830 LOC) and `1 passed`. Quote it.

- [ ] **Step 2: Confirm the drag sets**

  ```zsh
  cd $W && $PY -c "
  import sys; from pathlib import Path; sys.path.insert(0,'scripts/ci'); import tier_policy as t
  for f in ['Tests/UI/test_library_crit10_layout.py','Tests/UI/test_library_crit8_conversation_handoff.py','Tests/UI/test_library_conversations_continuity.py','Tests/UI/test_library_prompt_console_journeys.py','Tests/UI/test_library_conversation_reader.py']:
      r=t.select_changes([('M',f)], Path.cwd()); print(f, [x for x in r['targets'] if x.startswith('Tests/UI')], r.get('broad'))"
  ```
  Expected: crit10 lists itself, `test_library_notes_riders_r_editor.py` and `test_library_notes_wave_editor_keys.py`; each other file lists only itself (`test_library_conversation_reader.py` adds a broad note naming `test_library_adaptive_reader_closeout.py`). A longer list: add the extra file to Steps 3–6 and report it.

- [ ] **Step 3: Run the six CI-shaped, untouched**

  ```zsh
  G0=(Tests/UI/test_library_crit10_layout.py Tests/UI/test_library_notes_wave_editor_keys.py Tests/UI/test_library_notes_riders_r_editor.py Tests/UI/test_library_crit8_conversation_handoff.py Tests/UI/test_library_conversations_continuity.py Tests/UI/test_library_prompt_console_journeys.py)
  tl $G0 2>&1 | tee $S/s0-plain.txt | grep -E "^==|passed|failed|error" ; grep -c "raw_source_selection_changed" $S/s0-plain.txt
  ```
  Record each file's counts. A file already green gets no marker.

- [ ] **Step 4: Look behind the setup errors**

  ```zsh
  tw $G0
  ```
  Expected: everything passes except `test_library_notes_wave_editor_keys.py::test_preview_title_css_class_is_no_longer_dead` (`AssertionError: assert '#library-shell-grid.library-notes-compact #library-note-preview-region .destination-section' in '/* ====…COMPONENTS: Agentic Terminal chrome…`). Any other red: stop and report (lesson TASK-41772: `operation_provenance_invalid` is a held transaction, not a marker).

- [ ] **Step 5: Mark each file that died in Step 3**

  `grep -n pytestmark <file>` first (none has one). Insert after the last top-level import:

  ```python
  # TASK-34000.35 S0: this file boots the real app, which reads the selected
  # profile's config. Under the per-test sandbox that read raises
  # RecoveryRequired("raw_source_selection_changed") before any test body runs,
  # and polish-4a edits this file (or a file it imports), so the light job runs
  # it whole. The shared bootstrap profile is the route mounted Library suites
  # take; the conftest restores that profile's config after every test.
  pytestmark = [pytest.mark.bootstrap_profile]
  ```

  All six already `import pytest`.

- [ ] **Step 6: Fix the stale CSS-source path**

  In `test_preview_title_css_class_is_no_longer_dead`, change only `"tldw_chatbook/css/components/_agentic_terminal.tcss"` to `"tldw_chatbook/css/features/_library.tcss"`, and add one docstring line: `TASK-34000.35 S0: the grouped rule moved to the Library feature sheet (features/_library.tcss); the pin follows it.` Mutation control: point it back and read the same AssertionError as Step 4.

- [ ] **Step 7: Prove them green CI-shaped, twice**

  ```zsh
  for i in 1 2; do tl $G0; done
  ```
  Expected: every file `N passed`, zero failed/errors, the same N both times.

- [ ] **Step 8: Record the base family snapshots (diagnosis)**

  ```zsh
  twb $CONV_FAM --junitxml=$S/base-conv.xml >/dev/null 2>&1; reds $S/base-conv.xml > $S/base-conv-reds.txt; wc -l < $S/base-conv-reds.txt
  twb $PROMPT_FAM --junitxml=$S/base-prompt.xml >/dev/null 2>&1; reds $S/base-prompt.xml > $S/base-prompt-reds.txt; wc -l < $S/base-prompt-reds.txt
  tb Tests/UI/test_library_shell.py -k "conversation" --junitxml=$S/base-shell-conv.xml >/dev/null 2>&1; reds $S/base-shell-conv.xml > $S/base-shell-conv-reds.txt
  tb Tests/UI/test_library_shell.py -k "prompt" --junitxml=$S/base-shell-prompt.xml >/dev/null 2>&1; reds $S/base-shell-prompt.xml > $S/base-shell-prompt-reds.txt
  ```
  Quote the four counts. Expected for the prompt family: about 19 in `test_library_prompts_canvas.py`, 3 in `test_console_prompts_controller.py`, 7 in `test_console_composer_collapse.py`, 4 in `test_console_command_composer.py` (dossier §4).

- [ ] **Step 9: Commit (only the files you marked)**

  ```zsh
  cd $W && git add <each marked file>
  git commit -m "test(library): run the Conversations/Prompts edit set on the bootstrap profile

  TASK-34000.35 S0: polish-4a edits crit10, crit8, the Conversations
  continuity file and the Prompt journeys; the light job runs each changed
  file plus its importers whole, and crit10 drags two Notes files. All six
  died at setup with RecoveryRequired (raw_source_selection_changed);
  marked, and the Notes preview-title pin reads the sheet its rule moved to.
  Green CI-shaped twice.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```
  `tcount`: expected 6.

---

## Task 1: L-32, the Prompts list reaches a content-height pager (AC#6)

Dossier §1 L-32 and §3. `#library-prompts-pager` is a bare `Vertical` (`library_prompts_canvas.py:1226`, inside `_compose_pager`): Textual's default `1fr` makes it split the pane with `VerticalScroll#library-prompts-list` (`:1149`). Skills, Media and Conversations use `.library-source-pager` (`css/features/_library.tcss:345-351`, `height: auto`). No CSS changes, so no bundle rebuild.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_prompts_canvas.py` (`_compose_pager`, the `with Vertical(id="library-prompts-pager"):` line)
- Create: `Tests/UI/test_library_prompts_room_and_hint.py`

**Interfaces:**
- Produces: the new file and its helper `_prompts_host(tmp_path, prompts) -> tuple[db, list[int], host]` (Task 4 appends to the file and reuses the helper).

- [ ] **Step 1: Write the RED**

  ```python
  """TASK-34000.35: the Prompts list gets the room (L-32) and the editor
  explains double braces (L-26).

  Real PromptsDatabase + PromptScopeService, the real LibraryScreen under the
  production stylesheet, on the shared bootstrap profile.
  """

  from __future__ import annotations

  import pytest

  from Tests.UI.test_library_prompts_canvas import (
      _open_prompts_list,
      _real_prompt_scope_service,
      _wire_empty_non_prompt_services,
  )
  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _build_test_app,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]


  def _prompts_host(tmp_path, prompts):
      """``prompts``: (name, details, system, user) tuples, added in order."""
      db, service = _real_prompt_scope_service(tmp_path)
      ids = []
      for name, details, system, user in prompts:
          prompt_id, _, _ = db.add_prompt(
              name=name, author="", details=details,
              system_prompt=system, user_prompt=user,
          )
          ids.append(prompt_id)
      app = _build_test_app()
      _wire_empty_non_prompt_services(app)
      app.prompt_scope_service = service
      return db, ids, LibraryProductionCSSHarness(app)


  def _ten_prompts():
      return [
          (f"Prompt {i:02d}", f"Detail line for prompt {i}", "", f"Do task {i}.")
          for i in range(1, 11)
      ]


  @pytest.mark.parametrize(
      ("size", "visible_on_2d34cbf80d"),
      [((160, 45), 5), ((120, 36), 3)],
      ids=["160x45", "120x36"],
  )
  async def test_the_prompts_pager_is_content_height_and_the_list_reaches_it(
      tmp_path, size, visible_on_2d34cbf80d
  ):
      """AC#6 (L-32). RED on 5f89b829c1: the pager is 12 rows at 160x45 and 7 at
      120x36 for 2 rows of content (a 10-row / 5-row blank band), and only 4 /
      2 prompts are whole."""
      _db, _ids, host = _prompts_host(tmp_path, _ten_prompts())
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_prompts_list(screen, pilot)
          await _wait_for_selector(screen, pilot, "#library-prompts-pager")
          await _wait_for_condition(
              pilot,
              lambda: len(screen.query(".library-prompt-row")) == 10,
              message=lambda: f"rows: {len(screen.query('.library-prompt-row'))}",
          )
          def geometry() -> tuple:
              listing = screen.query_one("#library-prompts-list")
              pager = screen.query_one("#library-prompts-pager")
              content = sum(c.outer_size.height for c in pager.children if c.display)
              whole = [
                  row for row in screen.query(".library-prompt-row")
                  if row.region.height == row.outer_size.height
                  and listing.region.contains_region(row.region)
              ]
              return pager.region.height, content, pager.region.y, listing.region.bottom, len(whole)

          def settled() -> bool:
              pager_h, content, pager_y, list_bottom, whole = geometry()
              return (
                  pager_h == content
                  and pager_y == list_bottom
                  and whole > visible_on_2d34cbf80d
              )

          # PF3: geometry settles after layout, so wait on the asserted fact.
          await _wait_for_condition(
              pilot, settled,
              message=lambda: "(pager rows, content rows, pager y, list bottom, whole rows) = "
              f"{geometry()}",
          )
  ```

- [ ] **Step 2: Run the RED and read the reason**

  `t Tests/UI/test_library_prompts_room_and_hint.py` — expected FAIL at the `settled` wait, the message naming `(12, 2, …)` at 160x45 and `(7, 2, …)` at 120x36 (pager rows vs content rows; 4 / 2 whole rows). A timeout before the row-count wait is a test bug: fix the test.

- [ ] **Step 3: Fix** — `with Vertical(id="library-prompts-pager", classes="library-source-pager"):` with a comment `# TASK-34000.35 (L-32): content height, like Skills/Media/Conversations; the list takes the rest.` Do not add `library-source-pager-status` to the Statics (R16).

- [ ] **Step 4: Green, mutation, neighbours**
  - `tl Tests/UI/test_library_prompts_room_and_hint.py` → 2 passed. Quote the whole-row counts (expected ≥ 7 at 160x45, 4 at 120x36; the 120x36 margin is one row, dossier §2).
  - Mutation: drop the `classes=` argument → both nodes fail at the `settled` wait. Restore with Edit.
  - `tw Tests/UI/test_library_prompts_canvas.py --junitxml=$S/t1-pc.xml; reds $S/t1-pc.xml | comm -13 <(grep test_library_prompts_canvas $S/base-prompt-reds.txt) -` → expected empty (no new reds; the `[100x30]` pager-state reds are shared with base).
  - `tn Tests/UI/test_library_shell.py -k "prompt" --junitxml=$S/t1-shell.xml; reds $S/t1-shell.xml | comm -13 $S/base-shell-prompt-reds.txt -` → expected empty.
  - `mk` → 0. `adr` → passes; quote.
  - `tcount` → 7.

- [ ] **Step 5: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_prompts_canvas.py Tests/UI/test_library_prompts_room_and_hint.py
  git commit -m "fix(library-prompts): the pager takes its content height and the list the rest

  TASK-34000.35 L-32: #library-prompts-pager was a bare Vertical (1fr), so it
  split the pane with the list and left a 10-row blank band at 160x45. It now
  carries .library-source-pager like the other Library sources.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 2: L-09, a filter that hides the loaded conversation never acts on it (AC#1)

Dossier §1 L-09 and §3. The filter submit (`library_conversations_controller.py:1434-1446`) only requests page 1. On apply, `_adopt_library_conversation_state_selection` (`:784-802`) refuses to move the selection while the reader holds a conversation, and `loaded_actions_eligible` (`library_conversation_reader_state.py:80-93`) has no "in the current results" term, so Resume, `c` (`library_screen.py` `action_library_conversation_open_console`, gate `_library_conversation_handoff_ready`), Archive and Use as source stay live on the hidden conversation. Rulings C1, R1, R2, R3.

**Files:**
- Modify: `tldw_chatbook/Library/library_conversation_reader_state.py` (field, property, two functions, two constants; `select_conversation` resets the flag only for a different id, PF5)
- Modify: `tldw_chatbook/UI/Library_Modules/library_conversations_controller.py` (`_load_library_conversation_page`: capture the previous query before `self._library_conversation_query = normalized_query`; apply the settle after `_adopt_library_conversation_state_selection(...)`; Archive `handle_library_conversation_archive_action` and `resume_selected_conversation` fences; the `start_reader_selection` annotation `Callable[[str], None]` → `Callable[..., None]`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_conversation_reader_controller.py` (`_start_library_conversation_reader_selection`)
- Modify: `tldw_chatbook/Widgets/Library/library_conversation_reader.py` (`_open_console_disabled_tooltip`, `library_conversation_link_would_unblock`, `_actions_enabled`, the open-console/archive/restore `disabled` lines in `compose` and `sync_state`, Undo `disabled` in both, `_status_text`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (bodies only: `_library_conversation_handoff_ready`, `_undo_selected_conversation_workspace_link`, `_link_selected_conversation_to_workspace` — `loaded_actions_eligible` → `loaded_actions_in_results`; zero net lines)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (the `library_conversations_controller.py` and `library_conversation_reader_controller.py` rows)
- Test: `Tests/Library/test_library_conversation_reader_state.py` (append); Create `Tests/UI/test_library_conversations_listed_item_and_room.py`
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (the "The reader stays in step with Console." paragraph near `:613`)

**#4026 context to keep intact in `library_conversation_reader.py`** (Task 7 applies #4026's hunks with `git apply`): do not edit the three lines after `self._pending_find_navigation_index: int | None = None` in `__init__`, the `status.update(self._status_text())` … `find.value = state.find_query` lines, the `find_navigation.display = state.mode == "read"` line, or the `self._message_sync_generation += 1` / `self.call_later(self._sync_messages, …)` pair at the end of `sync_state`. Put new `sync_state` lines after `retry.display = …`.

**Interfaces:**
- Produces (in `library_conversation_reader_state.py`):
  - `ConversationReaderState.outside_results: bool = False` (last field)
  - property `ConversationReaderState.loaded_actions_in_results -> bool` = `self.loaded_actions_eligible and not self.outside_results`
  - `CONVERSATION_OUTSIDE_RESULTS_LABEL = "Not in current results"`
  - `CONVERSATION_OUTSIDE_RESULTS_SENTENCE = "Not in current results. Clear the filter or pick a listed conversation to act on it."`
  - `ConversationFilterSettle = Literal["keep", "first_match", "outside", "clear"]`
  - `conversation_filter_settle(*, loaded_id: str | None, previous_query: str, applied_query: str, page_ids: Sequence[str]) -> ConversationFilterSettle`
  - `project_conversation_outside_results(state: ConversationReaderState, *, outside: bool) -> ConversationReaderState` (returns `state` unchanged when `state.loaded_id` is None or the flag already has that value)
- Produces (reader controller): `_start_library_conversation_reader_selection(self, conversation_id: str, *, hand_stage: bool = True) -> None`
- Produces (test file): helpers `_golden_conversations()`, `_host(records=None, *, workspace=True) -> tuple[app, host]`, `_wait_loaded(screen, pilot, conversation_id="chat-00")`, `_record_focus_writes`, `_terminal_click`, `_focus`, `_filter(screen) -> Input` (always re-queries; the canvas recomposes on each page apply), `_focused_on_filter(screen) -> bool`, `_open_filter(screen, pilot) -> None`, `_submit_filter(screen, pilot, query) -> None`, `_memberships`, `_status`, `_painted_region` (Tasks 3, 6, 7 reuse them).

- [ ] **Step 1: Write the pure REDs** (append to `Tests/Library/test_library_conversation_reader_state.py`)

  ```python
  # --- TASK-34000.35 (L-09): the reader acts only on a listed conversation ---


  @pytest.mark.parametrize(
      ("loaded", "previous", "applied", "page", "expected"),
      [
          (None, "", "kubernetes", ("chat-04",), "keep"),
          ("chat-00", "", "kubernetes", ("chat-04",), "first_match"),
          ("chat-00", "", "zzz", (), "outside"),
          ("chat-00", "", "thesis", ("chat-00",), "clear"),
          ("chat-00", "zzz", "", ("chat-01", "chat-02"), "clear"),
          ("chat-00", "kube", "kube", ("chat-21",), "keep"),
          ("chat-00", "", "", ("chat-21",), "clear"),
      ],
      ids=["nothing-loaded", "new-filter-matches", "new-filter-empty",
           "loaded-is-listed", "filter-cleared", "same-filter-page-turn",
           "unfiltered-page-turn"],
  )
  def test_conversation_filter_settle_decides_first_match_outside_clear_or_keep(
      loaded, previous, applied, page, expected
  ) -> None:
      from tldw_chatbook.Library.library_conversation_reader_state import (
          conversation_filter_settle,
      )

      assert conversation_filter_settle(
          loaded_id=loaded, previous_query=previous,
          applied_query=applied, page_ids=page,
      ) == expected


  def test_outside_results_fences_actions_but_not_the_load() -> None:
      from tldw_chatbook.Library.library_conversation_reader_state import (
          project_conversation_outside_results,
      )

      loaded = _loaded_state()  # the file's own settled-load builder (:49)
      assert loaded.loaded_actions_eligible and loaded.loaded_actions_in_results
      hidden = project_conversation_outside_results(loaded, outside=True)
      assert hidden.loaded_actions_eligible, "the load fence is unchanged"
      assert not hidden.loaded_actions_in_results
      shown = project_conversation_outside_results(hidden, outside=False)
      assert shown.loaded_actions_in_results
      picked, _request = select_conversation(hidden, "chat-b", version=1)
      assert picked.outside_results is False, "picking another row clears it"
      # PF5 (pre-flight D7): a freshness reload of the SAME hidden id keeps it.
      reloaded, _request = select_conversation(hidden, hidden.loaded_id, version=4)
      assert reloaded.outside_results is True
      assert not reloaded.loaded_actions_in_results


  def test_outside_results_without_a_loaded_conversation_is_a_no_op() -> None:
      from tldw_chatbook.Library.library_conversation_reader_state import (
          project_conversation_outside_results,
      )

      empty = ConversationReaderState()
      assert project_conversation_outside_results(empty, outside=True) is empty
  ```

  Expected on base: each fails with `ImportError: cannot import name 'conversation_filter_settle'` / `'project_conversation_outside_results'` (capability-absent).

- [ ] **Step 2: Write the Pilot REDs** (create `Tests/UI/test_library_conversations_listed_item_and_room.py`)

  ```python
  """TASK-34000.35: Library Conversations act on the listed item (L-09) and
  give the transcript room (L-31).

  The real LibraryScreen under the production stylesheet on the shared
  bootstrap profile, seeded the way the Library Pilots seed it, with the real
  workspace registry (an active workspace the conversations are not in, so
  "Use as source" carries its link-on-use reason).
  """

  from __future__ import annotations

  import pytest
  from textual import events
  from textual.pilot import _get_mouse_message_arguments
  from textual.widgets import Button, Input, Static

  from Tests.UI.test_library_shell import (
      LibraryProductionCSSHarness,
      _active_library_screen,
      _build_test_app,
      _conversation_records,
      _seed_conversations,
      _wait_for_condition,
      _wait_for_library_shell,
      _wait_for_selector,
  )
  from tldw_chatbook.UI.Screens.library_screen import (
      LIBRARY_ROW_BROWSE_CONVERSATIONS,
      LibraryScreen,
  )

  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

  TITLES = (
      "Thesis: chapter 2 structure", "Release notes draft v1.0",
      "Refactor the ingest pipeline", "Japanese practice: keigo",
      "Kubernetes crashloop debugging", "Half-marathon training plan",
      "Trip planning: Lisbon", "Sourdough starter log", "Budget review Q3",
      "Reading list 2026", "Garden layout ideas", "Interview prep: systems",
  )


  def _golden_conversations():
      return [
          {
              "id": f"chat-{index:02d}", "title": title, "version": 3,
              "message_count": 40 if index == 0 else 6,
              "last_modified": f"2026-09-{28 - index:02d}T12:00:00Z",
          }
          for index, title in enumerate(TITLES)
      ]


  def _host(records=None, *, workspace: bool = True):
      app = _build_test_app()
      _seed_conversations(app, records if records is not None else _golden_conversations())
      if workspace:
          registry = app.workspace_registry_service
          registry.create_workspace(workspace_id="workspace-35", name="Polish 35")
          registry.set_active_workspace("workspace-35")
      screen = LibraryScreen(app)
      screen.restore_state({"library_selected_row_id": LIBRARY_ROW_BROWSE_CONVERSATIONS})
      return app, LibraryProductionCSSHarness(app, screen=screen)


  async def _wait_loaded(screen, pilot, conversation_id="chat-00"):
      await _wait_for_library_shell(screen, pilot)
      await _wait_for_selector(screen, pilot, "#library-conversation-reader")

      def loaded() -> bool:
          rs = screen._conversations_state.reader_state
          return rs.loaded_id == conversation_id and rs.loaded_actions_eligible and rs.complete

      await _wait_for_condition(
          pilot, loaded, timeout=30.0,
          message=lambda: f"never loaded {conversation_id}: {screen._conversations_state.reader_state}",
      )


  def _record_focus_writes(monkeypatch, screen) -> list:
      """Every ``set_focus`` write from now on (lesson TASK-41601)."""
      writes: list = []
      real = screen.set_focus

      def recording(widget, *args, **kwargs):
          writes.append(widget)
          return real(widget, *args, **kwargs)

      monkeypatch.setattr(screen, "set_focus", recording)
      return writes


  async def _terminal_click(host, pilot, widget) -> None:
      """Left-click ``widget`` the way the terminal driver does, after checking
      the hit lands on it (lesson "Pilot click identity…")."""
      widget.scroll_visible(animate=False)
      await pilot.pause()
      x, y = widget.region.x + 1, widget.region.y
      hit, _region = host.screen.get_widget_at(x, y)
      assert hit is widget, f"a click at ({x}, {y}) would land on {hit!r}, not {widget!r}"
      arguments = _get_mouse_message_arguments(widget, (1, 0), button=1)
      for event_type in (events.MouseDown, events.MouseUp):
          event = event_type(**arguments)
          event.set_sender(host)
          host._driver.send_message(event)


  async def _focus(screen, pilot, widget) -> None:
      widget.focus()
      await _wait_for_condition(
          pilot, lambda: screen.focused is widget,
          message=lambda: f"{widget!r} never took focus: {screen.focused!r}",
      )


  def _filter(screen) -> Input:
      """The CURRENT filter widget. The canvas recomposes on every page apply
      (``LibraryConversationsCanvas.sync_state``), so a held reference goes
      stale after the first settle (pre-flight D2): always re-query."""
      return screen.query_one("#library-conversations-filter", Input)


  def _focused_on_filter(screen) -> bool:
      focused = screen.focused
      return focused is not None and focused.id == "library-conversations-filter"


  async def _open_filter(screen, pilot) -> None:
      """Reach the filter the way a keyboard user does; at 80x24 the Items pane
      is collapsed, so its grip opens it first (Enter)."""
      if not screen._conversations_state.reader_layout.items_open:
          grip = screen.query_one("#library-conversations-items-grip")
          await _focus(screen, pilot, grip)
          await pilot.press("enter")
          await _wait_for_condition(
              pilot, lambda: screen._conversations_state.reader_layout.items_open,
              message="the Items grip never opened the list",
          )
      await _wait_for_selector(screen, pilot, "#library-conversations-filter")
      await _focus(screen, pilot, _filter(screen))


  async def _submit_filter(screen, pilot, query: str) -> None:
      """Focus the current filter, clear it, type and submit with keys, then
      wait for the page to settle AND the recomposed filter to hold focus
      again (``_finish_library_conversation_request_focus``)."""
      if not _focused_on_filter(screen):
          await _focus(screen, pilot, _filter(screen))
      await pilot.press("end")
      if _filter(screen).value:
          await pilot.press(*["backspace"] * len(_filter(screen).value))
      if query:
          await pilot.press(*query)
      await pilot.press("enter")

      def settled() -> bool:
          state = screen._conversations_state
          return (
              state.requested_query == query and state.query == query
              and not state.loading and _focused_on_filter(screen)
          )

      await _wait_for_condition(
          pilot, settled, timeout=30.0,
          message=lambda: f"filter {query!r} never settled: query={screen._conversations_state.query!r} focused={screen.focused!r}",
      )


  def _memberships(app, conversation_id: str) -> list:
      return list(app.workspace_registry_service.get_item_memberships(
          item_type="conversation", item_id=conversation_id,
      ))


  def _status(screen) -> str:
      return str(screen.query_one("#library-conversation-reader-status", Static).renderable)


  def _painted_region(screen, widget) -> str:
      region = widget.region
      strips = list(screen._compositor.render_strips())
      return "\n".join(
          strips[y].crop(region.x, region.right).text
          for y in range(max(0, region.y), min(region.bottom, len(strips)))
      )


  # --- L-09 (AC#1) -----------------------------------------------------------


  @pytest.mark.parametrize("size", [(160, 45), (80, 24)], ids=["160x45", "80x24"])
  async def test_a_filter_that_drops_the_loaded_conversation_loads_its_first_match(
      monkeypatch, size
  ):
      """AC#1 (L-09, ruling C1/R3). RED on 5f89b829c1: the reader stays on
      "Thesis: chapter 2 structure" (chat-00) while the list shows one match."""
      app, host = _host()
      resumed: list[str] = []
      app.resume_console_conversation = resumed.append
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          await _open_filter(screen, pilot)
          layout_before = screen._conversations_state.reader_layout
          writes = _record_focus_writes(monkeypatch, screen)

          await _submit_filter(screen, pilot, "kubernetes")

          def moved() -> bool:
              rs = screen._conversations_state.reader_state
              return (
                  rs.loaded_id == "chat-04" and rs.loaded_actions_in_results
                  and _status(screen).startswith("Loaded Kubernetes crashloop debugging")
              )
          await _wait_for_condition(
              pilot, moved, timeout=30.0,
              message=lambda: f"the reader never moved to the first match: {screen._conversations_state.reader_state} / {_status(screen)!r}",
          )
          layout = screen._conversations_state.reader_layout
          assert (layout.items_open, layout.priority_pane) == (
              layout_before.items_open, layout_before.priority_pane
          ), "the first match must load behind the list, not take the stage"
          assert _focused_on_filter(screen), screen.focused
          reader = screen.query_one("#library-conversation-reader")
          assert [w for w in writes if w is not None and (w is reader or reader in w.ancestors)] == [], writes

          row = screen.query(".library-conversation-row").first()
          await _focus(screen, pilot, row)
          await pilot.press("c")
          await _wait_for_condition(
              pilot, lambda: bool(resumed), message="c resumed nothing",
          )
          assert resumed == ["chat-04"]


  async def test_a_filter_with_no_match_keeps_the_transcript_and_acts_on_nothing():
      """AC#1 (L-09, ruling C1). RED on 5f89b829c1: the status still reads
      "Loaded Thesis: chapter 2 structure · …", every action is enabled and
      ``c`` resumes chat-00."""
      app, host = _host()
      resumed: list[str] = []
      notices: list[str] = []
      app.resume_console_conversation = resumed.append
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          app.notify = lambda message, **kwargs: notices.append(str(message))
          await _open_filter(screen, pilot)
          await _submit_filter(screen, pilot, "zzz")

          actions = (
              "#library-conversation-open-console",
              "#library-conversation-use-source",
              "#library-conversation-archive",
          )

          def fenced() -> bool:
              # The reader widget syncs in the canvas's ``then=`` callback,
              # after the state-level settle (PF3): wait on what is asserted.
              return _status(screen).startswith("Not in current results") and all(
                  screen.query_one(selector, Button).disabled for selector in actions
              )

          await _wait_for_condition(
              pilot, fenced,
              message=lambda: f"not fenced: {_status(screen)!r} "
              f"{[(s, screen.query_one(s, Button).disabled) for s in actions]}",
          )
          rs = screen._conversations_state.reader_state
          assert rs.loaded_id == "chat-00" and rs.complete, rs

          read = screen.query_one("#library-conversation-reader-read", Button)
          await _focus(screen, pilot, read)
          stack = len(host.screen_stack)
          await pilot.press("c")
          await _wait_for_condition(pilot, lambda: bool(notices), message="c said nothing")
          assert resumed == []
          assert any("Not in current results" in n for n in notices), notices
          assert len(host.screen_stack) == stack

          # Clearing the filter brings the actions back (ruling R1).
          await _submit_filter(screen, pilot, "")
          await _wait_for_condition(
              pilot,
              lambda: not _status(screen).startswith("Not in current results")
              and not screen.query_one("#library-conversation-open-console", Button).disabled,
              message=lambda: f"actions never came back: {_status(screen)!r}",
          )


  async def test_a_filter_that_keeps_the_loaded_conversation_moves_nothing():
      """Guard (R1): a filter that still lists the loaded conversation keeps it."""
      _app, host = _host()
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          generation = screen._conversations_state.reader_state.generation
          await _open_filter(screen, pilot)
          await _submit_filter(screen, pilot, "thesis")
          await _wait_for_condition(
              pilot,
              lambda: screen._conversations_state.reader_state.loaded_actions_eligible
              and _status(screen).startswith("Loaded Thesis: chapter 2 structure"),
              message=lambda: f"reader not settled on chat-00: {_status(screen)!r}",
          )
          rs = screen._conversations_state.reader_state
          assert rs.loaded_id == "chat-00"
          assert rs.generation == generation, "no reload"


  async def test_a_page_turn_keeps_the_reader_and_its_actions():
      """Guard (R1): an unfiltered page turn is not a filter; nothing moves."""
      _app, host = _host(_conversation_records(25))  # chat-001 … chat-025, 20 a page
      first = "chat-001"
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot, first)
          await _terminal_click(host, pilot, screen.query_one("#library-conversations-next", Button))
          await _wait_for_condition(
              pilot,
              lambda: screen._conversations_state.page == 2
              and not screen._conversations_state.loading
              and screen._conversations_state.reader_state.loaded_actions_in_results
              and _status(screen).startswith("Loaded Conversation 001"),
              message=lambda: f"page 2 / reader not settled: {_status(screen)!r}",
          )
          assert screen._conversations_state.reader_state.loaded_id == first
  ```

  (`LibraryConversationsState` fields used here: `page`, `query`, `requested_query`, `loading`, `reader_state`, `reader_layout`; all exist at base. `_conversation_records` titles are "Conversation 001"…)

- [ ] **Step 3: Run the REDs and read the reasons**

  ```zsh
  t Tests/Library/test_library_conversation_reader_state.py -k "settle or outside_results"
  t Tests/UI/test_library_conversations_listed_item_and_room.py
  ```
  Expected:
  - pure: `ImportError` for the new names (all 9 nodes).
  - `…first_match[160x45]`/`[80x24]`: FAIL at the `moved` wait, `the reader never moved to the first match: ConversationReaderState(selected_id='chat-00', … loaded_id='chat-00' …)`. (If it fails earlier on `loaded_actions_in_results` with an AttributeError inside `moved`, the condition raised: that also names the missing capability; quote it.)
  - `…no_match…`: FAIL at the `fenced` wait, message `not fenced: 'Loaded Thesis: chapter 2 structure · 40 of 40 messages · complete.' [(…open-console, False), …]`.
  - the two guards: PASS on base, except `test_a_page_turn…`, whose wait raises `AttributeError: … 'loaded_actions_in_results'` (predicate exceptions propagate). Accept that one capability-absent failure; it is a guard after the fix.
  - If `_open_filter` cannot open Items at 80x24 by its grip, stop and report what the grip did (do not substitute a programmatic layout change).

- [ ] **Step 4: Implement the pure state** in `library_conversation_reader_state.py`
  - Add the two constants above `ConversationReaderState`, the field `outside_results: bool = False` after `bulk_loaded_preview_selected`, and the property after `loaded_actions_eligible` (docstring: "`loaded_actions_eligible` and the loaded conversation is in the current results. Every action that acts on the loaded conversation reads this; the load fence and Find keep `loaded_actions_eligible` (TASK-34000.35 ruling R2).").
  - `select_conversation`'s `replace(...)` also sets `outside_results=state.outside_results and conversation_id == state.loaded_id` (PF5: a different conversation clears the flag; a freshness reload of the same hidden id, `library_conversation_reader_freshness.py:180`, keeps it).
  - `conversation_filter_settle`: exactly ruling R1, in that order (no loaded id → `"keep"`; loaded id in `page_ids` → `"clear"`; empty `applied_query` → `"clear"`; `applied_query != previous_query` → `"first_match"` if `page_ids` else `"outside"`; else `"keep"`). Google docstring.
  - `project_conversation_outside_results`: `replace(state, outside_results=outside)` unless `state.loaded_id is None` or the value is already set (then return `state`).
  - Add `from collections.abc import Sequence`.

- [ ] **Step 5: Implement the controllers**
  1. Reader controller `_start_library_conversation_reader_selection(self, conversation_id: str, *, hand_stage: bool = True)`: both `self._hand_the_list_stage_to_the_reader()` calls run only `if hand_stage:`; the version-`None` `dataclasses.replace(...)` also sets `outside_results=state.outside_results and conversation_id == state.loaded_id` (the same PF5 rule). Docstring line: "``hand_stage=False`` loads behind a list that holds the narrow stage (TASK-34000.35 R3: a filter's first match is not a row the user picked)."
  2. Conversations controller `_load_library_conversation_page`: read `previous_query = self._library_conversation_query` before `self._library_conversation_query = normalized_query`. After `self._adopt_library_conversation_state_selection(...)` and before `self._sync_library_conversation_canvas(...)`:

     ```python
             # TASK-34000.35 (L-09, rulings C1/R1/R3): a new filter that drops
             # the loaded conversation loads its first match behind the list;
             # with no match the transcript stays, every action fenced.
             pending = self._pending_library_source_open
             if pending is None or pending[0] != "conversations":
                 page_ids = tuple(
                     self._conversation_record_id(record, index)
                     for index, record in enumerate(records)
                 )
                 settle = conversation_filter_settle(
                     loaded_id=self._library_conversation_reader_state.loaded_id,
                     previous_query=previous_query,
                     applied_query=normalized_query,
                     page_ids=page_ids,
                 )
                 if settle == "first_match":
                     self._selected_conversation_id = page_ids[0]
                     self._start_library_conversation_reader_selection(
                         page_ids[0], hand_stage=False
                     )
                 elif settle in ("outside", "clear"):
                     self._library_conversation_reader_state = (
                         project_conversation_outside_results(
                             self._library_conversation_reader_state,
                             outside=settle == "outside",
                         )
                     )
     ```
     Import the two names in the existing `library_conversation_reader_state` import block. `_finish_library_conversation_page_apply` then finds the reader already selecting the first match (`ensure_reader_current` sees `selected_id == conversation_id` and `loading`) or the outside conversation still eligible, so it neither reloads nor clears the flag.
  3. `handle_library_conversation_archive_action` (single) and `resume_selected_conversation`: `loaded_actions_eligible` → `loaded_actions_in_results`. Leave `_open_selected_conversation_handoff` for Task 3.
  4. The `start_reader_selection` constructor annotation becomes `Callable[..., None]` (the screen's wiring lambda already forwards `*a, **k`).

- [ ] **Step 6: Implement the widget and screen fences**
  - `_open_console_disabled_tooltip(state)`: first statement `if state.outside_results and state.loaded_id: return CONVERSATION_OUTSIDE_RESULTS_SENTENCE` (before the `loaded_actions_eligible` early return). This also feeds `library_conversation_block_sentence`, so the `c` toast and the tooltips say it.
  - `library_conversation_link_would_unblock`, `_actions_enabled`, and every `open_console.disabled` / archive-restore `button.disabled` line in `compose` and `sync_state`: `loaded_actions_eligible` → `loaded_actions_in_results`. Leave the Find-navigation lines (`find_buttons`, `move_find_match`, `_finish_find_navigation`) on `loaded_actions_eligible` (R2).
  - Undo: in `compose` after `undo.display = …` add `undo.disabled = not self.state.loaded_actions_in_results`; in `sync_state` add the same after `retry.display = …` (the #4026-safe spot).
  - `_status_text`: in the settled-loaded branch (`if state.loaded_id:` … `return with_list_summary(f"Loaded {name} · …")`), when `state.outside_results`, return `f"{CONVERSATION_OUTSIDE_RESULTS_LABEL} · " + with_list_summary(...)` instead.
  - Screen: `_library_conversation_handoff_ready`, `_undo_selected_conversation_workspace_link` and `_link_selected_conversation_to_workspace` fences → `loaded_actions_in_results` (body text only).

- [ ] **Step 7: Run green, then mutation controls**

  ```zsh
  t Tests/Library/test_library_conversation_reader_state.py
  tl Tests/UI/test_library_conversations_listed_item_and_room.py
  ```
  Expected: all pass (reader-state 47 + 9). Mutations (each applied with Edit, run, quoted, restored with Edit):
  - M1: `loaded_actions_in_results` returns `self.loaded_actions_eligible` → `…no_match…` fails at the `fenced` wait.
  - M1b (PF5): `select_conversation` resets `outside_results=False` unconditionally → the pure `test_outside_results_fences_actions_but_not_the_load` fails at the same-id reload assert.
  - M2: `hand_stage=True` in the first-match call → `…first_match[80x24]` fails at the layout assert (at 160x45 the list never holds the stage; quote which node failed).
  - M3: drop the `"clear"` arm (only `"outside"` projects) → `…no_match…` fails at "actions never came back".
  - M4 (the over-eager first match): in `conversation_filter_settle`, return `"first_match"` whenever the loaded id is off a non-empty page (skip the empty-query and query-changed checks) → `test_a_page_turn_keeps_the_reader_and_its_actions` fails (the reader jumps to chat-021), and so do the `unfiltered-page-turn` and `same-filter-page-turn` pure rows.

- [ ] **Step 8: Neighbours, ratchets, ADR, guide**
  - `tl Tests/UI/test_library_crit10_layout.py Tests/UI/test_library_crit8_conversation_handoff.py Tests/UI/test_library_conversations_continuity.py` → green (Task 0 marked them).
  - Family: `tw $CONV_FAM --junitxml=$S/t2-conv.xml >/dev/null; reds $S/t2-conv.xml | comm -13 $S/base-conv-reds.txt -` → empty.
  - `tn Tests/UI/test_library_shell.py -k "conversation" --junitxml=$S/t2-shell.xml; reds $S/t2-shell.xml | comm -13 $S/base-shell-conv-reds.txt -` → empty.
  - Ratchets: raise the conversations-controller row (1800) and the reader-controller row (983) to the measured `wc -l`, each with a dated comment ("TASK-34000.35 L-09: a filter that drops the loaded conversation loads its first match or fences its actions"). `rat` → pass. `adr` → pass; quote.
  - `mk` → 0.
  - User Guide `media-and-conversations.md`: in the "The reader stays in step with Console." paragraph (near `:613`), add: "A filter whose results leave out the open conversation loads its first match into the reader (behind the list, without moving your cursor). When nothing matches, the reader keeps the transcript under **Not in current results**: Resume, Use as source, Archive and `c` stay off until you pick a listed conversation or clear the filter. Paging inside a filter, or without one, keeps the open conversation as before."
  - `tcount` → 10.
  - Hand-off note for Task 6: the two `undo.disabled = not …loaded_actions_in_results` lines this task adds must survive Task 6's rebuild of the action container.

- [ ] **Step 9: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Library/library_conversation_reader_state.py \
    tldw_chatbook/UI/Library_Modules/library_conversations_controller.py \
    tldw_chatbook/UI/Library_Modules/library_conversation_reader_controller.py \
    tldw_chatbook/Widgets/Library/library_conversation_reader.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/Library/test_library_conversation_reader_state.py \
    Tests/UI/test_library_conversations_listed_item_and_room.py \
    Tests/Architecture/test_library_modules_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-conversations): a filter that hides the open conversation never acts on it

  TASK-34000.35 L-09: a settled filter that drops the loaded conversation
  now loads its first match behind the list, or, with no match, keeps the
  transcript under 'Not in current results' with Resume, Use as source,
  Archive, Undo and c fenced by a new loaded_actions_in_results. The load
  fence and Find keep loaded_actions_eligible.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 3: L-09, "Use as source" links only when the hand-off can proceed (AC#2)

Dossier §1 L-09 (Use as source) and its secondary defect. The screen handler links first (`library_screen.py:33154-33170`), then `_open_selected_conversation_handoff` (`library_conversations_controller.py:1681-1725`) can still refuse, leaving "✓ linked" and the membership behind. Its payload getter (`library_screen.py:13963`) calls `_selected_conversation_record()` → `_ensure_selected_conversation_id()` (`library_conversations_controller.py:871-882`), which rewrites `_selected_conversation_id` as a side effect. The existing "Undo link" path (`_undo_selected_conversation_workspace_link`) is a no-op unless the receipt is *visible* (`library_screen.py:14148-14160`: no remaining block, same active workspace), so it cannot be the take-back (pre-flight D8). Rulings C3 (check-then-link, take back on refusal), R4, PF5.

**Files:**
- Modify: `tldw_chatbook/UI/Library_Modules/library_conversations_controller.py` (`_open_selected_conversation_handoff`, `use_selected_conversation_as_source`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (`use_selected_conversation_as_source` @on handler; `_selected_conversation_handoff_payload`; one new method `_link_selected_conversation_for_hand_off`, beside `_link_selected_conversation_to_workspace` — its name matches neither census pattern)
- Modify: `Tests/Architecture/test_screen_size_ratchet.py` (the `library_screen.py` row), `Tests/Architecture/test_library_modules_size_ratchet.py` (conversations-controller row again)
- Test: `Tests/UI/test_library_conversations_listed_item_and_room.py` (append)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (the "**A conversation outside the active workspace links itself on use.**" paragraph near `:841`)

**Interfaces:**
- Consumes (Task 2): `ConversationReaderState.loaded_actions_in_results`; the test helpers.
- Produces (controller):
  - `use_selected_conversation_as_source(self, event: Button.Pressed, *, link: Callable[[], Callable[[], None] | None] | None = None) -> None`
  - `_open_selected_conversation_handoff(self, *, link: Callable[[], Callable[[], None] | None] | None = None) -> None` — `link()` returns `None` when the link failed, otherwise the take-back for exactly what it inserted.
- Produces (screen): `_link_selected_conversation_for_hand_off(self) -> Callable[[], None] | None` — links through `_link_selected_conversation_to_workspace`; returns `None` on failure, a no-op callable when the membership already existed, else a callable that removes that membership by its workspace id, clears the receipt, invalidates the depth state and syncs the reader (no visible-receipt gate).
- The screen handler keeps calling `self._conversations_controller.use_selected_conversation_as_source(` (`test_library_conversations_wiring.py::test_screen_delegates_browse_handlers` checks that exact forwarding).

- [ ] **Step 1: Write the REDs** (append to the Conversations file)

  ```python
  # --- L-09 (AC#2): link only when the hand-off can proceed ------------------


  async def test_a_refused_stage_takes_back_the_link_it_wrote():
      """AC#2. RED on 5f89b829c1: the membership and its "✓ linked" receipt
      stay after Console refuses the stage."""
      app, host = _host()
      staged: list = []

      def refuse(payload, **kwargs):
          staged.append(payload)
          return False

      app.open_chat_with_handoff = refuse
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          source = screen.query_one("#library-conversation-use-source", Button)
          assert not source.disabled, "a link-resolvable block keeps it pressable"
          assert _memberships(app, "chat-00") == []
          selected = screen._selected_conversation_id

          await _terminal_click(host, pilot, source)
          await _wait_for_condition(pilot, lambda: bool(staged), message="the stage was never asked")
          await _wait_for_condition(
              pilot,
              lambda: _memberships(app, "chat-00") == []
              and not screen.query_one("#library-conversation-link-receipt", Static).display
              and not screen.query_one("#library-conversation-link-undo", Button).display,
              message=lambda: f"the link stayed: {_memberships(app, 'chat-00')}",
          )
          assert screen._selected_conversation_id == selected


  async def test_take_back_removes_only_what_this_press_inserted():
      """PF5 (pre-flight D8). RED on 5f89b829c1: AttributeError, no
      ``_link_selected_conversation_for_hand_off`` (capability-absent)."""
      app, host = _host()
      registry = app.workspace_registry_service
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          take_back = screen._link_selected_conversation_for_hand_off()
          assert callable(take_back)
          assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]
          # A block standing again hides the visible receipt (the Undo path's
          # gate); the take-back must not depend on it.
          registry.create_workspace(workspace_id="workspace-other", name="Other")
          registry.set_active_workspace("workspace-other")
          screen._invalidate_library_workspace_depth_state()
          screen._sync_library_conversation_reader()
          take_back()
          assert _memberships(app, "chat-00") == []

          # Already linked: this press inserted nothing, so nothing is taken back.
          registry.set_active_workspace("workspace-35")
          registry.link_membership("workspace-35", item_type="conversation",
                                   item_id="chat-00", title=TITLES[0])
          screen._invalidate_library_workspace_depth_state()
          screen._sync_library_conversation_reader()
          noop = screen._link_selected_conversation_for_hand_off()
          assert callable(noop)
          noop()
          assert [m.workspace_id for m in _memberships(app, "chat-00")] == ["workspace-35"]


  async def test_a_hand_off_refused_before_staging_writes_no_link():
      """AC#2. RED on 5f89b829c1: the link is written, then the hand-off
      refuses with "Select a conversation before using it in Console."."""
      app, host = _host()
      notices: list[str] = []
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          app.notify = lambda message, **kwargs: notices.append(str(message))
          screen._selected_conversation_handoff_payload = lambda: None
          await _terminal_click(host, pilot, screen.query_one("#library-conversation-use-source", Button))
          await _wait_for_condition(pilot, lambda: bool(notices), message="the refusal said nothing")
          assert "Select a conversation before using it in Console." in notices
          assert _memberships(app, "chat-00") == []
          assert not screen.query_one("#library-conversation-link-receipt", Static).display


  async def test_the_hand_off_payload_lookup_never_moves_the_list_selection():
      """R4. RED on 5f89b829c1: reading the payload after a page turn re-points
      the list selection to page 2's first row (chat-021)."""
      _app, host = _host(_conversation_records(25))
      async with host.run_test(size=(160, 45)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot, "chat-001")
          await _terminal_click(host, pilot, screen.query_one("#library-conversations-next", Button))
          await _wait_for_condition(
              pilot,
              lambda: screen._conversations_state.page == 2
              and not screen._conversations_state.loading
              and screen._conversations_state.reader_state.loaded_actions_eligible,
              message="page 2 never applied",
          )
          selected = screen._selected_conversation_id
          assert screen._selected_conversation_handoff_payload() is None
          assert screen._selected_conversation_id == selected, (selected, screen._selected_conversation_id)
  ```

- [ ] **Step 2: Run the REDs**

  `t Tests/UI/test_library_conversations_listed_item_and_room.py -k "link or payload or take_back"` — expected: the refused-stage node fails at "the link stayed: [WorkspaceMembership(…chat-00…)]"; the pre-staging node fails at `_memberships(...) == []` (one membership); the take-back node fails with `AttributeError: … '_link_selected_conversation_for_hand_off'`; the payload node fails at the selection assert (`('chat-001', 'chat-021')`).

- [ ] **Step 3: Implement the controller** — `_open_selected_conversation_handoff(self, *, link=None)` in this order:
  1. freshness `!= "fresh"` → return (unchanged);
  2. `not self._library_conversation_reader_state.loaded_actions_in_results` → the existing warning, except an outside conversation uses `CONVERSATION_OUTSIDE_RESULTS_SENTENCE` (`markup=False` not needed: static copy);
  3. `payload = self._selected_conversation_handoff_payload()`; `None` → "Select a conversation before using it in Console." (unchanged copy);
  4. `opener = getattr(self.app_instance, "open_chat_with_handoff", None)`; not callable → the unchanged "Console handoff is unavailable…" warning;
  5. `take_back = None`; `if link is not None:` `take_back = link()`; `if take_back is None: return` (a failed link stages nothing, task-32107);
  6. `workspace_state = self._library_workspace_depth_state()` **after** the link (the link invalidates it) and the existing `library_item_context_handoff` check; on refusal `if take_back is not None: take_back()` before the notify;
  7. `staged = opener(payload, action_label="Use in Console")`; `if staged is False and take_back is not None: take_back()` (C3: `None` counts as staged).

  `use_selected_conversation_as_source(self, event, *, link=None)`: `event.stop()` then `self._open_selected_conversation_handoff(link=link)`. Docstrings say the order and why (TASK-34000.35 L-09 AC#2, pre-flight D8).

- [ ] **Step 4: Implement the screen**
  - Handler body (replacing the link-first block and its comments):

    ```python
            # TASK-34000.35 (L-09, AC#2): the controller runs every refusal that
            # needs no link first, links only then, and takes back the link this
            # press inserted if the stage is refused (task-32107's one gesture,
            # now honest).
            link = (
                self._link_selected_conversation_for_hand_off
                if self._library_conversation_link_would_unblock()
                else None
            )
            return self._conversations_controller.use_selected_conversation_as_source(
                event, link=link
            )
    ```
  - `_link_selected_conversation_for_hand_off` (Interfaces): read the active workspace and whether this conversation is already a member of it (`registry.get_item_memberships(item_type="conversation", item_id=…)`) **before** calling `_link_selected_conversation_to_workspace()`; return `None` when that returns `""`; `lambda: None` when it was already a member or no active workspace was read; else a closure over that workspace id that calls `registry.unlink_membership(workspace_id, item_type="conversation", item_id=conversation_id)` (on an exception: `logger.opt(exception=True).warning(...)` and the existing "This link could not be undone. Try again." warning, then stop), then `self._set_library_conversation_link_receipt("")`, `self._invalidate_library_workspace_depth_state()`, `self._sync_library_conversation_reader()`. It never reads the visible receipt. Registry reads are wrapped like `_link_selected_conversation_to_workspace`'s.
  - `_selected_conversation_handoff_payload`: replace its first six lines with a read of `reader = self._conversations_state.reader_state`; `conversation_id = str(reader.loaded_id or "")`; return `None` unless `reader.loaded_actions_in_results and conversation_id`; `record = self._conversation_reader_controller._conversation_reader_record(conversation_id)`; `None` → return `None`. The rest of the body is unchanged. Docstring: "Reads only; never moves the list selection (TASK-34000.35 R4)."

- [ ] **Step 5: Green, guards, mutations**

  ```zsh
  tl Tests/UI/test_library_conversations_listed_item_and_room.py Tests/UI/test_library_crit10_layout.py Tests/UI/test_library_crit8_conversation_handoff.py
  t Tests/Architecture/test_library_conversations_wiring.py Tests/Architecture/test_library_cluster_membership_census.py
  ```
  Expected all green: crit10's `test_use_as_source_links_an_unlinked_conversation_and_proceeds`, `test_undo_removes_the_membership_the_press_added` and `test_undo_is_withheld_when_the_membership_already_existed` stub the opener with a `None`-returning lambda and must keep their link and receipt (Review Focus 2).
  Mutations:
  - M1: move the `link()` call above step 3 → `test_a_hand_off_refused_before_staging_writes_no_link` fails.
  - M2: delete the `staged is False` take-back → `test_a_refused_stage_takes_back_the_link_it_wrote` fails.
  - M3: `if not staged` instead of `is False` → crit10 `test_use_as_source_links_an_unlinked_conversation_and_proceeds` fails (receipt gone).
  - M4: restore `self._selected_conversation_record()` in the payload → the payload node fails.
  - M5 (D8): make the take-back call `self._undo_selected_conversation_workspace_link()` → `test_take_back_removes_only_what_this_press_inserted` fails (the membership stays after the workspace switch).

- [ ] **Step 6: Neighbours, ratchets, ADR, guide**
  - Families as in Task 2 Step 8 (`$S/t3-conv.xml`, `$S/t3-shell.xml`) → no new ids.
  - Ratchets: screen row `("LibraryScreen", 33648, 1318)` → measured lines, methods 1318 → 1319 (the new helper), dated comment "TASK-34000.35 L-09 AC#2: Use as source links after the preflight and takes back only what it inserted; the payload reads without moving the selection". Conversations-controller row → measured. `rat` → pass. `adr` → pass; `mk` → 0.
  - User Guide (`media-and-conversations.md`, the link-on-use paragraph): add "The link is written only when the hand-off can go ahead: a refusal that does not need the link (a stale list, a conversation that is not open, Console unavailable) writes nothing, and if Console then refuses the stage, the link and its receipt are taken back." Task 6 rewrites the sentence it quotes.
  - `tcount` → 11.

- [ ] **Step 7: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/UI/Library_Modules/library_conversations_controller.py \
    tldw_chatbook/UI/Screens/library_screen.py \
    Tests/UI/test_library_conversations_listed_item_and_room.py \
    Tests/Architecture/test_screen_size_ratchet.py Tests/Architecture/test_library_modules_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-conversations): Use as source links only when the hand-off can proceed

  TASK-34000.35 L-09 AC#2: every refusal that needs no link now runs first,
  the link is written only then, and a stage Console refuses takes the link
  and its receipt back. The payload lookup no longer re-points the list
  selection as a side effect.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 4: L-26, the editor and the shared dialog explain `{{name}}` and Instructions (AC#4, dialog half of AC#5)

Dossier §1 L-26 and §3. ADR-310's lexer turns `{{` into a literal `{` (`prompt_variables.py:376-383`); the dialog title is fixed (`prompt_variables_dialog.py:112-114`), its status covers only blocking reasons (`:155-163`), and nothing says "Instructions". Rulings O1, C2, C3, R5, R6, R8, R17, PF1. This task does not touch the screen or ADR-310 (PF1).

**Files:**
- Modify: `tldw_chatbook/Prompt_Management/prompt_variables.py` (new helpers and copy; one application field, the `instructions_left_out` lane flag, + validation)
- Modify: `tldw_chatbook/Widgets/Console/prompt_variables_dialog.py` (title id + text; Instructions line; status notice; `_application` lane flag)
- Modify: `tldw_chatbook/Widgets/Library/library_prompts_canvas.py` (hint Static in the Basic region after `#library-prompt-user`; update in `_basic_prompt_text_changed`)
- Modify: `Tests/Prompt_Management/test_prompt_variables.py` (append; update `test_prompt_application_contains_only_the_guarded_final_payload`)
- Create: `Tests/UI/test_prompt_insertion_feedback.py`
- Modify: `Tests/UI/test_library_prompts_room_and_hint.py` (append), `Tests/UI/test_library_prompt_console_journeys.py` (two `instructions_left_out` asserts in the keyboard journey; the direct-path test is not edited)
- Modify: `Docs/User_Guide/library/prompts.md` (the "Prompt variables at insertion time" section, `:472-500`), `Docs/User_Guide/console/context-and-rag.md` (the `/prompt` dialog paragraph after `:930`)

**Interfaces:**
- Produces (`prompt_variables.py`):
  - `escaped_variable_names(*lanes: str | None) -> tuple[str, ...]` — unique names in first-occurrence order across the given lanes (`None` lanes skipped), by R6 (used by the dialog notice and the editor hint only).
  - `PromptVariableApplication.instructions_left_out: bool = False`, declared after `system_fingerprint` and before `created_monotonic`: one more ADR-310 "lane flag" (ADR-310 l.104). `__post_init__`: a non-bool raises `TypeError("Prompt application lane flags must be booleans")` (the existing message), and `instructions_left_out and apply_system` raises `ValueError("Prompt application cannot both apply and leave out Instructions")`.
  - `literal_brace_notice(names: tuple[str, ...], *, has_variables: bool) -> str` — `""` for no names.
  - `literal_brace_hint(names: tuple[str, ...]) -> str` — `""` for no names.
  - `prompt_insert_receipt(*, placeholder_count: int, instructions_left_out: bool) -> str | None` (Task 5 calls it; it names no variable).
- Produces (dialog): `TITLE_ID = "prompt-variables-title"`, `INSTRUCTIONS_ID = "prompt-variables-instructions"`, `USE_PROMPT_TITLE = "Use prompt in Console"`, `VARIABLES_TITLE = "Prompt variables"`, `INSTRUCTIONS_NOT_APPLIED_COPY = "Instructions not applied."`.
- Produces (canvas): `Static#library-prompt-escape-hint` (class `library-prompt-field-hint`, `markup=False`).
- Exact copy (tests pin these):

  | Call | Result |
  |---|---|
  | `literal_brace_notice(("notes",), has_variables=False)` | `No variables — {{notes}} will be inserted as {notes}` |
  | `literal_brace_notice(("name",), has_variables=True)` | `{{name}} will be inserted as {name}` |
  | `literal_brace_notice(("a", "b"), has_variables=False)` | `No variables — {{a}}, {{b}} will be inserted as {a}, {b}` |
  | `literal_brace_notice(("a", "b", "c"), has_variables=True)` | `{{a}} and 2 more will be inserted with single braces` |
  | `literal_brace_hint(("notes", "date"))` | `{{notes}} is inserted as the literal text {notes}; write {notes} with single braces to be asked for a value.` |
  | `prompt_insert_receipt(placeholder_count=1, instructions_left_out=True)` | `Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer · Instructions not applied` |
  | `prompt_insert_receipt(placeholder_count=2, instructions_left_out=False)` | `Prompt inserted · 2 placeholders were left unfilled — they're shown in the composer` |
  | `prompt_insert_receipt(placeholder_count=0, instructions_left_out=True)` | `Prompt inserted · Instructions not applied` |
  | `prompt_insert_receipt(placeholder_count=0, instructions_left_out=False)` | `None` |

  (The notice lists at most two names, so it fits the dialog's one-row status at the 64x24 floor. The dialog and the editor are not notifications; the receipt is, so it carries a count only — ADR-310 Required Boundaries.)

- [ ] **Step 1: Pure REDs** (append to `Tests/Prompt_Management/test_prompt_variables.py`; imports inside bodies)

  ```python
  # --- TASK-34000.35 (L-26): say what {{name}} does, and what was left out ---


  @pytest.mark.parametrize(
      ("lanes", "expected"),
      [
          (("Summarize: {{notes}}",), ("notes",)),
          (("x {{a}} {{b}} {{a}}",), ("a", "b")),
          (("{{name}",), ("name",)),
          (('{{"key": "value"}}',), ()),
          (("{{{name}}}",), ()),
          (("{{ name }}",), ()),
          (("{name} and {{name}}",), ("name",)),
          (("Sys {{tone}}", None, "User {{notes}} {{tone}}"), ("tone", "notes")),
          ((None,), ()),
      ],
  )
  def test_escaped_variable_names_follow_the_adr_310_lexer(lanes, expected) -> None:
      from tldw_chatbook.Prompt_Management.prompt_variables import escaped_variable_names

      assert escaped_variable_names(*lanes) == expected


  def test_instructions_left_out_is_a_lane_flag() -> None:
      no_system = dict(apply_system=False, system_text=None, system_fingerprint=None)
      assert _application(**no_system).instructions_left_out is False  # default
      assert _application(**no_system, instructions_left_out=True).instructions_left_out is True
      with pytest.raises(TypeError):
          _application(**no_system, instructions_left_out="yes")
      with pytest.raises(ValueError):
          _application(instructions_left_out=True)  # the default _application applies System
  ```

  Plus `test_literal_brace_notice_copy`, `test_literal_brace_hint_copy` and `test_prompt_insert_receipt_copy`, each asserting the Interfaces table rows exactly. `_application` is the file's own builder (`:27`); it applies System by default, which is what the refusal case relies on.
  Update `test_prompt_application_contains_only_the_guarded_final_payload`: insert `"instructions_left_out",` after `"system_fingerprint",` with the comment `# TASK-34000.35: one more lane flag (ADR-310 lists "lane flags" among an application's contents); never values or source text.` The `forbidden` list is unchanged.

- [ ] **Step 2: Dialog REDs** (create `Tests/UI/test_prompt_insertion_feedback.py`)

  ```python
  """TASK-34000.35 (L-26): Prompt insertion says what happens to {{name}} and
  to Instructions, before Apply and after insert, and a short insert stays
  readable. The shared dialog (TASK-199 harnesses) and the real Console."""

  from __future__ import annotations

  import pytest
  from textual.widgets import Button, Checkbox, Static

  from Tests.UI.test_prompt_variables_dialog import (
      BundledDialogHarness,
      DialogHarness,
      _painted_region_text,
      _request,
  )
  from tldw_chatbook.Widgets.Console.prompt_variables_dialog import (
      APPLY_BUTTON_ID,
      ORIGINAL_BUTTON_ID,
      STATUS_ID,
      SYSTEM_CHECKBOX_COPY,
      SYSTEM_CHECKBOX_ID,
  )

  # Mounted Console tests (Task 5) retain the configuration admitted at collection.
  pytestmark = [pytest.mark.asyncio, pytest.mark.bootstrap_profile]

  SUMMARIZE = "Summarize the following notes into Decisions and Action Items: {{notes}}"
  RENDERED = "Summarize the following notes into Decisions and Action Items: {notes}"


  async def _until(pilot, predicate, message):
      from Tests.UI.test_library_shell import _wait_for_condition

      await _wait_for_condition(pilot, predicate, message=message)


  @pytest.mark.parametrize("size", [(120, 40), (64, 24)], ids=["120x40", "64x24"])
  async def test_a_prompt_without_variables_names_its_literal_braces_and_its_instructions(size):
      """AC#4/#5 (L-26). RED on 5f89b829c1: the title is "Prompt variables",
      the status is empty and nothing says "Instructions"."""
      from tldw_chatbook.Widgets.Console.prompt_variables_dialog import (
          INSTRUCTIONS_ID, TITLE_ID,
      )

      app = BundledDialogHarness()
      async with app.run_test(size=size) as pilot:
          app.show(_request(system_text="Be terse.", user_text=SUMMARIZE, destination="append_active"))
          await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
          dialog = app.screen
          assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Use prompt in Console"
          assert str(dialog.query_one(f"#{STATUS_ID}", Static).renderable) == (
              "No variables — {{notes}} will be inserted as {notes}"
          )
          line = dialog.query_one(f"#{INSTRUCTIONS_ID}", Static)
          assert line.display and str(line.renderable) == "Instructions not applied."
          assert _painted_region_text(line) == "Instructions not applied."
          checkbox = dialog.query_one(f"#{SYSTEM_CHECKBOX_ID}", Checkbox)
          assert str(checkbox.label) == SYSTEM_CHECKBOX_COPY == (
              "Replace the current session System prompt with this System lane"
          ), "ADR-310 copy unchanged (guard)"
          assert checkbox.value is False, "ADR-310 default unchanged (guard)"
          apply_button = dialog.query_one(f"#{APPLY_BUTTON_ID}", Button)
          assert 0 <= apply_button.region.y < size[1], "Apply stays reachable at the floor"

          checkbox.focus()
          await _until(pilot, lambda: dialog.focused is checkbox, "checkbox never focused")
          await pilot.press("space")
          await _until(pilot, lambda: not line.display, "the Instructions line never cleared")
          assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Use prompt in Console"


  async def test_a_prompt_with_variables_keeps_its_title_and_still_names_literal_braces():
      """AC#4. RED on 5f89b829c1: the status is empty."""
      from tldw_chatbook.Widgets.Console.prompt_variables_dialog import TITLE_ID

      app = DialogHarness()
      async with app.run_test(size=(120, 40)) as pilot:
          app.show(_request(user_text="Hello {name}; literal {{name}}."))
          await _until(pilot, lambda: bool(app.screen.query(f"#{STATUS_ID}")), "dialog never mounted")
          dialog = app.screen
          assert str(dialog.query_one(f"#{TITLE_ID}", Static).renderable) == "Prompt variables"
          assert str(dialog.query_one(f"#{STATUS_ID}", Static).renderable) == (
              "{{name}} will be inserted as {name}"
          )


  @pytest.mark.parametrize("control", [APPLY_BUTTON_ID, ORIGINAL_BUTTON_ID])
  async def test_the_dialog_application_carries_its_receipt_facts(control):
      """R5/PF1. RED on 5f89b829c1: AttributeError: instructions_left_out."""
      app = DialogHarness()
      async with app.run_test(size=(120, 40)) as pilot:
          app.show(_request(system_text="Be terse.", user_text=SUMMARIZE, destination="append_active"))
          await _until(pilot, lambda: bool(app.screen.query(f"#{control}")), "dialog never mounted")
          button = app.screen.query_one(f"#{control}", Button)
          button.focus()
          await _until(pilot, lambda: app.screen.focused is button, "button never focused")
          await pilot.press("enter")
          await _until(pilot, lambda: bool(app.results), "the dialog never dismissed")
      application = app.results[0]
      assert application.instructions_left_out is True
      assert application.user_text == (RENDERED if control == APPLY_BUTTON_ID else SUMMARIZE)
  ```

- [ ] **Step 3: Editor-hint RED** (append to `Tests/UI/test_library_prompts_room_and_hint.py`)

  ```python
  async def test_the_prompt_editor_explains_double_braces_as_they_are_typed(tmp_path):
      """AC#4 (L-26, ruling R8). RED on 5f89b829c1: no #library-prompt-escape-hint."""
      from collections.abc import Mapping

      from textual.widgets import Static, TextArea

      from Tests.UI.test_library_prompts_canvas import _open_prompt_editor

      _db, ids, host = _prompts_host(tmp_path, [
          ("Summarize meeting notes", "", "Be terse.",
           "Summarize the following notes into Decisions and Action Items: {{notes}}"),
          ("Plain prompt", "", "", "Say hello."),
      ])
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_for_library_shell(screen, pilot)
          await _open_prompt_editor(screen, pilot, ids[0])
          hint = await _wait_for_selector(screen, pilot, "#library-prompt-escape-hint")
          await _wait_for_condition(pilot, lambda: hint.display, message="hint hidden for {{notes}}")
          assert str(hint.renderable) == (
              "{{notes}} is inserted as the literal text {notes}; write {notes} "
              "with single braces to be asked for a value."
          )

          await _open_prompt_editor(screen, pilot, ids[1])
          # PF3 (pre-flight D3): _open_prompt_editor returns once ANY detail is
          # set, which is still prompt 1's here; wait for prompt 2's.
          await _wait_for_condition(
              pilot,
              lambda: screen._prompts_state.selected_prompt_id == ids[1]
              and isinstance(screen._prompts_state.detail, Mapping)
              and screen._prompts_state.detail.get("id") == ids[1],
              message=lambda: f"prompt 2 never opened: {screen._prompts_state.selected_prompt_id!r}",
          )
          await _wait_for_condition(
              pilot,
              lambda: not screen.query_one("#library-prompt-escape-hint", Static).display,
              message="the hint stayed for a prompt without {{name}}",
          )
          hint = screen.query_one("#library-prompt-escape-hint", Static)
          area = screen.query_one("#library-prompt-user", TextArea)
          area.focus()
          await _wait_for_condition(pilot, lambda: screen.focused is area, message="Message template never focused")
          area.move_cursor(area.document.end)  # setup: the typed keys below are the user's input
          await pilot.press("space", "left_curly_bracket", "left_curly_bracket", "x",
                            "right_curly_bracket", "right_curly_bracket")
          await _wait_for_condition(
              pilot, lambda: hint.display and "{{x}}" in str(hint.renderable),
              message=lambda: f"hint never followed the typing: {hint.display} {hint.renderable!s}",
          )
  ```

  (If Textual names the brace keys differently, read `textual.keys` for the names and use those; the keys must reach the TextArea as typed characters.)

- [ ] **Step 4: Journeys lane flag** (edit `Tests/UI/test_library_prompt_console_journeys.py`; the direct-path test is not edited)
  - In the keyboard journey, after `assert application.apply_system and application.apply_user` add `assert application.instructions_left_out is False`; after the original-placeholders application add `assert applications[1].instructions_left_out is True`.

- [ ] **Step 5: Run the REDs**

  ```zsh
  t Tests/Prompt_Management/test_prompt_variables.py -k "escaped or lane_flag or receipt or notice or hint or only_the_guarded"
  tl Tests/UI/test_prompt_insertion_feedback.py Tests/UI/test_library_prompts_room_and_hint.py Tests/UI/test_library_prompt_console_journeys.py
  ```
  Expected: pure nodes `ImportError`/`TypeError: __init__() got an unexpected keyword argument 'instructions_left_out'`; the field-tuple pin fails on the missing name; dialog nodes fail at the title assert (`'Prompt variables'`) or the empty status; the facts node fails with `AttributeError: … 'instructions_left_out'`; the hint node fails at `_wait_for_selector` naming `#library-prompt-escape-hint`; the journeys keyboard test fails with the same `AttributeError` (the pager nodes stay green).

- [ ] **Step 6: Implement `prompt_variables.py`** — the Interfaces names. `escaped_variable_names` walks each lane with the lexer's own rules (`{{` + `_variable_at`-style name scan + `}`; consume a second `}` when present; a `{` that starts a valid `{name}` is a variable and is skipped whole; `}}` is skipped). `literal_brace_notice`/`literal_brace_hint` format names with `{` / `}` around them exactly as the table shows; `prompt_insert_receipt` takes a count and the flag and never sees a name. Google docstrings; the module docstring gains one line: "It also states, for the dialog and the editor hint, which `{{name}}` escapes a lane holds."

- [ ] **Step 7: Implement the dialog**
  - `compose`: the header Static gets `id=TITLE_ID` and the text `self._title_copy`; right after the `#prompt-variables-system-authorization` row (inside the `if self.request.system_text is not None:` block) yield `Static(INSTRUCTIONS_NOT_APPLIED_COPY, id=INSTRUCTIONS_ID, markup=False)` with `display = not self._system_selected`. No CSS rule (boot sheet must not grow; an unstyled Static fills the width and wraps).
  - `_title_copy` property: `USE_PROMPT_TITLE if self._plan.is_valid and not self._plan.variables else VARIABLES_TITLE`.
  - `_status_copy`: after the two blocking branches, return `literal_brace_notice(self._active_escaped_names, has_variables=bool(self._plan.variables))` (which is `""` without names). `_active_escaped_names` = `escaped_variable_names(self.request.system_text if self._system_selected else None, self.request.user_text)`.
  - `_sync_action_state`: also update the title Static and the Instructions line's `display` (query by id; the line exists only when a System lane exists).
  - `_application(render)`: pass `instructions_left_out=self.request.system_text is not None and not apply_system` (both Apply and "Use original placeholders").

- [ ] **Step 8: Implement the editor hint**
  - Canvas: after the `#library-prompt-user` TextArea in the Basic region, yield `Static(literal_brace_hint(names), id="library-prompt-escape-hint", classes="library-prompt-field-hint", markup=False)` with `display = bool(names)`, `names = escaped_variable_names(basic_system, basic_user)`. Add `_sync_escape_hint(self) -> None` (reads both TextAreas, updates text and display; swallows `NoMatches`) and call it first thing in `_basic_prompt_text_changed` after `event.stop()`. Import the two helpers from `tldw_chatbook.Prompt_Management.prompt_variables` (already on Library's pre-import closure through the dialog).
  - No screen change: the Library and Console fast paths keep building their applications as today (`instructions_left_out` defaults to `False`, which is true there: a fast-path Prompt has no System lane).

- [ ] **Step 9: Green, mutations, neighbours**
  - `t Tests/Prompt_Management/test_prompt_variables.py` (whole, 89 + new) and `tl Tests/UI/test_prompt_insertion_feedback.py Tests/UI/test_library_prompts_room_and_hint.py Tests/UI/test_library_prompt_console_journeys.py` → green.
  - Mutations: (M1) `_title_copy` always `VARIABLES_TITLE` → the 64x24/120x40 title asserts fail; (M2) `instructions_left_out=False` always → the facts node fails; (M3) treat `{{"` as an escape start (drop the name check) → the JSON parameter fails; (M4) never call `_sync_escape_hint` on change → the hint typing step fails.
  - `tw Tests/UI/test_prompt_variables_dialog.py Tests/UI/test_library_crit8_polish_media.py` → no new ids against `$S/base-prompt-reds.txt` / `$S/base-conv-reds.txt` (the existing dialog pins: `test_real_bundle_keeps_one_scroll_owner_and_fixed_actions_reachable[64x24]` must stay green with the new Instructions row).
  - Prompt family (`tw $PROMPT_FAM`) → no new ids. `tn Tests/UI/test_library_shell.py -k "prompt"` vs base → no new ids.
  - `git diff --stat -- tldw_chatbook/UI/Screens/library_screen.py backlog/decisions` → empty (PF1). `adr`, `mk` → pass; quote `adr`.
  - User Guide: `prompts.md` "Prompt variables at insertion time": after the `{{customer}}` paragraph add the editor hint (its exact sentence for `{{customer}}`), the dialog's "{{name}} will be inserted as {name}" line, its "Use prompt in Console" title when there are no variables, and the "Instructions not applied." line under the checkbox; rename "The shared **Prompt variables** dialog" to "The shared dialog (titled **Prompt variables** when the Prompt has variables, **Use prompt in Console** when it has none)". `context-and-rag.md`: the same title sentence after its "**Prompt variables** dialog" mention.
  - `tcount` → 13.

- [ ] **Step 10: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Prompt_Management/prompt_variables.py \
    tldw_chatbook/Widgets/Console/prompt_variables_dialog.py \
    tldw_chatbook/Widgets/Library/library_prompts_canvas.py \
    Tests/Prompt_Management/test_prompt_variables.py Tests/UI/test_prompt_insertion_feedback.py \
    Tests/UI/test_library_prompts_room_and_hint.py Tests/UI/test_library_prompt_console_journeys.py \
    Docs/User_Guide/library/prompts.md Docs/User_Guide/console/context-and-rag.md
  git commit -m "feat(prompts): say what {{name}} inserts and when Instructions are left out

  TASK-34000.35 L-26 (AC#4, dialog half of AC#5): the Prompts editor hints
  that {{name}} inserts the literal {name}; the shared dialog is titled
  'Use prompt in Console' when there are no variables, names the literal
  braces before Apply, and shows 'Instructions not applied.' beside the
  unchanged ADR-310 checkbox. Applications carry one more lane flag,
  instructions_left_out, for Console's receipt.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 5: L-26, Console's receipt, and a short prompt insert stays text (receipt + chip halves of AC#4/#5)

Dossier §1 L-26 "Chip". `_apply_guarded_prompt_application` (`UI/Console_Modules/prompts.py:2048-2170`) inserts through `insert_text_as_paste` / `replace_snapshot_as_paste`, which collapse anything over `paste_collapse_threshold` (50, `config.py:1150`; `console_composer_bar.py:1964-1967`, `:5440-5446`), and it reports nothing on success. Rulings O1, O2, R5, R7, R15, PF1, PF4, PF7–PF9.

**Files:**
- Modify: `tldw_chatbook/Prompt_Management/prompt_variables.py` (`PROMPT_INSERT_LITERAL_MAX_CHARS = 400`, `PROMPT_INSERT_LITERAL_MAX_LINES = 6`, `prompt_insert_fits_literal`)
- Modify: `tldw_chatbook/Widgets/Console/console_composer_bar.py` (`replace_snapshot_as_paste`, `insert_pasted_text`, `insert_text_as_paste`: keyword-only `literal: bool = False`; the `insert_text_as_paste` docstring, PF8)
- Modify: `tldw_chatbook/UI/Console_Modules/prompts.py` (`_apply_guarded_prompt_application`: `literal=` at both insert sites and the count receipt on success; the `_console_command_insert_prompt` docstring, PF8). No fast-path change (PF1).
- Modify: `Tests/UI/test_console_composer_token_enter.py` and `Tests/UI/test_console_composer_token_expand_key.py` (`PROMPT_BODY` and its threshold assert, PF4)
- Modify: `Tests/Architecture/test_module_size_ratchet.py` (composer row)
- Test: `Tests/Prompt_Management/test_prompt_variables.py`, `Tests/UI/test_prompt_insertion_feedback.py` (append)
- Modify: `backlog/decisions/310-prompt-variable-grammar-and-guarded-insertion.md` (the presentation-only amendment), `Docs/User_Guide/console/chat-basics.md` (`:460-463` "Large pastes"), `Docs/User_Guide/console/context-and-rag.md` (`:928`), `Docs/User_Guide/library/prompts.md` (receipt sentence)

**Interfaces:**
- Consumes (Task 4): `PromptVariableApplication.instructions_left_out`, `prompt_insert_receipt(*, placeholder_count: int, instructions_left_out: bool) -> str | None`; `compile_prompt_variables` (already imported by `prompts.py`).
- Produces: `prompt_insert_fits_literal(text: str) -> bool` (`len(text) <= 400 and text.count("\n") < 6`); `ConsoleComposerBar.insert_text_as_paste(self, text: str, *, literal: bool = False) -> None`, `insert_pasted_text(self, text: str, *, literal: bool = False) -> None`, `replace_snapshot_as_paste(self, snapshot, text, *, literal: bool = False)`. `literal=True` means "never collapse" (the segment keeps `origin="paste"`); `False` keeps today's rule. Callers that pass nothing (the OS paste event, the image style token) are unaffected; one fake in `test_console_command_composer.py:2470` *receives* the keyword and turns vacuous (R15, follow-up).
- The receipt's count: `len(compile_prompt_variables(user_text=payload).variables)` over the inserted User payload (`""` when no User lane applies): the unique valid `{name}` spans the user now sees in the composer. Nothing is named.

- [ ] **Step 1: Pure RED** (append to `test_prompt_variables.py`)

  ```python
  def test_prompt_insert_fits_literal_is_six_lines_and_400_characters() -> None:
      from tldw_chatbook.Prompt_Management.prompt_variables import (
          PROMPT_INSERT_LITERAL_MAX_CHARS, PROMPT_INSERT_LITERAL_MAX_LINES,
          prompt_insert_fits_literal,
      )

      assert (PROMPT_INSERT_LITERAL_MAX_CHARS, PROMPT_INSERT_LITERAL_MAX_LINES) == (400, 6)
      assert prompt_insert_fits_literal("x" * 400)
      assert not prompt_insert_fits_literal("x" * 401)
      assert prompt_insert_fits_literal("\n".join(["line"] * 6))
      assert not prompt_insert_fits_literal("\n".join(["line"] * 7))
      assert prompt_insert_fits_literal("")
  ```

- [ ] **Step 2: Console REDs** (append to `Tests/UI/test_prompt_insertion_feedback.py`)

  ```python
  # --- Console: the count receipt, and literal text under the cap ------------

  ONE_LEFT = "Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer"


  def _recording_notify(app) -> list:
      calls: list = []
      app.notify = lambda message, **kwargs: calls.append((str(message), kwargs))
      return calls


  def _prompt_insert_channel():
      from tldw_chatbook.UI.Navigation.pending_handoff_store import HandoffChannel

      return HandoffChannel.CONSOLE_PROMPT_INSERT


  async def test_a_library_append_under_the_cap_is_text_with_a_receipt():
      """AC#5 (O2) + O1 receipt. RED on 5f89b829c1: the 70-character insert
      collapses into "Pasted text | 70 characters" and nothing is said."""
      from dataclasses import replace

      from Tests.UI.test_console_command_composer import _library_prompt_application
      from Tests.UI.test_console_send_acknowledgement import (
          build, eager_tasks, ready_console, until,
      )

      host, gateway, _timeline = build()
      async with host.run_test(size=(160, 45)) as pilot:
          with eager_tasks():
              console, composer = await ready_console(host, pilot, gateway)
              gateway.validation_release.set()
              composer.load_draft("")
              await until(lambda: composer.draft_text() == "")
              calls = _recording_notify(host.app_instance)
              application = replace(
                  _library_prompt_application(console, RENDERED), instructions_left_out=True,
              )
              host.app_instance.pending_handoffs.stage(_prompt_insert_channel(), application)
              await console._consume_pending_console_prompt_insert()
              await until(lambda: composer.draft_text() == RENDERED)
              shown = composer._display_draft_text()
              assert RENDERED in shown and "Pasted text" not in shown, shown
              assert composer.has_paste_segments(), "paste provenance kept (PF9)"
              await until(lambda: any(c[0].startswith("Prompt inserted") for c in calls))
              assert (ONE_LEFT + " · Instructions not applied", {"markup": False}) in calls, calls
              assert all("{" not in message for message, _kw in calls), calls  # names nothing (PF1)


  async def test_slash_prompt_under_the_cap_is_text_with_a_receipt(tmp_path):
      """AC#4/#5 (direct path). RED on 5f89b829c1: the body collapses and no receipt."""
      from Tests.UI.test_console_command_composer import _real_prompt_scope_service
      from Tests.UI.test_console_send_acknowledgement import (
          build, eager_tasks, press, ready_console, until,
      )

      host, gateway, _timeline = build()
      db, service = _real_prompt_scope_service(tmp_path)
      db.add_prompt(name="Summarize meeting notes", author="", details="",
                    system_prompt="", user_prompt=SUMMARIZE, keywords=[])
      host.app_instance.prompt_scope_service = service
      async with host.run_test(size=(160, 45)) as pilot:
          with eager_tasks():
              console, composer = await ready_console(host, pilot, gateway)
              gateway.validation_release.set()
              calls = _recording_notify(host.app_instance)
              composer.load_draft("/prompt Summarize meeting notes")
              await until(lambda: composer.draft_text() == "/prompt Summarize meeting notes")
              press(host, "enter", "\r")
              await until(lambda: composer.draft_text() == RENDERED)
              shown = composer._display_draft_text()
              assert RENDERED in shown and "Pasted text" not in shown, shown
              assert composer.has_paste_segments(), "paste provenance kept (PF9)"
              await until(lambda: any(c[0].startswith("Prompt inserted") for c in calls))
              assert (ONE_LEFT, {"markup": False}) in calls, calls
              assert all("{" not in message for message, _kw in calls), calls


  @pytest.mark.parametrize(
      ("payload", "count"),
      [
          ('{"key": "value"}', 0),       # the JSON escape {{"key": "value"}} rendered
          ("{X}", 1),                    # {{{name}}} rendered with value "X"
          ("{1x} and { a }", 0),         # not placeholder-shaped
          ("{a} {b} {a}", 2),            # unique names
      ],
  )
  def test_the_receipt_counts_placeholder_shaped_spans_only(payload, count):
      """Review Focus 4 (PF1): the count is the unique valid {name} spans the
      composer now shows. Guard (pure; the grammar already says so)."""
      from tldw_chatbook.Prompt_Management.prompt_variables import compile_prompt_variables

      assert len(compile_prompt_variables(user_text=payload).variables) == count


  @pytest.mark.parametrize("flow", ["append", "append-collapse-off", "slash"])
  async def test_a_prompt_over_the_cap_still_collapses(flow, tmp_path):
      """Guard (O2, R7, Review Focus 5): over the cap the paste rule still
      decides -- a chip when collapsing is on, text when it is off. Passes on
      5f89b829c1 and after."""
      from Tests.UI.test_console_command_composer import (
          _library_prompt_application, _real_prompt_scope_service,
      )
      from Tests.UI.test_console_send_acknowledgement import (
          build, eager_tasks, press, ready_console, until,
      )

      body = "w" * 401
      host, gateway, _timeline = build()
      if flow == "slash":
          db, service = _real_prompt_scope_service(tmp_path)
          db.add_prompt(name="Big", author="", details="", system_prompt="",
                        user_prompt=body, keywords=[])
          host.app_instance.prompt_scope_service = service
      async with host.run_test(size=(160, 45)) as pilot:
          with eager_tasks():
              console, composer = await ready_console(host, pilot, gateway)
              gateway.validation_release.set()
              composer.load_draft("")
              if flow == "append-collapse-off":
                  composer.collapse_large_pastes = False  # PF7: the setter
              if flow == "slash":
                  composer.load_draft("/prompt Big")
                  await until(lambda: composer.draft_text() == "/prompt Big")
                  press(host, "enter", "\r")
                  await until(lambda: composer.draft_text() == body)
              else:
                  host.app_instance.pending_handoffs.stage(
                      _prompt_insert_channel(), _library_prompt_application(console, body)
                  )
                  await console._consume_pending_console_prompt_insert()
                  await until(lambda: composer.draft_text() == body)
              shown = composer._display_draft_text()
              if flow == "append-collapse-off":
                  assert body[:20] in shown and "characters" not in shown, shown
              else:
                  assert composer.has_paste_segments(), shown
                  assert "characters" in shown and body[:20] not in shown, shown
  ```

- [ ] **Step 3: The two `/prompt` token pins follow the cap** (O2, PF4)
  - `test_console_composer_token_enter.py` and `test_console_composer_token_expand_key.py` (`:46`): `PROMPT_BODY = "Triage this incident: list the failing worker, the cause and a fix. " * 6` (414 characters) with a comment: `# TASK-34000.35 (owner ruling 2026-12-13): a prompt insert under 6 lines / 400 characters now lands as text; this flow pins a collapsed prompt token, so its body sits above the cap.`
  - In each, `assert len(PROMPT_BODY) > composer.paste_collapse_threshold` (token_enter's `prompt_insert` flow; expand_key `:114`) → `assert len(PROMPT_BODY) > PROMPT_INSERT_LITERAL_MAX_CHARS` (import it inside the test body).
  - token_enter's module docstring, first paragraph: add "(TASK-34000.35: a `/prompt` insert collapses only above 6 lines or 400 characters.)"
  - Both files carry `pytestmark = pytest.mark.bootstrap_profile` already. Run each whole with `tl` before and after (the light lane runs only their lane nodes, so a `[prompt-before]`/`[prompt-after]` break would first show in nightly).

- [ ] **Step 4: Run the REDs**

  ```zsh
  t Tests/Prompt_Management/test_prompt_variables.py -k "fits_literal"
  tl Tests/UI/test_prompt_insertion_feedback.py
  ```
  Expected: `ImportError` for the cap names; the two Console nodes fail at `"Pasted text" not in shown` (`'Pasted text | 70 characters | Ctrl+E expand'`); the count and over-cap guards pass. (`TypeError` on `replace(... instructions_left_out=...)` would mean Task 4 is missing: stop.)

- [ ] **Step 5: Implement**
  1. `prompt_variables.py`: the two constants (a comment: "sized so a typical prompt plus a typed question fits the composer's MAX_DRAFT_ROWS = 8; not a guarantee, R7") and `prompt_insert_fits_literal`.
  2. Composer: `replace_snapshot_as_paste(..., *, literal: bool = False)`: `should_collapse = not literal and self.collapse_large_pastes_enabled and len(text) > self.paste_collapse_threshold`. `insert_pasted_text(self, text, *, literal=False)`: add `not literal and` at the front of its `should_collapse` expression. `insert_text_as_paste(self, text, *, literal=False)`: forward `literal=literal`, and reword its docstring (PF8): it behaves like a user's paste "except that `literal=True` keeps a short prompt insert as visible text (TASK-34000.35); the segment keeps paste provenance either way". One `Args:` line each.
  3. Console `prompts.py`, `_apply_guarded_prompt_application`: per branch, `payload` = `replacement_text` (replace) or `application.user_text or ""` (append, before the `"\n"` prefix); pass `literal=prompt_insert_fits_literal(payload)` to `replace_snapshot_as_paste` and both `insert_text_as_paste` calls. Before `return True`:

     ```python
             receipt = prompt_insert_receipt(
                 placeholder_count=len(
                     compile_prompt_variables(user_text=inserted_user_text).variables
                 ),
                 instructions_left_out=application.instructions_left_out,
             )
             if receipt is not None:
                 self.app_instance.notify(receipt, markup=False)
     ```
     where `inserted_user_text` is the payload the composer received (`""` when `apply_user` is false or nothing was inserted).
  4. `_console_command_insert_prompt` docstring (PF8): "…via paste semantics, so a body over 6 lines or 400 characters still collapses to a token exactly like a real paste would; a shorter one lands as text."
  5. Imports: add `prompt_insert_fits_literal` and `prompt_insert_receipt` to `prompts.py`'s existing `prompt_variables` import.

- [ ] **Step 6: ADR-310 amendment** (its own section, appended before `## Links`; PF1 means there is no other amendment):

  ```markdown
  ## Amendment 2026-12-13: prompt insertion presentation (owner ruling 2026-12-13, TASK-34000.35)

  The grammar, the System checkbox copy and its Off default above are unchanged.

  A User payload of at most 6 lines and 400 characters is inserted into the
  Console composer as literal text, not a collapsed paste token, at every entry
  point (`/prompt`, the picker, Library `Use in Console`). A longer payload
  keeps the ordinary paste rule (collapsed above the configured threshold,
  never when collapsing is off). The cap is sized so a typical prompt plus a
  typed question fits the composer's eight visible rows; it bounds lines and
  characters separately, so it is not a guarantee. A literal insert keeps its
  paste provenance, so it is never parsed as a command. This reverses the
  paste-semantics presentation of prompt inserts (Task 12's
  `insert_text_as_paste`; described in TASK-33622.1's tests); TASK-33622.1's
  Enter-always-sends ruling (owner 2026-10-30) is unchanged.

  After an insert, Console states how many placeholders were left unfilled and
  that the composer shows them, and whether the Prompt's Instructions were not
  applied (the `instructions_left_out` lane flag). It names no variable.
  ```

- [ ] **Step 7: Green, mutations, neighbours**
  - `t Tests/Prompt_Management/test_prompt_variables.py`; `tl Tests/UI/test_prompt_insertion_feedback.py Tests/UI/test_console_composer_token_enter.py Tests/UI/test_console_composer_token_expand_key.py` → green (token_enter 14 passed and expand_key whole, none lost).
  - Mutations: (M1) `<=` → `<` at 400 → the boundary pure test fails; (M2) drop `literal=` at the append site → the Library-append node fails; (M3) drop the receipt `notify` → both Console nodes fail at the receipt wait; (M4) `literal=True` always → the over-cap guard fails; (M5, PF1) make the receipt list the names (`", ".join("{" + n + "}" …)`) instead of the count → both Console nodes fail at the no-`{` assert.
  - `tw $PROMPT_FAM --junitxml=$S/t5-prompt.xml; reds … | comm -13 $S/base-prompt-reds.txt -` → only the R15 nodes in `test_console_command_composer.py` may appear, and only under `tw` (they die at setup CI-shaped on base and head). Name them in the report.
  - Ratchet: composer row 7253 → measured, comment "2026-12-13, TASK-34000.35 L-26 (owner rule: raise by the change's own lines): a prompt insert under the cap stays literal (`literal=` on the two paste entry points)". `rat`, `adr`, `mk` → pass.
  - User Guide: `chat-basics.md` "Large pastes": "A text file you insert becomes a token too, and so does a `/prompt` or Library prompt insert over 6 lines or 400 characters; a shorter prompt insert lands as plain text (still as a paste, never a command)." `context-and-rag.md:928`: "A prompt body over 6 lines or 400 characters arrives as a collapsed paste token; a shorter one lands as text." `prompts.md`: after the dialog lines (Task 4), "After it inserts, Console says how many placeholders were left unfilled — for example `Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer` — and adds `· Instructions not applied` when the Prompt's Instructions were left out."
  - `tcount` → 16.

- [ ] **Step 8: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Prompt_Management/prompt_variables.py \
    tldw_chatbook/Widgets/Console/console_composer_bar.py tldw_chatbook/UI/Console_Modules/prompts.py \
    Tests/Prompt_Management/test_prompt_variables.py Tests/UI/test_prompt_insertion_feedback.py \
    Tests/UI/test_console_composer_token_enter.py Tests/UI/test_console_composer_token_expand_key.py \
    Tests/Architecture/test_module_size_ratchet.py \
    backlog/decisions/310-prompt-variable-grammar-and-guarded-insertion.md \
    Docs/User_Guide/console/chat-basics.md Docs/User_Guide/console/context-and-rag.md Docs/User_Guide/library/prompts.md
  git commit -m "feat(console-prompts): a short prompt insert stays text, and Console says what it left out

  TASK-34000.35 L-26 (owner rulings 2026-12-13): every prompt entry point
  inserts up to 6 lines / 400 characters as literal text (the chip above
  that), and a receipt counts the placeholders left unfilled and says when
  Instructions were not applied; it names no variable. Reverses the paste
  presentation of prompt inserts (ADR-310 amendment); TASK-33622.1's
  Enter-always-sends ruling is unchanged.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Task 6: L-31, the reader header becomes one compact block (AC#3, part 1)

Dossier §1 L-31 and §3. At 120x36 the header is heading 1 + modes 1 + stacked actions 7 + margin + status 2 + margin (`library_conversation_reader.py:257-385`, `css/features/_library.tcss:194-235`). This task drops the heading and "Link to workspace", turns the actions into one wrapping row with a one-line reason under it, makes the status one line, and keeps one margin. Find stays (Task 7). Rulings O3, R10, R11, R13, R9.

**#4026 context to keep intact** (Task 7 applies its hunks with `git apply`): in `compose`, the three comment lines starting `# (task-32056) The hand-off is header chrome, beside Read/Info,` stay verbatim (rewrite the comment only from its fourth line); do not touch the status `Static(...)` construction lines or anything from the Find `Input` down; in `sync_state` add lines only after `retry.display = …`; add any new method after `_reveal_reader_focus`, not before `move_find_match`; add any `__init__` field above `self._message_sync_generation = 0`.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_conversation_reader.py`
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (delete the `@on(Button.Pressed, "#library-conversation-link-workspace")` handler `link_selected_conversation_to_workspace`; `_link_selected_conversation_to_workspace` stays — Use as source calls it)
- Modify: `tldw_chatbook/css/features/_library.tcss` (`:194-235`) and the generated `tldw_chatbook/css/screen_agentic_library.tcss` (via `build_css.py`)
- Modify: `Tests/UI/test_library_crit8_conversation_handoff.py`, `Tests/UI/test_library_crit10_layout.py`, `Tests/Architecture/test_screen_size_ratchet.py`
- Test: `Tests/UI/test_library_conversations_listed_item_and_room.py` (append)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (controls table `:596-601`, the reader paragraph `:604-611`, the link-on-use paragraph `:841-858`)

**Interfaces:**
- Consumes (Task 2): `loaded_actions_in_results`; the test helpers.
- Produces (rw module level):
  - `LIBRARY_CONVERSATION_LINK_ON_USE_REASON = "Adds it to this workspace first — you can undo."`
  - `conversation_action_columns(widths: Sequence[int], available: int) -> int` — `available <= 0` or one width → `max(1, len(widths))`; all fit → `len(widths)`; else two columns (column widths `max(widths[0::2])`, `max(widths[1::2])`) when they fit → `2`; else `1`.
  - `LibraryConversationReader._sync_action_row_fit(self) -> None` (labels of displayed `Button` children of `.library-conversation-reader-actions`, each `cell_len(str(label)) + 2`, against `self.content_size.width`; sets `library-conversation-actions-two-col` when 2 and the row has more than 2 buttons, `library-conversation-actions-stacked` when 1 and more than 1; skips while `content_size.width == 0`). Class names are library-prefixed so the splitter routes their rules out of the boot bundle (PF2).

- [ ] **Step 1: Write the REDs** (append to the Conversations file)

  ```python
  # --- L-31 (AC#3, part 1): one compact header ---------------------------------


  def test_the_action_row_wraps_to_two_columns_then_stacks():
      """R10. RED on 5f89b829c1: ImportError (capability-absent)."""
      from tldw_chatbook.Widgets.Library.library_conversation_reader import (
          conversation_action_columns,
      )

      widths = (21, 15, 22)  # "Resume conversation", "Use as source", "Archive conversation"
      assert conversation_action_columns(widths, 68) == 3
      assert conversation_action_columns(widths, 48) == 2
      assert conversation_action_columns(widths, 30) == 1
      assert conversation_action_columns(widths, 0) == 3
      assert conversation_action_columns((21,), 10) == 1


  @pytest.mark.parametrize(
      ("size", "status_row"), [((120, 36), 5), ((80, 24), 4)], ids=["120x36", "80x24"]
  )
  async def test_the_reader_header_is_one_compact_block(size, status_row):
      """AC#3 part 1 (O3). RED on 5f89b829c1: the status line sits at reader
      row 11 (two rows) at 120x36 under a heading and a 7-row action stack."""
      _app, host = _host()
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          reader = screen.query_one("#library-conversation-reader")
          status = screen.query_one("#library-conversation-reader-status", Static)
          # PF3: the row fit relayouts after load; wait on the asserted geometry.
          await _wait_for_condition(
              pilot,
              lambda: status.region.height == 1
              and status.region.y - reader.region.y + 1 <= status_row,
              message=lambda: f"status at reader row {status.region.y - reader.region.y + 1}, "
              f"{status.region.height} rows (want <= {status_row}, 1)",
          )
          assert "Conversation reader" not in _painted_region(screen, reader)
          assert not screen.query("#library-conversation-link-workspace")
          reason = screen.query_one("#library-conversation-open-console-blocked", Static)
          assert str(reason.renderable) == "Adds it to this workspace first — you can undo."
          if size == (120, 36):
              assert _painted_region(screen, reason).strip() == str(reason.renderable)
          row = screen.query_one(".library-conversation-reader-actions")
          for button in row.query(Button).results(Button):
              if button.display:
                  assert reader.region.contains_region(button.region), button.id
                  assert cell_len(str(button.label)) <= button.content_region.width, button.id


  async def test_the_status_tooltip_carries_a_markup_shaped_title_literally():
      """Review Focus 6 (R13). RED on 5f89b829c1: the status has no tooltip."""
      from rich.text import Text

      records = _golden_conversations()
      records[0]["title"] = "[b]Release[/b] notes [/]"
      _app, host = _host(records)
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          status = screen.query_one("#library-conversation-reader-status", Static)
          await _wait_for_condition(
              pilot, lambda: status.tooltip is not None, message="the status has no tooltip",
          )
          assert Text.from_markup(str(status.tooltip)).plain == str(status.renderable)
          assert "[b]Release[/b] notes [/]" in str(status.renderable)
  ```

  Add `from rich.cells import cell_len` to the file's imports.

- [ ] **Step 2: Run the REDs** — `t Tests/UI/test_library_conversations_listed_item_and_room.py -k "wraps or header or tooltip"`. Expected: `ImportError: conversation_action_columns`; the header node fails at its geometry wait ("status at reader row 11, 2 rows" at 120x36); the tooltip node fails at "the status has no tooltip".

- [ ] **Step 3: Implement the widget**
  1. `compose`: delete the `Static("Conversation reader", …)` line. The actions container becomes `Horizontal(classes="ds-toolbar library-conversation-reader-actions")` holding only Buttons, in this order: Resume/Restore-and-resume, Use as source, Archive, Restore only, Undo link, Try again. The `Link to workspace` Button is gone. Task 2's `undo.disabled = not self.state.loaded_actions_in_results` line moves with the Undo button into the new row (and its `sync_state` twin stays), so Undo stays fenced. Right after the row yield the reason Static (`#library-conversation-open-console-blocked`) and then the receipt Static (`#library-conversation-link-receipt`), both unchanged in id, class and visibility logic. Rewrite the header comment from its fourth line: "…Stacked, not / a row, until TASK-34000.35 (L-31): one row that wraps to two columns, then one per row, only when its labels do not fit (`conversation_action_columns`); the reason and the receipt sit directly under it."
  2. `library_conversation_block_sentence`: the `link_offered` branch returns `LIBRARY_CONVERSATION_LINK_ON_USE_REASON`; update the `link_offered` Args line ("whether Use as source links the conversation on press") and the comment (task-32107's rule now said in one line, O3).
  3. `sync_state`: remove the `link = self.query_one("#library-conversation-link-workspace", Button)` lookup and `link.display = …`. After `retry.display = …` add the status tooltip (`status.tooltip = escape_markup(self._status_text())`) and `self._sync_action_row_fit()`. `on_mount` already calls `sync_state`; also call `_sync_action_row_fit()` from `on_resize`.
  4. Add `conversation_action_columns`, the constant, `_ACTION_BUTTON_CHROME = 2` and `_sync_action_row_fit` (after `_reveal_reader_focus`). Imports: `Sequence`, `cell_len` (`rich.cells`), `escape_markup` (`tldw_chatbook.Utils.input_validation`) — all already loaded on the Library route.
  5. Remove the now-unused `Vertical` import only if nothing else uses it.

- [ ] **Step 4: Implement the CSS** (`_library.tcss`)
  - `.library-conversation-reader-modes, .library-conversation-reader-actions`: `margin: $ds-space-0;` (was `0 0 1 0`).
  - New, after the `.library-conversation-reader-modes { margin }` rule:

    ```css
    /* TASK-34000.35 (L-31): one action row that wraps. The reader measures its
       labels (conversation_action_columns) and adds one of these only when a
       single row would clip them: two columns first, one per row last. The
       modifiers are library-prefixed so this rule leaves the boot bundle. */
    .library-conversation-reader-actions.library-conversation-actions-two-col {
        layout: grid;
        grid-size: 2;
        grid-columns: auto auto;
        grid-rows: $ds-size-1;
    }

    .library-conversation-reader-actions.library-conversation-actions-stacked {
        layout: vertical;
    }
    ```
  - `.library-conversation-reader-block-reason`: `padding: $ds-space-0;` (the 47-cell reason must fit the 48-cell reader at 120x36).
  - `#library-conversation-reader-status`: `height: $ds-size-1;`, add `text-wrap: nowrap;` and `text-overflow: ellipsis;`; keep its bottom margin (the one margin, O3).
  - `css` → rebuild + governance + bundle sync + boot bytes all pass. **Boot CSS byte-identical (PF2):** `git diff --stat $BASE -- tldw_chatbook/css/tldw_cli_modular.tcss` prints nothing (the proof), and `t Tests/Performance/test_boot_css_byte_budget.py -s` passes on `$W` (quote any measurement it prints beside base's from `tb … -s`). `grep -n "actions-two-col\|actions-stacked" tldw_chatbook/css/screen_agentic_library.tcss` finds both rules there.

- [ ] **Step 5: Screen** — delete `link_selected_conversation_to_workspace` (the @on handler for the removed button). `grep -rn "link_selected_conversation_to_workspace\b" tldw_chatbook Tests` → only `_link_selected_conversation_to_workspace` remains.

- [ ] **Step 6: Re-pin crit8 and crit10** (bodies and docstrings only; keep every test name)
  - crit8 `test_workspace_refusal_is_inline_with_a_link_action` and `test_mounted_reader_offers_the_link_then_enables_the_handoff`: the reason equals `"Adds it to this workspace first — you can undo."`; the link button is absent (`assert not …query("#library-conversation-link-workspace")`); the mounted test resolves the block by pressing "Use as source" with `app.open_chat_with_handoff = lambda payload, **kw: None` and then asserts the membership, the receipt and the hidden reason. `test_linking_clears_the_inline_refusal`, `test_link_is_withheld_while_the_selection_outruns_the_transcript`, `test_non_linkable_block_keeps_its_own_recovery_copy`: replace each link-button `query_one(...).display is False` with the button's absence, and keep their real claim (no link offered: `"Adds it to this workspace first" not in str(<use-source>.tooltip or "")` and the reason line shows the load or detail sentence). `test_blocked_state_paints_the_action_name_once` (PF10, its `"not in this workspace" in str(blocked.renderable)` at `:466`): assert `str(blocked.renderable) == "Adds it to this workspace first — you can undo."` instead; its one-name/one-sentence asserts (`"Use as source" not in …`, reason == tooltip) stay.
  - crit10: `BLOCK_SENTENCE = "Adds it to this workspace first — you can undo."`; `test_a_block_a_link_cannot_resolve_still_refuses` and `test_a_stale_page_refuses_instead_of_promising_a_link`: the link button's absence; `test_undo_rechecks_workspace_before_the_reader_refreshes`: create the link with "Use as source" (`host.tldw_app.open_chat_with_handoff = lambda payload, **kwargs: None`) instead of the removed button; `test_the_reason_line_sits_directly_under_the_action_it_describes`: the reason's previous sibling among the reader's children is the actions row, and that row contains `#library-conversation-use-source` (docstring: the deixis is gone, so the line belongs under the row).

- [ ] **Step 7: Green, mutations, neighbours**
  - `tl Tests/UI/test_library_conversations_listed_item_and_room.py Tests/UI/test_library_crit8_conversation_handoff.py Tests/UI/test_library_crit10_layout.py Tests/UI/test_library_notes_wave_editor_keys.py Tests/UI/test_library_notes_riders_r_editor.py` → green.
  - Mutations: (M1) never add `library-conversation-actions-two-col` → the 120x36 header node fails at the button-in-reader assert or the geometry wait; (M2) put the margin back on the actions row → the 120x36 geometry wait fails; (M3) status `height: auto` → the geometry wait fails at "2 rows" (rebuild with `css` before running, and again after restoring); (M4, PF2) rename one modifier to a bare `-two-col` in the CSS and the widget → `test_boot_css_byte_budget.py` / the boot diff shows the rule in `tldw_cli_modular.tcss`; restore and rebuild.
  - Families (`tw $CONV_FAM`, `tn …test_library_shell.py -k conversation` vs base) → no new ids. Expect `test_library_crit9_rail.py` unchanged (R9).
  - Screen ratchet → measured (−1 method: 1319 → 1318 after Task 3's helper), dated comment "TASK-34000.35 L-31: 'Link to workspace' is gone (Use as source links on use)". `rat`, `adr`, `mk` → pass.
  - User Guide `media-and-conversations.md`: delete the "Link to workspace" table row; the "Use as source" row says the line under the action row reads "Adds it to this workspace first — you can undo."; the reader paragraph drops 'headed **"Conversation reader"**', says the status is one line (the full text in its tooltip) and the actions wrap onto a second row in a narrow pane; the link-on-use paragraph quotes the new sentence and drops "The separate **Link to workspace** button is still there…".
  - `tcount` → 16.

- [ ] **Step 8: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_conversation_reader.py tldw_chatbook/UI/Screens/library_screen.py \
    tldw_chatbook/css/features/_library.tcss tldw_chatbook/css/screen_agentic_library.tcss \
    Tests/UI/test_library_conversations_listed_item_and_room.py Tests/UI/test_library_crit8_conversation_handoff.py \
    Tests/UI/test_library_crit10_layout.py Tests/Architecture/test_screen_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "fix(library-conversations): the reader header is one compact block

  TASK-34000.35 L-31 (owner-approved cuts): no 'Conversation reader' heading,
  one action row that wraps only when it must, a one-line reason ('Adds it to
  this workspace first — you can undo.'), a one-line status with its full
  text in a tooltip, one margin, and no 'Link to workspace' (Use as source
  links on use).

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```
  (If `build_css.py` regenerates other generated sheets too, stage exactly the files `git status` shows it changed and say so.)

---

## Task 7: L-31, Find on demand with Ctrl+F, PR #4026's hunks (AC#3, part 2) — LAST

Dossier §3 L-31 and §5 (#4026). Find (`Input` 3 rows + margin + navigation + position) is always mounted and visible in Read mode, and `ctrl+f` is bound only for the Media reader (`library_screen.py:1309`, gated by the Media group in `check_action`). PR #4026 (LIB-08) makes it on demand; this task copies its hunks byte-for-byte (R12).

**Step 0 (PF6): has #4026 merged?** `gh pr view 4026 --repo rmusser01/tldw_chatbook --json state,mergedAt,headRefOid`. If it is `MERGED`, the coordinator rebases this branch onto `origin/dev` first (`git rebase origin/dev`; re-measure every ratchet row; rerun Tasks 2–6's files), and this task **skips Steps 3–4** (the copy and the wiring are already on dev): it writes the Step 1 REDs (expected to pass on the rebased base except where Task 6 is needed, so read each and report), does Step 5's re-pins only where dev lacks them, and runs Step 6. If it is still open, apply as planned: at 2c97daa486 the five reader hunks are byte-identical to ff19df8d13's and `git apply` is safe.

**Files:**
- Modify: `tldw_chatbook/Widgets/Library/library_conversation_reader.py` (#4026's hunks: `_find_open`, the Find toggle in the modes row, Find/navigation/position visibility in `compose` and `sync_state`, `handle_find_toggle_pressed`, `toggle_find_bar`)
- Create: `tldw_chatbook/UI/Library_Modules/library_keyboard_focus.py` (only #4026's `conversation_find_available` and `toggle_conversation_find`)
- Modify: `tldw_chatbook/UI/Screens/library_screen.py` (#4026's `check_action` arm, placed directly before the `if action in (` group that lists `"library_media_reader_find"`)
- Modify: `tldw_chatbook/UI/Library_Modules/library_media_controller.py` (`action_library_media_reader_find`: #4026's branch, docstring kept)
- Modify: `Tests/Architecture/test_library_modules_size_ratchet.py` (media-controller row), `Tests/Architecture/test_screen_size_ratchet.py`
- Modify: `Tests/UI/test_library_conversation_reader.py` (`test_conversations_global_f6_cycles_visible_destination_roles`: `work` is `#library-conversation-reader-read`), `Tests/UI/test_library_conversations_continuity.py` (open Find with ctrl+f first)
- Test: `Tests/UI/test_library_conversations_listed_item_and_room.py` (append)
- Modify: `Docs/User_Guide/library/media-and-conversations.md` (the reader paragraph's Find bullet)

**Interfaces:**
- Consumes (Task 6): the compact header; the test helpers.
- Produces: `LibraryConversationReader._find_open: bool`, `toggle_find_bar(self, open_bar: bool | None = None) -> bool`, `Button#library-conversation-reader-find-toggle` (label "Find" / "✓ Find", tooltip "Find in transcript (Ctrl+F)"); `library_keyboard_focus.conversation_find_available(screen: Any) -> bool`, `toggle_conversation_find(screen: Any) -> None`.

- [ ] **Step 1: Write the REDs** (append to the Conversations file)

  ```python
  # --- L-31 (AC#3, part 2): the transcript starts high; Find on demand --------


  @pytest.mark.parametrize("size", [(120, 36), (80, 24), (160, 45)], ids=["120x36", "80x24", "160x45"])
  async def test_the_first_message_starts_high_in_the_reader(size):
      """AC#3. RED on 5f89b829c1: reader row 20 at 120x36; at 80x24 row 20 of
      a 19-row pane, so no message line is painted."""
      _app, host = _host()
      async with host.run_test(size=size) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          reader = screen.query_one("#library-conversation-reader")
          messages = screen.query_one("#library-conversation-reader-messages")
          text = screen._conversations_state.reader_state.messages[0].text
          limit = 8 if size == (120, 36) else reader.region.height

          def row() -> int:
              first = messages.children[0]
              return first.region.y - reader.region.y + 1 if first.region.height else 999

          # PF3: the first row mounts, then lays out; wait on the asserted facts.
          await _wait_for_condition(
              pilot,
              lambda: bool(messages.children)
              and row() <= limit
              and reader.scroll_y == 0
              and text.splitlines()[0][:20] in _painted_region(screen, reader),
              message=lambda: f"first message at reader row {row() if messages.children else None} "
              f"(limit {limit}), scroll_y={reader.scroll_y}",
          )
          assert not screen.query_one("#library-conversation-reader-find", Input).display


  async def test_ctrl_f_opens_find_on_demand_and_closes_it(monkeypatch):
      """AC#3 ("Find stays reachable with ctrl+f"). RED on 5f89b829c1: focus
      stays on the list row."""
      _app, host = _host()
      async with host.run_test(size=(120, 36)) as pilot:
          screen = _active_library_screen(host)
          await _wait_loaded(screen, pilot)
          row = screen.query(".library-conversation-row").first()
          await _focus(screen, pilot, row)
          find = screen.query_one("#library-conversation-reader-find", Input)
          writes = _record_focus_writes(monkeypatch, screen)
          await pilot.press("ctrl+f")
          await _wait_for_condition(
              pilot, lambda: find.display and screen.focused is find,
              message=lambda: f"Find never opened: display={find.display} focused={screen.focused!r}",
          )
          assert [w for w in writes if w is not None] == [find], writes
          writes.clear()
          await pilot.press("ctrl+f")
          read = screen.query_one("#library-conversation-reader-read", Button)
          await _wait_for_condition(
              pilot, lambda: not find.display and screen.focused is read,
              message=lambda: f"Find never closed: display={find.display} focused={screen.focused!r}",
          )
          assert find not in writes, writes
  ```

- [ ] **Step 2: Run the REDs** — `t Tests/UI/test_library_conversations_listed_item_and_room.py -k "first_message or ctrl_f"`. Expected: `[120x36]` fails at the wait, "first message at reader row 13 (limit 8)" (with Task 6 in); `[80x24]` and `[160x45]` fail at the Find-hidden assert (or `[80x24]` at the wait, if its first line is still below the fold); the ctrl+f node fails at "Find never opened … focused=<the row>".

- [ ] **Step 3: Apply #4026's reader hunk**

  ```zsh
  cd $W && gh pr view 4026 --repo rmusser01/tldw_chatbook --json headRefOid --jq .headRefOid   # quote it; pre-flight saw 2c97daa486 (reader hunks = ff19df8d13's)
  gh pr diff 4026 --repo rmusser01/tldw_chatbook > $S/4026.diff
  awk '/^diff --git a\/tldw_chatbook\/Widgets\/Library\/library_conversation_reader.py/{f=1;print;next} /^diff --git/{f=0} f' $S/4026.diff > $S/4026-reader.diff
  grep -c "^@@" $S/4026-reader.diff        # expected 5 hunks: __init__, modes row, Find compose, sync_state, toggle methods
  git apply --check $S/4026-reader.diff && git apply $S/4026-reader.diff
  ```
  If `--check` rejects a hunk, Task 2 or 6 disturbed a context line: apply that hunk by hand with its added lines byte-identical, and report which. If #4026's head has moved past 2c97daa486, read its reader diff for changes against the five hunks described above and report them before applying.

- [ ] **Step 4: Wire ctrl+f exactly as #4026**
  - Create `library_keyboard_focus.py`:

    ```python
    """Conversations Find-on-demand helpers (LIB-08).

    TASK-34000.35 (L-31) carries these two functions byte-for-byte from PR
    #4026, which creates this module with more helpers; when #4026 lands,
    its version of this file replaces this one. Imported only inside
    functions (ADR-097: never on the Library pre-import closure).
    """

    from __future__ import annotations

    from typing import Any


    def conversation_find_available(screen: Any) -> bool:
        """Return True when the active Conversations reader can open Find (LIB-08)."""
        from tldw_chatbook.Widgets.Library.library_conversation_reader import (
            LibraryConversationReader,
        )

        readers = screen.query("#library-conversation-reader")
        return bool(readers) and readers.first(LibraryConversationReader).state.mode == "read"


    def toggle_conversation_find(screen: Any) -> None:
        """Toggle the active Conversations reader's Find bar if mounted (LIB-08)."""
        from tldw_chatbook.Widgets.Library.library_conversation_reader import (
            LibraryConversationReader,
        )

        readers = screen.query("#library-conversation-reader")
        if readers:
            readers.first(LibraryConversationReader).toggle_find_bar()
    ```
  - Screen `check_action`, directly before `if action in (` / `"library_media_read_later",` (#4026's exact lines):

    ```python
            if (
                action == "library_media_reader_find"
                and self._library_selected_row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS
            ):
                from ..Library_Modules.library_keyboard_focus import conversation_find_available

                return conversation_find_available(self)
    ```
  - Media controller `action_library_media_reader_find`: keep the docstring, add one docstring sentence ("On Conversations the same key toggles that reader's Find bar (PR #4026, LIB-08).") and, before `self._toggle_library_media_find()`, #4026's lines:

    ```python
            if self._library_selected_row_id == LIBRARY_ROW_BROWSE_CONVERSATIONS:
                from .library_keyboard_focus import toggle_conversation_find

                toggle_conversation_find(self)
                return
    ```

- [ ] **Step 5: Re-pin F6 and continuity**
  - `test_library_conversation_reader.py::test_conversations_global_f6_cycles_visible_destination_roles`: `work = screen.query_one("#library-conversation-reader-read", Button)` with a comment "TASK-34000.35 (L-31): Find opens on demand, so F6's reader target is Read (the target list's second candidate)". Read the rest of the test: any later use of `work` as an Input is changed to match.
  - `test_library_conversations_continuity.py`: in `test_resize_retains_conversation_query_editing`, when `selector == "#library-conversation-reader-find"`, press `ctrl+f` after `_open` and wait for the Find input to be displayed before `field.focus()`; in `test_conversation_find_and_new_focus_survive_resize`, open Find the same way before typing. Comment: "Find opens on demand (TASK-34000.35 L-31, PR #4026 LIB-08)".

- [ ] **Step 6: Green, mutations, neighbours**
  - `tl Tests/UI/test_library_conversations_listed_item_and_room.py Tests/UI/test_library_conversation_reader.py Tests/UI/test_library_conversations_continuity.py Tests/UI/test_library_crit8_conversation_handoff.py Tests/UI/test_library_crit10_layout.py` → green. Quote the 120x36 first-message row (expected 7).
  - Mutations: (M1) `find.display = self.state.mode == "read"` in `compose` (Find always on) → `[120x36]` fails at `row <= 8`; (M2) drop the screen arm → the ctrl+f node fails ("Find never opened"); (M3) `toggle_find_bar` never focuses Find → the ctrl+f node fails at the writes assert.
  - Families: `tw $CONV_FAM` and `tn …test_library_shell.py -k conversation` vs base → no new ids. In particular `test_library_conversation_recovery_flow.py`, `test_library_archive_review_v5.py`, `test_library_conversation_reader_freshness.py` (they set a find query, which opens the bar) and `test_library_adaptive_reader_closeout.py` (the full run's dependent).
  - `t Tests/Architecture` (whole). Ratchets: media-controller row 11260 → measured (≈11263–11264 from 11257: #4026's five-line branch plus the kept docstring's added sentence), screen row → measured; dated comments ("TASK-34000.35 L-31: ctrl+f opens the Conversations Find bar (PR #4026's LIB-08 routing)"). `rat` → pass.
  - `adr` → **module count unchanged at 559** (the new module is lazy) and LOC within budget; quote. `mk` → 0. `css` → unchanged bundle (no CSS in this task); run `check_bundle_sync.py`.
  - User Guide reader paragraph: replace the "Find in complete transcript…" bullet with "**Find** beside Read and Info (or **Ctrl+F**) opens the "Find in complete transcript…" box; Ctrl+F again closes it while it is empty. A kept Find query keeps the bar open."
  - `tcount` → 17.

- [ ] **Step 7: Commit**

  ```zsh
  cd $W && git add tldw_chatbook/Widgets/Library/library_conversation_reader.py \
    tldw_chatbook/UI/Library_Modules/library_keyboard_focus.py tldw_chatbook/UI/Screens/library_screen.py \
    tldw_chatbook/UI/Library_Modules/library_media_controller.py \
    Tests/UI/test_library_conversations_listed_item_and_room.py Tests/UI/test_library_conversation_reader.py \
    Tests/UI/test_library_conversations_continuity.py \
    Tests/Architecture/test_library_modules_size_ratchet.py Tests/Architecture/test_screen_size_ratchet.py \
    Docs/User_Guide/library/media-and-conversations.md
  git commit -m "feat(library-conversations): Find opens on demand with Ctrl+F

  TASK-34000.35 L-31 (AC#3): the transcript's Find bar, navigation and
  position stay hidden until Find or Ctrl+F opens them, so the first message
  starts at reader row 7 at 120x36 and is on screen at 80x24. The reader
  hunks and the ctrl+f routing are PR #4026's (LIB-08) byte-for-byte.

  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  ```

---

## Final verification checklist (run by the coordinator, not an implementer)

- [ ] **1. Rebase state.** `git fetch origin && git rev-list --count HEAD..origin/dev`; `gh pr view 4026 --json state,mergedAt,headRefOid`. Rebase with `git rebase origin/dev`.
  - **If #4026 landed first** (and Task 7 did not already rebase onto it, PF6): the reader, screen-arm and media hunks are byte-identical and merge cleanly, except our media hunk, which keeps the docstring #4026 deletes (a one-hunk conflict: take theirs); `library_keyboard_focus.py` is an add/add conflict: take #4026's file whole (pre-flight D15). Tasks 2 and 6 hunks sit beside #4026's; resolve by keeping both. Re-measure every ratchet row (dev's value plus this PR's measured growth) and rerun Task 6–7 files.
  - **If we land first:** leave a note on #4026 that `library_keyboard_focus.py` will be an add/add conflict on its rebase (take its own file whole; our two functions are its own, byte-for-byte) and that its media hunk meets our kept docstring.
  - **If #4028 landed** (pre-flight D13): its `_status_text` "Loaded …" return (`msg_word`) is the line Task 2 prefixes with "Not in current results · ": keep its wording inside our prefix branch; its "Try again" → "Retry" sits inside the action row Task 6 rebuilt: carry "Retry" into the new row (and update any `"Try again"` assert we added); its `_apply_guarded_prompt_application` hunk is ≈30 lines above Task 5's insert lines: keep both.
  - Any landed PR touching the screen or a ratchet row: re-measure that row.
  - **ADR-097 after every rebase** (pre-flight D16): run `adrb` (on the rebased base) and `adr` paired and quote both; queued PRs bring pass headroom near 0. A failing `adr` is a stop for the owner, never a constant raise.
- [ ] **2. Light-tier selection and timing.**

  ```zsh
  cd $W && MB=$(git merge-base origin/dev HEAD) && HEAD_SHA=$(git rev-parse HEAD) && \
  $PY -c "import json,sys; from pathlib import Path; sys.path.insert(0,'scripts/ci'); import tier_policy as t; print(json.dumps(t.select_changes(t.changed_paths('$MB','$HEAD_SHA'), Path.cwd()), indent=1))" > $S/light.json
  $PY -c "import json; d=json.load(open('$S/light.json')); print('\n'.join(d['targets'])); print('NOTES', d.get('notes')); print('BROAD', d.get('broad'))"
  $PY -c "import json; print('\n'.join(sorted({t.split('::')[0] for t in json.load(open('$S/light.json'))['targets']})))" > $S/light-files.txt
  SECONDS=0; tl $(cat $S/light-files.txt) Tests/CI 2>&1 | tee $S/light-run.txt | grep -E "^==|s$|passed|failed"; print "TOTAL ${SECONDS}s"
  ```
  Expected: every file green; the summed time (the light job also runs `Tests/CI` with 4 workers) well under **40 minutes**; quote the total and the three slowest files. A red shared with dev still fails the PR: fix it or stop editing the file that drags it in. `tcount` = 17 (≤ 20 hard). Read the notes: the expected broad note names `test_library_adaptive_reader_closeout.py` (full run only; it was 55 passed on base CI-shaped — rerun it with `tl` here).
- [ ] **3. Guards.**

  ```zsh
  rat; adrb; adr; mk
  t Tests/Architecture
  (cd $W && $PY tldw_chatbook/css/check_bundle_sync.py)
  (cd $W && $PY scripts/check_persistent_diagnostic_inventory.py)   # read every drift row before any --write
  (cd $W && env PYTHON=$PY ./scripts/preflight.sh)
  uvx ruff@0.16.6 check tldw_chatbook --select F
  env -u TLDW_CONFIG_PATH $ENVS PYTHONPATH=$W:$W/packages/tldw_profile_core/src $PY -m pytest Tests --collect-only -q -p no:cacheprovider --rootdir=$W 2>&1 | tail -3
  tn Tests/UI/test_library_shell.py -k "conversation" --junitxml=$S/final-shell-conv.xml; reds $S/final-shell-conv.xml | comm -13 $S/base-shell-conv-reds.txt -
  tn Tests/UI/test_library_shell.py -k "prompt" --junitxml=$S/final-shell-prompt.xml; reds $S/final-shell-prompt.xml | comm -13 $S/base-shell-prompt-reds.txt -
  tw $CONV_FAM --junitxml=$S/final-conv.xml; reds $S/final-conv.xml | comm -13 $S/base-conv-reds.txt -
  tw $PROMPT_FAM --junitxml=$S/final-prompt.xml; reds $S/final-prompt.xml | comm -13 $S/base-prompt-reds.txt -
  ```
  Every check exits 0; collection reports zero errors; the four `comm` lines are empty except the R15 nodes of `test_console_command_composer.py` under `tw` (named in the task notes; the light lane never selects that file).
- [ ] **4. Live verification (AC#8).** Real app, isolated profile, at **80x24, 120x36 and 160x45**, on a quiet host (`uptime` load under ~15). Follow the `verify` skill, `backlog/docs/lessons-live-verification.md` and `$HARN/HARNESS.md`.
  - Profile: `APP_WT=$W $HARN/launch.sh p4a 160 45 empty`, Ctrl+Q; seed with a scratch `seed_35.py` (in `$S/live/`, not the PR) modelled on `$HARN/seed_conversations.py` (12 conversations with the Task 2 titles through `CharactersRAGDB.add_conversation`/`add_message`, "Thesis: chapter 2 structure" with 40 messages, the others 6) plus `PromptsDatabase(...).add_prompt` for exactly 10 prompts: "Summarize meeting notes" (Instructions "Be terse.", Message template "Summarize the following notes into Decisions and Action Items: {{notes}}"), "Notes template" (Message template only: "Summarize these notes: {{notes}}"), "Greeting" (Message template only: "Hello {{name}}, thanks for {topic}.") and 7 filler prompts with a details line, resolving DB paths through the run's config as `$HARN/import_bundle.py` does; `--check` prints the counts. Seed a cheap provider so Console accepts inserts: `SEED_RUN=runs/p4a PROVIDER=openai MODEL=gpt-4.1-mini KEY_FILE=<repo>/openai-api-key.txt $PY $HARN/seed_provider_key.py` (it never prints the key; never open the key file yourself). Relaunch with `REUSE=1` per size; answer "Don't check" once. The seeded conversations are not members of the active workspace, so "Use as source" shows its reason.
  - Capture each step with `$HARN/cap.sh p4a $S/live/captures <size>-<step>`.

  | AC | What to do and capture (each size unless noted) |
  |---|---|
  | #1 | Conversations ▸ Thesis loaded ▸ `/` `kubernetes` Enter: the reader shows "Kubernetes crashloop debugging", focus stays in the filter, `c` from the row resumes it in Console. Back; filter `zzz`: status "Not in current results · …", Resume/Use as source/Archive dim, `c` toasts the sentence. Clear the filter: actions return. At 80x24 do it with the Items pane open (its grip): the list stays on stage. |
  | #2 | (160x45) Use as source on Thesis → Console opens with the staged excerpt; back in Library the "✓ linked" receipt shows; Undo link removes it. (Refusal paths are Pilot-proven; note it.) |
  | #3 | Thesis loaded: count the reader rows above the first message (≤ 7 at 120x36), the first message line visible at 80x24 without scrolling, actions on one row at 160x45/80x24 and two at 120x36, the one-line reason whole at 120x36; Ctrl+F opens Find, Ctrl+F again closes it. |
  | #4 | Prompts ▸ "Summarize meeting notes": the hint under Message template. Use in Console: dialog titled "Use prompt in Console", status "No variables — {{notes}} will be inserted as {notes}", "Instructions not applied." under the checkbox. "Greeting": the dialog titled "Prompt variables" with "{{name}} will be inserted as {name}". |
  | #5 | Apply "Summarize meeting notes" (checkbox off): Console's composer shows the text (no chip) and the toast "Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer · Instructions not applied". Direct path: Library ▸ "Notes template" ▸ Use in Console (no dialog), and in Console `/prompt Notes template`: the text "Summarize these notes: {notes}" with no chip and the toast "Prompt inserted · 1 placeholder was left unfilled — it's shown in the composer". No toast names a variable. |
  | #6 | (160x45, 120x36) Prompts list: count whole rows (> 5, > 3); no blank band between the list and the "1-10 of 10" pager. |

  `tmux -L p4a kill-server` when done. Before any commit from `$W`: `git diff | grep -c "<first 6 chars of the key>"` prints 0.
- [ ] **5. Task file.** Tick AC#1–#8 (`backlog task edit 34000.35 --check-ac <n>`; then `git status` for an `R` and `git mv` back). Add `## Implementation Notes`: each finding's approach and files; owner rulings O1–O3, controller rulings C1–C3, planner rulings R1–R17, pre-flight rulings PF1–PF11; that O2 reverses the paste presentation of prompt inserts (TASK-33622.1's Enter ruling unchanged); "ADR-310 amendment (presentation only)"; the receipt counts and names nothing; ratchet rows as measured; `adrb`/`adr` lines; the light-run total time; the R15 nodes; live capture paths, branch and date verified.
- [ ] **6. Follow-ups** (IDs swept against origin/dev and every worktree, per `lessons-backlog-hygiene.md`):
  - **Census PR:** whole-file entries in `scripts/ui_pr_gate_census.txt` (and the measured `MINIMUM_FILES` block in `scripts/check_ui_pr_gate_census.py`) for `Tests/UI/test_library_conversations_listed_item_and_room.py`, `Tests/UI/test_library_prompts_room_and_hint.py` and `Tests/UI/test_prompt_insertion_feedback.py`, each run 3/3 green first.
  - **R15 (three nodes):** in the PR that marks `test_console_command_composer.py`: its two 200-character collapse pins → 401 characters (`test_console_prompt_command_large_user_prompt_collapses_to_paste_token`, `test_console_consumes_pending_prompt_insert_large_body_appends_as_collapsed_token`), and the `mutate_then_raise(text)` fake at `:2470` → `mutate_then_raise(text, **kwargs)` forwarding `**kwargs` to `real_insert`, because with `literal=` it now raises a TypeError before mutating and its rollback test passes vacuously (pre-flight D6).
  - **D11:** an Active/Archived/All scope switch that drops the loaded conversation is a list filter too and still keeps it; extend the L-09 settle rule to `(query, scope)`.
  - **R9:** the rail remedy "Link it from the conversation's header" → name "Use as source" (`library_screen.py:14980`, `test_library_crit9_rail.py` ×3, `test_library_crit10_notes_details.py:184`, `Docs/User_Guide/library.md:495`).
  - **R4:** "Use as source" on a loaded conversation that is off the current page refuses (as on dev); build its payload from the reader's retained metadata instead.
  - **R8:** the `{{name}}` hint in the Advanced (block) editor.
  - **Notes to other sessions:** TASK-45400.8 (`--append-notes`: this PR delivers its Conversations Find-on-demand half with #4026's hunks; Search/RAG half was polish-3b); TASK-45400.24 AC#3 ("Link to workspace" is dropped here); PR #4026 (our copies of its reader/wiring hunks, how to rebase); PR #4028 (its TASK-45400.24 AC#3 tick now has code behind it; our `_apply_guarded_prompt_application` edit); PR #4031 (ADR-310 copy kept by controller ruling; its rename needs an ADR-310 amendment first); TASK-34000.37 AC#6 (the `c` footer predicate is `_library_conversation_handoff_ready`, now fenced by `loaded_actions_in_results`).
  - **Lessons PR:** only if a task surfaced a generalisable trap (candidate: "editing a test file drags importers that are red on dev for reasons unrelated to markers — check them with the forced marker before planning the edit"); state the incident.
