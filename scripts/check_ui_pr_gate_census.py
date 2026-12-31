#!/usr/bin/env python3
"""Guard: the Tests/UI slice that gates pull requests can only grow.

TASK-32908. Before this, ``Tests/UI`` -- 25,917 collected tests, the largest
single directory in the tree -- gated **nothing** on a pull request:

* ``.github/workflows/test.yml`` does have a 12-shard ``ui-tests`` job, but
  that workflow is ``on: push: branches: ["main"]`` plus
  ``workflow_dispatch``. It does not accept ``pull_request`` events at all,
  so neither its core shards nor its UI shards are a PR gate.
* ``.github/workflows/nightly-deep.yml`` runs ``pytest ./Tests/`` on a
  schedule, which is where the UI suite was assumed to be covered. It is
  not: with no ``--continue-on-collection-errors`` a single bad import
  aborts the whole session, and it has been doing exactly that -- measured
  on run 35706024071 (2026-09-22), ``collected 101851 items / 1 error``
  then ``Interrupted: 1 error during collection``, **zero tests executed**,
  six consecutive nights.

So the only PR gate is ``derived-artifacts.yml``, and the cost of that gap
is not theoretical. ``Tests/UI/test_console_library_tool_setting.py``
asserted ``service._collections is app.local_library_collections_service``
against a ``LocalLibraryToolService`` that has had no ``_collections``
attribute since 5dd1077df6 retired it. The assertion could not pass. It sat
red and blocked nothing -- and the sibling copy of that same factory in
``Chat/console_runtime.py`` went on passing a now-rejected
``collections_service=`` keyword, i.e. a live ``TypeError`` on the
Console-direct Library tool path, for three weeks.

The full directory cannot go in the PR gate: measured at 25,917 tests and
~5.5 CPU-hours, against a fast lane budgeted in minutes. What goes in is a
**verified-green subset**, listed one path per line in
``scripts/ui_pr_gate_census.txt`` and run by the ``ui-fast-lane`` job.

This checker is what stops that subset from quietly evaporating. The tests
themselves are the ratchet on *behaviour* -- a censused file that goes red
turns the job red, which is the whole point. What tests cannot catch is the
census being edited instead of the bug:

* a listed path that no longer exists (renamed or deleted) makes pytest
  collect fewer files while still exiting 0 -- a gate that silently tests
  less than it claims;
* deleting lines is the path of least resistance when a censused file goes
  red, and nothing else would notice.

Hence: every listed path must exist, no duplicates, and the census may
never fall below ``MINIMUM_FILES``. Growing it is free; shrinking it
requires editing this file, which is the review checkpoint.

An entry is a whole file or, since TASK-33621.27, one test's pytest node id
(``Tests/UI/test_x.py::test_name`` or ``...::test_name[param]``). Node ids let
a P0 regression test whose file is too slow for the lane be gated on its own,
instead of the whole file staying ungated. A node id entry must name a test
its file still defines (a renamed test would otherwise make pytest refuse the
whole shard), may not contain whitespace (the lane reads the census one entry
per line), and may not sit beside its own file as a whole entry (pytest
collapses overlapping arguments, ADR-103).

Exits 0 when the census is intact, 1 otherwise.
"""

from __future__ import annotations

import ast
import heapq
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CENSUS_PATH = REPO_ROOT / "scripts" / "ui_pr_gate_census.txt"
#: Recorded seconds per census entry, read by the UI lane's duration-balanced
#: deal (TASK-43400). Written only by scripts/ui_lane_durations.py, from the
#: green UI shards of a run on dev or main, never from a pull request.
DURATIONS_PATH = REPO_ROOT / "scripts" / "ui_lane_durations.json"
#: Seconds charged to an entry the durations file has not timed yet (one
#: added since the last recording): the median timed entry at the first
#: recording (6.08 s, 2026-11-30). Only the deal uses it; the cap pins count
#: recorded seconds only, so new entries never fail a PR the PR cannot fix.
UNTIMED_SECONDS = 6.0
#: The most seconds one entry may record (the slowest is about 475 s); a
#: larger, infinite or NaN value means the file is damaged.
MAX_ENTRY_SECONDS = 2400.0
#: The share of each UI job's test budget (its cap less fixed setup and
#: collection and 5 min for a hung test's report) kept free at the recorded
#: worst, for entries added between recordings: about six days of the
#: heaviest growth seen (156 entries on 2026-11-29). Tests/CI pins it; when a
#: re-recording eats into it, that PR re-deals or adds a shard (the census
#: header and the TASK-43400 amendments in ADR-103 give the procedure).
GROWTH_MARGIN = 0.15
#: The serial lane's shard count (ui-fast-lane's matrix; Tests/CI pins it).
#: 17 since the review of 2026-11-30: at 16 the heaviest shard recorded 81% of
#: its budget, 4 points under the pin's 85%; at 17 it recorded 76% (70% since
#: TASK-48340 raised the cap to 55 minutes and re-recorded the durations;
#: 77% at TASK-74219's recording).
SERIAL_SHARDS = 17
#: The runs durations may come from: dev's or main's own code, never a pull
#: request, so a test that hangs or slows on a PR cannot raise its own
#: shard's share (scripts/ui_lane_durations.py applies them when recording).
RECORDING_EVENTS = frozenset({"push", "workflow_dispatch"})
RECORDING_BRANCHES = frozenset({"dev", "main"})
#: Hybrid mode (TASK-43400, owner decision 2026-11-30; UI_LANE_MODE=hybrid and
#: the nightly): the census files that must run serially, and the layout. The
#: other entries run as HYBRID_STREAMS concurrent census-ordered pytest
#: processes on each of HYBRID_RUNNERS runners; the serial-only files run on
#: HYBRID_SERIAL_SHARDS serial shards. The workflow's hybrid matrix lists
#: exactly these legs (Tests/CI pins it).
SERIAL_ONLY_PATH = REPO_ROOT / "scripts" / "ui_lane_serial_only.txt"
HYBRID_RUNNERS = 6
HYBRID_STREAMS = 4
HYBRID_SERIAL_SHARDS = 1
#: How much slower a test runs beside three others on a 4-vCPU runner than
#: alone (c). Each mode keeps its own measurements (review I-1): an entry's
#: ``seconds`` are serial times (serial-lane shards, the hybrid serial shard),
#: its ``stream_seconds`` raw hybrid stream times, and neither is converted
#: into the other. c is needed only where one is missing: the hybrid deal and
#: pin charge ``seconds * c`` to an entry with no stream time, and an entry
#: timed only in a stream gets an estimated serial time ``stream_seconds / c``.
#: Owner decision 2026-11-30: each recording of a hybrid run measures that
#: run's c (scripts/ui_lane_durations.py) and stores it with the run;
#: `contention` is the latest one, and this planning figure applies only
#: until one exists.
PLANNING_CONTENTION = 1.3
#: A measured c outside these bounds means the run's times are not comparable
#: with the stored ones (a different runner class, stale stored times, a
#: starved runner): the recording refuses rather than store them.
MIN_CONTENTION = 1.0
MAX_CONTENTION = 2.5
#: A run's c is its summed stream time over the summed stored serial time of
#: the entries that have both; it needs at least this many.
MIN_CALIBRATION_ENTRIES = 100

#: Ratchet floor. Raise it when the census grows; never lower it without
#: saying why in the commit message. This is deliberately a literal rather
#: than "len(census) at HEAD" -- a floor derived from the file it guards
#: guards nothing.
# TASK-32908 set this to 120 (120 files / 851 tests, verified green).
# TASK-32899 lowered it to 118: Tests/UI/test_media_handoffs.py and
# Tests/UI/test_media_v88_simple.py were removed because their SUBJECT was
# removed -- both import tldw_chatbook.UI.MediaWindow_v2 (and V88), which
# that task deleted as dead code. This is the one shrink the floor is not
# meant to stop: no behaviour went uncovered, the covered thing is gone.
# TASK-33621.15 raised it to 119: Tests/UI/test_console_session_tab_close.py
# (8 private-profile tests, ~90 s serial) guards the Console tab close that
# stayed broken for three weeks because no PR gate ran its routing tests.
# TASK-33622.10 raised it to 120: Tests/UI/test_quit_prompt_vanish.py gates
# the Ctrl+Q orphaned-prompt hang, which no other PR-gated test would catch.
# TASK-33661 raised it to 121: Tests/UI/test_console_turn_resend_ui.py pins
# the Resend action row, its `r` key, the in-flight guard, and a real-Console
# click and keypress through both Resend paths.
# Roleplay frame B0 raised it to 125: test_adaptive_pane_shell.py,
# test_destination_rail_row.py and test_base_app_screen_tab_region.py gate the
# shared pane shell, rail-row fitting and the behaviour-neutral Tab region.
# The mounted every-route Tab test (test_base_app_screen_tab_region_routes.py,
# ~65 s) stays out of the fast lane; the B0 gate run executes it on both arms.
# TASK-33006 raised it to 130: the five Chat settings files (core-first,
# disclosures, hidden fields, model change, saved defaults; ~5.3 min serial)
# gate the redesigned modal, now inside TASK-34353 sharded lane.
# Retain the existing Console pending-kind/compact approval floor increment
# (+3 over dev), alongside every incoming settings and existing UI census entry.
# TASK-33622.15 raised it to 135: test_close_under_quit_question.py and
# test_modal_quit_in_flight_hooks.py pin Ctrl+Q's still-working answer and a
# dialog that finishes under "Quit while still working?" closing after Wait
# (~35 s serial together). The PR's two real-app quit files were left out
# then; test_console_video_picker_cancel.py (~1 min locally) still is.
# test_app_quit_in_flight_modals.py runs in the lane since TASK-38978, one
# entry per test (see that row below).
# TASK-33003.20 adds the production approval batch geometry guard.
# TASK-34000.1 raised it to 139: the census held 138 files on dev (two past
# the 136 floor), and Tests/UI/test_library_quit_guard.py joins it. It is a
# deliberately lean core: 3 real-app boots, about 35-45 s locally; the typed
# tail and a new note reach the DB before exit; a refused save keeps the
# typist in place and Ctrl+Q asks. The other quit variants live in
# test_library_quit_guard_extended.py, outside this lane: it was near its
# 20-minute cap when they were written (TASK-34353 has since sharded it).
# TASK-34000.2 raised it to 140: Tests/UI/test_library_notes_sync_attention.py
# is one real-app boot over a real lasting-sync root wedged the way review
# finding N-02 left it: the tree row, the Notes list and the editor say "needs
# attention", and the real Recovery button heals the folder with no
# "RuntimeError". Measured 24 s wall (14 s call) alone and 56 s wall under
# local load, against the lane's 60 s per-file rule -- keep it a SINGLE test;
# further attention variants go in non-gated files.
# Re-measured at 142 after rebasing onto dev (138 files there + this branch's
# four): TASK-34000.3's test_library_export_replace_confirm.py (two real-app
# boots: a note and a prompt export ask before replacing) and the TASK-32633
# slice's test_library_notes_sync_delete_restore.py (one boot: Delete holds the
# synced folder, Undo returns it) joined the census without a floor bump of
# their own, which left them free to be deleted unnoticed.
# The wave's final review raised it to 143 (C1):
# Tests/UI/test_library_note_autosave_recovers.py is two real-app boots, about
# 20 s locally. A burst whose max wait had run out armed a 0 s timer, which
# Textual never fires, so autosave stayed dead after Keep editing on a refused
# quit and after a rail switch away and back. The unit test that should have
# caught it asserted the 0.0 against a fake ``set_timer``; these read the row.
# TASK-34100.5 raised it to 146 (dev's 143 plus its three files): the
# first-run handoff's mounted guards -- Console's real first mount warns
# nothing (test_console_first_chat_first_mount.py), toasts clear the nav and
# chips at 120x40 (test_console_toast_clears_header.py), and a turn finishing
# in the visible tab raises no hidden notice (test_console_visible_turn_
# attention.py). About 3.5 min serial under load average 30 locally.
# TASK-33620.9 adds the private-profile mounted rename publication regressions.
# TASK-31245 adds the private-profile hydration and handle-ownership regressions.
# TASK-31966 adds the mounted recovery-bar idempotence/geometry regressions.
# TASK-31966 adds the shared Send-reason size idempotence/resize regressions.
# TASK-34100.16 raised it to 151 (dev's floor plus its one file):
# Tests/UI/test_backup_restore_setup_entry.py -- setup's Restore entry opens
# on Inspect, names the format, and explains a settings file, a folder and a
# disabled Create.
# TASK-33620.5 raised it to 155: dev's census held 154 files (three above the
# 151 floor) and Tests/UI/test_console_send_acknowledgement.py joins it. It is
# the lean core -- Enter's "Sending..." frame ordering at 80x24 plus the
# acknowledgement's own rules, 9 tests, about 10 s locally. The mounted
# variants stay in test_console_send_acknowledgement_extended.py, outside the
# lane: the whole set ran 58-110 s serially, over the 60 s per-file rule. An
# earlier cut of that PR kept the file out, saying it pushed shard 3 past the
# 20-minute cap. It did not: shard 3 timed out again with the file removed,
# and none of that shard's 581 tests ran the acknowledgement. The shard was
# at capacity, which the fourth shard (TASK-34353, a920bfe149) fixed.
# TASK-34000.7 (2026-10-08) raised it to 156:
# Tests/UI/test_library_notes_tree_scrolls_wide.py -- the wide Library Notes
# tree is a scroll owner and a Down walk keeps the focused row in view
# (120x36/160x45 plus the 80x24/100x30 compact pins), 6 tests, about
# 26 s locally. The slower variants (200x50/235x52, wheel events, the
# breakpoint round trip, the Trash opener) stay in
# test_library_notes_tree_scrolls_wide_extended.py, outside the lane.
# TASK-34000.13 (2026-10-08) raised it to 157:
# Tests/UI/test_library_note_delete_prompt_visible.py -- Info > Delete shows
# the whole prompt (copy, Cancel, Delete) inside the Info box at 120x36 and
# 80x24, focus lands on a visible Cancel, Tab/Shift+Tab stay inside, and
# Cancel restores Info's scroll; 4 tests, about 14 s locally. The slower
# variants (160x30/160x45/235x52, the resize while open, the real-DB
# "Linked from" case and the DB-level Cancel/Delete checks) stay in
# test_library_note_delete_prompt_visible_extended.py, outside the lane.
# TASK-34000.8 (2026-10-09) raised it to 158:
# Tests/UI/test_library_note_header_fits_pane.py -- the note editor's Save
# and the whole "Use in Console" have a region inside the editor pane at
# 120x36 and 160x45, Discard new note is whole and its hiding never moves
# the mode row, widening 119 -> 235 never hides a header control, the save
# state is never a one-column strip, and F6/Tab/the footer only name a Save
# the user can see; 6 tests, about 22 s locally. The slower variants (140x40,
# 200x50 and 235x52 with the rail open, the long title, 200x24, the
# 235 -> 120 -> 235 round trip, the delete prompt while stacked) stay in
# test_library_note_header_fits_pane_extended.py, outside the lane.
# TASK-34000.25 (2026-10-09) raised it to 159:
# Tests/UI/test_library_rail_switch_keeps_reader_and_note.py -- a rail round
# trip keeps the open Media item (tab, scroll, the row's loaded marker) and a
# New-note note with autosaved text; a dirty note switched inside the
# debounce comes back with its text, the next autosave saves it and the DB
# version equals the snapshot's at every step; `n` in the Reader creates a
# note titled after the document whose first line is the media:// source
# link; 4 tests, about 29 s locally. The slower arms (the Info tab, the real
# external-edit conflict, `n` inside Find, the server-item refusal, the
# untouched-blank GC, the vetoed title, Back at 100x30, 120x36) stay in
# test_library_rail_switch_keeps_reader_and_note_extended.py, outside the lane.
# Roleplay frame B1 raised it to 163: test_roleplay_frame_state.py,
# test_roleplay_stylesheet.py and test_workbench_fitted_text.py gate the pure
# header state, the lazy Roleplay sheet's ownership and FittedText; TASK-34400's
# test_roleplay_hostile_text_surfaces.py (no lane ran it; B1 re-pins one of
# its tests) gates the widget-level hostile-text sinks. B1's mounted Roleplay
# files are bootstrap-profile and run in the PR Fast Lane's
# admission-sensitive step instead (TASK-32873).
# TASK-33621.27 (2026-10-10) raised it by 12, to 175: the Console review's P0
# regression tests (Save .md, Choose folder, the keep-alive's Ctrl+Q, Stop and
# the composer buttons) had run in no PR lane since they merged. Their files
# measured 148-942 s each under load, so they come in as 12 node-id entries --
# the first entries that are not whole files; see the module docstring. A
# node id counts as one entry toward this floor, like a file.
# TASK-34785 (2026-10-10) raised it by three, to 178: the transcript
# detach/lock/composition regressions enter as three node IDs (13 cases),
# preserving every existing file/node and its shard placement.
# TASK-34786 (2026-10-10) adds the actual native-owner retirement regression
# as one node, preserving all earlier shard placements.
# TASK-34797 adds the native Notes status context/shutdown module after green qualification.
# TASK-25907.23 / 34800 adds seven bounded privacy/currentness entries.
# PR2921: production Library Dreams reader and native modal layout/owner checks.
# PR3010 adds two bounded native rule phase/Stop event node IDs.
# TASK-33007.5 raised it to 136: test_settings_model_defaults_rows.py (~75 s
# serial) gates Settings' Model defaults rows, the one-row Select rows on
# Providers & Models and Console Behavior, and a real save of a blanked field.
# TASK-33007.6 raised it to 137: test_settings_advanced_disclosures.py (~75 s
# serial) gates the Advanced fold -- order, one-row titles that say their
# state, state words on every discovered and catalog row, one frame level,
# and '/' opening the closed disclosure it lands in.
# TASK-33007.7 raised it to 138: test_settings_console_fallback_rows.py (~45 s
# serial) gates Console Behavior's global fallbacks -- Model defaults' rows,
# the On/Off streaming Select, the config-key disclosure and a real save that
# a new chat and an inheriting model default both follow.
# TASK-33007.9 raised it to 139: test_settings_connect_rows.py (23 mounted
# cases, ~6.7 min serial measured at load average 35; 13-25 s a case) gates
# Connect's one-row rows -- the Provider control's name after a choice or
# Revert, painted from its head, its open list's box at both full-screen
# sizes, the key's source words, the Key check row and the Tab budget to Model.
# TASK-33007.9 (review round 2) raised it to 140:
# test_settings_default_model_picker.py (12 mounted cases, ~2.1 min serial)
# gates the Default model picker -- one row, ids grouped by where they came
# from, Custom ID and its rollback, and a wide id read from its head. The lane
# went to five shards in the same commit: this phase's five Settings files
# cost ~10.8 min serial, and replaying per-file seconds from three-shard job
# logs over dev's census plus them put 19-20.5 min of pytest in one of three
# shards and 16.6-17.5 in one of four; five give 13.3-14.5 at most.
# TASK-33007 (final review) raised it to 142: test_settings_save_reach.py
# (6 cases; the real D1 reach save and Ctrl+T in Console) and
# test_settings_providers_models_card_geometry.py (2 cases; the card's
# hit-test net from the region-module move) were left out of the lane.
# The capture review's items 9-11 (p7cf-b) raised it to 143:
# test_settings_console_behavior_grammar.py (5 cases) pins Console
# Behavior's one frame, one control column, its labels and prose inset.
# TASK-33007 (CI on #3057) raised it by three: test_settings_connect_rows.py
# ran 15+ min of one 20-min shard on CI (61 cases, each mounting the whole
# Settings screen) and timed the shard out. It is split by topic into itself
# (the Provider control), _tab_budget.py, _key_rows.py and _paint.py; the
# lane went to six shards in the same commit. Where the four sit in the
# census is decided with the other Phase 7 files, below.
# Placement (measured on #3057's six shard logs, every file timed): the eleven
# Phase 7 Settings files are 35.2 of the lane's 71.4 pytest minutes, and where
# they fall decides the split as much as the shard count does -- listed where
# they were, one of six shards ran 16.0 min (17.4 with setup, of 20). They now
# sit at the end of the census, so no earlier file's shard depends on them,
# ordered by scripts/ui_lane_shard_replay.py for the flattest split. Per-file
# seconds move about 40% between runs on the hosted runners (one file took
# 204 s in one run of #3057 and 295 s in the next), so the replay scores each
# file at the worst of the runs it is given. Over three runs of #3057 and
# dev's 180 entries above the tail, the best tail order replays at 14.2 min
# of pytest at most with six shards, 13.1 with seven and 13.7 with eight
# (dev's own entries fall unevenly over eight), so the lane went to seven. An
# entry added above the tail shifts its shards: re-run the replay then, and
# change the shard count only if the best order still nears the cap -- a new
# count re-deals every entry, and one more shard is not always lighter.
# Phase 7's counts above were taken on its own base; over dev's 179 its eleven
# files make 190, and the node that pins the Study card-list lock (the review
# of #3057) 191.
# The review of #3057 (ruling C11, 2026-10-11) raised it by 18, to 209: one
# new file and 17 node ids that were the only evidence for a ticked Phase 7
# criterion and ran in no PR lane (the census names the criterion beside
# each). They sit above the Phase 7 tail by that ruling, which moves the
# tail's files four shards on (18 mod 7): the replay is re-run after them.
# Integrating that review added one more, 210: the Saved model list's row-words
# test, red in no lane since its rows became Text (five shards on, 19 mod 7).
# Ruling C16 (2026-10-12) raised it by 27, to 237: the Tests/UI files the
# review's fix wave and rounds added, each 3 of 3 serial alone (tail +6 shards).
# C16 for the capture fix wave (2026-10-13): +9 node ids, to 246 (tail +2).
# C16 for capture fix 2 and its rounds (2026-10-13): +12 node ids, to 258 (tail +5).
# C16 for capture fix 3 and its rounds (2026-10-13): +5 node ids, to 263 (tail +5).
# Rebased onto dev (2026-10-13): dev's 190 entries and this PR's 84, 274. The 84
# are one block at the end, re-ordered as a whole: the replay over three runs of
# #3057, with the lanes report's worst local seconds x1.5 for the 53 entries no
# CI log timed, gives 17.6 min of pytest at most as they were listed over seven
# shards, 15.4 re-ordered (about 17 of the job's 20 with setup) and 13.5 over
# eight, so the lane went to eight. Its first CI run there (38458195175) timed
# one shard out: on CI the new entries took up to 1.9x their local seconds.
# Replayed over that run and the three before it (each file at its worst), the
# lane is 125 pytest minutes: 15.6 at most over eight, 13.9 over nine (about 16
# of 20 with setup), 12.5 over ten, so the lane went to nine. The rounds after the
# rebase appended five entries (279); the block of 89 is dealt as a whole.
# Round 4 after the rebase (ruling cf3r1-N1): one node appended after the
# block, a snapshot edit whose Changed has not landed is kept: 275.
# C16 for post-rebase round 1: +2 node ids after the block (leaving and
# Ctrl+Q wait for a snapshot Save still writing): 277.
# Capture 13c: +2 node ids after the block (a kept snapshot edit is
# forgotten once it is saved or reverted): 279.
# Review of #3057, findings 2 and 3: +2 node ids after the block (the
# unsaved-work check reads a kept Settings visit; a pipeline voice edit
# survives a Settings save/restore): 281.
# Their siblings: +1 node id after the block (undoing an audio.cpp review
# merge keeps a pipeline voice edit): 282.
# Rebased onto dev's six-shard lane (TASK-34917, 2026-10-14): no entry added,
# 282. Replayed over #3057's three CI runs and five six-shard runs, each file
# at its slowest, the re-ordered block gives 15.2 pytest min at most over nine
# shards, 13.7 over ten and 12.4 over eleven; ten leaves a hung test's report
# room under the 20-min cap, so the lane runs ten.
# Merge-gate review of #3057's rebased head (2026-10-14): no entry added, 282.
# The census's group notes for those rulings moved here, since the replay's
# --write now moves each entry with the comments above it and would have
# carried a group note with whichever entry sat under it. Ruling C11's 18
# entries and the nineteenth each passed three serial runs alone, at
# pytest's seconds for one run on a loaded machine (load average 40 and up),
# and are node ids where their files are slow or hold reds that are not this
# phase's. Each C16 round's entries are the Tests/UI files or tests it added
# that no lane ran, each 3 of 3 serial alone (seconds in the p7-review-fix
# lanes report). Their notes' "N shards on (N mod 7)" described the
# seven-shard lane of their day; the block has since been re-dealt whole for
# ten shards, so no earlier offset holds. Every block entry keeps its own
# "what it pins" comment, and a blank line ends the block's header.
# TASK-33008 (Phase 8 review, 2026-10-16) raised it by 33, to 315: the
# phase's new Console, Settings-return and Get started card tests ran in no
# PR lane. 33 node ids are appended after the Phase 7 block, so no earlier
# entry changes shard: the ten heaviest first, one to each of the ten shards
# (16-40 s each, local serial at load average ~30), then 23 that take about
# a second or less: about 225 s in all, 13-36 s a shard. Their files are too
# slow whole (the return file runs ~13 min, Use detected's ~4.5 min); the 33
# passed 3 of 3 serial runs together (243 s each).
# Its review round 2 raised it by 2, to 317: two more of the phase's Tests/UI
# tests ran in no lane, appended after the 33 (Use detected keeps the saved
# endpoint, ~5 s; the footer under a dialog, ~10 s), each 3 of 3 serial.
# Its review round 5 raised it by 3, to 320: the round's regression test (a
# card covered at launch runs discovery on the first return) and the two
# discovery-on-return tests it stopped masking ran in no lane. Appended after
# the 35, so they land on shards 8-10 of ten (5-6 s each), each 3 of 3 serial.
# The owner's decisions on its open questions (2026-10-17) raised it by 2, to
# 322: decision D2's keyless-403 hint in Settings' Test rows and in Chat
# settings' Test connection, appended last (1-2 s each), each 3 of 3 serial.
# TASK-35413 raised it by 1, to 323: the project-instruction status row's
# sync-before-compose pin, appended last (no app; well under 1 s).
# TASK-35444 raised it by 1, to 324: the recovery sync's no-wait-on-config-
# rebuild pin, appended last (one mounted Console, about 3 s).
# TASK-34406.28 raised it by two, to 326: ten browser Quit cases and the
# flat-search native-drain regression, appended without moving earlier entries.
# Phase 9 Task 2 (2026-10-17) appends its Tests/UI tests that no lane ran,
# each a node id (their files are slow whole or hold reds that are not this
# task's), each 3 of 3 serial alone. TASK-33005.11's switcher rows: 321.
# TASK-33002.9's unlisted-model lead and toast, and its key-source words: 323.
# TASK-33005.7's Inspector Setup row and send hint, and Settings' identity row: 325.
# TASK-33005.15's three Overview tests, its rewritten no-model pin and the
# NOT RUNNING filter: 330.
# Its review round 1: the identity row follows the Key check row on a poll
# tick (TASK-33005.7): 331; a Test that probes nothing toasts its summary
# literally (TASK-33002.9): 332.
# Phase 9 Task 6 (2026-10-17) appends its Tests/UI node ids that no lane ran,
# each 3 of 3 serial alone: pick mode offers a listing only for the endpoint
# that listed it (TASK-33006.19): 333; a new entry listed under the close
# guard says how to pick its model (TASK-33006.25): 334. Its review round 1:
# pick mode offers a listing only where a pick of it lands (TASK-33006.19): 336.
# Phase 9 Task 7 (2026-10-17) appends three entries no lane ran, each 3 of 3
# serial: the State line count file whole (TASK-33002.10, .11), the new
# fallback search file (TASK-33003.14), and the Test rows after Save
# (TASK-33005.8): 339 (after Task 6's 336, in the Wave 4 integration).
# Its review round 1: a Save that changes no connection field keeps the Key
# check row (TASK-33005.8): 340.
# Phase 9 Task 8 appends its two, each 3 of 3 serial: the mode strip's
# literal provider text (TASK-33002.19, a new file, whole) and the footer
# after Esc closes Chat settings (TASK-33006.20, a node id): 342 (after
# Task 7's 340, in the Wave 4 integration).
# Phase 9 Task 12 appends four, each 3 of 3 serial: the shared-evidence
# readers file whole (TASK-33005.9) and three TASK-33005.10 node ids (the
# late switcher probe, the Model summary reflow, the keyed Settings case): 346.
# Phase 9 Task 14 appends four model-config entries no lane ran, each 3 of 3
# serial in the lane's install set: the field-label file whole
# (TASK-33002.17), the Lab GGUF one-row node (TASK-33641.2), the Skills
# built-in rows file whole (TASK-33003.22) and the legacy [API] key save node
# (TASK-33001.15); it also widens the provider save-scope node to its whole
# file in place (TASK-33002.17, no count change): 350, after Task 12's 346,
# in the Wave 5 integration. Its review round 1 appends the Image Gen
# real-CSS backend-row node (TASK-33641.3), now a private-profile test: 351.
# Phase 9 Task 15 appends the credential round-trip node (TASK-33006.16),
# now a private-profile test, 3 of 3 serial: 352.
# Phase 9 Task 16 appends one node id, 3 of 3 serial: a local server's
# switcher rows are the models its probe listed (TASK-33005.12): 353, after
# Task 15's 352, in the Wave 6 integration. Its integration review round 1
# appends one node id, 3 of 3 serial: pick mode offers a Chat settings
# listing beside the configured server's own listing (TASK-33005.12): 354.
# Round 2 appends one node id, 3 of 3 serial: pick mode offers a Chat
# settings listing beside a loaded catalog (TASK-33005.12): 355.
# Phase 9 Task 18 renames those two nodes in place (TASK-35190: a listing at
# this chat's endpoint replaces the configured server's and the catalog, no
# count change) and appends three node ids, each 3 of 3 serial: a pick keeps
# the chat's session endpoint, a registry entry keeps its own URL, and Switch
# model keeps it and saves none (TASK-35190): 358. Its review round 1
# appends three node ids, each 3 of 3 serial: a pick takes its provider's
# latest endpoint, pick mode reads the session endpoint, and a Settings
# round trip keeps it (TASK-35190): 361. Its review round 2 appends one
# node id, 3 of 3 serial: Ctrl+N reads the configured endpoint, never
# probed on a public host (TASK-35190): 362. Its review round 3 appends one
# node id, 3 of 3 serial: an open's two probers share one in-flight cap
# (TASK-35190): 363. The Phase 9 capture fix wave appends one node id, 3 of
# 3 serial: a dispatched weekly row paints its relative next run
# (TASK-33641.4): 364; and one more, 3 of 3 serial: every Send disabled
# reason fits its strip whole (TASK-33005.7): 365; and one more, 3 of 3
# serial: both generation panels' backend editors are whole and Save is
# reachable (TASK-33641.3): 366. Its review round 1 moves the eleven
# bootstrap_profile node ids Phase 9 appended (TASK-33006.19's three,
# TASK-33006.25's, TASK-33005.12's two, TASK-35190's three, TASK-33641.4's
# and TASK-33641.3's) to the PR Fast Lane's admission-sensitive step, ledger
# R11's rule (TASK-32873: their keep_bootstrap_profile enrollment can poison
# sandboxed suites sharing a process). Each still runs in one PR lane: 355.
# Phase 9's whole-PR review, round 1 moves the four Chat settings geometry
# node ids out the same way (TASK-33006.24's module pytestmark made them
# bootstrap_profile), and four of the phase's private-profile and pure
# Tests/UI evidence nodes take their slots in place (TASK-33003.22's two
# governance ratchets, TASK-33641.4's definition row, TASK-33003.16's theme
# import), so no other entry changes shard. Each still runs in one PR lane: 355.
# Phase 9 was rebased onto dev at 69771c1811 (2026-10-19), whose floor was
# 324: the Phase 9 counts above were taken over its base's 320, so its 35
# entries end at 359 here. The whole-PR review's round 2 marks TASK-33641.4's
# definition-row node bootstrap_profile (its setup imports the app under the
# per-test redirect; it passed in shard 7 only beside files that import the
# app at collection) and moves it to the admission-sensitive step, ledger R11.
# The census's last entry, TASK-33005.7's reason-width node, takes its slot,
# so no other entry changes shard. Each still runs in one PR lane: 358.
# Rebased again onto dev at e3d32ce81a (2026-10-19), whose floor was 326
# (TASK-34406.28's two entries): Phase 9's 34 entries end at 360 here.
# Rebased onto dev 0fef489ece, whose TASK-34982 raised it by 1: the
# poll-timer-stop row-removal pins (a bare transcript host; well under
# 1 s), appended after Phase 9's entries so none of those changes shard
# from its measured runs: 361.
# Rebased onto dev 8e879de639, whose TASK-34751 (2026-10-19) raised it by 2:
# Study's literal-text pins (a markup-shaped workspace name in the scope
# banner; type-to-search over markup-shaped deck and quiz names) and its
# quit-mid-rebuild pin, appended last, after TASK-34982's entry: 363.
# TASK-35010 (S1 T1) adds its saved-lists file: 361.
# TASK-35011 (S1 T2, 2026-10-20) adds its pick-joins-the-list file: 362.
# Its review round 1 (2026-10-20) lists both S1 files as one node per test
# function (12 + 15) instead of two whole files, so no shard takes either
# file whole: 387.
# TASK-35012 (S1 T3, 2026-10-20) appends its nine test functions after
# T2's, one node id each, so nine of the S1 block's ten shard groups gain
# one function each: 396.
# Rebased onto dev 1bbc145ffc, where #3169 merged at 363 (three entries
# over S1's base of 360): S1's 36 nodes end at 399.
# TASK-35676/35677/35678 append six bounded Settings entries after dev
# ccf99a59c4: 405 entries before the parallel-run qualification.
# TASK-35680 appends three bounded parallel-run regressions: 408.
# TASK-35678 rebalances older entries after runs 39447290920/39455910928
# hit the 20-minute cap. Full-run timings and explicit unfinished-work
# reserves guide six further whole-file pairs; S1's 36-node block and the
# nine new entries stay in place at the 399-entry boundary. Coverage,
# shard count, timeout and the inherited floor are preserved.
# TASK-35865..35870 add seven representative mounted regressions and retain
# all 408 prior entries. Measured whole-file slot swaps preserve every node,
# the ten shards and all time limits; TASK-35834 headroom work stays open.
# TASK-35834: lane now runs thirteen. The model-defaults whole-file selector
# becomes all 16 function selectors (+15); see its coverage guard in Tests/CI.
# TASK-35597 raised it further: the five Tools-hub suites were made
# PR-gate-lane safe and re-censused (3 whole files + 112 node ids) on top of
# the 430 above.
# TASK-36036/36037 append four entries without changing dev slots or limits.
# TASK-36097..36100 append thirty-five regression selectors without moving dev slots.
# TASK-34000 clarify batch (2026-10-22, rebased onto dev 7700c63a68) raised it
# by 4, to 588: test_library_rag_answer_names_model.py (.21, the pre-Run line
# names provider and model), test_library_reports_demo_consent.py (.23, the
# paid-demo consent), test_nav_veto_keeps_highlight.py (.27, a vetoed nav
# switch says why) and test_library_media_use_in_console_links.py (.24, link
# on use; 3-4 boots, ~11-13 s quiet). All four are appended at the census
# tail so every existing entry keeps its round-robin shard
# (derived-artifacts.yml: a mid-file insert re-deals every later entry).
# TASK-36130..36132 append fifteen concrete nodes after dev's 588 selectors.
# TASK-33620.15.3 (2026-10-20; rebased onto dev e2cffbed60 2026-10-22)
# appends the idle heap re-freeze's mounted Console file at the tail
# (about 10 s locally): 588 + 1 = 589.
# TASK-33620.15.1.3 (2026-10-20) appends the Environment controller file,
# whose closed-rail test pins the rail guard before the root read. Rebased
# onto dev after the TASK-34000 clarify batch (588): 589.
# TASK-34000 P1-A batch (2026-10-22, rebased onto dev 28d7ab2c9a after a
# second queue conflict) appends 8 files at the census tail so no existing
# entry changes shard: .18's opened-item actions (+ _extended, + Reader
# controls in the list view), .22's dirty-editor Escape (+ _extended exits,
# + Reader-opener refusals), .9's autosave-after-dialog and .10's
# veto-in-place. Dev carried two assignments here (605, then 604; the last
# won) over 605 entries; collapsed to one: 605 + 8 = 613.
# TASK-35835 appends one more, to 614: the keyless-save pin
# (test_settings_keyless_provider_save_keeps_template_env_name_out
# [legacy-env-unset], one private-profile child, ~8 s) proves a quit keeps
# the bytes a Settings save wrote. Appended at the tail, like the others.
# TASK-35648 raised it by 1, to 615: test_sheet_size_ceiling, which ran in no
# PR lane while dev's Library panels sheet sat at 2,004 active lines. A
# static node (about 4-6 s with its private-profile child), appended at the
# tail so no existing entry changes shard.
# TASK-35649 raised it by 1, to 616: the class-level DEFAULT_CSS allowlist
# ratchet, which ran in no PR lane while six unlisted declarations accreted.
# A static node (an AST walk, about 5-10 s with its private-profile child),
# appended at the tail after TASK-35648's.
# TASK-36360..36363 append48 nodes after the complete616-entry dev census.
# 2026-10-23, TASK-34000.20 (P1-C batch, task 1) appends one whole-file entry at
# the tail -- Tests/UI/test_library_ingest_tilde_path_and_enter_waits.py (three
# 160x45 boots, ~15 s locally) -- so no existing entry changes shard: 664 -> 665.
# 2026-10-23, TASK-34000.16 (P1-C batch, task 2) appends one whole-file entry at
# the tail -- Tests/UI/test_library_notes_sync_skips_bad_files_by_name.py (one
# 160x45 boot) -- so no existing entry changes shard: 665 -> 666.
# 2026-10-24, TASK-34000.26 (P1-C batch, task 3) appends one whole-file entry at
# the tail -- Tests/UI/test_library_focus_never_lands_on_a_removed_widget.py
# (three 80x24 boots of the real app, ~15 s locally) -- so no existing entry
# changes shard: 666 -> 667.
# TASK-36512 lists four heavy whole-file entries by function (the MCP
# permissions handoff by parametrize case), so no shard takes one whole:
# every test still runs once, and the floor follows the entry count.
# Current UI lane: 17 shards, dealt by recorded duration (TASK-43400; 42 under TASK-39144).
# TASK-36454..36458 append all 58 exact mounted regressions after dev's
# measured split-file tail (TASK-36512), preserving its slots and coverage.
# 2026-10-24, TASK-36479 appends two static node ids at the tail -- the
# focus-edge contrast sweep over the 89 measurable themes and its
# discovery/shortfall-list guard (Tests/UI/test_theme_contrast.py; no
# mount, no config read, ~8 s locally) -- so no existing entry changes
# shard: 762 -> 764.
# TASK-36693 adds all fifteen mounted retirement/publication and Stop cases.
# TASK-36694 adds all thirteen ordinary button/delivery controls.

# Final TASK-36695/36698 review adds four positive/pruning controls.
# TASK-36728/36729 append twenty-two mounted cases; existing shard slots stay fixed.
# TASK-36899 adds eight context lifetime/error controls without moving existing slots.
# TASK-36900 adds eighteen real Reader/DB lifetime and pending-keyboard controls.
# TASK-34000 P1-B batch (2026-10-25, rebased onto dev 7a5e2513c5) appends its
# 6 lane files at the tail so no existing entry changes shard: .17, .14, .12,
# .11 (two files), .71: 893 + 6 = 899.
# TASK-33620.15.8 (2026-10-23) appends 2 at the tail: the composer
# state-restyle file (5 mounted tests, about 14 s locally) and one node, the
# catalog fingerprint's first-read yield (about 4 s); the rest of its file is
# TASK-33620.15.15's to place. Rebased 2026-10-25 onto dev's 899: 899 + 2 = 901.
# TASK-33620.15.7 (2026-10-20) appends its run-tick layout-request file, one
# entry of ~15 s locally, after P1-B's tail: 899 -> 900 (re-based 2026-10-25
# onto dev e554f25812).
# TASK-33620.15.4 (2026-10-23) appends 3 whole-file entries at the tail:
# the projection's off-loop read pins (Library activity, workspace display
# reads, checked display and run-start coalescing), each well under 30 s,
# so no existing entry changes shard: 899 -> 902.
# TASK-33620.15.4's rework (2026-10-23) appends 1 whole-file entry at the
# tail: a send's durable commit keeps the Console's whole syncs quiet
# (about 8 s), so no existing entry changes shard: 902 -> 903.
# TASK-36012 (2026-10-26) appends 1 whole-file entry at the tail: a send's
# start and end leave same-size widgets un-laid-out (20 tests, about 22 s
# locally, under the lane's 30 s per-file budget): dev's 905 + 1 = 906. It
# also drops a dead first `MINIMUM_FILES = 906` assignment dev carried
# above the live 905.
# TASK-35970 (2026-10-26) appends 1 whole-file entry at the tail: a collapsed
# Character section renders nothing while a send refreshes it (three cases,
# about 15 s locally), so no existing entry changes shard: 906 -> 907.
# Character section renders nothing while a send refreshes it (four cases,
# about 18 s locally), so no existing entry changes shard: 906 -> 907.
# TASK-35970 (2026-10-26) appends 1 whole-file entry at the tail: a collapsed
# Character section renders nothing while a send refreshes it (seven cases,
# about 29 s locally), so no existing entry changes shard: 906 -> 907. It also
# drops the dead 906 assignment that stood above dev's effective 905.
# PR #3251 retains all 908 live dev slots plus 56 exact controls.
# TASK-33162.1 gates both ingestion prompt MouseMove cases in one node entry.
# TASK-33620.15.15 (2026-10-27) raised it to 966 (dev's 964 + 2): the
# run-start yield node becomes its whole file in the node's own slot (net
# zero), and the first-send import-cycle and warm-up files join at the tail.
# zero), and the first-send warm-up and import-cycle files join at the tail.
# Replayed over seven green 17-shard runs, each new file charged at its local
# time under load ~38 (CI ran the run-start node in 4.3-6.1 s against 8.8 s
# at that load), shards 13, 14 and 17 come to 15.8, 16.3 and 16.0 pytest min;
# the heaviest shard (11, 17.2) is unchanged.
# TASK-37000 (2026-10-27) appends 3 entries at the tail: the collapsed-rail
# deferral file (four widget cases, about 8 s locally) and the two mounted
# Console cases of its send file as node ids (about 21 s and 30 s locally at
# load ~15), so no existing entry changes shard: 965 -> 968.
# TASK-33620.15.1.6 (2026-10-27) appends 1 whole-file entry at the tail: the
# Environment panel's worker root reads through the real registry (one
# private-profile journey), so no existing entry changes shard: 964 -> 965.
# Environment panel's worker root reads through the real registry (two
# private-profile journeys), so no existing entry changes shard: 964 -> 965.
# TASK-33620.15.1.6 (2026-10-27) appends 2 whole-file entries at the tail: the
# Environment panel's worker root reads through the real registry, and consent
# revoked in the hop before a landing (one private-profile journey each), so
# no existing entry changes shard: 964 -> 966.
# TASK-33620.15.17 (2026-10-27) appends 1 node entry at the tail: keys typed
# before the Console composer's first focus land in the draft, in order (one
# private-profile case), so no existing entry changes shard: dev's 964 + 1
# = 965.
# Textual audit controls retain every dev entry plus 167 tail entries.
# TASK-36611 (2026-10-27) appends 1 whole-file entry at the tail: a tab
# publication holding the session locks finishes while the Console screen's
# pump waits for it (one mounted case, 9-24 s per call locally depending on
# load, most of it the private-profile child's start-up), so no existing
# entry changes shard: 908 -> 909.
# Rebased 2026-10-29 onto dev's 1140 entries: 1140 + 1 = 1141.
# TASK-33620.15.1.1 (2026-10-27) appends 1 node id at the tail: a projecting
# poll tick reads the Agent rail's drilled sub-agent run once (one mounted
# case, about 17 s locally; its resumed-run twin stays in the file), so no
# existing entry changes shard. Rebased 2026-10-27 onto dev's 964: 964 + 1 = 965.
# Rebased 2026-10-29 onto dev's 1140 entries: 1140 + 1 = 1141.
# TASK-33620.15.22 (2026-10-27) appends 1 whole-file entry at the tail: a
# staged attachment gets one Send readiness from either sync site (four
# mounted cases, about 17 s locally), so no existing entry changes shard:
# dev's 964 + 1 = 965.
# TASK-33620.15.20 (2026-10-27) appends 1 whole-file entry at the tail: the
# Conversations tray's run-marker diff composes style no throwaway node (two
# cases, about 8 s locally), so no existing entry changes shard: dev's 1141 + 1
# = 1142.
# Conversations tray's run-marker patch builds no throwaway widget, and its
# A/B parity and drift cases (four tests, three app runs, about 15 s locally),
# so no existing entry changes shard: dev's 1141 + 1 = 1142.
# TASK-33620.15.20 (2026-10-27) appends 2 whole-file entries at the tail: the
# Conversations tray's run-marker patch builds no throwaway widget, with its
# A/B, drift and content-sized-box cases (five tests, four app runs), and its
# structural-sequence case (one test, one app run), each about 18 s locally
# at load 34, so no existing entry changes shard: dev's 1141 + 2 = 1143.
# TASK-33626.2 (2026-10-29) appends 2 node entries at the tail: the Console
# modal literal-colour ratchet and one light-theme rendered-contrast case
# (both under 5 s locally), so no existing entry changes shard: dev's 1141
# + 2 = 1143. Rebased 2026-10-29 onto dev's 1142: 1142 + 2 = 1144.
# Rebased 2026-10-29 onto dev's 1143: 1143 + 2 = 1145.
# Rebased 2026-10-29 onto dev's 1145 entries (dev carried two
# MINIMUM_FILES lines, 1145 and 1144; one kept): 1145 + 2 = 1147.
# TASK-33626.1 (2026-10-29) appends 2 node entries at the tail: the
# Hands-free consent gate and the Esc-during-model-preparation cancel (one
# mounted ChatScreen case each, ~10 s locally), so no existing entry changes
# shard: 1143 + 2 = 1145. Rebased 2026-10-29 onto dev's 1142: 1144 + 2 = 1146.
# Rebased 2026-10-29 onto dev's 1143: 1145 + 2 = 1147.
# Rebased 2026-10-29 onto dev's 1145 entries: 1147 + 2 = 1149.
# TASK-33622.6 (2026-10-29) appends 5 node ids at the tail: the Console rail
# filter's typing, binding-letter, titles-only count, painted-row and
# stale-sync cases, so no existing entry changes shard: dev's 1144 + 5 = 1149.
# Rebased 2026-10-29 onto dev's 1149 entries: 1149 + 5 = 1154.
# TASK-33621.51 (2026-10-29) appends 2 whole-file entries at the tail: the
# Library outcome line on a mounted ChatScreen (four cases, about 24 s
# locally) and its projection helper (16 cases, about 12 s), so no
# existing entry changes shard: dev's 1149 + 2 = 1151.
# TASK-36380 (2026-10-29) appends 1 node entry at the tail: the koboldcpp
# Discover journey (about 23 s locally), so no existing entry changes shard.
# An increment of 1 for that entry. The floor now equals the entry count,
# which also absorbs any lag in dev's floor (tail entries a merge added
# without raising it).
# TASK-36382 appends 9 entries at the tail: four Tests/UI files no lane ran
# (focus contracts, Evals skill eval, the llama.cpp refresh gate, the CSS
# staleness manifest) and five static contracts of test_modal_wide_tier.py
# by node id, whose whole file is over the per-file rule; the anchor check
# among them is one test, ~1 s. The floor now equals the entry count, which
# also absorbs any lag in dev's floor (tail entries a merge added without
# raising it).
# TASK-18925 adds the verified OS-notification Settings journey (+1).
# Console hook-file qualification remains open after native-worker teardown
# errors; no existing census entry is removed or replaced (review receipt).
# PR #3162 (2026-10-31): append the verified archive-card file only.
# The mounted flow remains outside this addition pending qualification.
# PR #3166: two independently verified regression nodes; retain all 1175 entries.
# PR #3173, 2026-10-31: retain all 1177 base entries and append four reviewed nodes.
# PR #3183: preserve current-base prefix and append five reviewed mount/retry/config-capture controls.
# PR #3259 (2026-10-31): retain all 1187 current-base entries and append ten reviewed Notes selectors.
# PR3289 (2026-10-31): retain all1197 current-dev entries and the one mounted rule journey.
# PR #3290 (2026-10-31): retain all1198 current-dev entries and append44 reviewed Textual nodes.

# TASK-34100.5.3 (rebased 2026-10-29 onto dev's 1140) appends 1 node at the
# tail: the Tools & MCP Tool gates pane's fit-to-content pin, which the Full
# agent tools group changed (about 3 s, 3 of 3 serial): 1140 + 1 = 1141. The
# task's other new files are bootstrap_profile and run in the PR Fast Lane's
# admission-sensitive job instead.
# PR3295, 2026-10-31: retain all1242 dev entries plus the Tool gates node.
# PR3299, 2026-10-31: retain all1243 dev entries and append three key-ownership nodes.
# TASK-33620.2 (2026-10-29) appends 2 node entries at the tail: the vision
# block's verbatim refusal through the real composer (AC#4) and the Switch
# model focus hand-back, one mounted Console case each, so no existing entry
# changes shard: dev's 1140 + 2 = 1142.
# Rebased 2026-10-29 onto dev's 1141 entries (TASK-36611 above): 1141 + 2
# = 1143.
# TASK-33620.2 review (2026-10-29) appends 1 more node entry at the tail:
# with no model chosen the vision row stays hidden under the setup strip.
# Dev's 1141 + 3 = 1144.
# PR3303 retains all 1249 dev entries and appends four loss-guard entries.
# PR3306 retains all 1253 dev entries and appends five character prompt nodes.
# TASK-33621.53 (2026-10-29) appends 3 entries at the tail: the unreserved
# commit-failure file (now four unmounted cases, about 11 s locally) and two
# mounted cases of its recovery file as node ids (about 5-13 s each), so no
# existing entry changes shard: dev's 1140 + 3 = 1143.
# Rebased 2026-10-29 onto dev's 1141 entries (TASK-36611's +1): 1141 + 3 = 1144.
# Rebased 2026-10-29 onto dev's 1145 entries (TASK-33620.15.20's +2): 1145 + 3 = 1148.
# TASK-33620.3 (2026-10-29) appends 1 node entry at the tail: a saved chat
# with no Library-policy row sends and its commit repairs the row (one
# mounted case, about 6-15 s locally): 1148 -> 1149.
# TASK-33620.3 review follow-up (2026-10-29) appends the repair's negative
# control at the tail (a broader staged policy still refuses and writes no
# row; one mounted case, about 5-12 s locally): 1149 -> 1150.
# TASK-33620.15.26 (2026-10-29) appends 3 node ids at the tail: a later send
# keeps the composer one row tall and moves the transcript at most twice (a
# stock send and an acknowledged-path send, one private-profile app run each)
# and the composer's kept-rows rule (one widget case), so no existing entry
# changes shard: dev's 1145 entries + 3 = 1148.
# TASK-33620.15.26 review fix (2026-10-29) appends 2 more node ids at the
# tail (a refused send's draft gets its rows back: a widget case and a
# mounted unknown-command resize), so no existing entry changes shard:
# 1148 + 2 = 1150.
# PR3310, 2026-11-01: retain all1263 current-dev entries and append five reviewed nodes.
# TASK-36381 appends 8 entries at the tail: the Settings endpoint probe
# file, one model-discovery race node and six hub guards, all red on dev
# while no PR lane ran them, so no existing entry changes shard.
# The floor now equals the entry count, which also absorbs any lag in
# dev's floor (tail entries a merge added without raising it).
# TASK-33621.17/.18 (2026-10-29) appends 1 whole-file entry at the tail: a
# Temporary chat's sends on the stock received path (five cases, about 25 s
# locally), so no existing entry changes shard: dev's 1144 + 1 = 1145. Dev
# carried a dead 1145 assignment above its effective 1144; one line now.
# Rebased 2026-10-30 onto dev's 1149 (TASK-33626.1/.2 landed): 1149 + 1 = 1150.
# PR3318 integration: preserve all 1276 dev entries and append the source entry.
# TASK-37811 (2026-10-29) appends 1 whole-file entry at the tail: the Menu's
# Save chat copy against what saving does to capture (one mounted case, about
# 7 s locally), so no existing entry changes shard: 1145 + 1 = 1146.
# Rebased 2026-10-30 onto dev's 1149 (TASK-33626.1/.2 landed): 1150 + 1 = 1151.
# TASK-37840 (2026-10-30) appends 1 whole-file entry at the tail: the
# Temporary status segment's copy (three cases, about 8 s locally), so no
# existing entry changes shard: 1163 + 1 = 1164.
# TASK-33621.17/.18 (2026-10-29) append 4 node ids at the tail: a Temporary
# chat's sends on the stock received path, one entry per test (the whole file
# measured 36 s at load 23; each test 5-10 s). TASK-37811 (2026-10-29)
# appends 1 whole file: the Menu's Save chat copy against what saving does to
# capture (one mounted case, about 7 s locally). TASK-37840 (2026-10-30)
# appends 1 whole file: the Temporary status segment's copy (three cases,
# about 8 s locally). No existing entry changes shard. Rebased 2026-10-30
# onto dev 7536ac3b87's 1163 entries: 1163 + 6 = 1169.
# PR3318 integration: all1276 dev entries plus the6 source selections.
# PR3318 integration appends three ownership/interruption entries.
# PR3319 integration: preserve1285 dev entries plus5 source selections.
# PR3320 integration preserves all1291 current-dev entries, then appends
# four original Connecting-tools cases and eight accepted-owner regression nodes.
# PR3321 integration: preserve1303 dev entries and append8 verified export/Inspector selectors.
# PR3323 integration: preserve1311 selectors and append4 verified readiness/modal entries.
# PR3330 integration appends the coded Send strip selector.
# PR3333 integration appends the recorded MiniMax Stop outcome file.
MINIMUM_FILES = 1317
# 2026-10-26, Roleplay frame B2b (TASK-33910.4), owner decision (expand
# limits, never contort code): appends Tests/UI/test_roleplay_import_sniff.py
# at the tail (the last assignment is the one that takes effect). History:
# 1,145 -> 1,146 on dev 38623632e9; rebased 2026-10-29 onto dev ff815f8559
# (1,156 entries, its floor read 1,149): 1,157; rebased 2026-10-30 onto dev
# 7536ac3b87 (1,163 entries, floor 1,163): the floor is the measured count, 1,164.
# PR3334 integration: retain current dev and append B2b sniff.
MINIMUM_FILES = 1318
# (Task 3) and Tests/UI/test_tag_filter_picker.py (Task 11) at the tail, one
# commit each (the last assignment is the one that takes effect). History:
# 1,145 -> 1,146 -> 1,147 on dev 38623632e9; rebased 2026-10-29 onto dev
# ff815f8559 (1,156 entries, its floor read 1,149): 1,157 / 1,158; rebased
# 2026-10-30 onto dev 7536ac3b87 (1,163 entries, floor 1,163): the floor is
# the measured count, 1,165.
# PR3334 integration: append tag picker after sniff.
# PR3346: preserve the reviewed 1,333-entry prefix and append two extraction controls.
# PR3346: reader cases use their existing whole-file slot; append closed-owner coverage.
# PR3346: append both native landing recomposition windows through one file.
MINIMUM_FILES = 1337
# TASK-38643 (2026-11-03) appends 12 node ids at the tail, one per test: the
# Console rails' compact access and rail-scope seeding. The whole file runs
# about 54-90 s serially, over the 30 s per-file budget. The floor is the
# measured entry count.
MINIMUM_FILES = 1349
# TASK-38649 (2026-11-03): appends four readiness nodes at the tail (closed
# owner, retry backoff, single retry timer, late delivery). The floor is the
# measured entry count.
MINIMUM_FILES = 1353
# TASK-36527 (2026-11-03): append eight File Notes git-panel quit/removal
# node ids at the tail: 1337 + 8.
MINIMUM_FILES = 1361
# TASK-38689 (2026-11-03): append the spoken-send capture node at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 1362
# TASK-38689 review (2026-11-03): append the spent-capture spoken-send node
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1363
# TASK-36524 (2026-11-03): append the skill-eval panel file at the tail.
MINIMUM_FILES = 1364
# TASK-36525 (2026-11-03): append the Settings category sweep's six
# (group, size) nodes and its coverage check at the tail.
MINIMUM_FILES = 1371
# TASK-38697 (2026-11-04): append the two widget-CSS base-before-subclass
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1373
# TASK-38686 (2026-11-04): append the mix-in off-loop save node, the
# contended-save cancel node and the Save to Library double-press node at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1376
# TASK-38710/38711/38700 (2026-11-04): append 18 File Notes regression node
# ids at the tail (width sweeps, refit, quit, push rehydrate). The floor is
# the measured entry count.
MINIMUM_FILES = 1394
# TASK-38701 (2026-11-03): append two archive-recovery flow nodes at the tail.
MINIMUM_FILES = 1396
# TASK-38695 (2026-11-04): append the File Notes git, push and workspace
# files' test functions (by parameter where one ran over the 30 s per-entry
# budget) at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1660
# TASK-38740 (2026-11-05): append the narrow Settings sweep's six
# (category, height) nodes at the tail.
MINIMUM_FILES = 1666
# TASK-38714 (2026-11-05): append the Settings ▸ Agents worker-connection
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1667
# TASK-38718 review (2026-11-05): append the Console resend guard's fifteen
# tests as node entries at the tail (the file runs 113-118 s serially).
# The floor is the measured entry count.
MINIMUM_FILES = 1682
# TASK-38745 (2026-11-05): append the pending display-owner controls file at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 1683
# TASK-38755 (2026-11-05): append the git panel fixed-region refit node at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 1684
# TASK-38757 (2026-11-05): append the File Notes narrow-view sweep's three
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1687
# TASK-38719 (2026-11-05): append the split modal tier-rule pin at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1688
# TASK-38741 (2026-11-05): append the 40x20 Notes source choices keyboard
# case at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1689
# TASK-38757 review (2026-11-05): append the four Library-screen nodes for
# the hidden work pane coming forward at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 1693
# TASK-38757 re-review (2026-11-05): append the five New-cancel, create and
# resize-failure nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1698
# TASK-38757 rev3 (2026-11-05): append the two navigator-choice nodes at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1700
# TASK-38966 (2026-11-06): append the Settings discovery-row capability node
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1701
# TASK-38983 (2026-11-06): append the failed-save next-step node at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 1702
# TASK-38982 (2026-11-06): append the six narrow-navigator focus, Session
# Git and refresh-failure nodes at the tail. The floor is the measured entry
# count.
MINIMUM_FILES = 1708
# TASK-38981 (2026-11-06): append the fifteen list-beside-item, Prompts and
# empty-list nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1723
# TASK-38957 (2026-11-06): append the Folder files focus-supersede node at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 1724
# TASK-38981 / TASK-38983 review (2026-11-06): append the fourteen
# stage-pick, empty-stage, Artifacts-stage and Retry-conflict nodes at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1738
# TASK-38981 re-review (2026-11-06): append the Media adjacent-key and Notes
# wide-step nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1741
# TASK-38981 re-review 3 (2026-11-06): append the three Notes widen nodes at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 1744
# TASK-38981 re-review 4 (2026-11-06): append the four stage-pick
# user-move nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1748
# TASK-39051 (2026-11-06): append the Library Notes Session Git layout file
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1749
# TASK-39050 (2026-11-06): append the two click-between-restores nodes
# (Database Notes, Folder files) at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 1751
# TASK-39062 (2026-11-06): append the two empty narrow Artifacts stage Tab
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1753
# TASK-39062 review (2026-11-06): append the two narrow Artifacts
# first-artifact Tab nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1755
# TASK-39052 review (2026-11-06): append the six per-destination Library
# grip persistence nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1761
# TASK-38978 / TASK-38979 / TASK-38980 (2026-11-06): append the Promote
# write node, the real-key Ctrl+Q in-flight modal tests (17 entries, one per
# test) and the portrait region editor tests (30 entries, per case for its
# five heaviest tests) at the tail, split so they spread over consecutive
# shards. The floor is the measured entry count.
MINIMUM_FILES = 1809
# TASK-33910.36 (2026-11-06, rebased on dev 8b762b52fa): append the five
# TestPersonaHumanIdentityRemoval node ids at the tail (the class errored at
# setup on dev until this change; the whole file is far over the 30 s
# per-file budget). The floor is the measured entry count.
MINIMUM_FILES = 1814
# TASK-38605 (2026-11-02 audit, re-landed 2026-11-06): the dead MediaViewerPanel
# and its whole-file entry Tests/UI/test_media_viewer_prompt_search_15477.py are
# deleted, so the census drops one entry: 1814 - 1 = 1813.
MINIMUM_FILES = 1813
# PR3036 resync: retain all 1813 current entries and append 4 approval contracts.
MINIMUM_FILES = 1817
# PR3036 whole-branch review: append two bounded literal-Details regressions.
MINIMUM_FILES = 1819
# TASK-34569: preserve actual feedback MessagePump dispatch without eager helpers.
MINIMUM_FILES = 1820
# TASK-39122 (2026-11-07): append the region editor's cancelled-before-mount
# case at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1821
# TASK-39146 (2026-11-07): append the cancelled-dialog-wait file (nine
# cases at insertion, eight since dev deleted media_viewer_panel.py; about
# 10 s) at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1822
# TASK-38977 (2026-11-07): append the five Prompts modal and response-rule
# copy/gateway nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1827
# TASK-38961 (2026-11-07): append the three Console endpoint-discovery
# retry and pick-mode nodes at the tail. The floor is the measured entry
# count.
MINIMUM_FILES = 1830
# TASK-38968 (2026-11-07): append the send-admission deferred-Enter capture
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1831
# TASK-39120 (2026-11-07): append the Console Inspector section file at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1832
# TASK-38948 (2026-11-07): append the two 100 ms Send-feedback route nodes
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1834
# TASK-39133 / TASK-39135 / TASK-39134 (2026-11-07): append the llama.cpp
# Settings handoff nodes (9), the moved-focus swap nodes (3) and the detail
# width sweep (1) at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1847
# TASK-39135 review r12s-rev1 (2026-11-07): append the PageDown case of the
# moved-focus swap test at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1848
# TASK-39135 review r12s-rev2 (2026-11-07): append the mid-rebuild move and
# the Tab-into-the-rebuilt-panes nodes at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 1850
# TASK-39135 review r12s-rev3 (2026-11-07): append the focus-reset and the
# new-pane control nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1852
# TASK-39142 / TASK-38993 / TASK-39136 (2026-11-07): append the inspector
# workflow file's 18 tests, the llama.cpp snapshot file's [size0] and its 13
# plain tests, and TASK-38953's 13 Settings sweep nodes at the tail, one
# entry each. The floor is the measured entry count.
MINIMUM_FILES = 1897
# Review r12l-rev1 (2026-11-07): append the inspector focus carriers file's 15
# nodes and the Console full config preparation file at the tail, out of the
# recovered-suites job (the census holds bootstrap_profile files). The floor
# is the measured entry count.
MINIMUM_FILES = 1913
# Round-12 restack (2026-11-09, dev 3a6498ae14): every round-12 block above
# was written before dev's blocks above joined, so each floor here counts
# dev's six net entries too; the two TASK-39142 / review r12l-rev1 blocks were
# also written before the other round-12 branches' tail entries, which follow
# theirs and are counted in both. The stacked census was then re-dealt over
# 36 shards.
# 2026-11-10 (TASK-38948, owner decision "Off the gate, reorder next"): the
# two 100 ms Send-feedback entries leave the PR gate until the paint reorder
# passes on CI. The floor is the measured entry count.
MINIMUM_FILES = 1911
# TASK-39169 (2026-11-10): append the Settings focus-keeping nodes (three
# parameter cases and one test) at the tail. The floor is the measured entry
# count.
MINIMUM_FILES = 1915
# TASK-39169 review r13p-rev1 (2026-11-10): append four more Settings focus
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1919
# TASK-39169 review r13p-rev2 (2026-11-10): append five more Settings focus
# and region-batch nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 1924
# Round 13 (2026-11-10): TASK-39154's MCP approval file, TASK-39158's resize
# node and 69 of TASK-39170's destination visual-parity functions join the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 1995
# Review r13c-rev1 (2026-11-10): TASK-39170's Collections action node joins
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 1996
# TASK-39171 (2026-11-10): append the theme picker's 80x24 status-line node
# and its Try-then-clean category switch node at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 1998
# TASK-39130 / TASK-39153 (2026-11-10): append five re-pinned Library nodes
# and the Console inspector rail minors file at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2004
# TASK-40132 review r13g-rev1 (2026-11-10): append the Backup screen group file
# and the Plugins screen file's fifteen tests at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2020
# TASK-40132 review r13g-rev2 (2026-11-10): append the Plugins authority
# dialog's restore-mismatch copy test at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 2021
# TASK-38948 round 13 (2026-11-10): append the skill discovery's eager-factory
# off-loop node and its superseded-refresh node at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2023
# TASK-38948 review r13n-rev1 (2026-11-10): append the four subscription
# stale-snapshot pins and the eager held-trust-build closing node at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 2028
# TASK-40720 (2026-11-13): append the native sync admission file at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 2029
# TASK-33621.59 (2026-11-06): append the four Stop-during-a-failed-commit
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2033
# TASK-33621.59 review (2026-11-06): append the two Stop-during-a-card-retry
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2035
# TASK-33628.16 and TASK-33628.20 with its PR #3458 review (2026-11-12):
# append the command-row loss nodes, the "a command that ran leaves an empty
# composer" nodes and the review's captured-draft nodes at the tail. The floor
# is the measured entry count.
MINIMUM_FILES = 2490
# TASK-33620.15.41 review (2026-11-05): append the run-chip activity-copy
# file and the Library Auto outcome file's six cases at the tail. The floor
# is the measured entry count.
MINIMUM_FILES = 2785
# TASK-36571.1 (2026-11-05): append the run tick's workspace-build pins (the
# projection's and control bar's label reads, the Agent section's flag read,
# the poll tick's one reuse and its push and unit guards) as node entries at
# the tail; the file runs about 60 s serially. The floor is the entry count.
MINIMUM_FILES = 2792
MINIMUM_FILES = 2785
# TASK-36571.1 (2026-11-05): the run-status reuse pin and the unchanged
# folder-availability re-read pin join them. The floor is the entry count.
MINIMUM_FILES = 2787
# folder-availability re-read pin join them, then the full-sync reuse, the
# workspace state builder reuse and the view key pins. The floor is the
# entry count.
MINIMUM_FILES = 2790
# workspace state builder reuse, the view key and the cached label read
# pins. The floor is the entry count.
MINIMUM_FILES = 2791
# workspace state builder reuse, the view key, the cached label read and the
# stale re-read renewal pins. The floor is the entry count.
MINIMUM_FILES = 2793
# TASK-36571.1 review fix (2026-11-06): the idle syncs' re-read pins, the run
# tick's no-re-read guard, the sub-agent renewal pin and the builder memo's
# conversation and identity pins join them. The floor is the entry count.
MINIMUM_FILES = 2798

# TASK-34601.1 (2026-11-11): feedback handoff, Stop and actual image-reader
# shutdown and held-read input join the gate without moving earlier shards.
# The spoken Send shared-reader control is appended without shifting existing entries.
# Dev includes the native sync-admission file before these five entries.
MINIMUM_FILES = 2034
# TASK-40311 (2026-11-13): append the three Plugins review dialog tests that
# now wait for the dialog's load and press state at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2037
MINIMUM_FILES = 2031
# TASK-40712 (2026-11-13): append the Plugins screen's Import… preview review
# buttons and the review dialog's load-failure test at the tail. The floor is
# the measured entry count.
MINIMUM_FILES = 2039
MINIMUM_FILES = 2033
# TASK-40308 (2026-11-13): append the Plugins screen's restore recovery and
# reset-fallback tests at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2041
MINIMUM_FILES = 2035
# TASK-40320 (2026-11-12): append the archive async-completion file at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 2042
MINIMUM_FILES = 2036
# TASK-40319 (2026-11-12): append the Settings Workspaces category file's 20
# tests at the tail, one entry each. The floor is the measured entry count.
MINIMUM_FILES = 2062
MINIMUM_FILES = 2056
# TASK-40318 (2026-11-12): append the Settings Workspaces lifecycle journeys'
# 13 cases at the tail, one entry each. The floor is the measured entry count.
MINIMUM_FILES = 2075
MINIMUM_FILES = 2069
# TASK-40320 review r14set-rev1 (2026-11-12): append the archive review
# regressions file at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2076
MINIMUM_FILES = 2070
# TASK-40322 (2026-11-12): append the Personas subscription-readiness and
# Console sync-tick storage files at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 2078
MINIMUM_FILES = 2072
# TASK-40324 (2026-11-12): append the readiness projection's unstarted-worker
# settlement node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2079
# Console sync-tick storage files' ten nodes at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2080
# TASK-40324 (2026-11-12): append the readiness projection's unstarted-worker
# settlement node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2087
MINIMUM_FILES = 2081
# TASK-40323 (2026-11-12): append the Console command-popup file's fourteen
# green tests and the controller wiring file's 34 tests at the tail. The floor
# is the measured entry count.
MINIMUM_FILES = 2135
MINIMUM_FILES = 2129
# TASK-40293 (2026-11-13): append the compact Media empty-page recovery-focus
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2136
MINIMUM_FILES = 2130
# TASK-40293 review r14lf-rev1 (2026-11-13): append the queued-grip-focus and
# wide rail-focus nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2138
MINIMUM_FILES = 2132
# TASK-40327 (2026-11-13): append the Media Find-toggle node at the tail. The
# floor is the measured entry count.
MINIMUM_FILES = 2139
MINIMUM_FILES = 2133
MINIMUM_FILES = 2029
# TASK-40328 (2026-11-13): append the Collections rail-press recompose node at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 2140
MINIMUM_FILES = 2134
MINIMUM_FILES = 2030
# TASK-40328 review r14ls-rev1 (2026-11-13): append the cancelled pane-repaint
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2141
MINIMUM_FILES = 2135
MINIMUM_FILES = 2031
# TASK-40328 review r14ls-rev3 (2026-11-13): append the focus-retry guard node
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2142
# TASK-40300 review r14ep-rev1 (2026-11-13): append the refused custom
# endpoint Settings node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2143
# TASK-38948 (2026-11-15): append the two 100 ms Send-feedback nodes at the
# tail (re-gated after eight green dev-push watch runs). The floor is the
# measured entry count.
MINIMUM_FILES = 2145
# TASK-41218 (2026-11-15): append the partial-prune Session Git row fitter
# regression. The floor is the measured entry count.
MINIMUM_FILES = 2146
# TASK-41248 adds the two-case Session Git row shutdown regression module.
MINIMUM_FILES = 2147
# TASK-41125 (2026-11-15): append the known-profiles backup review file at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 2148
# TASK-41139 (2026-11-15): append the popup-closed Send node and the visit
# dispatch file at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2150
MINIMUM_FILES = 2147
# TASK-41102 (2026-11-15): append the partial-excerpt node at the tail. The
# floor is the measured entry count.
MINIMUM_FILES = 2151
MINIMUM_FILES = 2148
# TASK-41102 review r15co-rev1 (2026-11-16): append the media, note and two
# tray-width nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2155
# TASK-41126 (2026-11-15): append the Collections actions in-place repaint
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2156
MINIMUM_FILES = 2146
# TASK-41304 (2026-11-16): append the two 80x24 annotation-draft journey nodes
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2158
MINIMUM_FILES = 2148
# TASK-41126 review r15lc-rev2 (2026-11-16): append the unsubmitted-text
# repaint node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2159
# TASK-41127 (2026-11-16): append 36 re-pinned or de-raced off-lane Library
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2195
MINIMUM_FILES = 2181
# TASK-41127 review r15lt-rev1 / TASK-41303 (2026-11-17): append 12
# screen-navigation nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2207
# TASK-41136 (2026-11-16): append the custom endpoint Settings file's four
# green nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2211
MINIMUM_FILES = 2149
# TASK-41138 (2026-11-16): append the Buddy conversation modal file's 21 green
# test functions at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2232
MINIMUM_FILES = 2170
# TASK-41136 review r15ti-rev1 (2026-11-17): append the custom endpoint
# Settings file's nine repaired nodes at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 2241
MINIMUM_FILES = 2179
# TASK-41138 review r15ti-rev1 (2026-11-17): split the real Console Buddy send
# by parameter and append the repaired cold-home node. The floor is the
# measured entry count.
MINIMUM_FILES = 2243
# Follow-ups burn-down lanes (2026-11-18, TASK-41307, TASK-41308, TASK-41313):
# append the turn activity line, the unbound-MCP Send, the five Inspector
# MCP-row nodes and the held tool slots files at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2251
# TASK-41500 (2026-11-18): append the three Library re-entry and boot nodes
# TASK-41127 left red, and the two that pin their fix, at the tail. The floor
# is the measured entry count.
MINIMUM_FILES = 2256
MINIMUM_FILES = 2248
# TASK-41702 (2026-11-18): append the exit-fence late-completion node at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 2257
MINIMUM_FILES = 2249
# TASK-41604 (2026-11-18): append the Trace import failure notice node at the
# tail. The floor is the measured entry count.
# TASK-41564: retain both wrapper-host native retirement and retry-fence guards.
MINIMUM_FILES = 2260
# TASK-36952.3 lane PR (2026-11-18): append the media body-move series' 147
# green guard entries (146 node ids and one whole file) at the tail. The
# floor is the measured entry count.
MINIMUM_FILES = 2407
# TASK-36952.3 lane PR review r1 (2026-11-18): append the series' 5 green
# retargets in files the slices' lane notes missed. The floor is the
# measured entry count.
MINIMUM_FILES = 2412
MINIMUM_FILES = 2258
MINIMUM_FILES = 2250
# TASK-41502/TASK-41503 (2026-11-18): append the two Prompts boot and route
# nodes, the prune-safe type filter pin and the two Collections reader pins at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 2417
MINIMUM_FILES = 2265
MINIMUM_FILES = 2263
MINIMUM_FILES = 2255
# TASK-41501, TASK-41506 (2026-11-18): append six test_screen_navigation.py
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2423
MINIMUM_FILES = 2271
MINIMUM_FILES = 2269
MINIMUM_FILES = 2261
MINIMUM_FILES = 2256
# TASK-41501 review r16nv-rev1 (2026-11-18): append the removal-window node at
# the tail. The floor is the measured entry count.
MINIMUM_FILES = 2424
MINIMUM_FILES = 2272
MINIMUM_FILES = 2270
MINIMUM_FILES = 2262
# TASK-41507, TASK-41509, TASK-41511 (2026-11-18): append five whole Console
# and Settings files at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2429
# TASK-41630..41655 burn-down lanes (2026-11-19): append four Console/trace UI
# files made green or added by the round and two new nodes at the tail (no
# re-deal: about 107 s of local serial time over six shards). The floor is the
# measured entry count.
MINIMUM_FILES = 2435
# TASK-41711, TASK-41715 (2026-11-19): append two test_screen_navigation.py
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2437
# TASK-41715 review r17ls-rev2 (2026-11-19): append the two repaired
# _focus_library_list_entry nodes at the tail. The floor is the measured
# entry count.
MINIMUM_FILES = 2439
# TASK-42073 (2026-11-20): append the Library character-repair file at the
# tail. The floor is the measured entry count.
MINIMUM_FILES = 2440
# TASK-42005 (2026-11-20): append the Tool Profiles settings file at the tail.
# The floor is the measured entry count.
MINIMUM_FILES = 2441
# TASK-42137 (2026-11-21): append the four Change Review copy-pin files
# (Console Undo All, the Review screen, commit and push) at the tail. The floor
# is the measured entry count.
MINIMUM_FILES = 2445
# TASK-42140 (2026-11-21): append seven test_console_send_admission_off_pump.py
# nodes at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2452
# TASK-34975 (2026-11-22): append the completed-response Stop node of
# test_console_response_rules.py at the tail. The floor is the measured entry
# count.
MINIMUM_FILES = 2453

# TASK-33910.49 / TASK-33910.50 (2026-11-22, port of PR #3431): append three
# Roleplay workbench width nodes and the Generate-whole-then-Blank concept-row
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2457
# Round 21 ports (2026-11-22, TASK-42382): append the Console [New] workspace
# file whole (28.9 s serially) and the Library workspace-depth file's 14 test
# functions as nodes (the file runs 114.1 s, over the 30 s per-entry budget)
# at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2472
# TASK-42416 (2026-11-23): append the Console shell-region and edge-rail
# geometry files (no lane before; now bootstrap_profile) as 48 nodes at the
# tail, one per test function, by parameter where a function ran over 30 s.
# The floor is the measured entry count.
MINIMUM_FILES = 2520
# TASK-33620.7, TASK-33620.15.25 (2026-11-21): append the staged-evidence
# sessions file and the typing-after-Enter node at the tail. The floor is the
# measured entry count.
MINIMUM_FILES = 2528
# sessions file as 19 node ids, one per test function (the whole file runs
# 54-79 s serially, over the 30 s per-file budget), and the typing-after-Enter
# node at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2546


MINIMUM_FILES = 2038
MINIMUM_FILES = 2045
MINIMUM_FILES = 2080
MINIMUM_FILES = 2149
MINIMUM_FILES = 2150
MINIMUM_FILES = 2151
# 2026-11-19: re-counted after rebasing onto dev a6df4d8d48. The floor is the measured entry count.
MINIMUM_FILES = 2439
# 2026-11-20: re-counted after rebasing onto dev d85e90bc9e. The floor is the measured entry count.
MINIMUM_FILES = 2443
# 2026-11-21: re-counted after rebasing onto dev f864f00762. The floor is the measured entry count.
# 2026-11-19: re-counted after rebasing onto dev a6df4d8d48. The floor is the measured entry count.
MINIMUM_FILES = 2447
MINIMUM_FILES = 2445
# 2026-11-21: re-counted after rebasing onto dev fe84affafc. The floor is the measured entry count.
MINIMUM_FILES = 2456
# 2026-11-22: re-counted after rebasing onto dev ddd3c02052. The floor is the measured entry count.
MINIMUM_FILES = 2461
# 2026-11-22: re-counted after rebasing onto dev 2f7790873a. The floor is the measured entry count.
MINIMUM_FILES = 2476
# 2026-11-21: re-counted after rebasing onto dev f864f00762. The floor is the measured entry count.
MINIMUM_FILES = 2478
# 2026-11-23: re-counted after rebasing onto dev fe8c87e3e2 (TASK-42416's 48 entries on dev's 2478). The floor is the measured entry count.
MINIMUM_FILES = 2526
# 2026-11-23, TASK-42478: two node ids at the tail, the Console's and Personas'
# credential-read gates (each runs two cases). The floor is the measured entry count.
MINIMUM_FILES = 2528
# 2026-11-23, TASK-42478 review: the Console credential poll's gate tests, whole
# file, at the tail. The floor is the measured entry count.
MINIMUM_FILES = 2529
# 2026-11-23, TASK-42478 second review: the mounted shared-evidence refresh test,
# red on dev unseen until this task's control-bar retry, at the tail (about 6.1 s
# serial with the lane's flags). The floor is the measured entry count.
MINIMUM_FILES = 2530
# TASK-36952.4 (2026-11-23): append the media controller's stand-in host file at
# the tail, after rebasing onto dev cf30a398f0 (2530). The floor is the measured entry count.
MINIMUM_FILES = 2531
# 2026-11-23, TASK-42457 and TASK-42460: three Trace files at the tail, whole
# (filters and navigation, the timeline integration, responsive layout and
# the inspector), red or flaky on no lane until now. The floor is the
# measured entry count.
MINIMUM_FILES = 2534
# 2026-11-23, TASK-42457 and TASK-42460 review: those three whole files are
# split into one node id per test function (79), each well under 30 s, so the
# rebalancer can deal them. The floor is the measured entry count.
MINIMUM_FILES = 2610
# 2026-11-23, TASK-42467 and TASK-42469: 67 entries at the tail, all on no lane
# before: the sub-agent badge file (whole file, ~20 s); the agent rail file as
# one node id per test function (about 30 s per entry at most), with
# test_initial_empty_log_semantics by case; and the tab-switch composer file's
# green tests by node id, its two slowest functions by parameter (TASK-35830's
# two red send-guard functions stay out). The floor is the measured entry count.
MINIMUM_FILES = 2677
# 2026-11-24, TASK-42461: the collapsed Context handle's short-height
# containment test at the tail, one entry per size (about 64 s serial as one).
# The floor is the measured entry count.
MINIMUM_FILES = 2683
# 2026-11-24, TASK-42462: the Inspector navigation file, in no lane before,
# at the tail as one node per green test function, by case where a function
# ran over 30 s serially (TASK-24705's still-red responsive hide/reveal node
# is left out). The floor is the measured entry count.
MINIMUM_FILES = 2721
# 2026-11-23, TASK-34100.3 (round 24 port): the Moonshot P0 gap-02 pilots, on
# no lane before, at the tail: the activity-sync race and the refused trace
# retry as whole files, and the saved-Kimi reasoning reply (about 17 min
# serially, more than one shard's budget) split up: two single-case test
# functions whole, then the 16 cases of its two smoke-matrix functions and
# the 3 Continue/Regenerate cases one per entry (the matrix is a literal list
# so this resolver reads each id). Times are in the task's notes. The floor
# is the measured entry count.
MINIMUM_FILES = 2744
# TASK-34100.2 (ported 2026-11-23 onto dev b31e3e9241, round 24) appends 21
# entries at the tail: test_switcher_capacity_rows.py (the switcher's 'window
# too small' rows and Fix model limits) as its 7 test functions,
# test_console_env_key_card.py (the Get started card's env-key offers and
# their one atomic commit) whole, and test_template_sample_switcher.py (AC#9:
# shipped samples never read Ready) as its 13 test functions; the two split
# files ran 34-35 s serially, over the 30 s entry budget. Appended after dev's
# tail, so no other entry changes shard. The floor is the measured entry count.
MINIMUM_FILES = 2765
# 2026-11-24, TASK-42472 (round 24): dev's mounted captured model-retry test
# (test_console_captured_model_retry.py), red on the stack and on no lane, at
# the tail as a whole file (22.6 s serially; the time is in the task's notes).
# The floor is the measured entry count.
MINIMUM_FILES = 2766
# 2026-11-20: re-counted after rebasing onto dev d85e90bc9e. The floor is the measured entry count.
# 2026-11-21: re-counted after rebasing onto dev f864f00762. The floor is the measured entry count.
# 2026-11-21: re-counted after rebasing onto dev fe84affafc. The floor is the measured entry count.
# 2026-11-22: re-counted after rebasing onto dev ddd3c02052. The floor is the measured entry count.
# 2026-11-22: re-counted after rebasing onto dev 2f7790873a. The floor is the measured entry count.
MINIMUM_FILES = 2769
MINIMUM_FILES = 2778
MINIMUM_FILES = 2785
# 2026-11-22: re-counted after rebasing onto dev fe8c87e3e2. The floor is the measured entry count.
MINIMUM_FILES = 2787
# 2026-11-23: re-counted after rebasing onto dev 9418f179e3. The floor is the measured entry count.
MINIMUM_FILES = 2805
# 2026-11-22: re-counted after rebasing onto dev fe8c87e3e2. The floor is the measured entry count.
MINIMUM_FILES = 2805
# 2026-11-26, TASK-42553 (round 27): test_console_poll_reconciliation.py, on no
# lane and red on dev, at the tail as its six nodes (the file runs over the
# 30 s entry budget; the times are in the task's notes). The floor is the
# measured entry count.
MINIMUM_FILES = 2811
# 2026-11-27, TASK-42629: adds the command popup's paint-hold anchor node. The floor
# is the measured entry count.
MINIMUM_FILES = 2812
# 2026-11-26: re-counted after rebasing onto dev 434eb71f95. The floor is the measured entry count.
MINIMUM_FILES = 2819
# 2026-11-22: re-counted after rebasing onto dev fe8c87e3e2. The floor is the measured entry count.
MINIMUM_FILES = 2821
MINIMUM_FILES = 2824
# 2026-11-22: re-counted after rebasing onto dev fe8c87e3e2. The floor is the measured entry count.
# 2026-11-23: re-counted after rebasing onto dev af4b13ea75. The floor is the measured entry count.
MINIMUM_FILES = 2825
# 2026-11-21: re-counted after rebasing onto dev f864f00762. The floor is the measured entry count.
MINIMUM_FILES = 2827
# 2026-11-22: re-counted after rebasing onto dev ddd3c02052. The floor is the measured entry count.
MINIMUM_FILES = 2832
# 2026-11-29, TASK-41036: the Personas visual-identity/expression generate file at
# the tail, one node id per test function (102), each well under 30 s. The floor
# is the measured entry count.
MINIMUM_FILES = 2934
# 2026-11-29, TASK-41040: the worktree-recovery file at the tail, one node id per
# test function and its preview matrix by parameter (54 entries, each well under
# 30 s). The floor is the measured entry count.
MINIMUM_FILES = 2988
# TASK-32185 adds ten mounted Notes source-return cases. Pin the new census count.
MINIMUM_FILES = 2998

# 2026-10-26, TASK-34000.29 (polish-1b batch), appended at the tail, so no
# existing entry changes shard:
# - task 6: Tests/UI/test_library_note_editor_feedback_is_honest.py (four
#   160x45 boots, ~26 s): 916 -> 917.
# - task 6 fix round 1: Tests/UI/test_library_notes_focus_capture_and_export_
#   outcomes.py (two 160x45 boots, ~27 s): 917 -> 918.
# - task 7: Tests/UI/test_library_notes_select_mode_counts_and_bulk.py (four
#   real-Library boots, ~27 s) and its `_extended` sibling (three boots,
#   ~25 s alone, so it is gated too -- the task 5 R2-1 precedent): 918 -> 920.
# - task 7 fix round 1 (2026-10-27): Tests/UI/test_library_notes_deferred_
#   visit_reload.py (one real-Library boot, ~6 s; review R0 M-1, ruling
#   T7-f): 920 -> 921.
# - task 8 (2026-10-27, part 8a, ruling T8-b): Tests/UI/test_library_notes_
#   trash_pages_and_purges.py (one real-Library boot, ~9 s alone): 921 -> 922.
# - task 8 fix round 1 (2026-10-27, ruling T8-g): Tests/UI/test_library_notes_
#   riders_trash.py (boot-free and canvas-only pins, ~7 s alone, no plugin): 922 -> 923.
# - task 9 (2026-10-27, TASK-34000.40 N-33, ruling T9-b): Tests/UI/test_library_
#   ctrl_s_saves_in_every_editor.py (four real-app boots: notes x2, prompts,
#   Folder files, ~24 s alone), its `_media` sibling (one production-CSS boot,
#   ~6 s) and its `_skills` sibling (one real-app boot, ~7 s): 923 -> 926.
# - task 9 fix round 1 (2026-10-27, review R0, rulings T9-g..j): the notes
#   file kept its two notes boots (~20 s alone); its prompt and Folder files
#   arms moved to Tests/UI/test_library_ctrl_s_saves_in_every_editor_extended.py
#   (~14 s alone), plus Tests/UI/test_library_ctrl_s_chip_follows_save_state.py
#   (two boots, ~15 s) and the boot-free Tests/UI/test_library_ctrl_s_
#   refusals.py (~2 s), all timed alone with no plugin: 926 -> 929.
# - task 10 (2026-10-29, TASK-34000.40 N-34, ruling T10-a): Tests/UI/test_library_
#   notes_import_escape_keeps_running.py (two production-CSS Library boots over
#   a real import, ~9 s alone at load ~6 and ~24 s at load ~28, no plugin): 929 -> 930.
# - task 8b (2026-10-29, TASK-34000.29 N-29, ruling T8b-f): Tests/UI/test_library_
#   notes_trash_pages_and_purges_extended.py (Delete forever: two production-CSS
#   Library boots over a real ChaChaNotes database and a real lasting-sync store,
#   ~19 s alone at load ~11, no plugin; its sibling was already ~33 s): 930 -> 931.
# - task 8b fix round 1 (2026-10-29, review R0 I-2): Tests/UI/test_library_notes_
#   trash_focused_row_purge.py (Delete forever on the focused row only: one
#   production-CSS Library boot at 120x36 over a real ChaChaNotes database,
#   ~5 s alone at load ~5, no plugin): 931 -> 932.
# - polish-1b final fix wave (2026-10-29, final review I-2/I-3/m-3): Tests/UI/
#   test_library_notes_trash_during_import.py (the Trash's reads under a running
#   import and the one interlock release: one production-CSS Library boot at
#   120x36 over a real ChaChaNotes database and the real import executor,
#   ~9 s alone at load ~7, w1b plugin): 932 -> 933.
# - polish-1b final fix wave (2026-10-29, parked T7 pin): Tests/UI/
#   test_library_notes_entry_focus_read_through.py (the entry reconcile's
#   detach window reads through to the captured control: one production-CSS
#   Library boot, ~8 s alone at load ~13, w1b plugin): 933 -> 934.
# - polish-1b final fix wave (2026-10-29, the 8a Pilot split): Tests/UI/test_
#   library_notes_trash_pages_and_purges.py measured 30.26 s alone with its
#   three boots under load, over the 30 s budget, so its slowest boot (the
#   160x45 paging and Restore-clamp arm, 10.78 s) moved by name to Tests/UI/
#   test_library_notes_trash_pages_reach_every_deleted_note.py. Alone at load
#   ~10-12: the original ~20 s (two 100x30 boots), the sibling ~12 s, with
#   and without the w1b plugin: 934 -> 935.
# - polish-1b final fix wave (2026-10-29, the live I-2 check's find): Tests/UI/
#   test_library_notes_trash_x_under_import_keeps_its_row.py (``x`` under a
#   held import keeps focus on its row through the release: one production-CSS
#   Library boot at 120x36 over a real ChaChaNotes database and the real import
#   executor, ~10-12 s alone at load ~17, with and without the w1b plugin; kept
#   out of its ~10 s sibling so neither nears the budget): 935 -> 936.
# Rebased 2026-11-24 onto dev 9fa2bf1b1d (2766 entries, floor 2766): the
# polish-1b entries above, then PR #3423's 3 review-fix pins, stay
# appended at the tail, so no existing slot moves; the floor is the
# measured entry count: 2766 + 23 = 2789.
# - PR #3423 re-review N-1/N-2/N-3 (2026-11-06): Tests/UI/test_library_notes_
#   bulk_keyword_per_note.py (per-note commits under a ready Sync v2 profile:
#   three production-CSS Library boots over a real ChaChaNotes database),
#   appended at the tail: 2789 -> 2790.
# - PR #3423 nav-home fix round 3 (2026-11-22): Tests/UI/test_library_resume_
#   focus_every_route.py (a Library resuming over nothing focused lands its
#   entry or its own rail row, on every rail row the shell builds and the
#   hub: production-CSS Library boots over a real ChaChaNotes database) is
#   about 55-60 s whole, over the 30 s per-file budget, so its nine tests go
#   in by node id at the tail (the route walk split four ways, about 7-10 s
#   each): 2790 -> 2799.
# - PR #3423 review r11n3 N3-1 (2026-11-22): that file's pin for a refused
#   entry write (one Library boot, about 3 s) goes in by node id at the tail:
#   2799 -> 2800.
# - PR #3423 r11n4 load flake (2026-11-22): that file's pin for a focus a
#   reset parked on a pane grip (one Library boot, about 3 s), at the tail:
#   2800 -> 2801.
# - PR #3423 r11n4 load flake (2026-11-22): that file's pin for an Artifacts
#   page read landing in a shell being removed (one boot, about 3 s), at the
#   tail: 2801 -> 2802.
# - PR #3423 review r11n4 N4-1 (2026-11-22): that file's pin for the re-check
#   staying on its own route (one Library boot, about 4 s), at the tail:
#   2802 -> 2803.
# - PR #3423 rebase 16 (2026-11-23): that file's pin for a Media list entry
#   landing on its already-focused row (one Library boot, about 4 s), at the
#   tail: 2803 -> 2804.
# - PR #3423 rebase 21 load flake (2026-11-24): Tests/UI/test_library_notes_
#   trash_landing_settles_after_layout.py (a Trash landing settles only once
#   its control is laid out: one production-CSS Library boot at 100x30 over a
#   real ChaChaNotes database, about 12-20 s alone, w1b plugin), at the tail:
#   2804 -> 2805.
# - PR #3423 rebase 32 (2026-11-30): re-based onto dev a1e85a8fc9, whose
#   census holds 2998 entries: 2998 + 39 = 3037.
MINIMUM_FILES = 3037
# TASK-42656 (round 30): two whole files appended, and the send-draft
# snapshot file's four node entries merged into one whole-file entry:
# 3037 + 2 - 3 = 3036.
MINIMUM_FILES = 3036
# 2026-11-29, TASK-41772: append the 63 media-series guards at the tail. The floor is the measured entry count.
MINIMUM_FILES = 3099
# 2026-11-29, TASK-41769: append the phase-C media row census. The floor is the measured entry count.
MINIMUM_FILES = 3100
# TASK-41986: register the floating Buddy close regression.
MINIMUM_FILES = 3101
# TASK-33621.190: register five Buddy dictation regressions.
MINIMUM_FILES = 3106
# TASK-33621.190: register the first-start dictation cancellation regression.
MINIMUM_FILES = 3107
# TASK-41773: register the seven Library fake tests at the tail; the floor is the measured entry count.
MINIMUM_FILES = 3114
# TASK-41037: append three RAG-only archive recovery restore scopes.
MINIMUM_FILES = 3117
# TASK-44744 (2026-12-06): register the fleet-seed host-drain node; measured entry count.
MINIMUM_FILES = 3118
# TASK-33621.4, TASK-33620.1: enroll 15 Console readiness-copy and emergency-stop tests at the tail.
MINIMUM_FILES = 3133
# TASK-32720.1: register the RAG resume mode-change regression.
MINIMUM_FILES = 3134
# 2026-11-28..12-03, TASK-34100.3.1 (g04): the trace-pause relaunch file and the
# recovery-reason file, listed by node id after dev's entries (several nodes run
# over the 30 s per-entry budget alone: relaunch nodes 18-150 s, the mounted
# reason widths ~55 s at load 22-50). Re-counted after rebasing onto dev
# 2fc70869d4; the floor is the measured entry count.
MINIMUM_FILES = 3148
# 2026-11-28..12-03, TASK-34100.7 (g01): the Model skip, Summary and re-pick pins
# (moved from Tests/Wizards), the code-review fixes' mounted pins, the credential-only
# persistence tests (moved from Tests/Chat) and the resumed sign-in Summary pin, all by
# node id at the tail. Re-counted after rebasing onto dev ad87944714 (g04 merged); the
# floor is the measured entry count.
MINIMUM_FILES = 3186
# TASK-34100.35 review r1: register the Settings RAG card's keyword-search copy render.
MINIMUM_FILES = 3187
# TASK-45820: lane the three approval files that drifted red off every lane.
# Re-counted after rebasing onto dev de1e1eca1b (TASK-34100.35's 3187 + these 3).
MINIMUM_FILES = 3190
# TASK-45830: lane the two re-pinned Console files that drifted red off every
# lane, after TASK-45820's entries; re-counted on dev 4d35801ee9 (3190 + 2).
MINIMUM_FILES = 3192
# 2026-12-10, TASK-34000.30 (Notes sync and Folder files; rebase onto
# 2bb0e6277d): this PR's census rows -- the Notes wave-3/wave-4 layout and
# wave-list files, the export and owed-reload Folder files guards, Receipts,
# comparison copy, View imported notes, the Session Git diff, the unlinked
# Folder files layout and the PR-edited Folder files files. The floor is the
# measured entry count.
MINIMUM_FILES = 3207


# 2026-11-28, TASK-34100.10 (g02): the setup entry/exit, Skip, model-list consent and
# Speech re-run pins join the tail (six files, from directories no PR lane runs).
# Re-counted after rebasing onto dev 2bb0e6277d; the floor is the measured entry count.
MINIMUM_FILES = 3213
# TASK-34100.5 review r2 (2026-12-10): register the 'no reply' new-chat default file.
MINIMUM_FILES = 3214
# TASK-34100.5 review r2 (2026-12-10): register the Home 'no reply' readiness file.
MINIMUM_FILES = 3215
# TASK-34100.5 code review item 3 (2026-12-10): register the 'no reply' recovery-action file.
MINIMUM_FILES = 3216
# TASK-42240 (2026-12-11): lane the pressed-draft file re-pinned to the stock
# route (11d71e5db5 refuses the custom-capture route it held); 3216 + 1.
MINIMUM_FILES = 3217
# TASK-34000.34 (2026-12-13): lane the four Search/RAG polish Pilots from
# PR #4184 (merged); 3217 + 4.
MINIMUM_FILES = 3221
# TASK-46328 (2026-12-12): register the Character title tooltip markup file; 3221 + 1.
MINIMUM_FILES = 3222
# TASK-47523 (2026-12-16): lane the persona delete pins (bulk, superseded
# reload, leave mid-reload for the bulk and the single delete, Delete while
# finishing with and without unsaved edits, single-delete toast) and the Actor
# Pack activation pin as eight node ids of the node-split workbench file;
# 3222 + 8.
MINIMUM_FILES = 3230
# TASK-47109 (2026-12-14): lane five Roleplay removal-window node ids and the
# actor-pack and Buddy-review files whole; 3230 + 7.
MINIMUM_FILES = 3237
# TASK-47109 review r3 (2026-12-14): lane the bulk-delete toast-order node; 3237 + 1.
MINIMUM_FILES = 3238
# TASK-47109 review r4 (2026-12-14): lane the leave-mid-refresh toast node; 3238 + 1.
MINIMUM_FILES = 3239
# TASK-47109 review r5 (2026-12-14): lane the quit and staying-failure toast nodes; 3239 + 2.
MINIMUM_FILES = 3241
# TASK-47123 (2026-12-14): lane six Roleplay removal-window node ids; 3241 + 6.
MINIMUM_FILES = 3247
# TASK-47508 (2026-12-14): lane two Roleplay loading-overlay node ids; 3247 + 2.
MINIMUM_FILES = 3249
# TASK-47508 review r1 (2026-12-14): lane the shielded-Duplicate node; 3249 + 1.
MINIMUM_FILES = 3250
# TASK-47508 review r2 (2026-12-14): lane the late-error delete and propagation nodes; 3250 + 2.
MINIMUM_FILES = 3252
# TASK-33792 (2026-12-17): register the rail Character header title file; 3252 + 1.
MINIMUM_FILES = 3253
# TASK-47111 (2026-12-14): the Chunking Lab removal-window file and the
# switcher's History-page removal node; 3253 + 2.
MINIMUM_FILES = 3255
# TASK-47511 (2026-12-14): the Chunking Lab results file whole and one node
# per test function of its screen (22) and recovery-flow (16) files; 3255 + 39.
MINIMUM_FILES = 3294
# TASK-47516 (2026-12-15): one node per test function of the crit8
# polish-shell file (32); 3294 + 32.
MINIMUM_FILES = 3326
# TASK-47537 (2026-12-17): the JSON-edit race test; 3326 + 1.
MINIMUM_FILES = 3327
# TASK-43700 (2026-12-12): register the Backup pause-refusal 80x24 status file; 3327 + 1.
MINIMUM_FILES = 3328
# TASK-47810 (2026-12-19): the briefing schedule dialog's two Ctrl+Q tests
# and the briefing summary's unchanged-tick test; 3328 + 3.
MINIMUM_FILES = 3331
# TASK-47810 (2026-12-19, review r2): the schedule dialog's save after a
# conflict; 3331 + 1.
MINIMUM_FILES = 3332
# TASK-47105 (2026-12-17): two Inspector focus-recovery nodes of the node-split
# navigation file (focus moves before the detach; an outer reconcile inside the
# removal window), listed beside the file's other nodes; 3332 + 2.
MINIMUM_FILES = 3334
# TASK-45782 registers the Notes cross-device deletion control.
MINIMUM_FILES = 3335
# TASK-46522 (rebased onto dev d926f130a7, 2026-12-20): lane the Send without
# compacting pins (disabled with the Retry's reason, a Discard press, three
# buttons painted whole at 80x24) as three node ids of the node-split
# recovery-reason file; 3335 + 3.
MINIMUM_FILES = 3338
# TASK-45821 (Kokoro voice mixer): the mix picker, mixer view and model, and mixer
# navigation files join the tail; re-counted on dev ab2772b7c2 (3338 + 4).
MINIMUM_FILES = 3342
# TASK-45711 (2026-12-21): six mounted ConsoleWorkflowStatus verification
# receipt & handoff UI pins added to scripts/ui_pr_gate_census.txt; 3338 + 6.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,344); the floor is the measured entry count.
MINIMUM_FILES = 3348
# TASK-45708 (rebased onto dev 542503f972, 2026-12-21): eight Feature Map proof
# unit node ids (runtime invariants and CLI isolation); 3338 + 8.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,346); the floor is the measured entry count.
MINIMUM_FILES = 3356
# TASK-37360 / TASK-40969 / TASK-1378.3: append three retained-editing / Speech
# ownership UI suites; 3338 + 3.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,341); the floor is the measured entry count.
MINIMUM_FILES = 3359
# TASK-47110 (2026-12-14), its reviews 1-4, TASK-47125 and TASK-47500,
# rebased onto dev b62ea6090f (2026-12-21): lane the removal-window Pilots and
# pins by node, the newly green files whole, and the MCP audit selection file
# by node. No test leaves a lane. test_speech_profile_navigation.py stays
# unlaned: ten of its tests fail on Linux CI (TASK-47545). 3338 + 25.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,363); the floor is the measured entry count.
MINIMUM_FILES = 3384
# TASK-45709 (rebased onto dev ea7c6ad61f, 2026-12-22): enroll
# Tests/UI/test_pit_of_success_primitives.py in the UI PR gate; 3338 + 1.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,339); the floor is the measured entry count.
MINIMUM_FILES = 3385
# TASK-33621.79, TASK-40970, TASK-40971 (PR #3610): append 6 Console Stop and Library onboarding/rail checks; 3338 + 6.
# Batch merge 2026-12-23: this PR joined after the PRs above (its own floor read 3,344); the floor is the measured entry count.
MINIMUM_FILES = 3391
# TASK-48441, TASK-47513 and TASK-48431 (2026-12-23): the Personas character-changed
# and destination-header floor files whole, and one node per test function of the
# dictionaries file; 3391 + 2 + 80.
MINIMUM_FILES = 3473
# TASK-48530 appends 1 whole file: a second window on one profile (the real
# app beside another holder of the Console lease); 3473 + 1.
# TASK-34100.16.1.3 (g12): register Tests/UI/test_backup_restore_reviewed_credentials.py,
# Review restore's Replace credential list; 3474 + 1.
# TASK-48551 (PR #4386): append Tests/UI/test_speech_pane_mount_exit.py; 3475 + 1.
# TASK-47538 (PR #4475): three Chunking Lab unhandled-input nodes; 3476 + 3.
MINIMUM_FILES = 3479
# TASK-45712 (PR #4233): lane Tests/UI/test_one_way_door_ui.py; 3479 + 1.
MINIMUM_FILES = 3480
# TASK-47541 (PR #4486): nine Chunking Lab late-edit and shortcut nodes; 3480 + 9.
MINIMUM_FILES = 3489
# task-32293 (PR #4492): the three Trash type chooser nodes at the tail; 3489 + 3.
MINIMUM_FILES = 3492
# TASK-52147 (PR #4549): append the Console custody privacy test, one node; 3492 + 1.
MINIMUM_FILES = 3493
# TASK-57183: +1, a quit landing while the start-up splash closes.
MINIMUM_FILES = 3494
# TASK-45604 (PR #4033): enroll two new TestDictionaryFormErgonomicsAndTryItPolish nodes in test_personas_dictionaries.py; 3494 + 2.
MINIMUM_FILES = 3496
# TASK-61894: append the first-chat handoff controller file; 3496 + 1.
MINIMUM_FILES = 3497
# TASK-55301: six edge-rail nodes (resize during a save and in a quick drag, toggle
# by hand, the character return, and when a collapse is announced); 3497 + 6.
MINIMUM_FILES = 3503
# TASK-48668 (2026-12-24): late Workflows panel updates during removal (nine
# cases, about 1 s each); 3503 + 1.
MINIMUM_FILES = 3504
# TASK-57038: append three Console files, two sync coalescers and headless wakes; 3504 + 3.
MINIMUM_FILES = 3507
# TASK-48180 (PR #4325): append Tests/UI/test_workbench_widgets.py; 3507 + 1.
MINIMUM_FILES = 3508

def read_census(path: Path) -> list[str]:
    """Read the census, dropping comments and blank lines.

    Args:
        path: The census file, one `Tests/UI/...` path per line.

    Returns:
        The listed paths in file order, comments and blanks removed.
    """
    """Return the census entries, in file order, ignoring blanks/comments."""
    entries: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        entries.append(line)
    return entries


def read_rows(path: Path = DURATIONS_PATH) -> dict[str, dict]:
    """The durations file's row per entry (``DURATIONS_PATH``).

    Each row may hold: ``seconds``, its serial time (``estimated`` when it was
    derived from a stream time, until a serial run times it);
    ``stream_seconds``, its raw time in a hybrid stream; ``seconds_run`` and
    ``stream_run``, the ``recorded_from`` run each time came from (rows of
    the first recordings name none); and its places, ``shard`` in the serial
    lane and ``stream`` or ``serial_shard`` in the hybrid lane. A census
    entry without a row is untimed and is placed at run time; a row whose
    entry left the census is ignored.
    """
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def read_durations(path: Path = DURATIONS_PATH) -> dict[str, float]:
    """The serial seconds per entry, measured or estimated (`read_rows`)."""
    return {
        entry: float(row["seconds"]) for entry, row in read_rows(path).items() if "seconds" in row
    }


def read_stream_seconds(path: Path = DURATIONS_PATH) -> dict[str, float]:
    """The raw hybrid stream seconds per entry (`read_rows`)."""
    return {
        entry: float(row["stream_seconds"])
        for entry, row in read_rows(path).items()
        if "stream_seconds" in row
    }


def stream_costs(
    seconds: dict[str, float], stream_seconds: dict[str, float], c: float
) -> dict[str, float]:
    """What an entry costs in a hybrid stream: its stream time, else its
    serial time times the contention `c`."""
    costs = {entry: spent * c for entry, spent in seconds.items()}
    costs.update(stream_seconds)
    return costs


def stored_hybrid_deal(
    entries: list[str],
    path: Path | None = None,
    serial_path: Path | None = None,
) -> tuple[list[list[list[str]]], list[list[str]]]:
    """The hybrid lane's deal as it runs: the committed rows and layout, the
    serial-only list, stream costs for the streams and serial seconds for the
    serial shards."""
    path = path or DURATIONS_PATH
    seconds = read_durations(path)
    c = contention(path)
    return hybrid_deal(
        entries,
        seconds,
        set(read_serial_only(serial_path or SERIAL_ONLY_PATH)),
        layout=read_layouts(path).get("hybrid"),
        stream_cost=stream_costs(seconds, read_stream_seconds(path), c),
        stream_untimed=UNTIMED_SECONDS * c,
    )


def durations_problems(path: Path = DURATIONS_PATH) -> list[str]:
    """Why the durations file cannot deal the lane, or [] (TASK-43400).

    Every PR's preflight runs this, because the UI lane itself does not run
    on a PR that only re-records durations: a file it cannot read would first
    fail the nightly. Entries the census no longer lists are ignored.
    """
    def refuse(constant: str):
        raise ValueError(f"{constant} is not a duration")

    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=refuse)
    except (OSError, ValueError) as error:
        return [f"durations file is unreadable: {path.name}: {error}"]
    problems: list[str] = []
    rows = data.get("entries") if isinstance(data, dict) else None
    runs = data.get("recorded_from") if isinstance(data, dict) else None
    listed = runs if isinstance(runs, list) else []
    named = {
        run["run_id"] for run in listed if isinstance(run, dict) and isinstance(run.get("run_id"), int)
    }
    if not isinstance(rows, dict) or not any(
        isinstance(row, dict) and ("seconds" in row or "stream_seconds" in row)
        for row in rows.values()
    ):
        return [f"durations file has no seconds: {path.name}"]
    for entry, row in rows.items():
        if not isinstance(row, dict):
            problems.append(f"durations file has no row for {entry}: {row!r}")
            continue
        for key in ("seconds", "stream_seconds"):
            value = row.get(key, 0.0)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value <= MAX_ENTRY_SECONDS
            ):
                problems.append(f"durations file times {entry} as {value!r} ({key})")
        if "estimated" in row and (
            row["estimated"] is not True or "stream_seconds" not in row or "seconds" not in row
        ):
            problems.append(
                f"durations file marks {entry} estimated without a stream time to estimate from"
            )
        for key in ("shard", "stream", "serial_shard"):
            place = row.get(key, 0)
            if not isinstance(place, int) or isinstance(place, bool) or place < 0:
                problems.append(f"durations file places {entry} at {key} {place!r}")
        for time_key, run_key in (("seconds", "seconds_run"), ("stream_seconds", "stream_run")):
            source = row.get(run_key)
            if run_key in row and (
                time_key not in row or not isinstance(source, int) or source not in named
            ):
                problems.append(
                    f"durations file attributes {entry}'s {time_key} to run {source!r}, "
                    "which it does not name"
                )
    if not isinstance(runs, list) or not runs:
        problems.append(f"durations file names no run it was recorded from: {path.name}")
    for run in runs if isinstance(runs, list) else []:
        if not isinstance(run, dict) or (
            run.get("event") not in RECORDING_EVENTS
            or run.get("head_branch") not in RECORDING_BRANCHES
        ):
            problems.append(
                f"durations file was recorded from a run that may not supply them: {run!r}\n"
                "    Record only from dev or main runs (scripts/ui_lane_durations.py)."
            )
            continue
        if run.get("hybrid_runners"):
            c, n = run.get("contention"), run.get("calibration_entries")
            if (
                not isinstance(c, (int, float))
                or isinstance(c, bool)
                or not MIN_CONTENTION <= c <= MAX_CONTENTION
                or not isinstance(n, int)
                or n < MIN_CALIBRATION_ENTRIES
            ):
                problems.append(
                    f"durations file stores hybrid run {run.get('run_id')} without a measured "
                    f"contention in [{MIN_CONTENTION}, {MAX_CONTENTION}] over at least "
                    f"{MIN_CALIBRATION_ENTRIES} entries: contention {c!r}, entries {n!r}"
                )
    return problems


def check_index(name: str, index: int, total: int) -> None:
    """Refuse an index outside range(total): a negative one would otherwise
    pick a part from the end and run it twice."""
    if not 0 <= index < total:
        raise ValueError(f"{name} index {index} is not in range({total})")


def contention(path: Path = DURATIONS_PATH) -> float:
    """The c that cap and layout math use: the one measured by the latest
    recorded hybrid run (highest run id), else PLANNING_CONTENTION."""
    data = json.loads(path.read_text(encoding="utf-8"))
    measured = [
        run for run in data.get("recorded_from") or [] if isinstance(run, dict) and "contention" in run
    ]
    if not measured:
        return PLANNING_CONTENTION
    return float(max(measured, key=lambda run: run["run_id"])["contention"])


def balanced_shards(
    entries: list[str],
    total: int,
    seconds: dict[str, float],
    untimed: float = UNTIMED_SECONDS,
) -> list[list[str]]:
    """Deal the census into `total` shards by recorded duration (TASK-43400).

    Longest processing time first: each entry, slowest first (census order
    breaks ties), goes to the shard with the least seconds so far (the lowest
    index breaks ties). Each shard then runs its entries in census order, so,
    as with the round-robin deal it replaces, every shard is a subsequence of
    the census and census order holds inside it (TASK-32908, TASK-34353). The
    same census and durations give the same shards on every machine.

    Args:
        entries: The census, in file order.
        total: The shard count (`strategy.job-total`).
        seconds: Recorded seconds per entry (`read_durations`).
        untimed: Seconds charged to an entry `seconds` does not time.

    Returns:
        The `total` shards, each in census order.

    Raises:
        ValueError: When `total` is not positive.
    """
    if total < 1:
        raise ValueError(f"shard count {total} is not positive")
    position = {entry: index for index, entry in enumerate(entries)}
    loads = [(0.0, index) for index in range(total)]
    shards: list[list[str]] = [[] for _ in range(total)]
    for entry in sorted(entries, key=lambda e: (-seconds.get(e, untimed), position[e])):
        load, index = heapq.heappop(loads)
        shards[index].append(entry)
        heapq.heappush(loads, (load + seconds.get(entry, untimed), index))
    return [sorted(shard, key=position.__getitem__) for shard in shards]


def read_layouts(path: Path = DURATIONS_PATH) -> dict:
    """Each mode's stored assignment of entries: the counts under ``layouts``
    and each entry row's places (see `read_durations`)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data.get("layouts") or {}
    rows = data.get("entries") or {}

    def places(key: str) -> dict[str, int]:
        return {entry: row[key] for entry, row in rows.items() if key in row}

    layouts = {}
    if "serial" in counts:
        layouts["serial"] = {**counts["serial"], "assigned": places("shard")}
    if "hybrid" in counts:
        layouts["hybrid"] = {
            **counts["hybrid"],
            "streams_assigned": places("stream"),
            "serial_assigned": places("serial_shard"),
        }
    return layouts


def sticky_shards(
    entries: list[str],
    total: int,
    seconds: dict[str, float],
    assigned: dict[str, int],
    untimed: float = UNTIMED_SECONDS,
) -> list[list[str]]:
    """Deal the census into `total` shards, keeping each assigned entry where
    `assigned` puts it (TASK-43400 review I1). Entries with no valid place
    (new since the layout was stored) go, longest first, onto the
    least-loaded shard, as in `balanced_shards`. Each shard keeps census
    order. With `assigned` empty this is `balanced_shards`.
    """
    if total < 1:
        raise ValueError(f"shard count {total} is not positive")
    position = {entry: index for index, entry in enumerate(entries)}
    shards: list[list[str]] = [[] for _ in range(total)]
    loads = [0.0] * total
    new = []
    for entry in entries:
        index = assigned.get(entry)
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < total:
            shards[index].append(entry)
            loads[index] += seconds.get(entry, untimed)
        else:
            new.append(entry)
    heap = [(load, index) for index, load in enumerate(loads)]
    heapq.heapify(heap)
    for entry in sorted(new, key=lambda e: (-seconds.get(e, untimed), position[e])):
        load, index = heapq.heappop(heap)
        shards[index].append(entry)
        heapq.heappush(heap, (load + seconds.get(entry, untimed), index))
    return [sorted(shard, key=position.__getitem__) for shard in shards]


def serial_deal(
    entries: list[str],
    total: int,
    seconds: dict[str, float],
    layout: dict | None,
    untimed: float = UNTIMED_SECONDS,
) -> list[list[str]]:
    """The serial lane's shards: the stored layout, kept while its shard count
    is `total` (a count change re-deals every entry)."""
    if layout and layout.get("shards") == total:
        return sticky_shards(entries, total, seconds, layout.get("assigned") or {}, untimed)
    return balanced_shards(entries, total, seconds, untimed)


def balanced_shard(
    entries: list[str],
    index: int,
    total: int,
    seconds: dict[str, float],
    untimed: float = UNTIMED_SECONDS,
) -> list[str]:
    """The UI Fast Lane's shard `index` of `total` (see `balanced_shards`).

    Raises:
        ValueError: When `index` is not in `range(total)`.
    """
    if not 0 <= index < total:
        raise ValueError(f"shard index {index} is not in range({total})")
    return balanced_shards(entries, total, seconds, untimed)[index]


def read_serial_only(path: Path = SERIAL_ONLY_PATH) -> dict[str, str]:
    """The serial-only census files and their evidence, in file order."""
    listed: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, _, reason = line.partition(" # ")
        listed.setdefault(name.strip(), reason.strip())
    return listed


def serial_only_problems(entries: list[str], path: Path = SERIAL_ONLY_PATH) -> list[str]:
    """Why the serial-only list cannot be used, or [] (TASK-43400)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        return [f"serial-only list is unreadable: {path.name}: {error}"]
    files = {entry.split("::", 1)[0] for entry in entries}
    problems: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, reason = line.partition(" # ")
        name = name.strip()
        if name in seen:
            problems.append(f"serial-only list names {name} twice")
        seen.add(name)
        if name not in files:
            problems.append(
                f"serial-only list names a file the census does not list: {name}"
            )
        if not separator or not reason.strip():
            problems.append(
                f"serial-only list gives no evidence for {name}: add ' # ' and the "
                "test that failed in a parallel stream and passed serially, and the date"
            )
    return problems


def hybrid_deal(
    entries: list[str],
    seconds: dict[str, float],
    serial_files: set[str] | frozenset[str],
    runners: int = HYBRID_RUNNERS,
    streams: int = HYBRID_STREAMS,
    serial_shards: int = HYBRID_SERIAL_SHARDS,
    untimed: float = UNTIMED_SECONDS,
    layout: dict | None = None,
    stream_cost: dict[str, float] | None = None,
    stream_untimed: float | None = None,
) -> tuple[list[list[list[str]]], list[list[str]]]:
    """Deal the census for hybrid mode (TASK-43400).

    The streams are balanced by `stream_cost` (charging `stream_untimed` to an
    entry it lacks), the serial shards by `seconds` (`untimed`); both default
    to the serial figures.

    With a stored `layout` of the same counts, every entry it places in a
    stream (or a serial shard) stays there, as in `sticky_shards`; an entry
    whose file joined or left the serial-only list since is dealt anew.

    Entries of a serial-only file go, longest first, onto `serial_shards`
    serial shards. Every other entry goes, longest first, onto
    `runners * streams` streams, balancing each stream's load, and runner `r`
    runs streams `r * streams` to `r * streams + streams - 1` at once. Each
    stream and each serial shard keeps census order, so each is a subsequence
    of the census, as a serial shard is.

    Returns:
        The streams by runner (`[runner][stream]`) and the serial shards.
    """
    serial = [entry for entry in entries if entry.split("::", 1)[0] in serial_files]
    parallel = [entry for entry in entries if entry.split("::", 1)[0] not in serial_files]
    kept = layout if layout and (
        layout.get("runners"), layout.get("streams"), layout.get("serial_shards")
    ) == (runners, streams, serial_shards) else {}
    flat = (
        sticky_shards(
            parallel,
            runners * streams,
            seconds if stream_cost is None else stream_cost,
            kept.get("streams_assigned") or {},
            untimed if stream_untimed is None else stream_untimed,
        )
        if parallel
        else [[] for _ in range(runners * streams)]
    )
    by_runner = [flat[index * streams : (index + 1) * streams] for index in range(runners)]
    serial_part = (
        sticky_shards(serial, serial_shards, seconds, kept.get("serial_assigned") or {}, untimed)
        if serial
        else [[] for _ in range(serial_shards)]
    )
    return by_runner, serial_part


def shard(entries: list[str], index: int, total: int) -> list[str]:
    """Pick one round-robin shard: every `total`-th entry from `index`.

    The UI lane dealt the census this way until TASK-43400, which deals it by
    recorded duration instead (`balanced_shard`). The shard replay's census
    reordering (`scripts/ui_lane_shard_replay.py`) still models this deal.

    Round-robin, not contiguous halves (TASK-34353): the census's slow files
    sit together (the Console cluster), so a contiguous split measured 14.2
    vs 2.3 min where round-robin gives 6.8 vs 9.7. Each shard is still a
    subsequence of the census, so census order holds inside it.

    Args:
        entries: The census, in file order.
        index: This shard, 0-based (`strategy.job-index`).
        total: The shard count (`strategy.job-total`).

    Returns:
        This shard's paths, in census order.

    Raises:
        ValueError: When `index` is not in `range(total)`.
    """
    if not 0 <= index < total:
        raise ValueError(f"shard index {index} is not in range({total})")
    return entries[index::total]


class _Unresolvable(Exception):
    """A parametrize id that cannot be worked out without importing the test."""


_PRIMITIVE = (str, int, float, bool, type(None))


def _module_values(tree: ast.Module) -> dict[str, ast.AST]:
    """Module-level ``NAME = <expr>`` assignments and def/class names."""
    values: dict[str, ast.AST] = {}
    for item in tree.body:
        if isinstance(item, ast.Assign) and len(item.targets) == 1:
            target = item.targets[0]
            if isinstance(target, ast.Name):
                values[target.id] = item.value
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            if item.value is not None:
                values[item.target.id] = item.value
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            values[item.name] = item
    return values


def _elements(node: ast.AST, scope: dict[str, ast.AST]) -> list[ast.AST]:
    """The argvalues sequence, as AST nodes, in iteration order."""
    if isinstance(node, ast.Name) and node.id in scope:
        return _elements(scope[node.id], scope)
    if isinstance(node, (ast.List, ast.Tuple)):
        return list(node.elts)
    if isinstance(node, ast.Dict):  # iterating a dict yields its keys
        if any(key is None for key in node.keys):
            raise _Unresolvable("a ** splat in a dict literal")
        return list(node.keys)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"list", "tuple", "sorted"}
        and len(node.args) == 1
        and not node.keywords
    ):
        items = _elements(node.args[0], scope)
        if node.func.id == "sorted":
            keys = [_literal(item, scope) for item in items]
            if not all(isinstance(key, str) for key in keys):
                raise _Unresolvable("sorted() over non-strings")
            return [ast.Constant(key) for key in sorted(keys)]
        return items
    raise _Unresolvable(f"argvalues built by {ast.unparse(node)!r}")


def _literal(node: ast.AST, scope: dict[str, ast.AST]):
    if isinstance(node, ast.Name) and node.id in scope:
        return _literal(scope[node.id], scope)
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        raise _Unresolvable(f"value {ast.unparse(node)!r}") from None


#: pytest's ``_non_printable_ascii_translate_table`` (``_pytest/compat.py``).
_NON_PRINTABLE = {i: f"\\x{i:02x}" for i in range(128) if i not in range(32, 127)}
_NON_PRINTABLE.update({ord("\t"): "\\t", ord("\r"): "\\r", ord("\n"): "\\n"})


def _ascii_escaped(value: str | bytes) -> str:
    """pytest's ``ascii_escaped``: how a str or bytes value appears in an id."""
    if isinstance(value, bytes):
        text = value.decode("ascii", "backslashreplace")
    else:
        text = value.encode("unicode_escape").decode("ascii")
    return text.translate(_NON_PRINTABLE)


def _scalar_id(value: object) -> str | None:
    """pytest's ``_idval_from_value`` for a value a literal can hold."""
    if isinstance(value, (str, bytes)):
        return _ascii_escaped(value)
    if value is None or isinstance(value, (float, int, bool, complex)):
        return str(value)
    return None


def _value_id(
    node: ast.AST, argname: str, index: int, scope: dict[str, ast.AST]
) -> str:
    """The id pytest gives one parameter value (``_idval`` in pytest 8.4)."""
    if isinstance(node, ast.Name) and isinstance(
        scope.get(node.id), (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    ):
        return node.id  # pytest uses a function's or class's __name__
    try:
        value = _literal(node, scope)
    except _Unresolvable:
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
            return f"{argname}{index}"
        raise
    scalar = _scalar_id(value)
    return scalar if scalar is not None else f"{argname}{index}"


def _unique(ids: list[str]) -> list[str]:
    """pytest's ``make_unique_parameterset_ids`` suffixing of repeated ids."""
    counts = {item: ids.count(item) for item in ids}
    suffixes: dict[str, int] = {}
    resolved = list(ids)
    for index, item in enumerate(ids):
        if counts[item] <= 1:
            continue
        sep = "_" if item and item[-1].isdigit() else ""
        number = suffixes.get(item, 0)
        candidate = f"{item}{sep}{number}"
        while candidate in resolved:
            number += 1
            candidate = f"{item}{sep}{number}"
        resolved[index] = candidate
        suffixes[item] = number + 1
    return resolved


def _is_param_call(node: ast.AST) -> bool:
    func = node.func if isinstance(node, ast.Call) else None
    return isinstance(func, ast.Attribute) and func.attr == "param"


def _parametrize_ids(decorator: ast.Call, scope: dict[str, ast.AST]) -> list[str]:
    """The ids one ``@pytest.mark.parametrize`` call generates, in order."""
    args = list(decorator.args)
    keywords = {keyword.arg: keyword.value for keyword in decorator.keywords}
    argnames_node = args[0] if args else keywords.get("argnames")
    argvalues_node = args[1] if len(args) > 1 else keywords.get("argvalues")
    if argnames_node is None or argvalues_node is None:
        raise _Unresolvable("parametrize without literal argnames/argvalues")
    argnames = _literal(argnames_node, scope)
    if isinstance(argnames, str):
        argnames = [name.strip() for name in argnames.split(",") if name.strip()]
    argnames = list(argnames)
    explicit = None
    ids_node = args[3] if len(args) > 3 else keywords.get("ids")
    if ids_node is not None:
        if not isinstance(ids_node, (ast.List, ast.Tuple, ast.Name)):
            raise _Unresolvable(f"ids={ast.unparse(ids_node)}")
        explicit = []
        for item in _elements(ids_node, scope):
            value = _literal(item, scope)
            if value is None:
                explicit.append(None)  # pytest falls back to the generated id
                continue
            text = _scalar_id(value)
            if text is None:
                raise _Unresolvable(f"ids entry {ast.unparse(item)!r}")
            explicit.append(text)
    ids: list[str] = []
    for index, item in enumerate(_elements(argvalues_node, scope)):
        given = None
        values = item
        if _is_param_call(item):
            id_keyword = next((k.value for k in item.keywords if k.arg == "id"), None)
            if id_keyword is not None:
                param_id = _literal(id_keyword, scope)
                if param_id is not None:
                    if not isinstance(param_id, str):
                        raise _Unresolvable(f"pytest.param id {param_id!r}")
                    given = _ascii_escaped(param_id)
            values = (
                ast.Tuple(elts=list(item.args)) if len(argnames) > 1 else item.args[0]
            )
        # pytest.param(id=...) wins over ids=[...] (pytest 8.4 _resolve_ids).
        if given is None and explicit is not None and index < len(explicit):
            given = explicit[index]
        if given is not None:
            ids.append(given)
            continue
        if len(argnames) == 1:
            ids.append(_value_id(values, argnames[0], index, scope))
            continue
        if isinstance(values, ast.Name) and values.id in scope:
            values = scope[values.id]
        if not isinstance(values, (ast.Tuple, ast.List)) or len(values.elts) != len(
            argnames
        ):
            raise _Unresolvable(f"multi-argument value {ast.unparse(values)!r}")
        ids.append(
            "-".join(
                _value_id(element, name, index, scope)
                for element, name in zip(values.elts, argnames, strict=True)
            )
        )
    return _unique(ids)


def _is_parametrize(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "parametrize"
    )


def _fixture_call(decorator: ast.AST) -> ast.Call | None:
    """The ``@pytest.fixture(...)`` call of a decorator, or None."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    name = (
        target.attr
        if isinstance(target, ast.Attribute)
        else getattr(target, "id", None)
    )
    if name != "fixture":
        return None
    return decorator if isinstance(decorator, ast.Call) else ast.Call(target, [], [])


def _fixtures(body: list[ast.stmt]) -> dict[str, tuple[bool, bool, list[str]]]:
    """Fixtures defined in `body`: name -> (parametrized, autouse, requests)."""
    found: dict[str, tuple[bool, bool, list[str]]] = {}
    for item in body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in item.decorator_list:
            call = _fixture_call(decorator)
            if call is None:
                continue
            keywords = {k.arg: k.value for k in call.keywords}
            name = item.name
            if isinstance(keywords.get("name"), ast.Constant):
                name = str(keywords["name"].value)
            autouse = isinstance(keywords.get("autouse"), ast.Constant) and bool(
                keywords["autouse"].value
            )
            requests = [a.arg for a in item.args.args if a.arg not in {"self", "cls"}]
            found[name] = ("params" in keywords, autouse, requests)
    return found


_ParsedSources = dict[Path, tuple[str, ast.Module]]


def _parse_source(path: Path, parsed_sources: _ParsedSources | None) -> ast.Module:
    """Read fresh UTF-8 text; reuse only a successful parse of the same body."""
    source = path.read_text(encoding="utf-8")
    if parsed_sources is not None:
        previous = parsed_sources.get(path)
        if previous is not None and previous[0] == source:
            return previous[1]
    tree = ast.parse(source)
    if parsed_sources is not None:
        parsed_sources[path] = (source, tree)
    return tree


def _parametrized_fixture(
    path: Path,
    tree: ast.Module,
    owners: list[ast.AST],
    *,
    _parsed_sources: _ParsedSources | None = None,
) -> str | None:
    """A parametrized fixture the test reaches, if the checker can see one.

    Looks at the test module, its classes, and every ``conftest.py`` from the
    file's directory up to the repository root; follows fixture requests
    transitively and counts autouse fixtures. Plugin fixtures are out of
    sight, which is one reason pytest stays the final check.
    """
    available: dict[str, tuple[bool, bool, list[str]]] = {}
    directory = path.resolve().parent
    conftests = []
    while True:
        candidate = directory / "conftest.py"
        if candidate.is_file():
            conftests.append(candidate)
        if directory == REPO_ROOT or directory.parent == directory:
            break
        directory = directory.parent
    for conftest in reversed(conftests):  # nearer conftests override
        try:
            available.update(_fixtures(_parse_source(conftest, _parsed_sources).body))
        except (OSError, SyntaxError, ValueError):
            continue
    available.update(_fixtures(tree.body))
    for owner in owners[:-1]:
        available.update(_fixtures(getattr(owner, "body", [])))
    function = owners[-1]
    wanted = [a.arg for a in function.args.args if a.arg not in {"self", "cls"}]
    for decorator in function.decorator_list:
        if (
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Attribute)
            and decorator.func.attr == "usefixtures"
        ):
            wanted += [a.value for a in decorator.args if isinstance(a, ast.Constant)]
    wanted += [name for name, (_, autouse, _) in available.items() if autouse]
    seen: set[str] = set()
    while wanted:
        name = wanted.pop()
        if name in seen or name not in available:
            continue
        seen.add(name)
        parametrized, _, requests = available[name]
        if parametrized:
            return name
        wanted.extend(requests)
    return None


def resolve_node(
    path: Path, node: str, *, _parsed_sources: _ParsedSources | None = None
) -> str | None:
    """Check that `path` still defines the test a node id names.

    Static on purpose: the census check runs install-free, so it cannot import
    the test module. A bracketed id (``test_x[enter-80x24]``) is worked out
    from the function's literal ``@pytest.mark.parametrize`` decorators the
    way pytest 8.4 builds ids -- closest decorator first; ``pytest.param(id=)``
    before ``ids=[...]``; str/bytes ascii-escaped; repeated ids suffixed --
    because a renamed id makes pytest exit 4 and the whole shard runs nothing
    (TASK-33621.27 review). This is a fast pre-check, not proof: pytest's own
    collection stays the final word (a ``pytest_make_parametrize_id`` hook, for
    one, can change an id). What it cannot see it refuses rather than accepts:
    ids built by code (a computed list, ``ids=lambda ...``), class- or
    module-level parametrize, and parametrized fixtures, which add their own
    id components. Gate the whole test instead, or give it literal ids.

    Args:
        path: The test file.
        node: The node id after the file, ``test_x``, ``test_x[id]`` or
            ``TestClass::test_x[id]``.

    Returns:
        None when the node resolves; otherwise why it does not.
    """
    name_part, bracket, param = node.partition("[")
    names = name_part.split("::")
    try:
        tree = _parse_source(path, _parsed_sources)
    except (OSError, SyntaxError, ValueError) as error:
        return f"cannot read {path.name}: {type(error).__name__}"
    body: list[ast.stmt] = tree.body
    owners: list[ast.AST] = []
    match: ast.AST | None = None
    for depth, name in enumerate(names):
        last = depth == len(names) - 1
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
        match = next(
            (item for item in body if isinstance(item, kinds) and item.name == name),
            None,
        )
        if match is None:
            return f"{path.name} does not define {name_part}"
        owners.append(match)
        body = getattr(match, "body", [])
    if not bracket:
        return None
    if not param.endswith("]"):
        return f"malformed node id {node!r}"
    wanted = param[:-1]
    module_marks = any(
        isinstance(item, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in item.targets)
        and any(_is_parametrize(sub) for sub in ast.walk(item.value))
        for item in tree.body
    )
    class_marks = any(
        _is_parametrize(decorator)
        for owner in owners[:-1]
        for decorator in getattr(owner, "decorator_list", [])
    )
    if module_marks or class_marks:
        return (
            f"parametrize id [{wanted}] cannot be resolved statically: module- or "
            "class-level parametrize. Gate the whole test instead."
        )
    fixture = _parametrized_fixture(path, tree, owners, _parsed_sources=_parsed_sources)
    if fixture is not None:
        return (
            f"parametrize id [{wanted}] cannot be resolved statically: the test "
            f"uses the parametrized fixture {fixture!r}, whose ids pytest adds "
            "to the node id. Gate the whole test instead."
        )
    scope = _module_values(tree)
    decorators = [d for d in reversed(match.decorator_list) if _is_parametrize(d)]
    if not decorators:
        return f"{name_part} is not parametrized, so it has no id [{wanted}]"
    try:
        combined = [""]
        for decorator in decorators:  # closest to the function first
            ids = _parametrize_ids(decorator, scope)
            combined = [
                f"{left}-{right}" if left else right
                for left in combined
                for right in ids
            ]
    except _Unresolvable as reason:
        return (
            f"parametrize id [{wanted}] cannot be resolved statically ({reason}). "
            "Gate the whole test, or give its parametrize literal ids."
        )
    if wanted not in combined:
        shown = ", ".join(combined[:8]) + (" ..." if len(combined) > 8 else "")
        return f"{name_part} has no parametrize id [{wanted}] (it has: {shown})"
    return None


def overlapping_targets(targets: list[str] | tuple[str, ...]) -> list[str]:
    """Pytest arguments that overlap another in the same invocation.

    Pytest collapses overlapping arguments (ADR-103): a file listed whole
    beside one of its node ids ran 1 of its 21 tests with everything green
    (TASK-33621.27 review). Shared by the census check and the Tests/CI pins
    on every PR-lane pytest step.

    Args:
        targets: One pytest invocation's targets (directories, files or node
            ids), in order.

    Returns:
        One problem line per overlap; empty when the targets are disjoint.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for target in targets:
        if target in seen:
            problems.append(f"duplicate entry: {target}")
        seen.add(target)
    unique = list(dict.fromkeys(targets))
    for outer in unique:
        outer_path = outer.rstrip("/")
        directory = "::" not in outer and not outer_path.endswith(".py")
        for inner in unique:
            if inner == outer:
                continue
            inner_file = inner.split("::", 1)[0].rstrip("/")
            if inner.startswith(outer_path + "::") or inner.startswith(
                outer_path + "["
            ):
                kind = "whole-file entry" if "::" not in outer else "listed target"
                problems.append(
                    f"node id overlaps a {kind}: {inner}\n"
                    f"    {outer} is also listed and contains it; pytest collapses "
                    "overlapping arguments (ADR-103). Drop one of the two."
                )
            elif directory and inner_file.startswith(outer_path + "/"):
                problems.append(
                    f"{inner} sits under the listed directory {outer_path}; "
                    "pytest collapses overlapping arguments (ADR-103)."
                )
    return problems


def main(argv: list[str] | None = None) -> int:
    """Verify the PR-gate census is intact, or print one shard of it.

    Args:
        argv: Command-line arguments; ``--shard INDEX TOTAL`` prints that
            shard's paths, one per line, instead of checking the census.

    Returns:
        0 when every entry is unique, sits under `Tests/UI/`, names a file
        that exists (and, for a node id, a test that file defines), and the
        census has not shrunk below its floor; 1 otherwise.
    """
    if not CENSUS_PATH.exists():
        print(f"FAIL: census file is missing: {CENSUS_PATH}", file=sys.stderr)
        return 1

    entries = read_census(CENSUS_PATH)
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["--shard"]:
        index, total = int(args[1]), int(args[2])
        check_index("shard", index, total)
        shards = serial_deal(
            entries, total, read_durations(DURATIONS_PATH), read_layouts(DURATIONS_PATH).get("serial")
        )
        print("\n".join(shards[index]))
        return 0
    if args[:1] in (["--hybrid-stream"], ["--hybrid-serial"]):
        streams, serial = stored_hybrid_deal(entries, DURATIONS_PATH, SERIAL_ONLY_PATH)
        if args[0] == "--hybrid-stream":
            runner, stream = int(args[1]), int(args[2])
            check_index("runner", runner, len(streams))
            check_index("stream", stream, len(streams[runner]))
            picked = streams[runner][stream]
        else:
            index = int(args[1])
            check_index("serial shard", index, len(serial))
            picked = serial[index]
        print("\n".join(picked))
        return 0
    problems: list[str] = []
    parsed_sources: _ParsedSources = {}

    # Duplicates, a node id beside its own whole file, and anything under a
    # listed directory: the same helper pins every PR-lane pytest step.
    problems.extend(overlapping_targets(entries))
    for entry in entries:
        if not entry.startswith("Tests/UI/"):
            problems.append(f"not a Tests/UI path: {entry}")
            continue
        if any(character.isspace() for character in entry):
            problems.append(
                f"entry contains whitespace: {entry!r}\n"
                "    The lane reads one entry per line; gate a node id without "
                "spaces (pick another parametrization, or the whole test)."
            )
            continue
        file_part, _, node = entry.partition("::")
        if not (REPO_ROOT / file_part).is_file():
            problems.append(
                f"listed file does not exist: {entry}\n"
                "    A renamed or deleted censused file makes the gate collect "
                "fewer tests while still exiting 0.\n"
                "    Update the census to the new path, or remove the line and "
                "lower MINIMUM_FILES with a reason."
            )
            continue
        if not node:
            continue
        reason = resolve_node(
            REPO_ROOT / file_part, node, _parsed_sources=parsed_sources
        )
        if reason is not None:
            problems.append(
                f"listed test does not resolve: {entry}\n"
                f"    {reason}\n"
                "    A renamed or deleted gated test makes pytest refuse the "
                "whole shard with 'not found' (exit 4, nothing runs).\n"
                "    Update the census to the test's current id, or remove the "
                "line and lower MINIMUM_FILES with a reason."
            )

    problems.extend(durations_problems(DURATIONS_PATH))
    problems.extend(serial_only_problems(entries, SERIAL_ONLY_PATH))

    if len(entries) < MINIMUM_FILES:
        problems.append(
            f"census has shrunk: {len(entries)} entries, floor is {MINIMUM_FILES}.\n"
            "    If a censused file genuinely had to leave the gate, lower\n"
            f"    MINIMUM_FILES in {Path(__file__).name} in the SAME commit and say why.\n"
            "    Deleting the line on its own is how a gate rots to nothing."
        )

    if problems:
        print(
            f"FAIL: {CENSUS_PATH.relative_to(REPO_ROOT)} is not intact "
            f"({len(problems)} problem(s)):",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    print(
        f"OK: {len(entries)} Tests/UI entries in the PR gate "
        f"(floor {MINIMUM_FILES}); every listed path exists."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
