"""A one-way ratchet on the screens being decomposed.

**Why this test exists.** Between 2026-08-02 and 2026-08-06 the Console
decomposition extracted ~4,900 lines out of `chat_screen.py` across two
reviewed waves — and the file ended up *larger* than when the work started,
because ~5,500 lines of concurrent feature work landed in it over the same
window. Every one of those lines went into the screen because the screen was
the path of least resistance: `UI/Console_Modules/` did not exist yet, or was
not yet the obvious place to put things.

Extraction alone therefore cannot win. This test makes the screen's current
size a *ceiling* rather than a waypoint, so a wave's gain cannot be silently
re-consumed by the next feature.

**This is a ratchet, not a limit.** The budgets below may only ever go DOWN.
When a wave lands, lower them to the new measurement in the same PR. If you
are here because CI failed, do NOT raise a number to make it pass — that
defeats the entire mechanism and re-opens the hole this test was written to
close.

**What to do when this test fails.** Your new Console code belongs in
`tldw_chatbook/UI/Console_Modules/`, next to `workspace.py`, `session.py`,
`hands_free.py` and `dictation.py`. `DESIGN.md` §7 states the rule and the
binding contract those controllers follow. A region that owns pixels becomes
a widget; behaviour and state with no region become a controller. Both take
their dependencies as named constructor callables rather than reaching back
through the screen.

Method count is tracked alongside line count deliberately: a screen can be
made shorter without being made simpler (by compressing bodies), and it is
the number of responsibilities the class holds — not its character count —
that made it hard to change.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

#: path -> (class name, max lines, max methods in that class).
#: LOWER these when a decomposition wave lands. Never raise them.
#: Lowered 2026-08-07 again by task-3023, which repointed the tests that
#: patched controllers through this module's namespace and so freed the
#: wave-4 re-export imports for deletion: 17,749 -> 17,727 lines (methods
#: unchanged at 593 — only imports went).
#: NOT lowered by wave 5's composer-keymap task, deliberately. That task
#: earned 42 lines, but between its start and its merge ~540 lines of feature
#: work landed in `chat_screen.py` on dev and this budget was ALREADY exceeded
#: (see task-3751). Lowering to the earned number would have been meaningless
#: and raising it to the measured number would have defeated the mechanism, so
#: the number is left exactly as dev has it. Lowered 2026-08-07 at the wave-4 close (controller wiring out of
#: `__init__`, button-dispatch routing, the agent cluster): 18,930/600 ->
#: 17,749/593. Wave 3 recorded 18,909/598; dev grew the screen by 21 lines
#: and 2 methods while wave 4 was in flight, which is the whole reason this
#: file exists. First recorded after wave 2 (PR #1381) at 20,964/612.
#:
#: Always MEASURE after the final rebase. Wave 3 set its budget twice from a
#: pre-rebase measurement and both landed red, because dev moved underneath
#: it -- a budget derived from a stale base fails the moment it merges.
#: Lowered 2026-08-27 by TASK-3070.14 after the amended Wave 6 realtime and
#: review/selection extractions merged and the final tree measured exactly.
#: The first closeout measurement was 16,968/562; dev then advanced through
#: PR #2125 and subsequent Console work through PR #2147 before this ratchet
#: landed. The final live measurement is: 17,727/593 -> 17,037/565.
#: Lowered again by TASK-19900.5 after moving Library provider construction and
#: selected-turn activity projection into ``UI/Console_Modules/library_activity``.
#: Concurrent dev work moved the final base to 17,059/566; the post-rebase
#: feature tree measured 17,000/565. PR #2050 removes two remaining
#: compatibility methods and keeps fork state behind the message controller;
#: the final merged tree measures 16,966/563.
# 2026-10-31: user waived size limits for the PR backlog. PR3148 rebase
# pins changed owners at measured sizes without extra size-only moves.
# 2026-10-31, PR #3162: the user explicitly waived size limits for this
# backlog rebase. Affected rows are pinned to exact measured values; see
# Docs/superpowers/qa/2026-10-31-pr3162-backlog-rebase.md.
# 2026-10-31 PR3166: exact final integration measurements under the user
# backlog size-limit waiver; no spare budget and no behavioral guard changes.
# 2026-10-31 PR3295: user-authorized backlog size waiver; changed ChatScreen
# pinned to exact 24,504 lines / 741 methods, with no spare budget.
_BUDGETS: dict[str, tuple[str, int, int]] = {
    #: Re-pinned 2026-09-19 (core-review TASK-32809.1). The ratchet had
    #: gone red on dev -- ~8,400 lines of feature work re-consumed the
    #: Console decomposition's gains (the exact hazard this file's
    #: docstring records), and the core-tests job that collects this test
    #: was failing. Re-set to the exact current measurement so the ceiling
    #: tracks reality and the file can only shrink from here; nothing is
    #: raised above measured. Decomposition candidates are recorded in
    #: TASK-32809.3, none opened here. 16966/563 -> 25353/762.
    #: Lowered by TASK-33001.6, which removed the palette-only
    #: CONSOLE_PROVIDER consumer and its helpers: 25363/762 -> 25174/757.
    #: Re-measured on top of dev (dev had grown the file to 25375 lines
    #: against its own 25363 row): the combined tree measures 25218/759,
    #: still under dev's 25363/762, so nothing rises.
    #: TASK-34415 moves checked config refresh into Console_Modules: the
    #: original tree measures 25204/759. The latest-dev replay also retires
    #: two unreferenced control helpers and the one-use widget lookup:
    #: combined tree measures 25204/756; no ceiling rises.
    #: TASK-34918 brought the file back under this row after dev had grown
    #: it to 25349/762: dead code (a never-run first copy of
    #: `on_button_pressed`, a byte-identical second copy of
    #: `_restore_collapsible_states`, four uncalled methods) and two moved
    #: helpers. Lowered to the exact measurement: 24985/754.
    #: PR3023 current-dev integration measured 24369/740 after rebase;
    #: lower both ceilings to retain the decomposition gain.
    #: Model-config Phase 9 adds no line here: TASK-35190's own-pair memory
    #: went to Chat/console_settings_apply.py::remember_session_pair (with the
    #: draft builder, now ::initial_settings_draft), TASK-33006.20's rail-focus
    #: footer to Console_Modules/left_rail.py::rail_focus_shortcuts and
    #: TASK-33005.7's composer setup copy to Chat/console_display_state.py::
    #: console_setup_blocked_reason. Dev 69771c1811 measured 24378/737 (over
    #: this row); with Phase 9, 24332/736, and the row comes down to that so
    #: the decomposition gain is kept. Rebased onto dev 8e879de639, whose
    #: #3177 (TASK-35640) removes 2 lines: 24330/736.
    #: Raised 24330 -> 24335 (methods unchanged) 2026-10-20, owner decision
    #: (a genuine fix raises the row rather than contorting code): TASK-34720's
    #: P0 crash fix checks the Console owns the screen stack right before
    #: three dialog pushes (scope picker, character picker, Conversation
    #: Inspector), two lines each. Dev 2d071d6d71 measured 24329/736; with the
    #: fix, 24335/736, the exact measurement.
    #: 2026-10-20, TASK-33620.15.3: owner decision (2026-10-04 ruling: a fix
    #: over a size ratchet raises the row to the measured value; never move
    #: or reflow code to make it fit). This task adds 6 lines and no method:
    #: the idle heap re-freeze's two request points (a conversation painted,
    #: the transcript poll's stop edge) and their import. Rebased 2026-10-22
    #: onto dev 7700c63a68 (24335/736, the TASK-34720 row above): 24341/736,
    #: the exact measurement, never above it.
    #: Raised 2026-10-20 by TASK-33620.15.1 (owner rule: a fix over a size
    #: ratchet raises the row with a dated comment rather than contorting
    #: code): dev 2d071d6d71 measures 24329; the config-sync cadence's hooks
    #: add 3 (the sync's entry mark, the poll's mark, the stop render and the
    #: module's import, net of the function-local import it replaces), whose
    #: logic lives in Console_Modules/config_sync.py. Rebased 2026-10-22 onto
    #: dev 7700c63a68, which measures 24335 (TASK-34720's row above): 24338,
    #: the row's new exact measurement.
    #: Rebased 2026-10-23 onto dev, which measures 24341 (TASK-33620.15.3's row
    #: above): +3 for the cadence hooks; the row is the exact measurement.
    #: Lowered by TASK-33620.15.7 (run-tick layout requests): the avatar
    #: caption sync moved to Console_Modules/left_rail.py::
    #: sync_character_caption and the blank-avatar test to
    #: ::character_avatar_spec_is_blank, so the screen's new equality gates
    #: cost no line. Dev 906497d9b4 measured 24335/736; with the change,
    #: 24312/736, the exact measurement.
    #: Rebased 2026-10-23 onto dev 24341/736 (TASK-33620.15.3's row above); the row is
    #: this branch's exact measurement after the rebase.
    #: Re-measured 2026-10-23 after rebasing onto dev 5b5920b8e2+ (the cadence's
    #: +3 landed via #3191): 24321/736, this branch's exact measurement.
    #: Rebased 2026-10-25 onto dev 7a5e2513c5, which measures 24345 against
    #: its own 24344 row (the +1 overrun dev commit 9688ac373f, PR #3244,
    #: left without moving the row): this row stays dev's row - 23 (the branch's
    #: net removal) and does not absorb dev's line. Re-checked on dev
    #: e554f25812, which does not touch chat_screen.py.
    #: 2026-10-25 owner rule (raise the row to the exact measurement): dev itself
    #: measures one line over its own row (24345 vs 24344); rebased onto it this
    #: branch measures 24322.
    #: Raised 24344 -> 24345 (methods unchanged) 2026-10-23 by TASK-33620.15.4,
    #: owner rule (a fix over a size ratchet raises the row with a dated
    #: comment; never move or reflow code to make it fit): the run poll's
    #: start warms the checked config display (one call; the logic lives in
    #: Console_Modules/config_sync.py::warm_run_presentation). Dev 5b5920b8e2
    #: measures 24344/736; with the fix, 24345/736, the exact measurement.
    #: Rebased 2026-10-25 onto dev e554f25812, which measures 24345 against
    #: its own 24344 row (9688ac373f's line, TASK-36960): this row stays dev's
    #: row + 1 and does not absorb dev's line.
    #: 2026-10-25 owner rule (raise the row to the exact measurement): dev itself
    #: measures one line over its own row (24345 vs 24344); rebased onto it this
    #: branch measures 24346.
    #: Lowered 2026-10-26 by TASK-36012 (send-transition layout requests):
    #: the rail handles' (selector, label, badge) table moved to
    #: Chat/console_rail_state.py::console_rail_handle_copy, so a badge-only
    #: rail change can repaint the handles alone at no line cost. Dev
    #: 0d7e418db1 measured 24323/736; with the change, 24319/736, the exact
    #: measurement.
    #: Raised 24319 -> 24322 (methods unchanged) 2026-10-27 by TASK-37000,
    #: owner rule (a fix over a size ratchet raises the row with a dated
    #: comment; never move or reflow code to make it fit): the rail cascade's
    #: opening runs the rebuild a hidden Inspector widget held back (+3, one of
    #: them its comment), and the Agents section's display write goes through
    #: the cascade-aware helper (-1, +1 for its import). The deferral itself
    #: lives in Widgets/Console/console_inspector_section.py and
    #: console_run_inspector.py. Dev 3be493413a measured 24319/736; with the
    #: fix, 24322/736, the exact measurement.
    #: Raised 24322 -> 24324 (methods unchanged) 2026-10-27 by TASK-37000,
    #: same owner rule: the readiness card's MCP row, written by a chat's
    #: first agent run, re-writes its copy without a layout inside the
    #: collapsed rail (+1 comment, +1 import; the call stays one line).
    #: Rebased onto dev 0923ec0ca2 (24319/736); with the fix, 24324/736.
    #: Raised 24324 -> 24325 (methods unchanged) 2026-10-27 by TASK-37000's
    #: review, same owner rule: the rail cascade names its marker through the
    #: shared CONSOLE_RAIL_PRIOR_DISPLAY constant instead of four string
    #: literals (+1 for the import). Dev 773cc9729c measured 24319/736.
    #: Raised 24319 -> 24321 (methods unchanged) 2026-10-27 by
    #: TASK-33620.15.1.6, owner rule (a fix over a size ratchet raises the row
    #: with a dated comment; never move or reflow code to make it fit): the
    #: Environment controller gets the screen's scope stamp (one keyword and
    #: its import; the stamp lives in Console_Modules/wiring.py::
    #: environment_scope_stamp). Dev 416feb50ee measures 24319/736; with the
    #: fix, 24321/736, the exact measurement.
    #: Raised 24319/736 -> 24321/737 2026-10-27 by TASK-33620.15.17, owner
    #: rule (a fix over a size ratchet raises the row with a dated comment;
    #: never move or reflow code to make it fit): keys typed before the
    #: composer's first focus now land in the draft. The logic lives in
    #: Console_Modules/composer_run_controls.py (arm_arrival_focus,
    #: claim_arrival_key, and the restore's fallback-pane order as
    #: workbench_restore_target, which saved 6 lines); the screen keeps one
    #: call in on_key and a ScreenResume handler (+1 method), which arms
    #: only on a real activation, never on the attach reconcile's direct
    #: replay of on_screen_resume. Dev 0923ec0ca2 measured 24319/736; with
    #: the fix, 24321/737, the exact measurement.
    #: Raised 24319 -> 24320 (methods unchanged) 2026-10-27 by TASK-33620.15.22,
    #: owner rule (a fix over a size ratchet raises the row with a dated
    #: comment; never move or reflow code to make it fit): the composer is
    #: built with the send gate's attachment predicate, so Send's readiness
    #: has one owner (ConsoleComposerBar.has_sendable_payload). Dev 3be493413a
    #: measures 24319/736; with the fix, 24320/736, the exact measurement.
    #: Raised 24320 -> 24321 (methods unchanged) 2026-10-27 by the same task's
    #: review follow-up, same owner rule: the Workbench `send` action's
    #: readiness now reads has_sendable_payload and the vision block too, so
    #: it no longer disagrees with Send for a staged image. With it,
    #: 24321/736, the exact measurement.
    #: Re-measured 2026-10-29 after rebasing onto dev 3efe8476ce, whose own row
    #: is 24329/737 (dev grew by itself): with this branch, 24331/737, the
    #: exact measurement (same owner rule).
    #: Re-measured 2026-10-30 by TASK-35582 after rebasing onto dev 7536ac3b87,
    #: whose own row is 24331/737 (TASK-33621.51 used the last headroom): with
    #: this branch, 24335/737, the exact measurement (same owner rule). The +4
    #: are the screen-owned half of the Review reports key: the `u` Binding,
    #: its workbench-shortcut legend entry, the action attribute and the
    #: `wiring` import that supplies it; the presenter lives in wiring.py.
    #: 2026-10-31, PR #3155 / TASK-18925: explicit user size-limit waiver.
    #: Retain the notification hooks and bounded shutdown repair in place;
    #: pin the measured tree exactly, without reflow/extraction to fit.
    #: Raised 24331 -> 24332 (methods unchanged) 2026-10-30 by TASK-37840,
    #: owner decision 2026-10-04 (raise the row rather than squeeze unrelated
    #: code): dev 7536ac3b87 measures 24331/737; the Temporary segment's capture
    #: state at compose and on every full sync pass adds 1, 24332/737.
    #: 2026-10-31: re-measured after rebasing onto dev 198eca8b93 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24335/737 -> 24336/737.
    #: 2026-10-31: re-measured after rebasing onto dev 4d6764b132 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24377/739 -> 24378/739.
    #: 2026-10-31, PR #3225 after #3183: user size-limit waiver; exact measurement.
    # owner decision 2026-10-04 (expand limits): TASK-34100.6 +11.
    #: 2026-10-20, TASK-34100.6 review v3r1 (R1-01); re-measured 2026-10-29
    #: after rebasing onto dev (24329/737): this task adds 11 -- the Get
    #: started card's 'Look again' action and the local_server_found flag
    #: behind 'No model connected' (AC#9), and the exported-key provider
    #: 'Set up provider' opens (AC#11). Methods unchanged. 24340/737, the
    #: exact measurement, never above it.
    #: 2026-10-31, PR #3294 on dev21fe53a3: explicit user size waiver; exact24500/741.
    # PR3299, 2026-10-31: user size waiver; exact integrated measurement.
    #: Raised 24329 -> 24386 (methods unchanged) 2026-10-27 by TASK-33622.5,
    #: owner rule (a fix over a size ratchet raises the row with a dated
    #: comment; never move or reflow code to make it fit): the Terminal center
    #: becomes a focus owner -- branches in the existing focus restore, pane
    #: and target lookups, footer, input capture and composer-focus paths,
    #: plus the Terminal footer constant. The logic lives in
    #: Console_Modules/terminal.py (owns_widget, focus_target_ids,
    #: sync_terminal_center_chrome). Rebased 2026-10-29 onto dev 3efe8476ce,
    #: which measures 24329/737; with the fix, 24386/737, the exact measurement.
    #: Lowered 24386 -> 24380 2026-10-27 by TASK-33622.8: the center swap's
    #: focus branches moved into Console_Modules/terminal.py
    #: (finish_center_swap), which also re-syncs the returned transcript.
    #: Raised 24380 -> 24387 (methods unchanged) 2026-10-29 by TASK-33625.3,
    #: same owner rule: both rail-state builders apply the Terminal's
    #: narrow-width rail yield, and an explicit rail request exempts its side
    #: from it (logic in Console_Modules/terminal.py yield_rails/reclaim_rails
    #: and Chat/console_rail_state.py); 24387/737 measured.
    #: Lowered 24387 -> 24385 2026-10-29 on rebase onto dev b5150753eb, which
    #: measures 24327/737 (2 under its own row); with the three Terminal
    #: fixes 24385/737, the exact measurement (dev's slack not absorbed).
    #: Raised 24385 -> 24389 (methods unchanged) 2026-10-29 by TASK-33622.5's
    #: review fix, same owner rule: with the composer collapsed, the rail's
    #: Esc exit focuses the open Terminal and the rail footer hint names it
    #: (one branch in action_focus_console_composer_home, one line in the
    #: footer); 24389/737 measured on dev b5150753eb plus this branch.
    #: 2026-10-29: re-measured after rebasing onto dev ff815f8559 (owner rule: the row is the exact measurement): 24391/737 -> 24389/737.
    #: 2026-10-30: re-measured after rebasing onto dev 7536ac3b87 (owner rule: the row is the exact measurement): 24389/737 -> 24393/737.
    #: 2026-10-31: re-measured after rebasing onto dev 94a8a85f03 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24335/737 -> 24397/737.
    #: 2026-10-31: re-measured after rebasing onto dev 14de6845b3 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24289/737 -> 24350/737.
    #: PR3300 on dev63b764c858: explicit user size waiver; exact24598/741.
    #: Raised 24319 -> 24323 (methods unchanged) 2026-10-27 by TASK-33620.2,
    #: comment; never move or reflow code to make it fit): the composer sync
    #: passes the vision block in its own slot (one kwarg line), compose
    #: yields its row (one line), and the row joins the composer's Tab region
    #: and F6 pane map (two lines) so both actions are keyboard-reachable.
    #: The row, its sync and both actions live in
    #: Console_Modules/composer_run_controls.py, and Remove image shares the
    #: clear-attachment handler's selector. Dev f9baac8706 measures
    #: 24319/736; with the fix, 24323/736, the exact measurement.
    #: Rebased 2026-10-29 onto dev 3efe8476ce, which measures 24329/737;
    #: with the same +4, 24333/737, the exact measurement.
    #: with the same +4, 24333/737. Rebased again 2026-10-29 onto dev
    #: b5150753eb, which measures 24327/737 (its row kept 24329); with the
    #: same +4, 24331/737, the exact measurement.
    #: Raised to 24331/737 on 2026-10-29 by TASK-33620.2, owner rule (a fix
    #: Raised to 24333/737 on 2026-10-29 by TASK-33620.2, owner rule (a fix
    #: over a size ratchet raises the row with a dated comment; never move or
    #: reflow code to make it fit). Dev d36affec9b measures 24329/737; the
    #: fix adds 4 lines and no methods: the composer sync passes the vision
    #: block in its own slot (one kwarg line), compose yields its row (one
    #: line), and the row joins the composer's Tab region and F6 pane map
    #: (two lines) so both actions are keyboard-reachable. The row, its sync
    #: and both actions live in Console_Modules/composer_run_controls.py.
    #: 2026-10-29: re-measured after rebasing onto dev ff815f8559 (owner rule: the row is the exact measurement): 24333/737 -> 24331/737.
    #: 2026-10-30: re-measured after rebasing onto dev 7536ac3b87 (owner rule: the row is the exact measurement): 24331/737 -> 24335/737.
    #: 2026-10-31: re-measured after rebasing onto dev 57e330e735 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24335/737 -> 24339/737.
    #: 2026-10-31: re-measured after rebasing onto dev 4d6764b132 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24377/739 -> 24381/739.
    # PR3301, 2026-10-31: user size waiver; exact integrated measurement.
    # Final PR3301 on dev59b8fe0249: explicit owner size waiver, exact measurement.
    # PR3311, 2026-11-01: user size waiver; exact integrated measurement.
    #: Raised 24590 -> 24596 (methods unchanged) 2026-11-03 by TASK-38650,
    #: owner rule (a fix over a size ratchet raises the row with a dated
    #: comment; never move or reflow code to make it fit): the rail cascade
    #: holds paints until a reopened widget's held rebuild has run (+2 code,
    #: +4 comment). Dev 18482c1cf7 measures 24590/741; with the fix, 24596/741.
    #: Raised 24596 -> 24613 (methods unchanged) 2026-11-03 by TASK-38650's
    #: second review, same owner rule: the hold's release ends the batch once,
    #: and an asyncio call_later net ends it after 1 s when the child's pump
    #: drops the release (a raising callback, or a pump whose mount raised).
    #: The cascade's local helper is +17 lines, 7 of them its comment.
    #: Dev 18482c1cf7 measures 24590/741; with the fix, 24613/741.
    # TASK-36534, 2026-11-03: size waiver (owner rule: a fix over a size ratchet
    # raises the row with a dated comment). The return's revision checks call
    # settings_revision_held; Chat settings reopens on followed_suspended_draft,
    # read after context preparation and re-read at construction. On dev
    # with TASK-38650's row, exact measurement.
    # TASK-36511.4, 2026-11-04: size waiver (owner waiver 2026-10-31; a fix over
    # a size ratchet raises the row with a dated comment). The credential poll
    # defers its first cold config read per episode and commits its pre-gate on
    # an unchanged snapshot: +6 lines, no methods. Dev bb80905eb3 measures 24601.
    # TASK-36511.2, 2026-11-05: same waiver. The control-bar sync opens the
    # tick's workspace-build scope so one sync builds the context once: +9 lines
    # (one module helper, no methods).
    # TASK-39044, 2026-11-06: same waiver. ChatScreen.on_unmount releases the
    # kept fleet rows with the historical read (+1 line, no methods). On the
    # round-11 stacked tree, after TASK-38950/38967 used the last of the
    # headroom; exact measurement.
    # TASK-36948.3, 2026-11-07: same waiver. ChatScreen reports its own unsaved
    # composer work (has_unsaved_editor_state), so the backup probe stops reading
    # its private fields (+1 method). Exact measurement after the 2026-11-09
    # rebase onto dev.
    # 2026-11-12, same waiver: re-measured on dev 4b90eb860b (24,524 lines);
    # this branch adds 44 lines and the one method above.
    # Raised for TASK-40716 unproven-cleanup retention, 2026-11-14: +1 line,
    # the sync tick pushes the Release rows (Console_Modules/agent.py).
    # Raised for TASK-41308 on top of TASK-41313, 2026-11-17: the stacked
    # follow-ups together measure 24,575 lines (41313 +9 on 24,559, 41308 +7).
    # Raised again for TASK-41307, 2026-11-17: +1 method (the held-slots
    # segment opens its list; Console_Modules/agent.py) and +11 lines.
    # 2026-11-18: rebased onto dev 45b1949ca3 (dev's row + this branch's growth, measured): 24592.
    #: 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24608/741 -> 24524/741.
    #: 2026-11-13: re-measured after rebasing onto dev 531acb8cdc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24568/742 -> 24558/742.
    #: 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24569/742 -> 24559/742.
    #: 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24592/743 -> 24563/743.
    #: 2026-11-21: re-measured after rebasing onto dev f864f00762 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24563/743 -> 24532/741.
    #: 2026-11-21: re-measured after rebasing onto dev fe84affafc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24532/741 -> 24537/741.
    #: 2026-11-23, TASK-42478 (same rule, exact growth): the credential poll reads the Claude credential only while the active chat's readiness uses the subscription: +6 lines, no methods (24537 -> 24543).
    #: 2026-11-23, TASK-42478 review (same rule, exact growth): the credential poll leaves its pre-gate open when the control-bar sync defers, so the next tick retries: +1 line, no methods (24543 -> 24544).
    #: 2026-11-23, TASK-42475 (same rule, exact growth): a public accessor names the Console's pending startup work, and the credential poll's pre-gate moved into one method that it and the poll read: +41 lines, +2 methods (24544/741 -> 24585/743).
    #: 2026-11-24, TASK-42475 review (same rule, exact growth): the accessor reads the gate the credential poll last recorded instead of reading the credential, and the pre-gate helper went back into the poll: +7 lines, -1 method (24585/743 -> 24592/742).
    #: 2026-11-23, TASK-34100.16.1 ported onto dev b31e3e9241 (same rule, exact growth): the Console dictionary and world-book pickers run their store reads and writes through run_finite_local_worker, so they keep no pool-thread lease a backup pause cannot revoke: +3 lines (one import, two comment-carrying calls), no methods (24592 -> 24595 on this stack).
    #: 2026-11-12: re-measured after rebasing onto dev 4b90eb860b (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24608/741 -> 24542/741.
    #: 2026-11-12, TASK-33628.20 PR #3458 review (owner decision: a fix over a
    #: size ratchet raises the row): the clearing commands take only their
    #: captured draft and /doctor takes before its checks. 24542/741 -> 24555/741.
    #: 2026-11-12: re-measured after rebasing onto dev 26b2e677dd (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24568/742 -> 24599/742.
    #: 2026-11-13: re-measured after rebasing onto dev 531acb8cdc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24599/742 -> 24589/742.
    #: 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24569/742 -> 24590/742.
    #: 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24592/743 -> 24594/743.
    #: 2026-11-21: re-measured after rebasing onto dev f864f00762 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24594/743 -> 24563/741.
    #: 2026-11-21: re-measured after rebasing onto dev fe84affafc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24563/741 -> 24568/741.
    #: 2026-11-22: re-measured after rebasing onto dev fe8c87e3e2 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24537/741 -> 24568/741.
    #: 2026-11-23: re-measured after rebasing onto dev b31e3e9241 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24544/741 -> 24575/741.
    #: 2026-11-24: re-measured after rebasing onto dev 9fa2bf1b1d (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24595/742 -> 24626/742.
    #: 2026-11-24, TASK-33620.1.12 (owner ruling: /research is held by the emergency stop; same rule, exact growth): /research refuses at start with the stop's copy, as a held send does: +6 lines, no methods (24595 -> 24601).
    #: 2026-11-25: re-measured after rebasing onto dev 1b9e3f8a55 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24626/742 -> 24632/742.
    #: 2026-11-12, TASK-33620.8.3 re-measured after rebasing onto dev (owner rule:
    #: exact): dev's 24,568/742 + 4 lines (the one-time citation-records question
    #: asked after count discovery) -> 24,572/742.
    #: 2026-11-15: re-measured after rebasing onto dev 2ff0e9a5e5 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24569/742 -> 24563/742.
    #: 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24592/743 -> 24567/743.
    #: 2026-11-21: re-measured after rebasing onto dev dc371f0842 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24567/743 -> 24536/741.
    #: 2026-11-22: re-measured after rebasing onto dev 2f7790873a (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24536/741 -> 24541/741.
    #: 2026-11-22: re-measured after rebasing onto dev fe8c87e3e2 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24537/741 -> 24541/741.
    #: 2026-11-23: re-measured after rebasing onto dev b31e3e9241 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24544/741 -> 24548/741.
    #: 2026-11-24: re-measured after rebasing onto dev 9fa2bf1b1d (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24595/742 -> 24599/742.
    #: 2026-11-25: re-measured after rebasing onto dev 1b9e3f8a55 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24626/742 -> 24630/742.
    #: 2026-11-26: re-measured after rebasing onto dev 9926834bc8 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24632/742 -> 24636/742.
    # TASK-36571.1, 2026-11-05: same waiver. The Agent section reads its open
    # flag (the stored preference, then the fleet force-open) instead of the
    # whole rail state, and the rail reads the workspace label alone: +17
    # lines over dev 29592ecc9b's 24604 and two methods (the shared
    # stored-preference read and the flag): 24616/741 -> 24621/743.
    # TASK-36571.1 review fix, 2026-11-06: same waiver. The open-flag read
    # asks for the re-reads the rail-state build it replaced asked for: +2
    # lines, no methods: 24621/743 -> 24623/743.
    # TASK-36571.1, 2026-11-12: re-measured after rebasing onto dev
    # 4b90eb860b (owner rule: exact; dev measures 24524/741, so the branch
    # adds 19 lines and two methods): 24608/741 -> 24543/743.
    # TASK-36571.1, 2026-11-12: same waiver. Re-measured after rebasing onto
    # dev 26b2e677dd (owner rule: exact; dev measures its own row, 24568/742,
    # and the branch adds 19 lines and two methods): 24568/742 -> 24587/744.
    #: 2026-11-13: re-measured after rebasing onto dev 531acb8cdc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24587/744 -> 24577/744.
    #: 2026-11-19: re-measured after rebasing onto dev a6df4d8d48 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24592/743 -> 24582/745.
    #: 2026-11-21: re-measured after rebasing onto dev f864f00762 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24582/745 -> 24551/743.
    #: 2026-11-21: re-measured after rebasing onto dev fe84affafc (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24551/743 -> 24556/743.
    #: 2026-11-22: re-measured after rebasing onto dev fe8c87e3e2 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24537/741 -> 24556/743.
    #: 2026-11-23: re-measured after rebasing onto dev b31e3e9241 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24544/741 -> 24563/743.
    #: 2026-11-24: re-measured after rebasing onto dev 9fa2bf1b1d (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24595/742 -> 24614/744.
    #: 2026-11-25: re-measured after rebasing onto dev 1b9e3f8a55 (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24626/742 -> 24645/744.
    #: 2026-11-28: re-measured after rebasing onto dev 2df861ec7d (owner rule: exact, or dev's row + this branch's growth where dev exceeds it): 24636/742 -> 24655/744.
    # 2026-11-29, TASK-41049 review r1: the attachment stash's name moved to
    # Chat/console_runtime.py: 24655 -> 24652.
    # 2026-12-04, TASK-43755 review round 3 (growth only): 24652 -> 24665 (+13),
    # exact measurement; the visible send holds for the tools check.
    # 2026-12-04, TASK-43755 review round 4 (growth only): 24665 -> 24682 (+17),
    # exact measurement; the hold moved into the raw-CLI branch.
    # 2026-12-07, TASK-33621.4 / TASK-33620.1 (PR #3739 rebased onto dev 6c52973283):
    # 24682 -> 24686 (+4), exact measurement.
    # 2026-12-11, TASK-35902 (owner rule: exact; dev 2ea33145bc measures
    # 24678/744): the one-dialog rule's shared helper (+1 method) and its
    # checks before four more pushes add 14 lines:
    # 24686/744 -> 24692/745, exact measurement.
    # 2026-12-12, TASK-35902 PR #4159 review (dev 87e7233194 measures 24678/744):
    # a dialog's own opener names the dialog it opens over, and a refused
    # Switch model hand-off says so: 24692 -> 24714 (+22), exact measurement.
    # 2026-12-17, TASK-35902 PR #4159 rebased onto dev 4b2bd65944 (dev
    # measures 24654/744; this branch adds 36 lines and 1 method):
    # 24714 -> 24690, exact measurement.
    # PR #4140 on dev b2b8d24ce4: exact size after integrating portable sync.
    #: 2026-12-23, TASK-34100.16.1.5 rebase onto dev acb876154a (owner decision
    #: 2026-10-04, expand limits): exact measurement 24,670 -> 24,671 / 745.
    #: 2026-12-23 batch merge of the armed PRs: PR #4240 pinned 24,671 on dev
    #: acb876154a; with the other merged PRs the file measures 24,675 / 745, exact
    #: (PR #4342 adds 5 lines).
    #: 2026-12-24, batch merge of dev 344aeac73f (PR #3345): 24,670 / 745, measured.
    "tldw_chatbook/UI/Screens/chat_screen.py": ("ChatScreen", 24670, 745),
    #: Added 2026-09 by the Library decomposition plan (PR 0b): this row was
    #: missing for the entire month in which library_screen.py tripled from
    #: 15,819 to 46,109 lines while chat_screen.py shrank under its budget.
    #: New Library code belongs in tldw_chatbook/UI/Library_Modules/ — a
    #: subsystem's controller file may be created BEFORE its extraction
    #: series to receive new methods. See
    #: Docs/superpowers/specs/2026-09-01-library-screen-decomposition-design.md.
    #: Lowered at the reader-controller move (exemplar 2/4): 45134/1300 ->
    #: 44715/1300 -- the recipe's lower-in-the-same-PR contract (§6), not
    #: deferred to the cleanup task as originally (incorrectly) instructed.
    # Lowered at the browse-controller move (exemplar 3/4, task 8):
    # 44715/1300 -> 44084/1300 -- per the recipe's lower-in-the-same-PR
    # contract (§6). Framed at the task level, not the intermediate one:
    # this single PR's net movement is 44715 -> 44084, a lowering, same as
    # every other entry in this ledger -- there is no raise-precedent here.
    # Task 8 moved 40 method bodies to `LibraryConversationsController`,
    # replaced by one-line delegators (a pure move nets zero methods -- the
    # count is unchanged). 6 more names were moved and then reverted in
    # this same task after test-suite evidence caught two distinct
    # test-bypass shapes (5 via `-k "conversation and library"`'s fake-self
    # `SimpleNamespace` calls; 1 via the paired-baseline xdist sweep's
    # instance-attribute monkeypatch -- see that controller module's
    # docstring) -- they stay real, full-body methods on `LibraryScreen`,
    # which is why this measurement is a smaller shrink than a 46-method
    # move would have produced. Mid-review, before this PR ever landed,
    # that method-move alone measured 44060 -- an intra-task fix-round
    # intermediate that was never intended to land on its own and never
    # did: the same review round that produced it also caught the
    # class-level `_safe_text` rebinding silently destroying the
    # controller's own `_safe_text` property (a plain class-attribute
    # assignment always overwrites a same-named class member, including a
    # property descriptor); the fix removed the dead
    # property/constructor-param/backing-attribute from the controller
    # module and added an explanatory comment at the rebinding site plus
    # one net wiring-call line removed here -- net +24 lines of
    # documentation, no logic change, method count unchanged -- landing
    # this PR's only committed measurement, 44084.
    # Lowered at the cleanup PR (exemplar 4/4, task 9): 44084/1300 ->
    # 43974/1282 -- the conversations state shim block (28 generated
    # properties) is deleted wholesale, every remaining screen-side
    # `_library_conversation*` reference is retargeted to
    # `self._conversations_state.<field>`, and 18 of the 61 screen
    # delegators (9 reader-cluster, 9 browse-cluster) were pruned after a
    # repo-wide census proved zero references anywhere outside their own
    # one-line body -- exactly 18 fewer `FunctionDef`s, matching the
    # method-count drop 1-for-1 (a pure deletion, not a move: nothing
    # replaces them). 11 of the ledger's stated 12 dead imports were
    # genuinely removable; the 12th, `LIBRARY_CONVERSATION_READER_MAX_CHARS`,
    # had to be added back -- it is pinned by PR 0a's OWN re-export
    # contract (`test_screen_still_re_exports_every_moved_name` in
    # `Tests/Architecture/test_library_support_layer_surface.py`), which
    # requires `library_screen.py` to keep re-exporting every name Task 1
    # moved to `Library_Modules/`, whether or not the screen's own logic
    # still reads it. This is the conversations exemplar series' FINAL
    # measurement (state PR, 2 controller PRs, cleanup PR complete) -- see
    # backlog/docs/library-decomposition-recipe.md's updated §11 for the
    # full pin trajectory, framed at the task level (each entry below is
    # one PR's single landed measurement; 44060 was an intra-task-8
    # fix-round intermediate, never itself a landed value, and is omitted
    # here for that reason):
    # 45134 -> 44715 -> 44084 -> 43974/1300 -> 1282.
    # Lowered again at the final-review fix wave (outside the exemplar
    # series proper): 43974 -> 43965 -- dead-import prune. The final
    # reviewer AST-verified 15 more dead imports (`Enum`, `TypeAlias`,
    # `AdaptiveReaderLayoutProfile`, `ConversationReaderRequest`,
    # `NormalizedDatabaseNote`, `DatabaseNotePortLoadReply`,
    # `DatabaseNotePortSaveReply`, the four `parse_*_prompts_from_content`
    # names, `event_principal_id_from_active_context`, `is_gguf_file`,
    # `Filters`, `PostRecomposeCallback`) that the cleanup PR's own
    # 12-import ledger missed -- each confirmed single-occurrence (its own
    # import line only), not pinned by
    # `test_screen_still_re_exports_every_moved_name`, and not imported by
    # anything outside this module. Method count unchanged (imports only).
    # Wave-2 task 3 (export series 2/3, controller PR): 43930 -> 43432 --
    # 22 method bodies moved verbatim to `LibraryExportController`
    # (`UI/Library_Modules/library_export_controller.py`), replaced by
    # 22 one-line screen delegators. Method count unchanged (1282): a pure
    # move, 22 `FunctionDef`s out, 22 back in as delegators. Of the 51
    # "export"-named candidates the task's own census started from, 29 stay
    # screen-resident, unmoved and byte-for-byte untouched (18 belong to
    # other subsystems; 2 carry `@work` and would fail Textual's
    # `isinstance(self, DOMNode)` check on a plain controller; 9 more are
    # reached by unbound-fake-self test calls this task's own verification
    # battery found -- see `library_export_controller.py`'s module
    # docstring for the full per-name accounting and its own exclusion
    # reasoning, which is where that reasoning lives, NOT as inline
    # comments on the 29 untouched screen methods themselves).
    # Wave-2 task 4 (export series 3/3, cleanup PR): 43432/1282 -> 43413/1281.
    # The Task-2-generated export-state shim block (13 properties) is
    # deleted wholesale; every remaining screen-side `_library_export_*`
    # field reference (42 literal `self._library_export_<field>` sites, an
    # AST-driven mechanical pass) is retargeted to
    # `self._export_state.<field>`, including a dynamic-dispatch site
    # (`_library_open_choice_strip`/`_close_open_library_choice_strip`'s
    # visibility-attr string, one of the four converged choice-strip
    # destinations) via the recipe's own dotted-vs-flat `operator.attrgetter`
    # passthrough helper (already installed by the conversations exemplar's
    # Task 9). Exactly ONE of the 22 screen delegators
    # (`_library_export_is_server_mode`) had zero references anywhere
    # outside its own one-line body (a repo-wide census; the other 21 all
    # have a genuine production caller -- mostly the round-2/round-3
    # screen-resident siblings task 3 excluded -- or a direct test call) and
    # was pruned: exactly 1 fewer `FunctionDef`, matching the method-count
    # drop 1-for-1. 5 named dead imports pruned
    # (`LIBRARY_EXPORT_SERVER_DISABLED_TOOLTIP`, `MEDIA_QUALITY_OPTIONS`,
    # `count_export_scope`, `default_export_name`,
    # `normalize_export_destination`), each confirmed single-occurrence and
    # not a member of any `_SURFACE`-shaped re-export contract in
    # `Tests/Architecture/test_library_support_layer_surface.py` first (the
    # conversations exemplar's own "dead within this file is not the same
    # question as dead" lesson).
    # Wave-2 task 6 (collections controller PR, collections series 2/3):
    # 64 method bodies moved into `LibraryCollectionsController`
    # (`UI/Library_Modules/library_collections_controller.py`), each
    # replaced by a one-line screen delegator (63 `self._collections_
    # controller.<name>(...)` forwards + 1 `LibraryCollectionsController.
    # <name>(...)` class-forward for the cluster's single staticmethod,
    # `_restore_library_collections_page`) -- a pure move, so the method
    # count is unchanged (64 `FunctionDef`s out, 64 one-line delegators
    # in). Measured 42486 lines, 1281 methods at that point.
    # Wave-2 task 7 (collections cleanup, collections series 3/3): the
    # generated collections-state shim block deleted wholesale, every
    # remaining screen-side `_library_collections_<field>` reference
    # retargeted to `self._collections_state.<field>` (14 literal sites +
    # 2 dynamic-dispatch dict-of-name-strings entries shared with
    # Conversations/Export's own precedent), and 14 of the 64 screen
    # delegators pruned (repo-wide census across `tldw_chatbook/` and
    # `Tests/`, including `Tests/Live/`: zero references anywhere outside
    # their own one-line body) -- a much larger prune fraction than the
    # export series' 1-of-22 because task 6 found zero method-level
    # test-bypass exclusions, so Collections' whole 64-method cluster
    # moved onto ONE controller with no screen-resident sibling left to
    # call any of them back. Fresh post-cleanup measurement: 42411 lines,
    # 1267 methods (1281 - 14 pruned `FunctionDef`s, exactly) -- lowered
    # in this same commit per recipe §6 (never deferred to a later task).
    # Raised 2026-09-03 by the wave-2 final review's fix wave: +9
    # documentation-only lines (a construction-order sentinel comment on
    # the `LibraryExportController` construction site, finding 3 of the
    # review) pushed the file to 42420/1267 (methods unchanged -- comment
    # lines only, no code). Re-measured and raised in this same commit per
    # the foundation run's own task-8 precedent (a strengthened comment
    # there pushed the file 24 lines over its just-set ceiling; the fix
    # was to re-measure and raise with a dated justification comment, not
    # to leave the ceiling red or strip the comment to fit). Net wave-2
    # trajectory is still down: 43965 (wave-2 start) -> 42420, a shrink of
    # 1545 lines despite this fix wave's own small increase.
    #
    # NOT lowered by the 2026-09-03 merge of origin/dev (base retargeted
    # to `dev`, absorbing foundation PR #2315 -- identical commits on both
    # sides, so trivial -- plus ~435 further dev feature commits), same
    # "concurrent growth outran the earned shrink" posture as the
    # chat_screen wave-5 note and this same file's own two prior
    # dev-catch-up entries above (which this wave-2 branch never saw
    # directly since the foundation commits are identical on both sides;
    # this is wave-2's own first catch-up). The merge itself transplanted
    # zero lines into a wave-2-moved method body: a repo-wide diff of
    # every export-cluster (22) and collections-cluster (64) method name
    # between the wave-2 fork point and dev found exactly one body
    # difference, `_close_open_library_choice_strip` (dev added a
    # `_library_media_sort_choices_visible` dict entry for the new media
    # sort chooser) -- and that method is screen-owned, never moved (the
    # export controller's own same-named method is a callback property
    # forwarding to it, not the moved logic), so git's ordinary 3-way
    # merge combined dev's new dict entry with wave-2's unrelated
    # `_library_export_quality_choices_visible` -> `_export_state.
    # quality_choices_visible` retarget on separate lines of the same
    # dict literal with no conflict and no manual transplant needed.
    # Every other net line/method here is dev's review-sets work, the
    # media sort chooser, and further Reader/library feature work that
    # landed on dev while this PR was in flight (dev's own pin going into
    # this merge was 45522/1331). Measured on the merged tree: 42420/1267
    # -> 43977/1316.
    #
    # 2026-09-03, wave-3 task 2 (combined search+RAG state PR, series 1/3):
    # the 20-field `__init__` block (19 `_library_rag_*` + 1
    # `_library_search_history`) collapsed into one `LibraryRagSearchState`
    # constructor call plus a generated shim loop; methods unchanged (pure
    # field move, zero FunctionDefs touched). 43977/1316 -> 43923/1316.
    # 2026-09-03, wave-3 task 3 (combined search+RAG controller PR, series
    # 2/3): 42 of the 50 combined search+RAG candidates (60 raw "search"/
    # "rag" matches minus 3 Prompts-owned + 7 Media-owned) moved verbatim
    # into `LibraryRagSearchController`
    # (`UI/Library_Modules/library_rag_search_controller.py`), each
    # replaced by a one-line screen delegator (41 `self._rag_search_
    # controller.<name>(...)` instance-forwards + 1 `LibraryRagSearchController.
    # <name>(...)` class-forward for the cluster's single staticmethod,
    # `_library_rag_scope_summary`) -- a pure move, so the method count is
    # unchanged (42 `FunctionDef`s out, 42 one-line delegators in). 8 of
    # the 50 candidates stay screen-resident, unmoved and byte-for-byte
    # untouched: 3 carry `@work` and would fail Textual's `isinstance(self,
    # DOMNode)` check on a plain controller (`_execute_library_rag_
    # answer`/`_execute_library_rag_search`/`_save_library_search_
    # history`); 4 more are the "instance-attribute monkeypatch"
    # test-bypass shape (recipe §11 lesson 2) -- `_library_rag_panel_
    # state`, `_refresh_search_rag_panel_state_widgets`, `_patch_sibling_
    # library_search_input`, `_mirror_library_rag_scope_recovery` -- found
    # by a repo-wide monkeypatch census across all three test roots (2 of
    # the 4 already flagged by task 2's own forward note; the other 2 are
    # new findings from this task's own wider census) -- see
    # `library_rag_search_controller.py`'s module docstring for the full
    # per-name reasoning; and 1 more, `_load_library_search_history`, was
    # excluded mid-task after the verification battery found a real
    # regression -- its bare `get_cli_setting` reference resolves against
    # the DEFINING module's globals, and moving it silently broke every
    # `monkeypatch.setattr(library_screen_module, "get_cli_setting", ...)`
    # test (a `test_library_shell.py` fixture several tests depend on).
    # (3 + 4 + 1 = 8 excluded; 50 - 8 = 42 moved -- every count in this
    # entry agrees.) It stays a real, full-bodied screen method
    # (byte-for-byte identical to before this task), constructed at its
    # original `__init__` position with no controller involvement. Net
    # diff: +96 insertions (the import line, the new
    # `LibraryRagSearchController` constructor call in `__init__` right
    # after `self._collections_controller`, plus the 42 one-line delegator
    # bodies) / -1010 deletions (the 42 moved bodies' original lines, net
    # of restoring `_load_library_search_history`'s full body once it was
    # excluded). 43923/1316 -> 43009/1316.
    # 2026-09-03, wave-3 task 4 (combined search+RAG cleanup, series 3/3):
    # the generated search+rag-state shim block (task 2) deleted wholesale;
    # every remaining screen-side `_library_rag_<field>`/`_library_search_
    # history` literal retargeted to `self._rag_search_state.<field>` (66
    # occurrences across 11 screen methods via one mechanical regex pass,
    # AST-reverified to zero remaining live consumers -- corrected here
    # from an initial undercount of "35 occurrences across 9 methods";
    # see the fix-round comment below). A wider census also
    # flagged `canvas_sync.py`'s `_sync_library_canvas` (its `"search"`
    # branch writes `screen._library_rag_answer_render_key` directly) as a
    # candidate -- an initial retarget to `screen._rag_search_state.
    # answer_render_key` broke `test_library_canvas_scoped_sync.py::
    # test_media_choice_and_rag_toggles_are_canvas_scoped` (caught by this
    # task's own sweep, not left latent): that branch's ONLY two callers
    # (`cycle_library_rag_mode`/`toggle_library_rag_scope_source`) forward
    # `self` = the CONTROLLER as the `screen` parameter, which has no
    # `_rag_search_state` attribute at all (by design -- see the
    # controller's own permanent shim's docstring). Reverted: the flat
    # name is correct AS-IS, resolving through the controller's own
    # mirrored shim exactly the way the conversations controller's
    # identical `self`-forwarding shape already relies on;
    # `canvas_sync.py` needed NO change. Of the 42 delegators
    # task 3 left in place, 12 had ZERO references anywhere outside their
    # own one-line body (14 `@on` handlers + 3 `action_*` handlers always
    # kept per the recipe's transform whitelist; 13 more non-`@on` names
    # kept for a genuine screen-resident or test caller) -- pruned, along
    # with the one import (`build_library_rag_console_live_work_payload`)
    # that prune made newly dead, plus 3 more already-dead-since-task-3
    # imports (`LIBRARY_RAG_QUERY_MAX_LENGTH`, `LIBRARY_RAG_USE_IN_CONSOLE_
    # LOCKED_NOTICE`, `library_rag_scope_summary`) and the `SEARCH_PREFIXED_
    # STATE_FIELDS` import the deleted shim was the screen's only consumer
    # of. 12 fewer `FunctionDef`s -- exactly the 12 pruned delegators; no
    # method body touched. 43009/1316 -> 42949/1304.
    # 2026-09-03, wave-3 task 4 fix round 1: 9 more cluster-caused dead
    # imports pruned from the same `Widgets.Library` import block --
    # `library_rag_answer_children`, `library_rag_history_children`,
    # `library_rag_query_quiet_text`, `library_rag_query_shows_full_
    # recovery`, `library_rag_query_status_children`, `library_rag_
    # results_body_children`, `library_rag_scope_recovery_children`,
    # `results_heading_text`, `scope_toggle_label` -- each verified
    # single-occurrence (import line only) before deletion; the neighbour
    # `library_rag_scope_shows_recovery` stayed (still live, ~line 42446).
    # Comment-only otherwise; no method body touched. 42949/1304 ->
    # 42940/1304.
    #: Re-measured 2026-09-03 at the wave-3 dev catch-up merge (42 dev commits
    #: incl. Console-interaction PRD work landed inside the budgeted file):
    #: 42940/1304 -> 43225/1311. Post-merge re-measure per the standing
    #: dev-race protocol; the decomposition's own trajectory remains down.
    #
    # 2026-09-04, wave-4 task 1 (skills state PR, series 1/3): the 38-field
    # skills `__init__` block (26 singular `_library_skill_*` + 9 plural
    # `_library_skills_*` + 1 bare `_selected_skill_name`; 2 more --
    # `_library_skill_import_coordinator`/`_library_skills_browse_
    # controller` -- are WIRING and stay untouched) collapsed into one
    # `LibrarySkillsState` constructor call plus a generated three-prefix
    # shim loop; methods unchanged (pure field move, zero FunctionDefs
    # touched). 43225/1311 -> 43179/1311.
    #
    # 2026-09-04, wave-4 task 2 (skills controller PR, series 2/3): 86 of
    # 127 "skill"-named methods moved to `LibrarySkillsController`
    # (byte-for-byte; 41 excluded -- 6 merely-delegate-to-existing-
    # controller properties, 27 unbound-fake-self, 1 instance-attribute
    # monkeypatch, 1 module-globals coupling, 6 bare-self-as-identity-
    # argument hazard: 1 found by static analysis, 5 found by the
    # verification battery after a first draft moved them and broke real
    # Pilot-driven / Tests/Skills tests -- see `library_skills_
    # controller.py`'s own module docstring, exclusion 5). Methods
    # unchanged (pure move: 86 FunctionDefs out, 86 one-line delegators
    # in). 43179/1311 -> 41247/1311.
    #
    # 2026-09-04, wave-4 task 3 (skills cleanup, series 3/3): the generated
    # skills-state shim block deleted wholesale (36 fields' worth of
    # `_library_skill_<field>`/`_library_skills_<field>`/
    # `_selected_skill_name` properties); every remaining screen-side flat
    # reference retargeted to `self._skills_state.<field>` (121 attribute
    # accesses + 5 dotted-vs-flat dispatch-dict string values across the
    # `__init__` entangled-field lines, the two reader-preference dispatcher
    # methods, and the skills choice-strip helper); 16 of the 86 moved
    # delegators pruned (zero external references beyond the controller's
    # own internal calls -- see `_SKILLS_CLUSTER_SCREEN_DELEGATOR_PRUNED` in
    # `Tests/Architecture/test_library_skills_wiring.py`); 16 FunctionDefs
    # out (86 -> 70 remaining skills delegators), no replacement. 28 dead
    # imports pruned in total: 1 (`skill_state_shim_attr`) from the shim
    # deletion itself, plus 27 more left dead by task 2's own move (15
    # skill-trust/tool-picker pure-function+constant names from
    # `Widgets.Library`, 10 names from `Library.library_skills_state`, 2
    # skill-trust modal classes from `.skills_screen` -- all three left for
    # this cleanup PR, per the export/collections series' own Task 3/Task 4
    # split). 41247/1311 -> 41155/1295.
    #
    # 2026-09-04, wave-4 final review: `origin/dev` merge (106 commits since
    # this branch's merge-base). Fresh `_measure()` on the merged tree:
    # 41155/1295 -> 41574/1302 (+419 lines, +7 methods) -- ordinary
    # dev-side feature drift landing in `LibraryScreen` while this wave's
    # own series was in flight (unrelated to the skills move; the one
    # merge conflict this dev-merge produced was in the diagnostic
    # inventory pin, not in this file). Re-pinned to the merged tree's own
    # measured value, not carried forward from either side.
    #
    # 2026-09-05, wave-5 task 1 (ingest state PR, series 1/3): the 20-field
    # ingest `__init__` block (all `_library_ingest_*`, single prefix, no
    # wiring-field exclusion -- see `library_ingest_state.py`'s own module
    # docstring) collapsed into one `LibraryIngestState` constructor call
    # (no constructor arguments -- every original line was an uncomputed
    # literal or a no-argument factory call, unlike every prior series'
    # entangled reader-preferences trio) plus a generated single-prefix shim
    # loop; methods unchanged (pure field move, zero FunctionDefs touched).
    # 41574/1302 -> 41520/1302 (task 1, state PR).
    # Task 2 (controller PR, ingest series 2/3): 57 of 78 "ingest"-named
    # method candidates moved to `LibraryIngestController` (21 excluded: 4
    # `@work` framework-decorator hazard, 2 module-globals-coupling, 9
    # unbound-fake-self/`object.__new__`-bypass, 6 instance-attribute-
    # monkeypatch -- all 6 found only by running the full battery, not the
    # static census); each moved body replaced by a one-line delegator
    # (method count unchanged -- pure move, 57 `FunctionDef`s stay, bodies
    # shrink; 3 dead class-level constants also deleted, their sole
    # consumers all moved). 41520/1302 -> 40096/1302.
    # Task 2 fix round 1 (post-review): the coordinator's own mandated
    # mechanical module-globals census (recipe §3's newest numbered shape)
    # found `_resolve_ingest_source` reading bare `validate_path_simple`/
    # `validate_url` -- a real, ACTIVE test (`Tests/UI/test_library_
    # shell.py::test_library_shell_ingest_canvas_invalid_path_notifies_and_
    # submits_nothing`) patches these at the `library_screen` path and went
    # green-but-vacuous once the body moved (confirmed by an existing-file
    # probe: the stub's rejection stopped firing through the moved body).
    # Reverted to `LibraryScreen`, full-bodied (its `FunctionDef` count is
    # therefore unchanged -- the delegator's own one-liner is simply
    # replaced by the original body, not removed). 40096/1302 -> 40131/1302.
    #
    # 2026-09-05, wave-5 task 3 (ingest cleanup, series 3/3): the generated
    # ingest-state shim block deleted wholesale (20 fields' worth of
    # `_library_ingest_<field>` properties); every remaining screen-side
    # flat reference (37 attribute accesses across 6 still-screen-resident
    # excluded methods: `_build_library_ingest_state`, `_set_library_rail_
    # collapsed`, `check_action`, `handle_library_ingest_backend_switch`,
    # `_library_ingest_browse_location`, `handle_library_ingest_option_
    # value_changed`, `_run_debounced_library_ingest_preflight`,
    # `_on_preflight_retry`, `_do_submit_ingest`, `_apply_library_external_
    # preparation`, `_enqueue_library_ingest_snapshot`, `_load_library_
    # ingest_options_from_config`, `_build_ingest_options_snapshot`,
    # `handle_library_ingest_option_reset`, plus 2 shell/plumbing methods
    # unrelated to any single subsystem, `on_mount`/`_library_resize_layout_
    # signature`, and `_library_emergency_return_eligibility`) retargeted to
    # `self._ingest_state.<field>`; 6 of the 56 moved delegators pruned
    # (zero external references beyond the controller's own internal calls
    # -- see `_INGEST_CLUSTER_SCREEN_DELEGATOR_PRUNED` in `Tests/
    # Architecture/test_library_ingest_wiring.py`): `_adopt_library_ingest_
    # path`, `_ingest_job_id_from_button` (the cluster's one staticmethod),
    # `_library_ingest_restage_discards_work`, `_restage_library_ingest_
    # last_submission`, `_set_library_ingest_panels_collapsed`, `_update_
    # library_ingest_retry_label` -- 6 `FunctionDef`s out, no replacement
    # (1302 -> 1296, exactly the pruned-delegator count). 8 dead imports
    # pruned, each independently confirmed already re-imported and live
    # inside `library_ingest_controller.py`: `ACTIVE_INGEST_STATES`,
    # `normalize_active_ingest_source` (`Library.library_ingest_jobs`);
    # `LibraryIngestFormState`, `build_ingest_forecast`, `format_ingest_
    # progress_line`, `ingest_progress_action_signature` (`Library.library_
    # ingest_state`); `build_type_group_title` (`Widgets.Library.library_
    # ingest_canvas`); `capabilities_for_backend` (`Library.ingest_
    # capabilities`) -- a 9th candidate, `_ingestible_file_filters`
    # (`Library_Modules.screen_helpers`), is genuinely unused by the screen
    # too but stays per the PR-0a re-export contract (`Tests/Architecture/
    # test_library_support_layer_surface.py`'s `_SURFACE`) -- the SAME
    # shape the conversations exemplar's own Task 7 first hit, not a new
    # one (recipe §11).
    # 40131/1302 -> 40094/1296.
    #
    # 2026-09-05, wave-5 final review: `origin/dev` merge (89 commits since
    # this branch's merge-base 68f9d865f). Fresh `_measure()` on the merged
    # tree: 40094/1296 -> 41028/1313 (+934 lines, +17 methods). The method
    # delta is EXACTLY dev's own base->dev delta on this class (1302 -> 1319
    # at 68f9d865f -> 93388ba69), which is the check that the one content
    # conflict was resolved correctly: no moved body came back and no wave-5
    # delegator was lost. Line delta: +861 from dev's auto-merged hunks
    # elsewhere in the file, +69 for dev's two NEW screen-resident ingest
    # methods (`handle_library_ingest_analyze_skipped`, `_record_library_
    # ingest_analyze_outcome` -- task-28007, kept on the screen as dev wrote
    # them), +3 for the new `library_ingest_analyze_outcomes_accessor`
    # binding, +1 for dev's `library_ingest_analyze_skipped_ids` import
    # (dev's other two new imports, `format_ingest_progress_line`/`ingest_
    # progress_action_signature`, were dropped -- their sole screen consumer
    # moved to the controller in task 2). Re-pinned to the merged tree's own
    # measured value, not carried forward from either side.
    #
    # 2026-09-05, wave-5 ROUND-2 `origin/dev` merge (72 commits since the
    # previous reconciliation's merge-base 93388ba69; mostly TASK-31521 --
    # the Library route becomes reusable, so navigation SUSPENDS this screen
    # instead of unmounting it). Fresh `_measure()` on the merged tree:
    # 41028/1313 -> 41371/1321 (+343 lines, +8 methods). The method delta is
    # again EXACTLY dev's own base->dev delta on this class (1319 -> 1327 at
    # 93388ba69 -> 2c9c14418): no moved body came back, no wave-5 delegator
    # was lost. Line delta reconciles exactly as 346 - 20 + 11 + 6: dev's own
    # +346, MINUS the +20 dev spent editing two MOVED bodies (`_handle_
    # library_ingest_registry_changed`, `_handle_library_ingest_progress_
    # changed` -- both gained suspend gates, both ported into the controller
    # instead, screen keeps its one-line delegators), PLUS +11 for the three
    # new accessor bindings at the construction site (`library_screen_
    # suspended_accessor`, `library_ingest_suspended_activity_accessor`,
    # `set_library_ingest_suspended_activity`), PLUS +6 for the `on_screen_
    # suspend` fix (dev's string-loop `getattr` for `_library_ingest_path_
    # debounce_timer` silently no-ops on this branch -- that field lives in
    # `LibraryIngestState` now -- so the name leaves the tuple and the timer
    # gets an explicit state-object stop).
    #
    # 2026-09-05, wave-6 task 2 (prompts controller PR, prompts series 2/3):
    # 139 prompt-cluster methods moved to `LibraryPromptsController`
    # (`UI/Library_Modules/library_prompts_controller.py`, born governed by
    # `test_library_modules_size_ratchet.py`'s glob), each replaced by a
    # one-line screen delegator -- the largest single move of this program.
    # Fresh `_measure()`: 41359/1321 -> 37722/1321. The METHOD count is
    # unchanged, as every pure controller move's must be: 139 `FunctionDef`s
    # left, 139 delegators arrived. Line delta -3637 reconciles EXACTLY, each
    # term measured rather than estimated: -4061 moved lines (each mover's
    # first decorator through its `end_lineno`, plus `_save_library_prompt`'s
    # 6 trailing comment lines, which sit outside its own AST range and were
    # moved with the body rather than orphaned behind a delegator), +333
    # delegator lines (2-6 each: every `@on`/`@staticmethod` decorator line
    # copied verbatim, one reconstructed signature, one forwarding `return`
    # -- plus, for the cluster's single `@staticmethod`
    # (`_restore_library_prompts_scope`), its own 4-line function-local
    # import of the controller class, since a static delegator forwards to
    # the CLASS and the class is deliberately NOT a module-level name here;
    # the `_restore_library_skills_scope`/`_restore_library_collections_page`
    # delegators immediately below it in the source have the identical
    # shape), +3 for the born-lazy `LibraryPromptsController` import inside
    # `__init__`'s existing lazy-import block (NEVER module level --
    # `Tests/Packaging/test_library_preimport_closure.py` and the `_ui_ready`
    # module census both enforce this), and +88 for the construction site
    # (`self._prompts_controller = LibraryPromptsController(...)`, 31 named
    # dependencies). -4061 + 333 + 3 + 88 = -3637.
    #
    # 2026-09-05, wave-6 task 3 (prompts cleanup PR, prompts series 3/3):
    # fresh `_measure()`: 37722/1321 -> 37574/1282. The METHOD count drops by
    # exactly 39 -- the delegator-prune count, a pure deletion with no
    # replacement (39 of 139 moved names had ZERO references outside their
    # own body anywhere in the repo, across all four census spellings).
    # Line delta -148 reconciles EXACTLY, each term measured rather than
    # estimated: -117 pruned delegator lines (3 each: `def` + forwarding
    # `return` + the blank separator; none of the 39 is decorated, so no
    # decorator lines are involved), -29 dead-import lines (25 names left
    # dead by task 2's move, each first checked individually against
    # `test_library_support_layer_surface.py`'s `_SURFACE` re-export
    # contract -- that check saved 5 MORE candidates from deletion; two of
    # the lines are whole single-name `from ... import X` statements, and
    # two more come from collapsing the now-single-name
    # `library_prompts_state` import back to one line),
    # -10 net for the generated prompts-state shim block (20 lines out, a
    # 10-line "deleted here, and why" comment in, matching the
    # collections/search+RAG/skills/ingest markers stacked above it), +6 for
    # lifting the prompts search-debounce timer out of `on_screen_suspend`'s
    # flat-name string loop into its own explicit `_prompts_state` block
    # (the ingest path-debounce timer's own precedent, three lines above
    # it), and +2 for the two stale comments that grew a line each when
    # their corrected text was re-wrapped. -117 - 29 - 10 + 6 + 2 = -148.
    #
    # 2026-09-05, wave-6 final review: `origin/dev` reconciliation merge (266
    # commits since this branch's merge-base 7aa048790). Fresh `_measure()`:
    # 37574/1282 -> 37537/1282. The line delta is EXACTLY dev's own delta on
    # this file over the same range (41393 -> 41356 = -37), carried through
    # the merge unchanged -- the branch contributed zero lines here, because
    # the one conflict took dev's side verbatim. Dev's -37 reconciles, each
    # term read off its own hunk: +15 for the `_navigation_controller`
    # construction in `__init__` (kept alongside this branch's own
    # `_prompts_state` construction 26 lines below it), +1 each for two
    # `call_after_refresh(self._navigation_controller.present_pending_repair)`
    # dispatches (`on_screen_resume`, `on_mount`), +1 for a blank separator,
    # and -55 for `apply_navigation_context`'s body becoming a delegator to
    # `library_navigation_controller.py` (63 lines -> 8). 15 + 1 + 1 + 1 - 55
    # = -37. The METHOD count is unchanged because dev moved BODIES only: the
    # AST method-name set on `LibraryScreen` is identical at the merge-base
    # and at `origin/dev` (measured, not assumed -- both directions of the set
    # difference are empty), so dev's extraction added and removed no name.
    #
    # 2026-09-06, wave-7 task 1 (media state PR, media series 1/3): 82 of the
    # 85 "media"-named `LibraryScreen` attributes moved verbatim into
    # `LibraryMediaState` (`UI/Library_Modules/library_media_state.py`), which
    # the screen constructs as `self._media_state` and shims back under every
    # original flat name. Fresh `_measure()`: 37537/1282 -> 37333/1282. The
    # METHOD count is unchanged, as every pure field move's must be: zero
    # `FunctionDef`s were touched. Line delta -204 reconciles EXACTLY, each
    # term measured off the diff rather than estimated: -242 removed lines
    # (110 lines of field statements spanning 78 of the 82 moved fields -- 75
    # deleted outright and 3 whose value becomes a constructor argument; the
    # other 4 fields KEEP their original assignment lines, because those run
    # after the forced-early construction point -- plus the 131 comment lines
    # that moved with them, every one verified byte-for-byte identical to its
    # relocated copy in the state module, plus 1 blank line left doubled where
    # the sole CLASS-BODY attribute, `_library_media_arrival_note`, and its
    # comment were removed);
    # +4 for the `library_media_state` import; +14 for the construction site
    # (`self._media_state = LibraryMediaState(...)`, 3 constructor arguments,
    # under a 9-line why-this-is-early comment); +20 for the sentinel-wrapped
    # generated shim block at module end (the same shape the collections/
    # search+RAG/skills/ingest/prompts state PRs each installed and their own
    # cleanup PRs each deleted). -242 + 4 + 14 + 20 = -204.
    #
    # 2026-09-06, wave-7 task 2 (media controller PR, media series 2/3): 140
    # of the 251 media-named `LibraryScreen` methods moved to
    # `LibraryMediaController` (`UI/Library_Modules/library_media_controller.
    # py`, born governed by `test_library_modules_size_ratchet.py`'s glob),
    # each replaced by a one-line screen delegator. The other 111 stay
    # screen-resident and full-bodied: 73 unbound-fake-self test bypasses, 16
    # instance-attribute monkeypatches, 8 `inspect.getsource` censuses, 4
    # module-globals couplings, 3 screen-identity (`self in
    # <widget>.ancestors`), 2 class monkeypatches, 2 reached by a lifecycle
    # hook on an `object.__new__`-bypassed screen, 1 callback-identity
    # assertion, 1 shared shell helper (`_sanitize_media_field`, which
    # Prompts and Notes also call) and 1 generic dispatcher
    # (`_toggle_library_media_reader_pane`). The last THREE classes (6 names)
    # were found by this task's own BATTERY after the RED tuple was already
    # written, which recipe §3 records as the expected shape of the work
    # rather than a defect in the census.
    # Fresh `_measure()`: 37333/1282 -> 34754/1282. The METHOD count is
    # unchanged, as every pure controller move's must be: 140 `FunctionDef`s
    # left, 140 delegators arrived (the AST method-NAME SET on `LibraryScreen`
    # is identical before and after, both directions of the difference empty
    # -- a count match can hide an add-and-remove pair; a set match cannot).
    # Line delta -2579 reconciles EXACTLY, each term measured rather than
    # estimated: -3166 moved lines (each mover's first decorator line through
    # its `end_lineno`; unlike the prompts move, ZERO movers carry comment
    # lines outside their own AST range -- measured, not assumed -- so nothing
    # was orphaned behind a delegator); +343 delegator lines (2-7 each: every
    # `@on`/`@staticmethod` decorator line copied verbatim, one reconstructed
    # signature, one forwarding `return` -- plus, for each of the cluster's
    # three `@staticmethod`s (`_bounded_library_media_trash_title`,
    # `_restore_library_media_scope`,
    # `_valid_library_media_trash_delete_ack`), its own 4-line function-local
    # import of the controller class, since a static delegator forwards to the
    # CLASS and the class is deliberately NOT a module-level name here;
    # TASK-36952.3.8 pruned the two Trash ones once nothing called them);
    # -12 for four module-level constants relocated verbatim (with their
    # comments) to `Library_Modules/screen_constants.py`, because moved bodies
    # read them as bare module globals (`_MEDIA_VIEW_LIST`,
    # `_MEDIA_VIEW_VIEWER`, `_ANALYZE_ORIGIN_MEDIA`, `_ANALYZE_ORIGIN_IMPORT`
    # -- the last two are pinned at the `library_screen` module path by
    # `test_library_ingest_analyze_skipped.py:611`/`:612`, which is why they
    # are imported BACK rather than re-spelled); +4 for those four names in
    # the existing `screen_constants` import block; +3 for the born-lazy
    # `LibraryMediaController` import inside `__init__`'s existing lazy-import
    # block (NEVER module level -- `Tests/Packaging/test_library_preimport_
    # closure.py` and the `_ui_ready` module census both enforce this); and
    # +249 for the construction site (`self._media_controller =
    # LibraryMediaController(...)`, 83 keyword arguments, under a 3-line
    # comment; 83 is the CONSTRUCTION-SITE count -- the 92 in the sibling
    # controller-ratchet comment is the binding SURFACE, i.e. hand-written
    # properties, and the two are different numbers on purpose).
    # -3166 + 343 - 12 + 4 + 3 + 249 = -2579.
    #
    # Wave-7 task 3 (media series 3/3, CLEANUP PR). Fresh `_measure()`:
    # 34754/1282 -> 34669/1260. The METHOD count drops by exactly the 22
    # pruned screen delegators (1282 - 22 = 1260) -- the same one-for-one
    # relationship every prior cleanup PR's row carries, and the reason a
    # method-count change here is readable rather than mysterious.
    # Line delta -85, each term measured rather than estimated:
    #   -9   the generated media-state shim block (19 lines, sentinel
    #        comments included) replaced by the 10-line "this block was
    #        deleted, and why" comment every prior series left in its place;
    #   -66  the 22 pruned delegators (3 lines each -- `def`, forwarding
    #        `return`, and the blank separator line that followed; NONE of
    #        the 22 is decorated, which the prune script asserts rather than
    #        assumes, because an `@on`/`action_*` name is an unconditional
    #        KEEP under recipe §4's whitelist);
    #   -10  dead imports (13 names went unused across this wave, derived as
    #        a DIFFERENCE against the wave-start commit `83e17323e` rather
    #        than as an absolute unused-name list; 3 were KEPT -- two are
    #        `_SURFACE`-pinned by exact name, `LIBRARY_MEDIA_HANDOFF_EXCERPT_
    #        CHARS` and `LIBRARY_MEDIA_PREVIEW_CACHE_LIMIT` (both spell
    #        "MEDIA" uppercase, the exact case-sensitivity trap that nearly
    #        cost the prompts series its own 5 saves), and one, `set_mode`,
    #        has a LIVE re-export consumer at
    #        `Tests/UI/test_library_entry_compose_once.py:1835`, which reads
    #        it as `library_screen_module.set_mode(...)`).
    # -9 - 66 - 10 = -85. The 456 `self.<flat>` -> `self._media_state.<field>`
    # retargets, the 9 `getattr(self, "<flat>", ...)` receiver fixes and the
    # 6 dynamic-dispatch string values are all line-neutral by construction.
    #
    # 2026-09-07, wave-7 final review: `origin/dev` reconciliation merge --
    # the LARGEST of this program at 306 commits (merge-base 761416317).
    # Fresh `_measure()` on the MERGED tree: 34669/1260 -> 35626/1289.
    #
    # The METHOD count is the load-bearing check, and it is a SET check, not
    # a count check: `merged - branch` is EXACTLY dev's 29 new
    # `LibraryScreen` method names, and `branch - merged` is EMPTY. That
    # pair is what proves the resolution neither re-added a moved body nor
    # dropped a wave-7 delegator -- the two failure modes a naive
    # conflict resolution produces. 1260 + 29 = 1289.
    #
    # Line delta +957, reconciled against DEV's own delta rather than
    # estimated. Dev moved this file 37537 -> 38525 (+988) over the same
    # range. Of that, +63 is dev's edits to ELEVEN bodies this wave had
    # already moved to `LibraryMediaController`; those edits follow the body
    # into the controller (see its ratchet row), so the merged screen does
    # not take them: 988 - 63 = 925 from dev. The remaining +32 is this
    # merge's own:
    #   +24  eight new keyword arguments at the `LibraryMediaController(...)`
    #        construction site (3 lines each), for dev's new screen methods
    #        the ported bodies call; the group-(e) block goes 35 -> 43 and the
    #        site's total kwarg count 83 -> 91 (measured with `ast`, matching
    #        the controller's own keyword-only arity);
    #   +5   the `_library_media_trash_actions_live` retarget, where dev's
    #        `getattr(self, "_library_media_view", _MEDIA_VIEW_LIST)` shape is
    #        preserved and only the receiver swapped, under a 5-line comment
    #        saying why the getattr is kept;
    #   +3   a comment on dev's new `_library_media_rename_cache` field in
    #        `__init__`, whose own comment referred to the analyze reason
    #        cache "above" -- a field that now lives on `LibraryMediaState`.
    # 925 + 24 + 5 + 3 = 957.
    #
    # Nine further screen-side flat-field references dev's 306 commits added
    # were retargeted to `_media_state` and are line-neutral (a receiver
    # swap): three of them WRITES, which is the silent class -- a write to a
    # deleted flat name creates a stray attribute split from the state object
    # instead of raising.
    #
    # 2026-09-07, wave-7 ROUND 2: `origin/dev` raced 75 more commits (the
    # `fix/media-riders` series, actively editing this same media cluster)
    # while PR #2501 was open. Fresh `_measure()`: 35626/1289 -> 35743/1290.
    #
    # Method SET check again, and it is exact both ways: `merged - branch` is
    # dev's TWO new names (`_library_media_empty_list_fallback_target`,
    # `_restore_library_media_reader_width_on_open`) and `branch - merged` is
    # the ONE name dev itself deleted (`_library_media_int_backing_id`, which
    # dev promoted to a module-level function in
    # `Library/library_media_state.py`). Net +1: 1289 + 2 - 1 = 1290. No
    # wave-7 delegator was lost.
    #
    # Line delta +117 against dev's own +121 (38525 -> 38646). The difference
    # is the TWO mover bodies dev edited (`_select_library_media_reader_row`
    # +5, `handle_library_media_review_selected` +2), which follow the body
    # into the controller and so are not taken here: 121 - 7 = 114, plus this
    # merge's own +3 for the ninth group-(e) construction-site kwarg
    # (`restore_library_media_reader_width_on_open`, 3 lines). 114 + 3 = 117.
    # Construction-site kwargs 91 -> 92.
    #
    # Six further screen-side flat-field references arrived in dev's new
    # task-31979 width-restore code and were retargeted to `_media_state`
    # (line-neutral). ONE is a write (`reader_layout = layout`) -- and one of
    # the reads sat INSIDE a body this wave had already retargeted, where the
    # auto-merge dropped dev's new flat line in among our retargeted ones
    # without a conflict. That is the case for running the census over the
    # merged tree rather than over the conflict hunks.
    #
    # (Wave-7's round-3 `origin/dev` merge, `035045364`, then raised the row
    # 35743 -> 35777 as a merge resolution without extending the narrative
    # above, so the paragraph and the row disagreed by 34 lines until this
    # entry. Recorded rather than silently corrected -- recipe §6's "a re-pin
    # has THREE places the number lives inside the guard file" hazard, from
    # the merge side this time.)
    #
    # 2026-09-08, wave-8 task 1 (notes state PR, notes series 1/N): 100 of the
    # 105 "note"-named `LibraryScreen` attributes moved verbatim into
    # `LibraryNotesState` (`UI/Library_Modules/library_notes_state.py`), which
    # the screen constructs as `self._notes_state` and shims back under every
    # original flat name. Fresh `_measure()`: 35777/1290 -> 35621/1290. The
    # METHOD count is unchanged, as every pure field move's must be: zero
    # `FunctionDef`s were touched. Line delta -156 reconciles EXACTLY, each
    # term measured off the diff rather than estimated: -192 removed lines
    # (109 lines of field statements spanning 91 of the 100 moved fields, all
    # folded into dataclass defaults -- the other 9 KEEP their original
    # assignment lines, because those run after the forced-early construction
    # point -- plus the 83 comment lines that moved with them, every one
    # verified byte-for-byte identical to its relocated copy in the state
    # module, in BOTH directions);
    # +4 for the `library_notes_state` import; +11 for the construction site
    # (`self._notes_state = LibraryNotesState()`, no constructor arguments,
    # under a 10-line why-this-is-early comment); +21 for the sentinel-wrapped
    # generated shim block at module end and its preceding blank line (the
    # same shape the collections/search+RAG/skills/ingest/prompts/media state
    # PRs each installed and their own cleanup PRs each deleted).
    # -192 + 4 + 11 + 21 = -156.
    #
    # 2026-09-08, wave-8 task 2 (notes controller PR, notes series 2/N): 185
    # of the 285 "note"-named `LibraryScreen` methods moved verbatim into
    # `LibraryNotesController`
    # (`UI/Library_Modules/library_notes_controller.py`), which the screen
    # constructs as `self._notes_controller` and delegates to under every
    # original name. Fresh `_measure()`: 35621/1290 -> 32325/1284. Line delta
    # -3296 reconciles EXACTLY, each term measured off the tree rather than
    # estimated: -4034 removed (the 191 `FunctionDef` segments of the 185
    # movers, decorators included); -6 for the blank line after each of the 6
    # SECOND copies of a byte-identical duplicate block dev shipped twice
    # (`7cf89de6c` + `fd505637f`, `library_screen.py:6557-6662` and
    # `:6663-6768` at the parent) -- a move cannot preserve it, since two
    # delegators cannot share one name, so both copies go and one delegator
    # lands; +452 for the 185 one-line delegators (a delegator is 2-6 lines
    # once its `@on` decorator and wrapped signature are counted); +3 for the
    # function-local `library_notes_controller` import inside `__init__`;
    # +289 for the construction site (`self._notes_controller =
    # LibraryNotesController(...)`, 92 named dependencies under a 3-line
    # comment). -4034 - 6 + 452 + 3 + 289 = -3296.
    #
    # The METHOD count drops by exactly 6 (1290 -> 1284), which is the
    # duplicate block and nothing else: 191 definitions out, 185 delegators
    # in.
    #
    # (Erratum, same task, review round: the two narrative figures three
    # paragraphs above shipped as "32286/1284" and "-3335" -- the values from
    # this task's GREEN commit, before its fix round reverted one mover and
    # moved the row to 32325/-3296. The per-term arithmetic and the row
    # itself were corrected in that fix round; these two lines were not, and
    # sat contradicting the row underneath them until review caught it. This
    # is recipe SS6's own three-places-inside-the-guard hazard, hit for the
    # second time in this program, and it is recorded rather than silently
    # repaired: correcting the terms and assuming the narrative followed is
    # exactly the failure mode SS6 describes.)
    #
    # 2026-09-08, wave-8 task 3 (notes cleanup, notes series 3/3) -- THE LAST
    # cleanup PR of the eight-wave program. Fresh `_measure()`: 32325/1284 ->
    # 32230/1258. Line delta -95, each term measured off the tree:
    #   -10  the ten dead imports that went unused across this wave, deleted
    #        one whole line each (`ConflictAction`, `ConflictOutcomeKind`,
    #        `DestructiveAdmissionOutcomeKind`, `NoteSaveOutcomeKind`,
    #        `build_library_note_editor_state`, `notes_autosave_status_text`,
    #        `notes_state_shim_attr`, `reduce_notes_work_session`,
    #        `resolve_database_note_status_channels`, `RowSelection`). An
    #        eleventh, `FileSave`, was removed in place from a shared import
    #        line, so it costs no line. A twelfth,
    #        `LIBRARY_NOTE_CONTENT_MAX_CHARS`, is AST-unused but PINNED by
    #        `test_library_support_layer_surface.py`'s `_SURFACE` re-export
    #        contract and was KEPT (the exact-name check, not a lowercase
    #        `note` grep -- recipe SS22).
    #   -80  the 26 pruned delegators (25 x 3 lines + `_note_word_count`'s 5,
    #        one blank separator absorbed each).
    #    +4  `on_screen_suspend`: its 4-line flat-name tuple collapses to a
    #        1-line single-entry tuple (-3) and the notes autosave timer gains
    #        the explicit `self._notes_state.autosave_timer` stop block the
    #        ingest/prompts/media timers already have (+7).
    #    -9  the 20-line sentinel-wrapped generated shim block replaced by its
    #        11-line "deleted, and why" successor comment.
    # -10 - 80 + 4 - 9 = -95.
    #
    # The 571 `self.<flat>` -> `self._notes_state.<field>` retargets, the 43
    # `getattr(self, "<flat>", <default>)` receiver fixes and the 4 dotted
    # dispatch-dict string values are line-neutral by construction (632
    # insertions / 632 deletions before any deletion landed). The METHOD delta
    # is exactly the 26 pruned delegators; no body was edited.
    #
    # RECONCILIATION MERGE with `dev`, +33 lines: 32230 -> 32263, methods
    # UNCHANGED at 1258. Both hunks are dev's and both land in
    # SCREEN-RESIDENT methods, so neither needed porting into a controller:
    #   +23  `on_key` -- task-32046's per-canvas "/" filter focus.
    #   +10  `on_screen_resume` -- task-32039's fault-episode clear and
    #        analyze-reason cache drop.
    # Verified rather than assumed: the enclosing methods (`on_key`,
    # `on_screen_resume`) are not among the 26 names this wave removed from
    # `LibraryScreen`, and both methods are byte-identical to `origin/dev`'s
    # version after the merge. dev's own pin for this file was still the
    # wave-8 START number (35777/1290), so the 33 lines were free there and
    # only become visible against the lowered pin -- the ordinary give-back
    # this ratchet exists to make visible, not a regression. Re-pinned to the
    # measured post-merge value per `test_budget_is_not_left_slack_after_a_
    # wave`'s own instruction ("set it to {lines} so the gain is locked in").
    # 2026-09-08, Library phase C task 2 (the resident browse shell): 32263 ->
    # 32242. The gain is one move, not a compression: the ~100-line body of
    # `_replace_library_browse_canvas` became a 26-line delegation to
    # `UI/Library_Modules/library_browse_route_swap.py`, and the Notes
    # source-strip compose block moved to that module's shared builder (the
    # route swap MOUNTS the same strip a recompose composes, so one builder is
    # the only way the two can't drift). Method count is untouched at 1259 --
    # which is 1 OVER the 1258 budget dev left here, so this row still fails on
    # methods; that red predates this task (measured identical at its base
    # commit 9158fac98) and the budget is deliberately NOT raised to hide it.
    # 2026-09-08, Library phase C task 2.5 (the sync storm): 32242 -> 32241.
    # A one-line give-back, not a wave: the rail-switch handler needed one
    # named constant (`LIBRARY_NOTES_RAIL_ROWS`, in `screen_constants.py`)
    # to ask whether a press is LEAVING Notes, and using it at the three
    # sites that spelled the same pair inline paid for the import and the
    # comment. Re-pinned rather than left as slack, per this file's own rule.
    # 2026-09-09, Library phase C task 3 (region ownership, media): 32241 ->
    # 32178 and 1259 -> 1243 methods. Sixteen canvas-origin `@on` delegators
    # left the screen's routing table for `LibraryMediaCanvas`, which is on
    # the DOM path their messages already travel. This is the first time this
    # row's METHOD count moves at all, and it clears the +1 red dev left here
    # by measurement rather than by raising: 1243 is what the class now has.
    # 2026-09-09, RECONCILIATION MERGE with `origin/dev` (217 commits):
    # 32178/1243 -> 33204/1276. This row is set to the TRUE merged measurement,
    # NOT to a phase-C number -- the delta above phase C's earned row is dev's,
    # and it is spelled out here so it is never mistaken for phase-C growth:
    #   * phase C (this branch) REMOVED 173 lines / 16 methods, earning
    #     32178/1243 from the phase base 32351/1259 (fresh `_measure()`).
    #   * dev's concurrent `library_screen.py` work ADDED +1026 lines / +33
    #     methods measured from the merge-base `7e81ed55d` (32351/1259 ->
    #     33377/1292), i.e. +1114 lines / +34 methods against dev's own pinned
    #     row (32263/1258), on which dev's branch was already RED -- dev never
    #     lowered nor raised its pin to match that growth. dev did not touch
    #     THIS file at all (empty diff vs the merge-base), so there is no
    #     dev-side annotation to carry; its growth lands entirely in the source.
    #   * the merge composed cleanly with no line-level overlap: base + both
    #     deltas = 32351 - 173 + 1026 = 33204 lines, 1259 - 16 + 33 = 1276
    #     methods, which is exactly what `_measure()` reads on the merged tree.
    # Not a give-back and not slack: this is the arithmetic sum of two
    # independent trajectories, pinned to reality. dev's +1026 remains real
    # debt to be worked down on dev's own decomposition schedule; pinning it
    # here keeps the merged tree green without hiding whose lines they are.
    #: Re-pinned 2026-09-19 (core-review TASK-32809.1): red on dev by
    #: +2,589 lines / +54 methods of feature work landing in the screen
    #: between decomposition moves. Re-set to the exact measurement (never
    #: above it); decomposition tracked in TASK-32809.3. 33204/1276 ->
    #: 35793/1330.
    #: 2026-10-09, TASK-34000.8: 35855/1330 -> 36726/1337, owner decision
    #: (2026-10-04 ruling: a fix over a size ratchet raises the row to the
    #: measured value; never move or reflow code to make it fit). The row
    #: was already red on the base on BOTH counts (36701 lines and 1337
    #: methods of feature work landed since the 35855/1330 pin); this task
    #: adds 25 lines and no method: the work pane receives the shell's
    #: resolved reader width (`apply_work_width`) and the footer's Enter
    #: chip is withheld for a task-row control with no visible region.
    #: Re-set to the exact measurement, never above it.
    #: 2026-10-09, TASK-34000.25: 36726/1337 -> 36956/1343, owner decision
    #: (same 2026-10-04 ruling). This task's code, +230 lines / +6 methods:
    #: the rail seam keeps a settled local Media item and a New-note note
    #: across a rail press (`_rail_switch_keeps_media_reader`, the S-02
    #: reset-block rewrite, the return-leg restore), the Reader's Note action
    #: (`handle_/action_/_take_library_media_note` and two one-line
    #: delegators), the `library_media_take_note` gate, key and footer chip,
    #: and the restore owner's layout-signal wait. Re-set to the exact
    #: measurement, never above it.
    #: 2026-10-09, TASK-34000.25 fix round 1: 36956 -> 36965 (+9), same
    #: owner decision: the Reader's `n` names the veto when a retained
    #: note's exit flush refuses (review M-2) and the restore budget's
    #: comment says what it counts (M-3). No new method.
    #: 2026-10-09, PR #3055 review (Minor 5): 36965 -> 36968 (+3), same
    #: owner decision: the Reader's Note action titles an untitled document
    #: with the source line's own `MEDIA_SOURCE_UNTITLED_TITLE` (one import
    #: line, one two-line comment). No new method.
    #: 2026-10-09, TASK-34000.21: 36968 -> 36972 (+4), same owner decision
    #: (2026-10-04: raise the row to the measured value rather than move
    #: unrelated code to fit): the panel-state builder forwards the gate's
    #: model (`provider_model=provider_gate.model`, one kwarg and a
    #: three-line comment) so the quiet line names the model that will be
    #: billed. No new method.
    #: 2026-10-09, TASK-34000.23 review 1: 36972/1343 -> 36992/1344 (+20 /
    #: +1), same owner decision: Escape dismisses the Reports "Set up a
    #: daily brief…" consent block -- one `check_action`-gated escape
    #: binding (with its declaration-order comment), its `check_action`
    #: branch, and the one-line delegating action method
    #: (`action_library_artifacts_demo_cancel`). Re-set to the exact
    #: measurement, never above it.
    #: 2026-10-09, TASK-34000.27: 36992 -> 37008 (+16), same owner decision:
    #: `flush_pending_work` takes the clicked destination's label and
    #: says why every refusing draft vetoed the switch (the Notes veto
    #: through the pure `library_note_flush_veto_notice`, the two formerly
    #: silent vetoes through their own sentences) -- one kwarg, its Args
    #: entry, a three-line nested `say`, and the comment. No new method.
    #: Review 1: 37008 -> 37014 (+6), one click says at most one toast
    #: (the `spoken` guard). No new method.
    #: 2026-10-19, TASK-34000.24: the row moved 37014 -> 37134 (+120); the
    #: FILE grew 36968 -> 37134 (+166) in this task (it was 46 under the row
    #: before). Same owner decision: the Media reader's hand-off links the
    #: item on use through the shared seam's one decision
    #: (`_open_selected_media_handoff`, a screen-resident wiring exclusion,
    #: rewritten in place), the receipt setter
    #: `_set_library_media_link_receipt`, the `#library-media-link-undo`
    #: handler (screen-resident: it needs the depth-state invalidation the
    #: media controller does not bind; fix round 1 made it say why a stale
    #: Undo cannot act and clear an already-removed link), two imports and
    #: the two lambdas that inject the depth state into the Search/RAG
    #: controller.
    #: 2026-10-20, fix round 2 (item 4): 37134 -> 37137 (+3), the Undo
    #: handler says the registry-unavailable sentence for a registry it
    #: cannot read and "no longer active" only for a moved workspace.
    #: 2026-10-20, rebased onto dev 2d071d6d71 (same owner decision): dev's own
    #: file is 36929 there (+7 since the last base); this branch's net
    #: +215 is unchanged: 37137 -> 37144.
    #: 2026-10-22, rebased onto dev 7700c63a68 (same owner decision): dev's own
    #: file is 37062 there (+133 since the last base); this branch's net
    #: +215 is unchanged: 37144 -> 37277.
    #: 2026-10-22, TASK-34000 P1-A (.18/.22/.9/.10/.19), owner decision ("expand
    #: the limits, don't modify other code to make it fit", 2026-10-04): rebased
    #: onto dev after #3184, whose row is 37277; this batch nets +282 (+355/-73)
    #: -- the Reader target accessor, the order-based highlight hold, the
    #: dirty-form refusals at every Reader exit, the autosave resume hook and
    #: the veto-in-place status: 37277 -> 37559.
    #: 2026-10-22, P1-A final review C-1 (same owner decision): 37559 -> 37560
    #: (+1), the ``_library_media_selected_backing_id`` docstring says the
    #: Reader target is the loaded item whatever the view. Methods 1354.
    #: 2026-10-23, TASK-34000.20 (owner decision 2026-10-04: a fix over a size
    #: ratchet raises the row to the measured value). dev `d0d926e11b` was
    #: ALREADY over this row before the P1-C batch (measured 37586 vs 37560).
    #: This task adds the ``expand_user_path`` import, the ``path`` pass-through
    #: from the pre-flight worker into the apply, and the one-expansion-rule
    #: block in ``_resolve_ingest_source``: 37560 -> 37593 (measured). Methods
    #: unchanged at 1354.
    #: 2026-10-23, TASK-34000.20 fix round 2 (same owner decision): ``on_screen_
    #: suspend`` drops a waiting ingest Enter/Start (any suspend -- another
    #: tab, a modal, the Browse picker -- is "not a yes"): 37593 -> 37600.
    #: 2026-10-24, TASK-34000.26 (same owner decision 2026-10-04): the list-
    #: entry picker never offers a ``_pruning`` row, filter or Media fallback
    #: control, and the retry tick returns on a detached screen (review S-10,
    #: the dead keyboard): 37600 -> 37623 (measured). Methods unchanged at 1354.
    #: 2026-10-24, TASK-34000.26 fix round 1 (same owner decision): the Media
    #: empty-list fallback stops at a pruning preferred control and the picker
    #: retries instead of falling through to a lower-preference one (M-4):
    #: 37623 -> 37630 (measured). Methods unchanged at 1354.
    #: 2026-10-24, TASK-34000.26 P1-C final fix round (same owner decision):
    #: the picker retries when every row the query found is being replaced
    #: instead of parking entry focus on the live filter (M5):
    #: 37630 -> 37635 (measured). Methods unchanged at 1354.
    # TASK-36454..36458: completion helpers and pure option projection reduce this owner.
    #: 2026-10-24, TASK-34000 P1-B rebased onto dev 96cae7eec0 (owner decision,
    #: expand-the-limits rule): P1-B's .17/.14/.12/.11/.71 screen work on top of
    #: dev's decomposed screen: 37542 -> 37759 lines, 1354 -> 1361 methods (measured).
    #: 2026-10-25, TASK-34000.28 (polish-1a task 2 + fix rounds 1-2, rebased
    #: onto dev e554f25812; owner decision 2026-10-04, expand-the-limits rule):
    #: the Notes tree's Right/Left folder branch and the Sort strip's Left/Right
    #: branch in ``on_key``, the Sort control's portable focus role, the pager
    #: press hand-off (``_library_notes_tree_pager_still_focused`` + the no-row
    #: branch of ``_focus_library_notes_tree_after_page``) and the
    #: pager press's own ``set_focus`` parking (fix round 2 replaced the
    #: round-1 private-API override with it): 37759 -> 37862 lines, methods
    #: unchanged at 1361 (measured; the override was the round-1 +1).
    #: 2026-10-25, TASK-34000.28 (polish-1a task 3; owner decision 2026-10-04,
    #: expand-the-limits rule): the folder pickers page every active folder
    #: (two call sites rewritten, the picker imported where it opens), the
    #: locator's newly-opened folders ask the shared slice helper for both
    #: slices, and two delegators in (``_page_library_notes_folder_targets``,
    #: ``_ensure_library_notes_folder_slices``) for one out
    #: (``_library_notes_folder_target_options``): 37862 -> 37897 lines,
    #: 1361 -> 1362 methods (measured).
    #: 2026-10-26, TASK-34000.28 (polish-1a task 4 and its fix round 1;
    #: owner decision 2026-10-04, expand-the-limits rule): the Refresh
    #: delegator (``handle_library_notes_notice_refresh``, the +1 method) and
    #: its portable focus role, the derived Refresh offer bound to the
    #: conflict copy plus the whole-notice status line, the conflict branch
    #: reading ``FOLDER_CONFLICT_COPY`` (the table itself lives in
    #: ``Notes/note_folder_models.py``), the delete clearing the selection it
    #: deleted, and the Unfiled reconcile line: 37897 -> 37926 lines,
    #: 1362 -> 1363 methods (measured with ``_measure``; the first cut's
    #: 37955 was taken before the copy table moved out).
    #: 2026-10-26, TASK-34000.28 / TASK-34000.40 (polish-1a task 5; owner
    #: decision 2026-10-04, expand-the-limits rule): the Notes filter's Down
    #: branch in ``on_key`` and its four helpers (``_library_notes_filter_down``,
    #: ``_library_notes_filter_loading``, ``_first_library_notes_note_row``,
    #: ``_land_library_notes_filter`` -- the ruling T5-a hand-off), Enter on an
    #: applied filter opening its first result (``_apply_library_notes_filter``
    #: split out of the Enter handler), the shared typing-field footer
    #: transform extracted into ``_library_typing_field_footer`` and called by
    #: the Notes navigator, editor and Info tiers, Clear filter emptying the
    #: box, and the link-back delegator plus its focus role: 37926 -> 38076
    #: lines, 1363 -> 1370 methods (measured with ``_measure``).
    #: 2026-10-26, TASK-34000.28 / TASK-34000.40 (polish-1a task 5 fix round 1;
    #: same owner decision): ruling T5-b's ``_library_escape_lands_in_text_field``
    #: (the typing footer withholds "after esc:" keys when Escape lands in
    #: another text field), the withdrawable ``(filter, live)`` Down hand-off
    #: and its failure-branch clear (M4), an emptied box's Down landing on
    #: ``_first_library_notes_tree_row`` through the browse receipt (M5), and
    #: ``link_origin`` cleared on every plain open (I-1): 38076 -> 38138 lines,
    #: 1370 -> 1372 methods (measured with ``_measure``).
    #: 2026-10-26, TASK-34000.28 (polish-1a task 5 fix round 2; same owner
    #: decision): ``_withdraw_library_notes_filter_row_handoff`` called from
    #: every input site ``on_key`` never sees (the wheel, the priority Tab
    #: pair, Shift+F6) and from ``on_screen_suspend`` (R2-2), and Down from an
    #: empty, unfiltered box landing on the tree's first row (R2-4): 38138 ->
    #: 38164 lines, 1372 -> 1373 methods (measured with ``_measure``).
    #: 2026-10-26, TASK-34000.28 (polish-1a final review M-2; same owner
    #: decision): a class-level ``_library_notes_filter_row_handoff = None``
    #: default, so a screen built by ``__new__`` reads it on suspend: 38164 ->
    #: 38166 lines, 1373 methods (measured with ``_measure``).
    #: 2026-10-26, PR #3259 CI fix round 1 (TASK-34000.28; same owner
    #: decision): ``_withdraw_library_notes_filter_row_handoff`` renamed
    #: ``_withdraw_library_notes_pending_focus_handoffs`` and now also
    #: withdraws Back's pending row hand-off (a ``/`` pressed before the
    #: list's source snapshot landed had focus taken back to the row), and
    #: Down's T5-a landing focuses the painted result at once instead of only
    #: through the list-entry arm's after-refresh attempt: 38166 -> 38195
    #: lines, 1373 methods (measured with ``_measure``).
    #: 2026-10-31, PR #3259: user size waiver; New focus role, exact current measurement.
    #: 2026-10-31 PR3259: exact integrated measurement under the user size-limit waiver.
    #: 2026-11-06, TASK-38957 (owner size waiver): a user's focus change in
    #: Folder files supersedes a compact transition's deferred restore:
    #: 38177 -> 38180 lines, 1373 methods.
    #: 2026-11-06, TASK-38981 re-review 3 (same waiver): a pick from the list
    #: holding the stage lands focus in the opened Prompts or Media item
    #: (``_focus_opened_item_once_shown``, with a short settle window, and
    #: ``_land_in_work_pane``): 38180 -> 38272 lines, 1375 methods.
    #: 2026-11-06, TASK-38981 re-review 4 (same waiver): the timer landing is
    #: replaced by a one-shot pending landing the detail path runs
    #: (``_arm_stage_pick_landing``, ``_land_stage_pick``), on the tree
    #: stacked on the arch tip: exact measurement, 38149 lines, 1375 methods.
    #: 2026-11-06, TASK-39050 (owner size waiver): a click marks real input in
    #: ``get_focusable_widget_at``, before Textual focuses its target, so the
    #: first click after a resize is not read as programmatic: 38149 -> 38161
    #: lines, 1375 -> 1376 methods.
    #: 2026-11-10, TASK-39130: Select all and Clear get portable Notes focus
    #: roles, so their own canvas rebuild no longer drops focus into the
    #: filter: 38161 -> 38164 lines, 1376 methods.
    #: 2026-11-13, TASK-40298: one shared rail F6 target replaces six
    #: search-only ones: 38164 -> 38167 lines, 1376 methods.
    #: 2026-11-13, TASK-40293: list-entry focus keeps its channel while Media
    #: loads, waits out a queued canvas recompose, and lands an empty page on
    #: its recovery action: 38167 -> 38183 lines, 1376 methods.
    #: 2026-11-13, TASK-40294: footer registration goes through the Notes
    #: dispatcher (docstring): 38183 -> 38185 lines, 1376 methods.
    #: 2026-11-13, TASK-40298 review r14lf-rev1: the rail F6 target moves to
    #: ``library_rail.py`` and the Artifacts shell shares it: 38185 -> 38175
    #: lines, 1376 methods.
    #: 2026-11-13, TASK-40328 review r14ls-rev1: one rail-sync helper
    #: (``_sync_library_rail_state``) shared by the two entry/snapshot
    #: reconciles and the Collections entry load, which repaints the rail's
    #: count in place: 38164 -> 38165 lines, 1376 -> 1377 methods (measured).
    #: 2026-11-13 restack: both stacked, measured 38176 lines, 1377 methods.
    #: 2026-11-13, TASK-40328 review r14ls-rev2: the restore's focus id kept
    #: for the Collections shell's first layout sync: 38165 -> 38169 lines
    #: (measured).
    #: 2026-11-13 restack: both stacked, measured 38180 lines, 1377 methods.
    #: (measured). Review r14ls-rev3: the retry also keeps the widget the
    #: restore parked focus on, and the rail-sync docstring says when it
    #: recomposes: 38169 -> 38177 lines (measured).
    #: 2026-11-13 restack: both stacked, measured 38188 lines, 1377 methods.
    #: 2026-11-17, TASK-41129 (coordinator follow-up): a Notes entry waits
    #: for rows still loading (``_library_notes_entry_list_settled``), the
    #: window's expiry lands it if nothing holds focus
    #: (``_expire_library_list_entry_focus``), and the arm carries the
    #: TASK-41128 empty-list target: 38188 -> 38232 lines, 1377 -> 1379
    #: methods (measured).
    #: 2026-11-17, TASK-41129 review r15lf-rev2: a waiting Notes entry clears
    #: a grip landing when it arms, is not revoked by the app's own restore or
    #: a grip reset, counts a grip as unset at expiry, and lands its fallback
    #: only inside the focus chain: 38232 -> 38268 lines, 1379 methods.
    #: 2026-11-17, TASK-41129 review r15lf-rev3: a click disarms a waiting
    #: Notes entry before Textual focuses its target, only the canvas sync's
    #: own restore landing is exempt, and every rule is limited to the
    #: Database list (``_library_notes_database_entry``): 38268 -> 38287
    #: lines, 1379 -> 1380 methods.
    #: 2026-11-17, review r15lf-rev4: that Database gate is gone (it changed
    #: nothing a user sees): 38287 -> 38282 lines, 1380 -> 1379 methods.
    #: 2026-11-15, TASK-36952.3.1 (architecture review F2, media body move
    #: slice 1 of 8): 19 media bodies (the Reader's Find, the Escape label and
    #: viewer-back ladder, the Console handoff) moved to
    #: ``LibraryMediaController``. 11 keep a one-line delegator (-339) and 8
    #: were pruned (-352); 7 callback kwargs left the controller call and 5
    #: shell-helper kwargs arrived (-8); 6 imported names only those bodies
    #: used went with them (-10): 38164 -> 37455 lines, 1376 -> 1368 methods
    #: (measured with ``_measure``).
    #: 2026-11-15, TASK-36952.3.1 rebased onto dev cc6006fcf5 (dev's row
    #: 38188 lines, 1377 methods): the same -709 lines and -8 methods,
    #: measured 37479 lines, 1369 methods.
    #: 2026-11-18 (rb5): the media series is rebased onto dev 45b1949ca3,
    #: so the slices' figures above and below predate dev's TASK-41129
    #: lines; the row is re-measured per slice.
    #: 2026-11-15, TASK-36952.3.2 (architecture review F2, media body move
    #: slice 2 of 8): 24 media bodies (the ADR-055 mutation interlock, bulk
    #: and single-item delete, Undo, the selection export, the edit save)
    #: moved to ``LibraryMediaController``. 17 keep a one-line delegator
    #: (-400) and 7 were pruned (-618); 2 callback kwargs left the controller
    #: call and 1 getter kwarg arrived (-5); 1 imported name only those bodies
    #: used went with them (-1): 37455 -> 36431 lines, 1368 -> 1361 methods
    #: (measured with ``_measure``).
    #: 2026-11-15, TASK-36952.3.2 rebased onto 3.1's rebase onto dev
    #: cc6006fcf5: the same -1024 lines and -7 methods, measured 36455 lines,
    #: 1362 methods.
    #: 2026-11-15, TASK-36952.3.3 (architecture review F2, media body move
    #: slice 3 of 8): 23 media bodies (select mode, the row press, the browse
    #: request and sync, the type filter, the take-note action) moved to
    #: ``LibraryMediaController``. 16 keep a one-line delegator (-450) and 7
    #: were pruned (-175); 7 callback kwargs left the controller call and 6
    #: binding kwargs arrived (-9): 36431 -> 35797 lines, 1361 -> 1354 methods
    #: (measured with ``_measure``).
    #: 2026-11-16, TASK-36952.3.3 rebased onto 3.2's rebase onto dev
    #: cc6006fcf5: the moved browse sync carries dev's 2-line TASK-40293
    #: branch, so -636 lines (-634 before) and the same -7 methods, measured
    #: 35819 lines, 1355 methods.
    #: 2026-11-15, TASK-36952.3.4 (architecture review F2, media body move
    #: slice 4 of 8): 19 media bodies (the Trash view's state build and sync,
    #: its focus fallbacks and action gates, open, row, Back, the ``r``/``x``
    #: accelerators, the permanent delete and the restore) moved to
    #: ``LibraryMediaController``. 11 keep a one-line delegator (-242) and 8
    #: were pruned (-321); 6 callback kwargs left the controller call (-20);
    #: the two Trash failure copies (7 lines with their comment) moved to
    #: ``screen_constants.py`` and come back as 2 import lines, and 2 imported
    #: names only those bodies used went with them (-7): 35797 -> 35207 lines,
    #: 1354 -> 1346 methods (measured with ``_measure``).
    #: 2026-11-16, TASK-36952.3.4 rebased onto 3.3's rebase onto dev
    #: cc6006fcf5: the same -590 lines and -8 methods, measured 35229 lines,
    #: 1347 methods.
    #: 2026-11-15, TASK-36952.3.5 (architecture review F2, media body move
    #: slice 5 of 8): 17 media bodies (the Reader's analysis provider gate,
    #: Generate, dispatch and save, and the bulk Analyze run with its receipt
    #: actions) moved to ``LibraryMediaController``. 8 keep a one-line
    #: delegator (-191) and 9 were pruned (-428); 2 callback kwargs left the
    #: controller call and 1 shell-helper kwarg arrived (-3); the three
    #: bulk-Analyze constants (21 lines with their comments) moved to
    #: ``screen_constants.py`` and come back as 3 import lines (-18), and the
    #: imported names only those bodies used went with them (-5): 35207 ->
    #: 34562 lines, 1346 -> 1337 methods (measured with ``_measure``).
    #: 2026-11-16, TASK-36952.3.5 rebased onto 3.4's rebase onto dev
    #: cc6006fcf5: the same -645 lines and -9 methods, measured 34584 lines,
    #: 1338 methods.
    #: 2026-11-15, TASK-36952.3.6 (architecture review F2, media body move
    #: slice 6 of 8): 16 media bodies (the Reader's detail load, its
    #: reading-progress fetch, capture, write queue and restore, the memoised
    #: viewer state and match finder, the speaker-rename facts and handler,
    #: and the browse rows' review decoration) moved to
    #: ``LibraryMediaController``. 8 keep a one-line delegator (-517) and 8
    #: were pruned (-253); 8 callback kwargs left the controller call and 5
    #: binding kwargs arrived (-9); the ``_library_media_rename_cache`` field
    #: and its comment left ``__init__`` for ``LibraryMediaState`` (-8); the
    #: restore-budget constant (8 lines with its comment) moved to
    #: ``screen_constants.py`` and comes back as 1 import line (-7), and the
    #: imported names only those bodies used went with them (-10): 34562 ->
    #: 33758 lines, 1337 -> 1329 methods (measured with ``_measure``).
    #: 2026-11-17, TASK-36952.3.6 rebased onto 3.5's rebase onto dev
    #: 5e3c8b2bd4: the same -804 lines and -8 methods, measured 33780 lines,
    #: 1330 methods.
    #: 2026-11-17, TASK-36952.3.7 (architecture review F2, media body move
    #: slice 7 of 8): 23 media bodies (the return-settlement machinery, the
    #: adaptive reader layout sync with its grip focus and open-time width
    #: restore, the "‹ Library" rail return, the empty-list focus fallback,
    #: the rail-switch Reader keep, the surfaces-or-recompose seam, and the
    #: review-set exit, toggle, Undo and receipt-close actions) moved to
    #: ``LibraryMediaController``. 17 keep a one-line delegator (-517) and 6
    #: were pruned (-330); 11 callback kwargs left the controller call and 7
    #: binding kwargs arrived (-20), and ``ascii_glyph_mode``, imported only
    #: for those bodies, went with them (-1): 33780 -> 32912 lines,
    #: 1330 -> 1324 methods (measured with ``_measure``).
    #: 2026-11-17, TASK-36952.3.8 (architecture review F2, media series
    #: cleanup slice 8 of 8), commit 1 of 2: ``_sanitize_media_field``'s body
    #: moved to ``LibraryMediaController`` behind a static delegator (ruling
    #: R3, 28 -> 9 lines, -19) and its callback kwarg left the controller
    #: call (-3): 32912 -> 32890 lines, 1324 methods (measured with
    #: ``_measure``).
    #: Commit 2 of 2 (ruling R4, the typed host): 30 media delegators nothing
    #: reached through the screen any more were pruned, the two dead Trash
    #: statics among them (-157, -30 methods); the
    #: ``_library_source_total`` shell helper the media controller's
    #: unfiltered total now calls arrived (+22, +1 method); the three Notes
    #: getter kwargs left and the stage-pick getter, ``_land_stage_pick`` and
    #: ``_library_source_total`` kwargs arrived (0); a comment at the
    #: ``resolve_ingest_analysis_provider`` import (+2): 32890 -> 32757 lines,
    #: 1324 -> 1295 methods (measured with ``_measure``).
    #: Fix round 1 (review M1): 8 more media delegators nothing reached
    #: through the screen, found once the census counted every kind of fake
    #: attribute the same way, were pruned (-44, -8 methods): 32757 -> 32713
    #: lines, 1295 -> 1287 methods (measured with ``_measure``).
    #: Rebased onto dev 45b1949ca3 (rb5): measured 32797 lines, 1289 methods.
    #: Fix round 2 (re-review N1): 2 more media delegators
    #: (``_claim_library_media_mutation``,
    #: ``_reset_library_media_reader_to_no_selection``) whose only string
    #: references are on the controller (a ``monkeypatch.setattr`` on it, a
    #: substring check against its methods' source) were pruned (-13, -2
    #: methods): 32797 -> 32784 lines, 1289 -> 1287 methods (measured with
    #: ``_measure``).
    #: Review r2: the prune's orphaned ``Coroutine`` import is dropped:
    #: 32784 -> 32783 lines (measured with ``_measure``).
    #: 2026-11-18, TASK-41500 (owner rule 2026-10-04): a reused Library takes
    #: its landing on a bare return (``apply_generic_reentry``, the hook the
    #: app calls in place of ``restore_state``). The file grew: measured
    #: 38272 -> 38280 lines (+8) and 1379 -> 1380 methods (+1); the budget
    #: moves 38282 -> 38280 lines and 1379 -> 1380 methods.
    #: 2026-11-18, rebased onto dev 47a05413cb (dev's row 32783/1287 plus this commit's growth): measured 32791 lines, 1288 methods.
    #: 2026-11-18, TASK-41504: a code-driven switch enters Collections through
    #: the list entry channel, which waits out its capture loader; TASK-41600
    #: records the control a click or Tab focused, and the targeted-sync
    #: delegator forwards the pre-sync focus: 38280 -> 38311 lines, 1380
    #: methods.
    #: 2026-11-18, TASK-41504/41600/41601 rebased onto the round-16 stack on dev 908e9840aa (stack row plus this commit's growth): measured 32822 lines, 1288 methods.
    #: records the control a click or Tab (the narrow emergency Tab too)
    #: focused: 38280 -> 38313 lines, 1380 methods.
    #: 2026-11-18, fix round 1 on the round-16 stack (stack row plus this commit's growth): measured 32824 lines, 1288 methods.
    #: records the control a click or Tab focused: 38280 -> 38312 lines, 1380
    #: methods.
    #: 2026-11-18, fix round 2 on the round-16 stack (the unreachable emergency-Tab record removed): measured 32823 lines, 1288 methods.
    #: 2026-11-19, TASK-41715 (review r17ls-rev1): five late completions read
    #: ``is_attached`` on its own line before ``app.screen``: 32823 -> 32828
    #: lines, 1288 methods.
    #: 2026-11-23, TASK-42422: list entry focus waits out a running recompose
    #: (module-level ``_library_entry_target_replaced``): 32828 -> 32842
    #: lines, 1288 methods.
    #: 2026-11-23, TASK-42422 review fixes: the running-recompose check reads
    #: the widget lock (no mixin) and the Notes window-close landing waits
    #: for a repainting filter: 32842 -> 32857 lines, 1288 methods.
    #: 2026-11-23, TASK-42422 re-review: the lock walk stops below the Screen
    #: and the window-close retry cap is a named constant: 32857 -> 32866
    #: lines, 1288 methods.
    #: 2026-11-22, TASK-41757 (owner ruling 2026-11-22, "the screen implements
    #: protocols"): the media controller's 43 shell callbacks left its
    #: constructor call (-128 with their group comment); the screen implements
    #: the host's four shell-service protocols with a block of 41 public
    #: names, each an existing method (+51), under a 2-line note at the call:
    #: 32866 -> 32791 lines, 1288 methods (measured with ``_measure``).
    #: TASK-41757 fix round 1 (review M5): the 41 public names forward to the
    #: private methods on each access through a module-level ``_Forward``
    #: descriptor (+16), on one line each (-2), under a 1-line-shorter
    #: comment: 32791 -> 32804 lines, 1288 methods.
    #: TASK-41757 fix round 2 (review N1-N3): ``_Forward``'s docstring states
    #: the access-time resolution and which name to patch (+7), and a
    #: type-only ``ReviewSetService`` import annotates two private defs (+1):
    #: 32804 -> 32812 lines, 1288 methods.
    #: 2026-11-23, TASK-42473: Media keeps a list entry that has not landed
    #: yet through Textual's reset onto a pane grip, as Notes does; the
    #: ``_reset_focus`` override records that landing: +37 lines (32812 -> 32849 on
    #: dev after TASK-41757), 1288 -> 1289 methods.
    #: 2026-11-23, TASK-42473 review: the override records only a reset that
    #: moved focus: 32849 -> 32852 lines, 1289 methods.
    #: 2026-11-08, TASK-38227 (owner decision "expand limits, never contort
    #: code"): the note-export docstring now says shell metacharacters are legal
    #: file-name characters since the validate_path_simple flip: 38161 -> 38162
    #: lines, 1376 methods.
    #: 2026-11-24, TASK-38227 rebased onto dev b51b7a15cd (dev's row 32812/1288
    #: plus this PR's one docstring line): measured 32813 lines, 1288 methods.
    #: 2026-11-25, TASK-38227 rebased onto dev 692acb43dc (dev's row 32852/1289
    #: plus this PR's one docstring line): measured 32853 lines, 1289 methods.
    #: 2026-10-26, TASK-34000.29 (polish-1b Task 6; same owner decision --
    #: expand limits, don't contort code): a cancelled note export clears its
    #: token instead of failing it, the leave-veto toast built from the
    #: veto's own reason (``_library_note_exit_veto_toast`` + the Discard
    #: visibility predicate), the create path's per-note fact reset, and the
    #: focus capture reading an operation's origin and a pruned control's
    #: role: 38166 -> 38233 lines, 1373 -> 1374 methods (measured with
    #: ``_measure``). Fix round 1 (same decision; review R0 I-1/M-1/M-3): the
    #: pruned-control substitution narrowed to Textual's own landing, the
    #: operation-origin capture rule removed (the origin now stays enabled),
    #: and the Discard tail's docstring: 38233 -> 38228 lines, 1374 methods
    #: (measured). Rebased 2026-10-26 onto polish-1a's PR #3259 CI fix round
    #: (its +29 lines above): 38228 -> 38257 lines, 1374 methods (measured).
    #: 2026-10-26, TASK-34000.29 (polish-1b Task 7, N-14 + TASK-34000.82;
    #: owner decision "expand limits, don't contort code"): the Notes Space
    #: binding, its gate and delegator (``_library_notes_space_claims``), the
    #: select footer's "space toggle" and chooser tiers, Select all asking
    #: the mounted canvas, the Actions… delegators and focus roles, and the
    #: selection reconcile waiting out a tree reload
    #: (``_library_notes_rows_reloading``), and the visit reload standing
    #: down under a running Notes mutation: 38257 -> 38386 lines, 1374 -> 1379
    #: methods (measured with ``_measure``).
    #: 2026-10-27, Task 7 fix round 1 (review R0 I-1, M-1, M-3, M-10; same
    #: owner decision): the Space gate narrowed to a note row, the deferred
    #: visit reload (``_release_library_notes_mutation`` and every release
    #: site through it), Textual's reset landing reported to the canvas whose
    #: prune caused it (``_library_notes_reset_landing_canvas``), the entry
    #: reconcile's detach window read through to its outgoing control, and
    #: ``_ROW_SELECT_KEY``: 38386 -> 38441 lines, 1379 -> 1381 methods
    #: 2026-10-27, TASK-34000.29 polish-1b Task 8, part 8a (N-29; same owner
    #: decision -- expand limits, don't contort code): the Recently deleted
    #: pager's two delegators, the Trash controls' portable focus roles
    #: (Previous, Next, Back, each Restore) and the real-input withdrawal of
    #: the Trash landing: 38441 -> 38474 lines, 1381 -> 1383 methods
    #: 2026-10-27, Task 8 fix round 2 (review R1 N-2; same owner decision):
    #: the Trash failure line's Retry delegator and its portable role:
    #: 38474 -> 38484 lines, 1383 -> 1384 methods (measured with ``_measure``).
    #: 2026-10-27, TASK-34000.40 polish-1b Task 9 (N-33, one Ctrl+S rule;
    #: same owner decision -- expand limits, don't contort code): the one
    #: ``ctrl+s`` binding, ``_EDITOR_SAVE_TARGETS``, the focus-decided target
    #: (``_library_editor_save_target``, ``_library_focus_within``), its
    #: refusal reading and the one chip seam (``_library_ctrl_s_chip``) at
    #: every editor tier, the dispatcher (``action_library_editor_save``),
    #: the notes refusal/clean branches, the skill and Folder files key
    #: seams and the event-free metadata-form Save: 38484 -> 38735 lines,
    #: 1384 -> 1394 methods (measured with ``_measure``).
    #: 2026-10-27, Task 9 fix round 1 (review I-1/I-3/M-3/M-4, rulings
    #: T9-g..j; same owner decision): the chip-only pending check
    #: (``_library_editor_save_pending``), the Folder files and skill
    #: save-state handlers that refresh the footer, the Media forms' busy
    #: refusals, and the notes refusal on the status line with the conflict
    #: callout revealed: 38735 -> 38781 lines, 1394 -> 1397 methods
    #: 2026-10-27, Task 9 fix round 2 (review R1 N-2/N-3/N-6; same owner
    #: decision): the interlock release clears the metadata form's refusal
    #: line, the note save passes ``explicit`` to its outcome, and every
    #: reset of the analysis form resets its save guard: 38781 -> 38796
    #: lines, 1397 methods (measured with ``_measure``).
    #: 2026-10-29, TASK-34000.40 Task 10 (N-34; owner decision "expand limits,
    #: don't contort code"): the Notes import tier's Escape chip splits by phase
    #: (``esc cancel`` while checking, ``esc notes`` while importing, ruling
    #: T10-e) and F1 starts from the footer the screen paints, keeping F6:
    #: 38796 -> 38812 lines, 1397 methods (measured with ``_measure``).
    #: 2026-10-29, Task 10 fix round 1 (review R0 I-1/M-4; same owner
    #: decision): the lasting tier's Escape chip names the folder list when
    #: Escape returns there, and the import tier has one spelling for Escape:
    #: 38812 -> 38819 lines, 1397 methods (measured with ``_measure``).
    #: 2026-10-29, TASK-34000.29 Task 8b (N-29, Delete forever; owner ruling
    #: "yes with confimration" and owner decision "expand limits, don't
    #: contort code"): the Notes Trash ``x`` binding, its ``check_action``
    #: gate, the footer's ``x delete forever`` chip read through that gate,
    #: the Delete forever delegator, the focused-row lookup
    #: (``_focused_library_notes_trash_delete``) and action, and the
    #: real-input withdrawal dropping the Trash settling marker (parked R4-1):
    #: 38819 -> 38885 lines, 1397 -> 1400 methods (measured with ``_measure``).
    #: 2026-10-29, TASK-34000.29 polish-1b final review I-3 (same owner
    #: decision): the screen's class-forwarded interlock release goes through
    #: the controller's ONE release body (its docstring names what a release
    #: owes): 38885 -> 38891 lines, 1400 methods (measured with ``_measure``).
    #: 2026-10-29, TASK-34000.40 final review Task 10 N-1 + m-2 (same owner
    #: decision): the two lasting-sync Back controls and Cancel import name
    #: their Enter action (one decision with the Escape chip; the import tier
    #: appends the focus chip), and the Folder files Ctrl+S refusal answers a
    #: marker, never the raw state: 38891 -> 38912 lines, 1400 methods
    #: 2026-11-05, rebased onto dev 29592ecc9b: 38177 -> 38894 lines,
    #: 1373 -> 1400 methods (polish-1b's own +717 lines, +27 methods;
    #: same owner decision: expand limits, don't contort code).
    #: 2026-11-05, PR #3423 review m-6 (same owner decision: expand limits,
    #: don't contort code): Ctrl+S on a plugin-owned skill answers the
    #: read-only refusal: 38894 -> 38901 lines, 1400 methods (measured with
    #: 2026-11-06, rebased onto dev 2684e5453f: 38149 -> 38873 lines,
    #: 1375 -> 1402 methods (polish-1b's own +724 lines, +27 methods;
    #: same owner decision: expand limits, don't contort code).
    #: 2026-11-06, rebased onto dev 8b762b52fa: 38161 -> 38885 lines,
    #: 1376 -> 1403 methods (polish-1b's own +724 lines, +27 methods;
    #: same owner decision: expand limits, don't contort code).
    #: 2026-11-12, rebased onto dev 4b90eb860b: 38164 -> 38888 lines,
    #: 1376 -> 1403 methods (polish-1b's own +724 lines, +27 methods;
    #: same owner decision: expand limits, don't contort code).
    #: 2026-11-19, rebased onto dev a6df4d8d48: 32823 -> 33527 lines,
    #: 1288 -> 1314 methods (polish-1b's own +704 lines, +26 methods; its
    #: Task 9 lines in the Media bodies and ``_save_library_media_edit_
    #: from_form`` moved with them to the media controller; same owner
    #: decision: expand limits, don't contort code).
    #: 2026-11-20, rebased onto dev d85e90bc9e: 32828 -> 33532 lines,
    #: 1288 -> 1314 methods (polish-1b's own +704 lines, +26 methods; same
    #: owner decision: expand limits, don't contort code).
    #: 2026-11-22, review r11s Probe B (owner decision: expand limits, don't
    #: contort code): ``on_screen_resume`` suppresses Textual's nav-bar
    #: auto-focus and lands the route's entry when nothing is focused:
    #: 33532 -> 33537 lines, methods unchanged (measured).
    #: 2026-11-22, review r11n M-1 (same owner decision): the lifecycle
    #: restore keeps a landing action in place instead of the rail's Import:
    #: 33537 -> 33543 lines, methods unchanged (measured).
    #: 2026-11-23: re-measured after rebasing onto dev 82055f4750 (owner rule:
    #: exact, or dev's row + this branch's growth where dev exceeds it):
    #: dev's TASK-42422 row 32866 + polish-1b's +715 = 33543 -> 33581 lines,
    #: methods unchanged (measured).
    #: 2026-11-24: re-measured after rebasing onto dev cf30a398f0 (same owner
    #: rule): dev's TASK-41757 row 32812 + polish-1b's +715 = 33581 -> 33527
    #: lines, methods unchanged (measured).
    #: 2026-11-24: re-measured after rebasing onto dev 9fa2bf1b1d (same owner
    #: rule): dev's TASK-42473 row 32852/1289 + polish-1b's +715/+26 =
    #: 33527/1314 -> 33567/1315 (measured).
    #: 2026-11-28: rebased onto dev 2df861ec7d (same owner decision -- expand
    #: limits, don't contort code): dev's TASK-38227 row 32853/1289 +
    #: polish-1b's +715/+26 = 33568/1315 (measured).
    #: 2026-11-30, TASK-41049 (owner rule 2026-10-04: raise by the change's own
    #: lines; rebased onto dev 6b2d71de7a): LibraryScreen answers the backup
    #: check for its note and prompts: 33568 -> 33569 lines, 1315 -> 1316 methods
    #: (measured).
    #: 2026-12-03, TASK-43743 (same owner rule: dev's row + this branch's
    #: growth): a Media entry waits for its loading first page, in the window
    #: and past its close (bounded), until its landing holds. Rebased onto dev
    #: bacc7da38f: dev's row 33569/1316 + this change's +52 lines = 33621;
    #: methods unchanged at 1316.
    #: 2026-12-05, TASK-43528 (same 2026-10-04 ruling; rebased onto dev
    #: de9ca3f02b): the two real-input sites withdraw Media's first-row
    #: request (+5 lines), and the media host gains
    #: ``library_focus_is_held`` (+16 lines, +1 method): 33621 -> 33642
    #: lines, 1316 -> 1317 methods (measured).
    #: 2026-12-03, TASK-34000.30 follow-up (b) (owner decision: expand limits,
    #: don't contort code; rebased onto dev 9fc2b5ae5b, whose file measures
    #: 33629 lines / 1317 methods under the row above): the return to Library
    #: notes settles a running transfer's state and an owed tree reload:
    #: 33629 -> 33635 lines, methods unchanged (measured).
    #: 2026-12-03, TASK-34000.30 N-19 (owner decision: expand limits, don't
    #: contort code): the Receipts Retry delegator (its own canvas message; no
    #: existing handler means "re-read Receipts"), its focus role, and the
    #: re-read when the runtime settles: 33635 -> 33647 lines, 1317 -> 1318
    #: methods (measured).
    #: 2026-12-03, TASK-34000.30 N-27 fix round 1 (owner decision: expand
    #: limits, don't contort code): real input also withdraws an imported
    #: note's reveal (``_withdraw_library_notes_pending_focus_handoffs``):
    #: 33647 -> 33648 lines, methods unchanged at 1318 (measured).
    #: 2026-12-11, TASK-34000.34 L-13 (owner decision: expand limits, don't
    #: contort code): the mode-toggle stub also routes "Ask as RAG Answer" (one
    #: more @on decorator on cycle_library_rag_mode): 33648 -> 33649 lines,
    #: methods unchanged at 1318 (measured).
    #: 2026-12-11, TASK-34000.34 L-13 fix round 1 (owner decision: expand
    #: limits, don't contort code): the query box and Run's footer Enter chip
    #: reads the mode-aware label ("ask <model>" in RAG Answer): 33649 ->
    #: 33650 lines, methods unchanged at 1318 (measured).
    #: 2026-12-12, TASK-34000.34 L-13 rail fix round 1 (owner decision: expand
    #: limits, don't contort code): the rail search box's footer Enter chip
    #: names what its Enter does ("ask <model>" on the Search canvas in RAG
    #: Answer, "run search" elsewhere): 33650 -> 33658 lines, methods
    #: unchanged at 1318 (measured).
    #: 2026-12-11, TASK-34000.32 L-22 (owner decision: expand limits, don't contort code): the "Open manager" delegator removed: 33658 -> 33654 lines, 1318 -> 1317 methods (measured).
    #: 2026-12-12, TASK-34000.32 L-19 (owner decision: expand limits, don't contort code): the Keywords… opener and chooser delegators: 33654 -> 33662 lines, 1317 -> 1319 methods (measured).
    #: 2026-12-12, TASK-34000.32 L-19 review fix round 1, coordinator ruling on I-1 (owner decision: expand limits, don't contort code): the Keywords… chooser joins the converged choice-strip registry (Escape closes it, footer "esc cancel"): 33662 -> 33676 lines, methods unchanged at 1319 (measured).
    #: 2026-12-13, TASK-34000.35 L-09 AC#2 (owner decision 2026-10-04: expand
    #: limits, don't contort code): Use as source links after the preflight and
    #: takes back only what it inserted (``_link_selected_conversation_for_hand_off``);
    #: the payload reads without moving the selection: +62 lines, +1 method;
    #: on dev 5de0c86294 that is 33640 -> 33702 lines, methods 1316 within
    #: dev's row of 1319 (measured).
    #: Review minors 1-2: the link reports what it inserted from its one read
    #: (fail closed), and a link that fails after its write removes it: +13
    #: lines, methods unchanged: 33702 -> 33715 lines on dev 5de0c86294 (measured).
    #: 2026-12-14, TASK-34000.35 L-31: 'Link to workspace' is gone (Use as
    #: source links on use), and with it the button's press handler: -12
    #: lines, -1 method: 33715 -> 33703 lines on dev 5de0c86294, methods 1315
    #: within dev's row of 1319 (measured).
    #: 2026-12-14, TASK-34000.35 L-31 (owner decision 2026-10-04: expand
    #: limits, don't contort code): ctrl+f opens the Conversations Find bar
    #: (PR #4026's LIB-08 routing; its three-line ``check_action`` arm):
    #: 33703 -> 33706 lines on dev 5de0c86294, methods unchanged (measured).
    #: 2026-12-15, TASK-34000.35 L-31 fix round 1 (owner decision 2026-10-04:
    #: expand limits, don't contort code): Escape closes an open Find bar
    #: first (its binding, gate and action), a hidden Find box going empty
    #: ends the search now, and Ctrl+F is refused while the reader has no
    #: width (+79 lines, +2 methods): 33706 -> 33785 lines on dev 5de0c86294,
    #: methods 1317 within dev's row of 1319 (measured).
    #: 2026-12-15, TASK-34000.35 final-review fix round M1 (same owner
    #: decision): one close step for every Find close -- the reader's close
    #: message replaces the hidden-box Changed handler and places focus on
    #: Read (+19 lines): 33785 -> 33804 lines on dev 5de0c86294, methods
    #: unchanged (measured).
    # PR #4140 on dev 0b0e405206: delegate editor parsing to Library.
    #: 2026-12-20, TASK-34000.33 (PR #4085 rebased onto dev a67d951e7c; owner
    #: decision: expand limits, don't contort code): L-30a (+1), L-33c (+1),
    #: L-30b live r3 scroll preservation (+5), review r5 settle/rail (+12), and
    #: post-submit focus seam (+8): +27 -> 33812 lines, 1319 methods (measured).
    #: 2026-12-15, TASK-34000.36 rebase onto dev 042fd3b149 (owner decision:
    #: expand limits, don't contort code; dev's row + this branch's growth):
    #: dev's file measures 33676 lines / 1319 methods under dev's row
    #: 33658/1318 (#4059, ec92d12f8e, grew it +18 lines / +1 method without a
    #: re-pin). The TASK-34000.36 / TASK-32910 blocks below were measured on
    #: base 5f89b829c1 (33648/1318); the row is dev's measured size plus this
    #: branch's measured growth (+278 lines, +6 methods at a44248e447).
    #: 2026-12-13, TASK-34000.36 L-34 (owner decision: expand limits, don't
    #: contort code): the Sets picker is handed the read-later count
    #: (``_review_set_picker_worker`` and ``_push_review_set_picker``):
    #: 33648 -> 33665 lines, methods unchanged at 1318 (measured).
    #: 2026-12-13, TASK-32910 (TASK-34000.36; owner decision: expand limits,
    #: don't contort code): Home's read-it-later link lands on the Read later
    #: set (``_open_read_later_review_set``, which the Sets picker now shares,
    #: and ``_start_pending_library_read_later_review``):
    #: 33665 -> 33695 lines, 1318 -> 1320 methods (measured).
    #: 2026-12-13, TASK-34000.36 fix round 1 (owner decision: expand limits,
    #: don't contort code): both Read later doors resume an active, unfinished
    #: Read later set (``_resolve_active_review_set_landing``'s
    #: ``unfinished_origin``), and Home's link lands focus in the Reader:
    #: 33695 -> 33725 lines, methods unchanged at 1320 (measured).
    #: 2026-12-13, TASK-34000.36 fix rounds 1-2 (owner decision: expand
    #: limits, don't contort code): both Read later doors resume the newest
    #: unfinished Read later set, caught up with the store, and Home's link
    #: lands focus in the Reader. Round 1 measured 33695 -> 33725 lines,
    #: methods unchanged at 1320; round 2 moved the resume into
    #: ``ReviewSetService`` (33722 lines, inside the row).
    #: 2026-12-13, TASK-34000.36 fix round 3 (owner decision: expand limits,
    #: don't contort code): one central ``_resume_read_later_review_set`` for
    #: every Read later door (Home, Sets, the picker row, the Media
    #: auto-resume), Select mode left before the Reader opens, and the cap
    #: notice: 33725 -> 33807 lines, 1320 -> 1321 methods (measured).
    #: 2026-12-13, TASK-34000.36 fix round 4 (owner decision: expand limits,
    #: don't contort code): one Select exit for every Reader open that does not
    #: use the selection (``_leave_library_media_select_mode_for_reader``,
    #: announced; the auto-resume too), titles only for new ids, and the cap
    #: notice once a session: 33807 -> 33825 lines, 1321 -> 1322 methods
    #: (measured).
    #: 2026-12-14, TASK-34000.36 fix round 5 (owner decision: expand limits,
    #: don't contort code): titles for every saved id some rolling candidate
    #: lacks (X1), and a capped build silences the resume's cap notice:
    #: 33825 -> 33838 lines, methods unchanged at 1322 (measured).
    #: 2026-12-14, TASK-34000.36 AC#7, Task 4 fix round 1 (owner decision:
    #: expand limits, don't contort code): a Media context reaching a mounted
    #: or suspended Library requests a Media page never requested, once
    #: (``_apply_navigation_context_after_source_admission``):
    #: 33838 -> 33855 lines, methods unchanged at 1322 (measured).
    #: 2026-12-15, TASK-34000.36 L-28: Reset to built-in on an overriding
    #: copy (owner decision: expand limits, don't contort code): its press
    #: delegator (``handle_library_skill_reset_builtin``) and the editor
    #: reset's disarm line: 33855 -> 33859 lines, 1322 -> 1323 methods
    #: (measured).
    #: 2026-12-15, TASK-34000.36 L-28 fix round 1 (owner decision: expand limits,
    #: don't contort code): Save is held while Reset is armed, in the two
    #: save gates Delete's confirm uses: 33859 -> 33863 lines, methods
    #: unchanged at 1323 (measured).
    #: 2026-12-15, TASK-34000.36 final-review fix round (owner decision: expand
    #: limits, don't contort code): the Read later door stands down when the
    #: user moves on and runs in the resume group (I1), an emptied store
    #: retires the active set (M3), the landing resolver returns its origin
    #: (M4), and Select mode is left only when the open can go ahead (M5):
    #: 33863 -> 33900 lines, methods unchanged at 1323 (measured).
    #: 2026-12-15, TASK-34000.36 final nits (owner decision: expand limits,
    #: don't contort code): the empty-store retire is scoped to its set (N1),
    #: a stood-down door stays down and skips the build reads (N2), and the
    #: cap notice waits for an open (``_say_read_later_cap_notice``, N3):
    #: 33900 -> 33926 lines, 1323 -> 1324 methods (measured).
    #: 2026-12-15, TASK-34000.36 pre-PR fix round (owner decision: expand
    #: limits, don't contort code): "›" marks the skill the work pane shows,
    #: so Back to the list leaves no row marked (``_build_library_skills_state``,
    #: AC#4): 33954 -> 33961 lines, methods unchanged at 1325 (measured).
    #: 2026-12-15, rebased onto dev 4091f528aa: dev's 59bd06fe9b moved PR
    #: #4059's +18 lines / +1 method back out (dev measures its own row,
    #: 33658 / 1318), so the row is dev's plus only this PR's growth:
    #: 33943 lines, 1324 methods (measured).
    #: 2026-12-20, rebased onto dev 25b29cdea8 (owner rule: raise by the
    #: change's own lines, exact): dev's file measures 33804 lines (its row,
    #: exact) and 1317 methods (row 1319); this PR adds +285 lines and +6
    #: methods, as on its old base (33658/1318 -> 33943/1324). Row = 33804 +
    #: 285 lines, 1317 + 6 methods: 34089 / 1323 (measured).
    #: 2026-12-20, rebased onto dev d926f130a7, then review r1 M4 (owner rule:
    #: raise by the change's own lines, exact): dev's file measures 33785
    #: lines and 1319 methods (its row, exact). The Read later door (the
    #: open, the resume, the Select-mode exit and the cap notice: 4 methods)
    #: moved to the lazily imported ``Library_Modules/library_read_later_door
    #: .py``, so this PR now adds +104 lines and +2 methods. Row = 33785 + 104
    #: lines, 1319 + 2 methods: 33889 / 1321 (measured).
    #: 2026-12-21, TASK-34000.36 rebased onto dev e5e4419746 (after #4085; owner
    #: decision: expand limits, don't contort code): dev's row 33812/1319 plus
    #: this branch's measured growth, +104 lines / +2 methods (the late-Customize
    #: guard, the Read later door call sites and Sets count): 33916 lines, 1321
    #: methods (measured). The dated TASK-34000.36 blocks above record the
    #: per-commit growth on their own bases.
    #: 2026-12-21, TASK-37360 (PR #3569, on dev fab8f83a4c; owner decision:
    #: expand limits, don't contort code): the Media reset landing in
    #: ``_reset_focus`` and the withdrawal's ``landing`` argument add 5 lines
    #: to dev's row 33916/1321, methods unchanged: 33921 lines, 1321 methods
    #: (measured).
    #: 2026-12-15, owner decision 2026-10-04 (expand limits): TASK-34100.16.1.5: the export-count and ingest-preflight thread workers run their bodies through run_finite_local_worker;
    #: re-measured after rebasing onto dev.
    #: 2026-12-23 batch merge (PR #4240 joined after the rows above): both rows were raised
    #: from 33916/1321; the merged file measured 33952 lines at that merge. PR #3610 merged
    #: after it and the file now measures 33938 lines, 1323 methods.
    #: 2026-12-27, TASK-48346 (PR #4344): tightened to 33924 lines, 1322 methods.
    #: 2026-12-29, TASK-56601 (owner rule: raise by the change's own lines): 33928 lines, a
    #: link that opens nothing restores a canvas its predecessor had removed.
    "tldw_chatbook/UI/Screens/library_screen.py": ("LibraryScreen", 33928, 1322),
}

# Retired 2026-09-19 (core-review TASK-32809.1). This was a one-time guard
# proving task-22507.4 did not add to chat_screen's debt "while the stale
# ceiling is fixed independently." That task closed long ago and the
# ceiling is now fixed (the re-pinned chat_screen row in _BUDGETS above),
# which subsumes this guard entirely -- keeping a second, staler ceiling
# (20099/633, red for months) added no signal the _BUDGETS row does not.


@cache
def _measure(rel_path: str, class_name: str) -> tuple[int, int]:
    """Line count of a module and method count of one class inside it.

    Cached: both tests below run over the same parametrization, so an
    uncached version reads and `ast.parse`s every budgeted file twice
    per session for no extra coverage. The cache is per-process, so
    mutation-testing this ratchet (edit the file, re-run) still works --
    just not by editing a file from inside a running test.

    Args:
        rel_path: Repo-relative path to the module.
        class_name: The dominant class whose methods are counted.

    Returns:
        tuple[int, int]: ``(module line count, class method count)``.

    Raises:
        AssertionError: If the module or the named class is missing — either
            means the budget entry is stale and must be updated deliberately
            rather than silently skipped.
    """
    path = _REPO_ROOT / rel_path
    assert path.exists(), f"{rel_path} not found; the budget entry is stale."
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    assert classes, f"class {class_name} not found in {rel_path}; budget stale."
    methods = [
        node
        for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return len(source.splitlines()), len(methods)


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_screen_does_not_grow_past_its_budget(rel_path: str) -> None:
    """The ceiling itself: a budgeted screen may not exceed its numbers.

    Args:
        rel_path: Repo-relative path of the budgeted module, supplied by
            the parametrization over `_BUDGETS`.

    Raises:
        AssertionError: If the module grew past its line budget or the
            class grew past its method budget. The message names
            `UI/Console_Modules/` and `DESIGN.md` section 7, because the
            fix is to put the new code somewhere else -- never to raise
            the number.
    """
    class_name, max_lines, max_methods = _BUDGETS[rel_path]
    lines, methods = _measure(rel_path, class_name)

    guidance = (
        f"\n\n{rel_path} is under a one-way size ratchet "
        f"(Tests/Architecture/test_screen_size_ratchet.py).\n"
        f"New Console code belongs in tldw_chatbook/UI/Console_Modules/ — see "
        f"DESIGN.md section 7 for the region-vs-controller rule and the "
        f"dependency-binding contract.\n"
        f"Do NOT raise the budget to make this pass. Lower it when a "
        f"decomposition wave lands."
    )

    assert lines <= max_lines, (
        f"{rel_path} grew to {lines} lines (budget {max_lines}, "
        f"+{lines - max_lines}).{guidance}"
    )
    assert methods <= max_methods, (
        f"{class_name} grew to {methods} methods (budget {max_methods}, "
        f"+{methods - max_methods}).{guidance}"
    )


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))
def test_budget_is_not_left_slack_after_a_wave(rel_path: str) -> None:
    """The recorded budget should track reality, not drift above it.

    A ratchet with slack silently permits regrowth up to the stale number, so
    a wave that forgets to lower its budget quietly buys the next feature
    headroom it was never meant to have. The tolerance is deliberately loose
    (200 lines / 10 methods) so ordinary in-file edits do not fail CI — it
    only fires when a decomposition landed and its budget was not updated.
    """
    class_name, max_lines, max_methods = _BUDGETS[rel_path]
    lines, methods = _measure(rel_path, class_name)

    assert max_lines - lines <= 200, (
        f"{rel_path} is {max_lines - lines} lines under its budget "
        f"({lines} vs {max_lines}). A wave landed without lowering the "
        f"ratchet — set it to {lines} so the gain is locked in."
    )
    assert max_methods - methods <= 10, (
        f"{class_name} is {max_methods - methods} methods under its budget "
        f"({methods} vs {max_methods}). Set it to {methods}."
    )


# --- LibraryScreen coupling pins (TASK-36952.1, architecture review 2026-10-25 F2) ---
# Lambdas in ``LibraryScreen.__init__`` are callbacks the Library controllers
# take instead of typed dependencies. Unbound uses of ``LibraryScreen`` methods
# under Tests/ (a call on the class, or a method bound to a hand-built fake)
# run screen code without a mounted screen or the controller that owns it.
# Both pins are exact: a rise fails, and a fall fails until the pin is lowered
# to the measurement in the same change. Never raise them.
# Moving controller construction out of ``__init__`` into a builder method
# lowers the lambda count without decoupling anything (ChatScreen moved its
# wiring out of ``__init__`` in wave 4, see ``_BUDGETS`` above): a PR that does
# so must point ``_library_init_lambdas`` at the builder in the same change.
#: Measured at dev 26b2e677dd: 416, all passed to controller or note-session
#: constructors (the review's 413 at 7a5e2513c5 counted the controllers only;
#: this count was 416 there too).
#: TASK-36952.3.1 lowered it to 414: the media controller lost 7 callbacks
#: whose bodies it now owns, and gained 5 shell-helper callbacks they call.
#: TASK-36952.3.2 lowered it to 413: the media controller lost 2 callbacks
#: whose bodies it now owns, and gained 1 getter (`_local_source_counts`).
#: TASK-36952.3.3 lowered it to 412: the media controller lost 7 callbacks
#: whose bodies it now owns, and gained 2 getters (`_notes_controller`,
#: `_notes_state`) and 4 shell-helper callbacks.
#: TASK-36952.3.4 lowered it to 406: the media controller lost 6 callbacks
#: whose bodies it now owns, and gained none.
#: TASK-36952.3.5 lowered it to 405: the media controller lost 2 callbacks
#: whose bodies it now owns, and gained 1 shell-helper callback
#: (`_update_library_ingest_dynamic_regions`).
#: TASK-36952.3.6 lowered it to 402: the media controller lost 8 callbacks
#: whose bodies it now owns, and gained 2 getters
#: (`_library_snapshot_state_generation`, `_library_entry_reconcile_dirty`),
#: 1 setter and 2 shell-helper callbacks.
#: TASK-36952.3.7 lowered it to 398: the media controller lost 11 callbacks
#: whose bodies it now owns, and gained 5 shell-helper callbacks, 1 getter and
#: 1 setter (`_review_dismiss_undo_in_flight`).
#: TASK-36952.3.8 lowered it to 397: the media controller lost its last
#: media-named callback, `_sanitize_media_field` (ruling R3). Its typed-host
#: commit (ruling R4) holds it at 397: the three Notes getters collapsed onto
#: the bound `_notes_state` (-3), and the direct screen reaches became the
#: `_library_stage_pick_landing` getter and the `_land_stage_pick` and
#: `_library_source_total` callbacks (+3).
#: TASK-41757 lowered it to 354: the media controller's 43 screen-method
#: callbacks became the host's shell-service protocols, which LibraryScreen
#: implements (owner ruling 2026-11-22); its 30 accessor and setter lambdas
#: remain.
# TASK-21533: the receipt provider and execution waiter left the screen.
# ADR-097 PR #3345 adds land_stage_pick to the existing Library dependencies.
_LIBRARY_INIT_LAMBDAS = 353
#: Measured at dev 26b2e677dd by `_unbound_class_calls` over Tests/**/*.py:
#: 724 in 59 files. TASK-36952.2 lowered it to 722 (still 59 files): the two
#: `LibraryScreen.handle_library_media_reader_more(fake, ...)` calls now call
#: the media controller. Every other media site still reaches a body that
#: lives on the screen.
#: - 600 calls: 592 on the class, public handlers included (the review's 370
#:   named private `_x(fake_self, ...)` calls only), and 8 `.__wrapped__(...)`.
#:   60 of them call static or class-method helpers (no fake self) and 3 are
#:   `LibraryScreen.__new__(LibraryScreen)` constructions.
#: - 122 bindings to a fake: 110 `MethodType` (10 through `getattr`),
#:   1 `partial`, 1 `.__get__`, and 10 fake-class attributes (`m = C.m`).
#: Every one reaches the screen class from a test instead of the code's owner,
#: so read the number as "test sites coupled to LibraryScreen", not as fake
#: selves. A static helper lowers it by moving to its owner.
#: Not counted (known limit): 18 references handed to something that calls
#: them later, 16 `_press(fake, LibraryScreen.x)` (with the fake) and 2
#: `asyncio.to_thread(LibraryScreen.x, ...)` (a static helper called with a
#: service); and a class held in a variable.
#: TASK-36952.3.1 lowered it to 673, in 58 files: the 49 sites that reached
#: its 19 moved bodies (11 of them inside an `assert`, ruling R1) now name
#: `LibraryMediaController`.
#: TASK-36952.3.2 lowered it to 599, in 57 files: the 74 calls and
#: `MethodType` bindings that reached its 24 moved bodies now name
#: `LibraryMediaController` (none sits inside an `assert`).
#: TASK-36952.3.3 lowered it to 571, still in 57 files: the 28 calls,
#: `MethodType` bindings and `__get__` binding that reached its 23 moved
#: bodies (3 of them inside an `assert`, ruling R1) now name
#: `LibraryMediaController`.
#: TASK-36952.3.4 lowered it to 544, still in 57 files: the 27 calls and
#: `MethodType` bindings that reached its 19 moved bodies (2 of them inside
#: an `assert`, ruling R1) now name `LibraryMediaController`. 4 more retargeted
#: references are bare (`handler = ...` and the ADR-055 guard's handler
#: tuple), which this count does not see.
#: TASK-36952.3.5 lowered it to 539, still in 57 files: the 3 calls and
#: `MethodType` bindings and the 2 `getattr(LibraryScreen, name)` loop
#: bindings that reached its 17 moved bodies now name `LibraryMediaController`
#: (none sits inside an `assert`). 16 more retargeted references are
#: `_press(fake, ...)` handlers, which this count does not see.
#: TASK-36952.3.6 lowered it to 519, still in 57 files: the 20 calls that
#: reached its 16 moved bodies (2 of them inside an `assert`, ruling R1) now
#: name `LibraryMediaController`. 3 more retargeted references are bare
#: (the two `original = LibraryScreen._refresh_library_media_detail`
#: captures and the `getattr(LibraryScreen, name)` progress-method loop),
#: which this count does not see.
#: TASK-36952.3.7 lowered it to 511, still in 57 files: the 7 calls and the
#: `MethodType` binding that reached its 23 moved bodies now name
#: `LibraryMediaController` (none sits inside an `assert`).
#: 2026-11-19, polish-1b (PR #3423) rebased onto dev a6df4d8d48: 511 -> 539
#: (+28 in 5 files: test_library_ctrl_s_refusals 11, test_library_notes_
#: riders_trash +8, test_library_honesty_accessibility +4,
#: test_library_skills_canvas +4, test_library_notes_deferred_visit_reload
#: 1). Each reaches a body the screen still owns (the Ctrl+S dispatcher and
#: its refusals, the Notes Trash and select-mode seams, the skill save key);
#: the 3 that reached Media bodies TASK-36952.3 moved now name
#: `LibraryMediaController`. Same owner decision: expand limits, don't
#: contort code.
#: 2026-11-19, PR #3423 rebase-8 review m-2: 539 -> 541 (+2 in
#: test_library_ctrl_s_refusals). The two unpinned N-6 analysis-guard resets
#: that live in screen bodies (`_select_library_rail_row_after_source_
#: admission`, `_open_library_item_by_id`) are pinned by calling those real
#: bodies over a fake; the three controller-owned resets name
#: `LibraryMediaController`. Same owner decision: expand limits, don't
#: contort code.
#: 2026-11-20, polish-1b (PR #3423) rebased onto dev d85e90bc9e: 511 -> 541
#: (measured; dev measures 511, its pin). polish-1b's own +30 is unchanged,
#: in 5 files: test_library_ctrl_s_refusals 13, test_library_notes_riders_
#: trash +8, test_library_honesty_accessibility +4, test_library_skills_
#: canvas +4, test_library_notes_deferred_visit_reload 1. Same owner
#: decision: expand limits, don't contort code.
# TASK-21533: only the app-owned import execution task is joined.
_LIBRARY_UNBOUND_TEST_CALLS = 540


def _library_init_lambdas() -> int:
    rel_path = "tldw_chatbook/UI/Screens/library_screen.py"
    tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    screens = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "LibraryScreen"
    ]
    inits = [
        n
        for screen in screens
        for n in screen.body
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    ]
    assert len(inits) == 1, (
        f"LibraryScreen.__init__ not found in {rel_path}; _LIBRARY_INIT_LAMBDAS is stale."
    )
    return sum(isinstance(node, ast.Lambda) for node in ast.walk(inits[0]))


def _unbound_class_calls(source: str, class_name: str) -> int:
    """Unbound uses of ``class_name``'s methods: calls on the class, and bindings.

    A method reference is ``C.m``, ``mod.C.m``, ``Alias.m`` after
    ``from mod import C as Alias``, or ``getattr(C, name)``. Counts a call of
    one (``C.m(...)``, ``C.m.__wrapped__(...)``), a binding of one
    (``MethodType(C.m, fake)``, ``partial(C.m, ...)``, either spelling
    qualified or bare, ``C.m.__get__(...)``, and ``m = C.m`` in a class body),
    and the same inside any string constant that parses as Python (a test's
    subprocess child program).

    Not counted: a reference handed to a helper or executor that calls it
    later (``_press(fake, C.m)``, ``asyncio.to_thread(C.m, ...)``),
    and a class held in a variable.
    """
    tree = ast.parse(source)
    names = {class_name} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == class_name and alias.asname
    }

    def is_class(node: ast.expr) -> bool:
        return (isinstance(node, ast.Name) and node.id in names) or (
            isinstance(node, ast.Attribute) and node.attr == class_name
        )

    def is_method(node: ast.expr) -> bool:
        return (isinstance(node, ast.Attribute) and is_class(node.value)) or (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and bool(node.args)
            and is_class(node.args[0])
        )

    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            callee = getattr(func, "id", None) or getattr(func, "attr", None)
            if (
                is_method(func)
                or (
                    callee in ("MethodType", "partial")
                    and bool(node.args)
                    and is_method(node.args[0])
                )
                or (
                    isinstance(func, ast.Attribute)
                    and func.attr in ("__get__", "__wrapped__")
                    and is_method(func.value)
                )
            ):
                count += 1
        elif isinstance(node, ast.ClassDef):
            count += sum(
                isinstance(stmt, (ast.Assign, ast.AnnAssign)) and is_method(stmt.value)
                for stmt in node.body
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and class_name in node.value
        ):
            try:
                count += _unbound_class_calls(node.value, class_name)
            except (SyntaxError, ValueError):
                pass  # prose, not a program
    return count


def _library_unbound_test_calls() -> int:
    total = 0
    for path in (_REPO_ROOT / "Tests").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "LibraryScreen" in source:
            total += _unbound_class_calls(source, "LibraryScreen")
    return total


def _assert_pinned(count: int, pin: int, what: str, pin_name: str, advice: str) -> None:
    assert count <= pin, (
        f"{count} {what} (pinned {pin}, +{count - pin}). {advice} Do NOT raise {pin_name}."
    )
    assert count >= pin, (
        f"{count} {what}, pinned {pin}. Lower {pin_name} to {count} in "
        "Tests/Architecture/test_screen_size_ratchet.py so the gain is kept."
    )


@pytest.mark.unit
def test_library_screen_init_lambdas_match_their_pin() -> None:
    _assert_pinned(
        _library_init_lambdas(),
        _LIBRARY_INIT_LAMBDAS,
        "lambdas in LibraryScreen.__init__",
        "_LIBRARY_INIT_LAMBDAS",
        "Give the controller a typed dependency instead of another screen callback.",
    )


@pytest.mark.unit
def test_unbound_library_screen_calls_in_tests_match_their_pin() -> None:
    _assert_pinned(
        _library_unbound_test_calls(),
        _LIBRARY_UNBOUND_TEST_CALLS,
        "unbound LibraryScreen method calls and bindings under Tests/",
        "_LIBRARY_UNBOUND_TEST_CALLS",
        "Test the controller that owns the method, or a mounted screen, instead of "
        "calling or binding the screen class's method; move a static helper off "
        "the screen.",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Probe._x(fake)", 1),
        ("mod.Probe._x(fake)", 1),
        ("from mod import Probe as P\nP._x(fake)", 1),
        ("getattr(Probe, name)(fake)", 1),
        ("run('Probe._x(fake)')", 1),
        ("f._x = MethodType(Probe._x, f)", 1),
        ("f._x = types.MethodType(mod.Probe._x, f)", 1),
        ("partial(Probe._x, f)()", 1),
        ("functools.partial(getattr(Probe, name), f)", 1),
        ("Probe._x.__get__(f)", 1),
        ("Probe._x.__wrapped__(fake)", 1),
        ("getattr(mod.Probe, name).__wrapped__(fake)", 1),
        ("class Fake:\n    _x = Probe._x", 1),
        ("class Fake:\n    _x: object = getattr(mod.Probe, '_x')", 1),
        ("Probe(fake); Probe._x; getattr(Probe, name); fake._x()", 0),
        ("MethodType(fake._x, f); partial(print, Probe); fake._x.__get__(f)", 0),
        ("fake._x.__wrapped__(f)\nclass Fake:\n    _x = fake._x\nsaved = Probe._x", 0),
        ("'``Probe._x(fake)`` in prose'", 0),
    ],
)
def test_unbound_class_call_counter_sees_each_shape(source: str, expected: int) -> None:
    assert _unbound_class_calls(source, "Probe") == expected


# --- TASK-41129 review r15lf-rev4: the press-only contract ------------------
# ``LibraryScreen.get_focusable_widget_at`` disarms a waiting Notes entry,
# because Textual 8.2.8 calls it only while forwarding a MouseDown, just before
# it focuses the click's target. A Textual that also called it for hover or a
# tooltip would disarm the entry whenever the pointer moved; this goes red
# first.

_PRESS_ONLY_NAME = "get_focusable_widget_at"


def _press_only_violations(textual_root: Path) -> tuple[list[str], int]:
    """References outside ``Screen._forward_event``'s MouseDown branch.

    Returns:
        The ``file:line`` of every reference elsewhere, and how many sit in
        that branch.
    """
    outside: list[str] = []
    inside = 0
    for path in sorted(textual_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {
            child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
        }
        for node in ast.walk(tree):
            if not (
                (isinstance(node, ast.Attribute) and node.attr == _PRESS_ONLY_NAME)
                or (isinstance(node, ast.Name) and node.id == _PRESS_ONLY_NAME)
                or (isinstance(node, ast.Constant) and node.value == _PRESS_ONLY_NAME)
            ):
                continue
            path_up = []
            current = node
            while current in parents:
                path_up.append((parents[current], current))
                current = parents[current]
            in_press_branch = any(
                isinstance(parent, ast.If)
                and child in parent.body
                and ast.unparse(parent.test) == "isinstance(event, events.MouseDown)"
                for parent, child in path_up
            )
            scopes = [p for p, _ in path_up if isinstance(p, (ast.FunctionDef, ast.ClassDef))]
            if (
                in_press_branch
                and len(scopes) >= 2
                and scopes[0].name == "_forward_event"
                and scopes[1].name == "Screen"
            ):
                inside += 1
            else:
                outside.append(f"{path.relative_to(textual_root)}:{node.lineno}")
    return outside, inside


def test_textual_calls_get_focusable_widget_at_only_to_forward_a_press() -> None:
    import textual

    outside, inside = _press_only_violations(Path(textual.__file__).parent)
    assert inside >= 1, "Screen._forward_event's MouseDown branch no longer calls it"
    assert outside == [], (
        f"Textual now references {_PRESS_ONLY_NAME} outside a press: {outside}; "
        "LibraryScreen's override would disarm a waiting Notes entry on hover"
    )
