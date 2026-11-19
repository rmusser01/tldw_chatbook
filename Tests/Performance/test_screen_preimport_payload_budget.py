"""Payload budget for the whole-registry screen pre-importer (TASK-22214).

The pre-importer (`app.py _preimport_heavy_screens`) compiles every screen
route's import closure on a GIL-holding daemon thread starting 0.2 s after
mount. Between the 2026-08-22 pin and the 2026-08-24 review that payload
grew +99 modules / +74.5k LOC with no guard able to see it: the import-weight
guard measures `import tldw_chatbook.app`, the `_ui_ready` census pins the
pre-importer OFF, and the Packaging closure guards each watch one named seam.
This guard closes that gap: it measures what the PASS ITSELF pays -- the
modules the registry walk adds beyond the boot closure -- so the next +30k
LOC of screen payload lands in review instead of in users' laps.

Census method (mirrors the pass's real starting condition): a fresh
subprocess imports `tldw_chatbook.app`, pre-warms the initial Chat route
(both boot paths complete `_push_initial_screen` before the pass arms, so
chat is always a `sys.modules` dict hit at pass time -- and the Chat leg has
its own guards: `test_ui_ready_module_census.py` and
`test_rag_boot_import_closure.py`), snapshots `sys.modules`, then walks
`TldwCli._screen_preimport_route_order()` calling the exact
`load_screen_class()` the pass calls, recording each route's marginal
tldw_chatbook modules and their LOC.

Measured 2026-08-25 (branch fix/task-22214-perf, exactly reproducible across
runs -- module sets and LOC are deterministic, unlike wall time):

    pass-added (beyond app + chat): 478 modules / 365,692 LOC
    top routes by marginal LOC:
        library                161 mods / 133,517 LOC
        ccp (personas)          66 mods /  53,429 LOC
        settings                50 mods /  56,421 LOC
        watchlists_collections  38 mods /  30,279 LOC
        stts                    26 mods /  19,570 LOC

Re-measured 2026-08-28 (dev b5eaa9cf64, TASK-23029): 488 modules /
374,697 LOC (library alone 166 / 137,494) -- headroom 12 modules /
5,303 LOC.

Budgets sit just above reality with headroom deliberately SMALLER than the
+74.5k LOC growth this task answers (and smaller than the +30k the AC names):

* MAX_PASS_ADDED_LOC / MAX_PASS_ADDED_MODULES -- the drift signal for the
  whole pass.
* MAX_SINGLE_ROUTE_ADDED_LOC -- catches one route ballooning while another
  shrinks (the library route alone grew +43k LOC between the last two pins).

RATCHET (TASK-23029 / ADR-097,
`backlog/decisions/097-boot-budget-ratchets.md`): the three budgets below
never rise. On a breach, defer the screen payload that grew (lazy-import it
behind the seam its route mounts through) or shed equivalent payload
elsewhere in the same PR; the only other path is an explicit owner
exception recorded in the ADR's exception ledger. The breach message diffs
the per-route table AND the pass-wide module set against the pinned
snapshot (`boot_budget_snapshots/preimport_payload.json`) so the grown
route and the exact new modules are named (the module-set diff is
order-independent, so trust it over row-level attribution). Refresh the
snapshot only via `scripts/update_boot_budget_snapshots.py`. When a diet
drops a measured number well below its limit, LOWER the limit to measured
+ standard slack (ADR-097's tightening convention) in that same PR.

The first-send warm-up (TASK-33620.15.13). Since TASK-33620.15.5 the same
daemon thread also imports the Console's first-send modules
(``Chat/console_first_send_modules.py``), which the route walk never ran.
``test_first_send_warmup_payload_stays_within_budget`` walks that list from
the same start (app + chat) in the warm-up's own order and pins its marginal
module count as its own row, ``MAX_FIRST_SEND_WARMUP_ADDED_MODULES``
(snapshot ``boot_budget_snapshots/first_send_warmup.json``). It also fails if
the warm-up newly imports one of ``test_app_import_weight.HEAVY_MODULES``, so
a heavy third-party import (invisible to a tldw-only module count) is named
too. Measured 2026-10-20: 94 modules / 61,281 LOC; re-pinned 2026-10-22:
94 modules / 61,609 LOC (dev grew ``local_tool_provider``).

Honest blind spots:

* LOC is a proxy for import cost, not a measurement of it -- a small module
  with heavy module-scope work is invisible to this census; the duty-cycle
  pacing (`SCREEN_PREIMPORT_*` in app.py) is what bounds the felt cost.
* Marginal attribution is walk-order-dependent: a module shared by two
  routes bills to whichever the pass reaches first. The walk order here is
  the pass's own order, so the attribution matches what the pass pays, but
  a route-order change can move modules between rows without any real
  growth (totals are order-independent -- trust them over rows).
* Only `tldw_chatbook.*` is counted. A screen adding a heavy third-party
  import grows this census by one line (`import x`) while the real payload
  is invisible; `test_app_import_weight.py`'s HEAVY_MODULES idea applies if
  that becomes a problem.
* The Chat route's own closure is excluded by design (pre-warmed; see
  above): growth there is TASK-22213's census's territory, not this one's.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Total tldw_chatbook modules the registry walk adds beyond app + chat.
#: Measured 478 on 2026-08-25. RATCHET (ADR-097): never rises -- see the
#: module docstring before touching any of the three constants below.
#:
#: TASK-33260 (PERF-01) re-pin, ADR-097 exception ledger 2026-09-28: this
#: guard was not in perf-guard.yml, so it went red on dev unseen (554/500
#: modules, 410,347/378,740 LOC, library 125,111/123,319 LOC at 9cd9aad65f;
#: the 2026-09-27 audit read 409,566 LOC at 840ed2ca58). All three limits
#: are re-pinned at that measurement -- modules exactly, LOC plus ADR-097's standard slack, since
#: LOC moves with every line edited in those 554 modules -- so the guard can
#: run as a PR gate. The paydown back under the old limits is owned by
#: TASK-33276 (PERF-17, boot import diet + pre-import ratchet paydown); that
#: PR lowers these constants again. Modules re-pinned 554 -> 556 on 2026-09-29
#: when #2888 was rebased onto dev 6423c4fbd1: dev had added
#: ``Widgets.Settings_Widgets`` and ``speech_tts_panel_types`` to the Settings
#: route after the first measurement (owner approved 556; ADR-097 ledger).
#: 556 -> 557 on 2026-09-30 after the rebase onto dev 75c06af39a: #2922's
#: ``settings_screen`` imports ``settings_hooks`` at module level (owner
#: approved). 557 -> 556 on 2026-10-03: TASK-33642 made it lazy again.
#: B0 TASK-33910.1: 556 -> 557 (2026-10-03), owner-approved; ADR-097 ledger.
#: B1 TASK-33910.2: 557 -> 558 (2026-10-04), owner-approved; ADR-097 ledger.
MAX_PASS_ADDED_MODULES = 558

#: TASK-31552 pinned 378,740 (363,740 + 15,000 slack). TASK-33260 re-pin:
#: 410,347 measured + 15,000 standard slack; TASK-33276 pays it down.
#: 2026-10-26 TASK-34000.28/.40 polish-1a (PR #3259): +1,188 LOC over dev, owner-approved
#: 2026-10-29; re-measured after the rebase onto dev 38c9d2edcf (paired arms: dev
#: 425,011 -> head 426,199, the same +1,188): 425,347 -> 426,199; ADR-097 ledger.
#: 426,199 -> 426,512 (2026-11-05, TASK-38765; owner size waiver 2026-10-31),
#: pinned at the measurement, a LOC-only re-pin with modules still within 558.
#: Three arch/p2 merges went in red past this guard (the tour failed first and
#: skipped the step): #3368 +4 LOC, #3369 +21, #3375 +316. #3375 moved
#: `Canvas.config_policy` (312 lines) out of `config.py`, which the census
#: counts as baseline, into a module `settings_screen` imports, so the pass
#: shows code that was already resident.
#: 426,512 -> 426,539 (2026-11-05, TASK-36516; owner size waiver 2026-10-31):
#: +27 in `settings_screen` (the koboldcpp native-route save refusal), modules
#: unchanged, pinned at the measurement.
#: 426,539 -> 426,703 (2026-11-06, TASK-38981 with TASK-38957 and their
#: review fixes; owner size waiver): +164 in `library`, all in modules the
#: route already pre-imports: `library_screen` +95 (the Folder files focus
#: intent, and a pick from the list holding the stage landing in the opened
#: Prompts or Media item), `Widgets.adaptive_pane_shell` +46 (the work-pane
#: hide, its focus return when the list closes, and the Artifacts opt-out),
#: `screen_constants` +17 (the profile flags), `library_notes_canvas` +4 (the
#: list keeps its focus across a resize reshape) and
#: `library_media_reader_state` +2. `Utils.adaptive_reader_state` is not in
#: the route. Modules unchanged, pinned at the measurement.
#: 426,703 -> 426,388 (2026-11-06, TASK-38981 re-review 4; owner size
#: waiver): re-measured after stacking this branch on the arch tip b7c8e809b3
#: (the arch tip alone measures 426,268). The stacked tree measured 426,432
#: before this change; `library_screen` then drops 44 lines
#: (the timer landing becomes a one-shot pending landing). Modules unchanged
#: (556), pinned at the measurement.
#: 426,388 -> 426,400 (2026-11-06, TASK-39050; owner size waiver): +12 in
#: `library`, all `library_screen` (a click marks real input before Textual
#: focuses its target). Modules unchanged, pinned at the measurement.
#: 426,400 -> 426,467 (2026-11-06, TASK-38953 with TASK-38975 and their
#: review fixes; owner size waiver): re-measured on the round-11 stacked tree.
#: The growth is in `settings_screen`, a module the route already pre-imports
#: (one pane at a time at 70 columns and below, and the stale-echo checks).
#: Modules unchanged, pinned at the measurement.
#: 426,467 -> 426,575 (2026-11-06, TASK-39040 PR #3426, rebased on dev
#: 8b762b52fa; owner decision 2026-11-05 "Re-pin per PR (Rec.)"): paired
#: arms measured dev 426,467 (headroom 0) -> head 426,575, +108, a LOC-only
#: re-pin at the measurement with no new pre-imported module. The growth is
#: in two already-resident modules: `TTS/audio_player.py` (the HANDED_OFF
#: state and the hand-off retention bound) and
#: `UI/Speech/speech_playback_mixin.py` (a clip handed to the default app is
#: kept for the bound instead of deleted on Stop, and its progress polling
#: ends); ADR-097 ledger.
#: 426,575 -> 427,830 (2026-11-07, PR #3361, TASK-38600; owner size waiver):
#: paired arms measured dev cf24ef7ba3 426,575 -> head 427,830, +1,255.
#: +1,209 is a move, not new code: the lint fix dropped `app.py`'s unused
#: `LocalChatDictionaryService` import, so
#: `Character_Chat/local_chat_dictionary_service` now loads on the `ccp` route
#: instead of at app import (the boot is lighter by the same module; +1
#: module, 557, under the 558 ceiling). The other +46 is the audit's fixes in
#: already-resident modules (watchlists +50, settings +10, llm +2, schedules
#: -16).
#: 2026-10-26 TASK-34000.28/.40 polish-1a + TASK-34000.29 polish-1b Task 6: 425,347 -> 425,954 (paired arms; dev 424,643 + 1,159, then ddb9693e3b + 90, then fix round 1 + 18 + 15; rebased onto polish-1a's CI fix: dev 424,643 + 1,311 = 425,954) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 TASK-34000.29 polish-1b Task 7 (N-14 + TASK-34000.82): 425,954 -> 426,403 (paired arms: base 9097b11dd7 425,954 + 449; dev 424,643 + 1,760) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 7 fix round 1 (review R0): 426,403 -> 426,480 (paired arms: base 9a95797a2b 426,403 + 77; library route 132,527 of 135,111; modules 558 and ui-ready 1030/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 TASK-34000.29 polish-1b Task 8, part 8a (N-29, Recently deleted pages): 426,480 -> 426,651 (paired arms: base 734e632f07 426,480 + 171; library route 132,698 of 135,111; modules 558 and ui-ready 1030/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 8 fix round 1 (review R0 minors): 426,651 -> 426,667 (paired arms: base c677c8a89a 426,651 + 16; library route 132,714 of 135,111; modules 558 and ui-ready 1030/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 8 fix round 2 (review R1 N-1/N-2/N-3): 426,667 -> 426,720 (paired arms: base 739adc11c8 426,667 + 53; library route 132,767 of 135,111; modules 558 and ui-ready 1030/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 TASK-34000.40 polish-1b Task 9 (N-33, one Ctrl+S rule across the six Library editors): 426,720 -> 427,002 (paired arms: base 500d09c43a 426,720 + 282; library route 133,049 of 135,111; modules 558 and ui-ready 1030/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 9 fix round 1 (review R0, rulings T9-g..j): 427,002 -> 427,100 (paired arms: base 67b7b485d9 427,002 + 98; library route 133,147 of 135,111; modules 558 and ui-ready 1031/1031 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 9 fix round 2 (review R1 N-2/N-3/N-6): 427,100 -> 427,118 (paired arms: base 2e9914f87c 427,100 + 18; library route 133,165 of 135,111; modules 558 and ui-ready 1031/1031 unchanged, both arms, 3 runs each) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-27 Task 9 fix round 3 (review R2 N2-2 and the release's line-clear skip): 427,118 -> 427,126 (paired arms: base 7c84ec20a2 427,118 + 8; library route 133,173 of 135,111; modules 558 and ui-ready 1031/1031 unchanged) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-29 Task 10 (TASK-34000.40 N-34: Escape leaves a running import, the import footer chip and F1's painted-footer source, the lasting-sync back label): 427,126 -> 427,160 (paired arms: base 9c73c82855 427,126 + 34; library route 133,207 of 135,111; modules 558, ui-ready 1030/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-29 Task 10 fix round 1 (review R0: Escape follows ‹ Sync folders through one decision, the shared roots return, the receipt's single door, the import tier's one spelling, the progress-region re-entry focus): 427,160 -> 427,178 (paired arms: base 861dc0e176 427,160 + 18; library route 133,225 of 135,111; modules 558, ui-ready 1030/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-29 TASK-34000.29 Task 8b (N-29, Delete forever: the Trash row's button and confirm, the x gate and footer chip, the purge worker and its refusals, the parked R4-1/R4-2 settling rules; NotesScopeService.purge_note, CharactersRAGDB.hard_delete_note): 427,178 -> 427,297 (paired arms: base 71f8d8a487 427,178 + 119; library route 133,344 of 135,111; modules 558, ui-ready 1030/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-29 TASK-34000.29 Task 8b fix round 1 (review R0: Delete forever on the focused row and a title click that focuses it, the busy reason, one confirm at a time, the page read's purge-scope facts, the roleless read's marker drop; the purge's id-only publication tombstones, FTS optimize, Sync v2 outbox discard and semantic-index removal; Library semantic search's liveness check): 427,297 -> 427,377 (paired arms: base 780fe1da8b 427,297 + 80; library route 133,424 of 135,111; modules 558, ui-ready 1030/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-29 TASK-34000.29 polish-1b final fix wave (final review C-1, I-2/I-3/m-3, T10 N-1, m-1, m-2; the finishing pass's fenced-x focus owe): 427,377 -> 427,404 (paired arms: base 29d2272b95 427,377 + 27; library route 133,451 of 135,111; modules 558, ui-ready 1031/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-10-30 TASK-34000.29 polish-1b residual R-3 (a Restore refused by an import's fence names Restore: `RESTORE_BUSY_NOTICE` in `Widgets/Library/library_notes_canvas.py`): 427,404 -> 427,406 (paired arms: base ff2efa993b 427,404 + 2; library route 133,453 of 135,111; modules 558, ui-ready 1030/1031 and first-send 93/94 unchanged, both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-11-05 TASK-34000.29/.40/.82 polish-1b rebased onto dev 29592ecc9b (polish-1a merged as PR #3259): 426,512 -> 428,054 (same-session paired arms: a `git archive 29592ecc9b` export 557 modules / 426,512 LOC vs head 557 / 428,054, +1,542; library route 177 / 132,480 -> 177 / 134,022 of 135,111; modules 557 of 558, ui-ready 1037/1037, first-send 93/94 and boot import 687/688 the same on both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-11-05 PR #3423 review fixes (I-1, I-2, m-1, m-3, m-6): 428,054 -> 428,061 (same-session paired arms: a `git archive 29592ecc9b` export 557 modules / 426,512 LOC vs head 557 / 428,061, +1,549; a `git archive bd01c0e46b` export 557 / 428,054, so the fixes add +7, all of it m-6's read-only Ctrl+S refusal in `UI/Screens/library_screen.py` -- the Notes controller and scope service sit outside the walk; library route 134,029 of 135,111; modules 557 of 558, ui-ready 1036/1037, first-send 93/94 and boot import 687/688 the same on both arms) -- PENDING OWNER SIGN-OFF, ADR-097 ledger.
#: 2026-11-06 TASK-34000.29/.40/.82 polish-1b rebased again, onto dev 2684e5453f, with the PR #3423 re-review fix: 426,388 -> 427,937 (same-session paired arms: a `git archive 2684e5453f` export 556 modules / 426,388 LOC vs head 556 / 427,937, +1,549, the same delta as on dev 29592ecc9b -- the re-review fix sits in the Notes controller, outside the walk; library route 132,530 -> 134,079 of 135,111; modules 556 of 558, ui-ready 1037-1038 of 1038 across two paired runs (the documented +/-1 wobble), first-send 93/94 and boot import 687/688 the same on both arms) -- owner-signed 2026-11-06 (dev's measured size + 1,549), ADR-097 ledger.
#: 2026-11-06 TASK-34000.29/.40/.82 polish-1b rebased a third time, onto dev 8b762b52fa, with the PR #3423 CI and Qodo fixes: 426,467 -> 428,016 (same-session paired arms: a `git archive 8b762b52fa` export 556 modules / 426,467 LOC vs head 556 / 428,016, +1,549, the owner-signed delta -- none of the fixes adds a line to the walk; library route 132,542 -> 134,091 of 135,111; modules 556 of 558, ui-ready 1037/1038, first-send 93/94 and boot import 687/688 the same on both arms) -- owner-signed 2026-11-06 (dev's measured size + 1,549), ADR-097 ledger.
#: 2026-11-07 TASK-34000.29/.40/.82 polish-1b rebased a fourth time, onto dev cf24ef7ba3 (whose TASK-39040 re-pin is 426,467 -> 426,575): 426,575 -> 428,124 (same-session paired arms: a `git archive cf24ef7ba3` export 556 modules / 426,575 LOC vs head 556 / 428,124, +1,549, the owner-signed delta -- dev's +108 sits in `TTS/audio_player.py` and `UI/Speech/speech_playback_mixin.py`, which polish-1b does not touch; library route 132,542 -> 134,091 of 135,111; modules 556 of 558, ui-ready 1037/1038, first-send 93/94 and boot import 687/688 the same on both arms) -- owner-signed 2026-11-06 (dev's measured size + 1,549), ADR-097 ledger.
#: 2026-11-12 TASK-34000.29/.40/.82 polish-1b rebased a fifth time, onto dev 4b90eb860b (whose PR #3361 re-pin is 426,575 -> 427,830; dev itself now measures 426,420): 427,830 -> 427,969 (same-session paired arms: a `git archive 4b90eb860b` export 555 modules / 426,420 LOC vs head 555 / 427,969, +1,549, the owner-signed delta -- the constant is dev's measured size + 1,549, so it rises only +139 over dev's stale constant; library route 132,545 -> 134,094 of 135,111; modules 555 of 558) -- ADR-097 ledger, owner-signed +1,549 unchanged.
#: 2026-11-12 TASK-34000.29/.40/.82 polish-1b rebased a sixth time, onto dev 26b2e677dd (which keeps the PR #3361 constant 427,830 and itself now measures 427,048): 427,969 -> 428,597 (same-session paired arms: a `git archive 26b2e677dd` export 557 modules / 427,048 LOC vs head 557 / 428,597, +1,549, the owner-signed delta -- dev's own +628 since 4b90eb860b sits outside the library route, which dev measures at 132,545 both times; library route 132,545 -> 134,094 of 135,111; modules 557 of 558, ui-ready 1039/1040, first-send 94/94 and boot import 687/688 the same on both arms) -- ADR-097 ledger, owner-signed +1,549 unchanged.
#: 2026-11-19 TASK-34000.29/.40/.82 polish-1b rebased an eighth time, onto dev a6df4d8d48 (which keeps the PR #3361 constant 427,830 while dev itself now measures 423,403: TASK-36952.3 moved the Media bodies out of `UI/Screens/library_screen.py` into the lazily imported media controller, off the walk): 428,597 -> 424,952 (same-session paired arms: a `git archive a6df4d8d48` export 558 modules / 423,403 LOC vs head 558 / 424,932, +1,529 -- rebase 7's +1,548 less the 19 polish-1b lines that moved with those bodies out of the walk; the constant is dev's measured size + 1,549, the owner-signed delta, so it falls 2,878 below dev's constant; library route 127,195 -> 128,724 of 135,111; modules 558 of 558, ui-ready 1039/1040, first-send 90/90 and boot import 687/688 the same on both arms) -- ADR-097 ledger, owner-signed +1,549; measures +1,529.
MAX_PASS_ADDED_LOC = 424_952
#: Historical B2b source pin only (TASK-33910.4): 425,347 -> 440,410;
#: integration retains current dev 426,512 above. The old measurement at
#: B2b's Task 5 (425,410) plus ADR-097's standard 15,000-line slack, modules
#: unchanged (558). Task 5 is B2b's first commit over the ceiling, so the
#: re-pin lands there (controller ruling, 2026-10-29: dev's own growth to
#: 38c9d2edcf moved the first breach from the plan's Task 10 to Task 5).
#: Dev 38c9d2edcf measured 425,011; B2b's glue to Task 5 adds 399 LOC
#: (Roleplay route 57,676 -> 58,076, Settings -1) in personas_screen,
#: roleplay_frame_state, roleplay_list_window_state and the Inspector pane,
#: net of the library pane's and the file picker's cuts; its two new modules
#: (the import sniff, the choice modal) stay lazy. Owner decisions D6,
#: 2026-10-26 ("Pre-authorise LOC (Rec.)": a LOC-only re-pin; a new
#: pre-imported module stays a STOP) and D6a, 2026-10-29 ("Pin + 15,000
#: slack (Rec.)"); ADR-097 ledger.
#: 2026-11-05: this B2b note predates polish-1b's raise of MAX_PASS_ADDED_LOC above; its "current dev 426,512" is dev 29592ecc9b's measurement.

#: TASK-31552 pinned 123,319 (Library 113,319 + 10,000 slack). TASK-33260
#: re-pin: Library 125,111 measured + 10,000 slack; TASK-33276 pays it down.
MAX_SINGLE_ROUTE_ADDED_LOC = 135_111

#: tldw_chatbook modules the first-send warm-up adds beyond app + chat.
#: New row, owner decision 2026-10-20 ("Measure, then merge", TASK-33620.15.13):
#: since TASK-33620.15.5 the pass also imports the Console's first-send
#: modules (``Chat/console_first_send_modules.py``) on the same daemon thread,
#: after the last route (TASK-33620.15.14), and the route walk above never ran
#: them. A separate row rather than a raise of MAX_PASS_ADDED_MODULES: the
#: route census stays comparable with its history. This one is measured from
#: the same start (app + chat), so it is an upper bound on what the warm-up
#: adds once the routes have run.
#: Pinned at the measurement on 2026-10-20 (origin/dev 2d071d6d71 plus the
#: warm-up list), modules exactly, no slack. RATCHET (ADR-097): never rises.
#: No LOC row: a LOC pin with no slack would fail every edit that adds a line
#: to one of these Console modules; the per-entry LOC is printed instead.
#: 2026-11-05 (TASK-33620.15.53): ``Agents.agent_lesson_promotion`` takes the
#: last slot, 93 -> 94 at this limit, not a raise (the owner declined one on
#: 2026-10-31). Its ``Notes.agent_lessons`` import moved into the one function
#: that uses it, so it adds one module, not two. The review service a first
#: send also imported stays out: an ordinary turn no longer loads it.
#: 2026-11-18 (TASK-41533, after #3627 / TASK-41800; rebased onto dev
#: 8be7babc14 on 2026-11-19): this census reads 90, and the limit is lowered
#: to match. Two changes took it to 99.
#: ``RAG_Search.scope_evidence`` (TASK-36947.3) is listed because a first
#: Automatic send's evidence capture imports it on the UI loop. TASK-41319
#: took ``Chat.console_ordinary_tree`` off the boot path, so the listed
#: ``console_agent_reply`` now brings it in,
#: with ``Agents.ordinary_tree``, ``Agents.execution_capacity`` and
#: ``Workspaces.worktree_activity``. That is five new modules. They are paid
#: for in two steps:
#: - #3627 (TASK-41800, e5f0484644) removed five modules from the census
#:   only, 99 -> 94: app_served, Canvas.compilation, Canvas.profiles,
#:   Canvas.runtime_assets and Workspaces.worktree_activity. A booted Console
#:   already holds all five, so the live warm-up does not change.
#: - #3533 (395d2e8b91, 59365c0a36) removed four, 94 -> 90: it unlisted
#:   served_relay_publisher (served mode only) and Guardian.settings (which
#:   startup already holds), and each took its package, ``Web_Server`` and
#:   ``Guardian``, out of the census. It reads 90 on dev 8be7babc14 and here.
#:   This branch also unlisted textual_serve, a third-party step listed only
#:   for the relay publisher.
#: The limit drops 94 -> 90 (ADR-097's tightening convention). This row was
#: pinned exactly, with no slack, so headroom it frees is banked rather than
#: left to be used up silently, which is how the collision happened. When
#: #3571 unlists scope_evidence, the limit should drop again, to 89, and the
#: owner's "Accept until #3571" closes.
#: Live, measured from a warm boot after a 3 s settle and the screen-route
#: walk (where the real warm-up starts), the native warm-up loads 78 modules
#: (3 of 3 runs on this branch and on dev 8be7babc14, review r16cs-rb)
#: (80 on ffdf0c5472, which is dev d0486978dd plus round-16 waves 1 and 2
#: without this branch). The last in-budget trees, a94c4aec67 and
#: 5d1fc43130, load 77, so this is one live module more. That module is the
#: collision: those trees listed only one of scope_evidence and
#: agent_lesson_promotion, and this one lists both. It goes away when #3571
#: unlists scope_evidence. The owner accepted it until then ("Accept until
#: #3571", 2026-11-18). The ruling is recorded in TASK-41533 and in ADR-097's
#: exception ledger. Otherwise, the TASK-41319 trio's +3 is matched by the two
#: served-mode sheds and by ``MCP.console_snapshot``, which TASK-41308 made
#: resident at UI-ready. For information only: at today's file sizes that is
#: about 1,500 to 2,300 more lines. Counted right at ``_ui_ready`` with no
#: settle, one tree read 80 and 93 in two runs, so that count is not
#: comparable from one run to the next.
#: 2026-11-21 (TASK-40608): raised 90 -> 224 by owner decision ("Warm up after
#: UI ready", answered in the TASK-40608 work session that day; ADR-097
#: exception ledger). A first message in a project chat with local tools
#: still imported 102 application modules plus anyio and cryptography after
#: every listed step (about 0.5-0.7 s on Windows, inside the send): the
#: remote-binding status read, the personal-context, plugin and project-index
#: services, trace capture and the agent's local tool dispatch. They are now
#: the last block of the list. Counted from app + chat this census reads
#: 224: the 105 new entries bring 134 modules here, more than the 102
#: measured live, because the census starts before the screen routes. Pinned
#: exactly, no slack; the rule for every other entry is unchanged.
#: 2026-11-27 (TASK-40608, rebased onto dev c0a999302f): lowered 224 -> 203.
#: TASK-33620.15.57 had since made the warm-up's closing re-freeze book what
#: it imported as runtime growth, which must stay under ADR-198's compaction
#: floor (50,000 objects); with the whole project-chat block it booked
#: 53,988. The plugin services, trace capture, the profile tool provider and
#: anyio left the block (21 entries; the first project message imports them,
#: about 0.2 s there) and the warm-up books about 44,300. Census: 203, pinned
#: exactly.
MAX_FIRST_SEND_WARMUP_ADDED_MODULES = 203

_CENSUS_SCRIPT = """
import json
import sys
from types import SimpleNamespace

import tldw_chatbook.app as app_module
import tldw_chatbook.UI.Screens.chat_screen  # noqa: F401  (pre-warm, see docstring)


def tldw_modules():
    return {
        m
        for m in sys.modules
        if m.startswith("tldw_chatbook") and sys.modules[m] is not None
    }


def loc_of(mods):
    total = 0
    for name in mods:
        path = getattr(sys.modules.get(name), "__file__", None)
        if not path or not path.endswith(".py"):
            continue
        try:
            with open(path, "rb") as fh:
                total += sum(1 for _ in fh)
        except OSError:
            pass
    return total


routes = app_module.TldwCli._screen_preimport_route_order(SimpleNamespace())
baseline = tldw_modules()
rows = []
for route in routes:
    before = tldw_modules()
    route.load_screen_class()
    added = tldw_modules() - before
    rows.append(
        {
            "route": route.screen_name,
            "added_modules": len(added),
            "added_loc": loc_of(added),
            "modules": sorted(added),
        }
    )
    print(
        "ROUTE:{}:{}:{}".format(
            route.screen_name, len(added), rows[-1]["added_loc"]
        ),
        flush=True,
    )

final = tldw_modules() - baseline
print(
    "BUDGET_JSON:"
    + json.dumps(
        {
            "pass_added_modules": len(final),
            "pass_added_loc": loc_of(final),
            "routes": rows,
        }
    ),
    flush=True,
)
"""


#: The first-send warm-up's census (TASK-33620.15.13): the same starting
#: condition as the route walk (app + the initial Chat route), then
#: ``FIRST_SEND_MODULES`` in the warm-up's own order, one marginal row per
#: listed module. ``argv[1]`` is the heavy third-party set (JSON) whose new
#: arrivals are reported by name.
_WARMUP_CENSUS_SCRIPT = """
import importlib
import json
import sys

import tldw_chatbook.app  # noqa: F401
import tldw_chatbook.UI.Screens.chat_screen  # noqa: F401  (pre-warm, as above)
from tldw_chatbook.Chat.console_first_send_modules import FIRST_SEND_MODULES

heavy = json.loads(sys.argv[1])


def tldw_modules():
    return {
        m
        for m in sys.modules
        if m.startswith("tldw_chatbook") and sys.modules[m] is not None
    }


def loc_of(mods):
    total = 0
    for name in mods:
        path = getattr(sys.modules.get(name), "__file__", None)
        if not path or not path.endswith(".py"):
            continue
        try:
            with open(path, "rb") as fh:
                total += sum(1 for _ in fh)
        except OSError:
            pass
    return total


heavy_before = {m for m in heavy if m in sys.modules}
baseline = tldw_modules()
rows = []
for name in FIRST_SEND_MODULES:
    before = tldw_modules()
    heavy_seen = {m for m in heavy if m in sys.modules}
    importlib.import_module(name)
    added = tldw_modules() - before
    rows.append(
        {
            "entry": name,
            "added_modules": len(added),
            "added_loc": loc_of(added),
            "modules": sorted(added),
            "heavy": sorted(m for m in heavy if m in sys.modules and m not in heavy_seen),
        }
    )

final = tldw_modules() - baseline
print(
    "BUDGET_JSON:"
    + json.dumps(
        {
            "listed": list(FIRST_SEND_MODULES),
            "warmup_added_modules": len(final),
            "warmup_added_loc": loc_of(final),
            "heavy_added": sorted(m for m in heavy if m in sys.modules and m not in heavy_before),
            "entries": rows,
        }
    ),
    flush=True,
)
"""


def _run_census(tmp_path: Path, script: str = _CENSUS_SCRIPT, *args: str) -> dict:
    """Walk the pre-importer's route order in an isolated fresh interpreter.

    Fresh interpreter because `sys.modules` is process-global: an earlier
    test importing any screen module would deflate the census. Isolated
    HOME/XDG so importing the app never touches the developer's live
    profile.

    Args:
        tmp_path: Directory for the subprocess's isolated profile.
        script: The census to run (the route walk by default;
            ``_WARMUP_CENSUS_SCRIPT`` for the first-send warm-up).
        *args: Command-line arguments for ``script``.

    Returns:
        The census payload the script printed after ``BUDGET_JSON:``.
    """
    home = tmp_path / "home"
    data = tmp_path / "data"
    config_dir = tmp_path / "config"
    for directory in (home, data, config_dir):
        directory.mkdir(mode=0o700, exist_ok=True)

    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "XDG_DATA_HOME": str(data),
        "XDG_CONFIG_HOME": str(config_dir),
        "TLDW_TEST_MODE": "1",
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), str(REPO_ROOT / "packages/tldw_profile_core/src"))
        ),
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("TLDW_CONFIG_PATH", None)

    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"payload census subprocess failed (rc={result.returncode}):\n"
        f"stdout={result.stdout[-2000:]}\nstderr={result.stderr[-4000:]}"
    )
    payloads = [
        line[len("BUDGET_JSON:") :]
        for line in result.stdout.splitlines()
        if line.startswith("BUDGET_JSON:")
    ]
    assert payloads, f"census sentinel missing:\n{result.stdout[-2000:]}"
    return json.loads(payloads[-1])


def _route_table(census: dict) -> str:
    rows = sorted(census["routes"], key=lambda r: -r["added_loc"])
    return "\n".join(
        f"  {r['route']:<28} {r['added_modules']:>4} mods {r['added_loc']:>8} LOC"
        for r in rows
    )


def _snapshot_diff(census: dict, ratchet) -> str:
    """Diff the live census against the pinned snapshot, naming culprits.

    Two views: per-route LOC deltas (attribution is walk-order-dependent, see
    the module docstring) and the pass-wide module-name delta, which is
    order-independent and therefore the authoritative culprit list.

    Args:
        census: The live census payload (``routes`` rows with ``modules``).
        ratchet: shared ratchet helper.

    Returns:
        A multi-line report block.
    """
    snapshot = ratchet.load_json_snapshot("preimport-payload")
    pinned_routes = snapshot.get("routes", {})
    if not pinned_routes:
        return (
            "(no pinned snapshot at boot_budget_snapshots/"
            "preimport_payload.json -- regenerate deliberately with "
            f"`{ratchet.SNAPSHOT_REFRESH}`)"
        )
    live_loc = {r["route"]: r["added_loc"] for r in census["routes"]}
    pinned_loc = {name: row["loc"] for name, row in pinned_routes.items()}
    live_modules = {m for r in census["routes"] for m in r.get("modules", [])}
    pinned_modules = {m for row in pinned_routes.values() for m in row["modules"]}
    return (
        "vs pinned snapshot boot_budget_snapshots/preimport_payload.json:\n"
        + ratchet.format_byte_diff(live_loc, pinned_loc, "route")
        + "\npass-wide module set (order-independent -- trust this over "
        "row attribution):\n"
        + ratchet.format_name_delta(
            live_modules,
            pinned_modules,
            "module",
            added_note="these consumed the headroom; defer them or shed elsewhere",
        )
    )


@pytest.mark.integration
def test_preimport_pass_payload_stays_within_budget(tmp_path: Path, ratchet) -> None:
    """The registry walk's total marginal payload stays at its pinned size.

    Args:
        tmp_path: pytest fixture; isolated dir for the subprocess's profile.
        ratchet: shared ratchet helper (see ``conftest.py``).
    """
    census = _run_census(tmp_path)
    # Printed on pass too (visible under `-s`): the raise procedure in the
    # module docstring needs the current table, and a table only visible on
    # failure cannot be diffed against the pinned numbers.
    print(
        f"\nPREIMPORT PAYLOAD CENSUS: {census['pass_added_modules']} modules / "
        f"{census['pass_added_loc']} LOC added by the registry walk\n"
        f"{_route_table(census)}"
    )

    # Anti-vacuity: an empty or near-empty census means the walk did not
    # actually import the registry (e.g. the pre-warm accidentally pulled
    # everything, or route resolution broke) -- a budget trivially "met" by
    # measuring nothing is the tests-that-cannot-fail failure mode.
    assert census["pass_added_modules"] > 300, (
        f"census looks degenerate: only {census['pass_added_modules']} modules "
        f"added by the whole registry walk\n{_route_table(census)}"
    )
    heavy_routes = [r["route"] for r in census["routes"] if r["added_loc"] > 20_000]
    assert "library" in heavy_routes and "settings" in heavy_routes, (
        "census looks degenerate -- library/settings did not import their "
        f"closures:\n{_route_table(census)}"
    )

    diff = _snapshot_diff(census, ratchet)
    refresh = f"Deliberate snapshot refresh: `{ratchet.SNAPSHOT_REFRESH}`"
    assert census["pass_added_modules"] <= MAX_PASS_ADDED_MODULES, (
        f"pre-importer pass adds {census['pass_added_modules']} tldw modules "
        f"(ratchet limit {MAX_PASS_ADDED_MODULES}). Per-route census:\n"
        f"{_route_table(census)}\n{diff}\n"
        f"{ratchet.ratchet_policy('MAX_PASS_ADDED_MODULES')}\n{refresh}"
    )
    assert census["pass_added_loc"] <= MAX_PASS_ADDED_LOC, (
        f"pre-importer pass adds {census['pass_added_loc']} LOC "
        f"(ratchet limit {MAX_PASS_ADDED_LOC}). Per-route census:\n"
        f"{_route_table(census)}\n{diff}\n"
        f"{ratchet.ratchet_policy('MAX_PASS_ADDED_LOC')}\n{refresh}"
    )

    fattest = max(census["routes"], key=lambda r: r["added_loc"])
    assert fattest["added_loc"] <= MAX_SINGLE_ROUTE_ADDED_LOC, (
        f"route '{fattest['route']}' alone adds {fattest['added_loc']} LOC "
        f"(per-route ratchet limit {MAX_SINGLE_ROUTE_ADDED_LOC}). "
        f"Full census:\n{_route_table(census)}\n{diff}\n"
        f"{ratchet.ratchet_policy('MAX_SINGLE_ROUTE_ADDED_LOC')}\n{refresh}"
    )
    ratchet.emit_headroom(
        ratchet.headroom_line(
            "preimport-payload",
            [
                ("modules", census["pass_added_modules"], MAX_PASS_ADDED_MODULES),
                ("LOC", census["pass_added_loc"], MAX_PASS_ADDED_LOC),
                (
                    f"LOC fattest-route ({fattest['route']})",
                    fattest["added_loc"],
                    MAX_SINGLE_ROUTE_ADDED_LOC,
                ),
            ],
        )
    )


def _heavy_modules() -> tuple[str, ...]:
    """The boot guard's heavy third-party set, read from its own file."""
    path = Path(__file__).with_name("test_app_import_weight.py")
    spec = importlib.util.spec_from_file_location("tldw_perf_heavy_modules", path)
    assert spec is not None and spec.loader is not None, f"unloadable: {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.HEAVY_MODULES)


def _warmup_table(census: dict) -> str:
    rows = sorted(census["entries"], key=lambda r: -r["added_modules"])
    return "\n".join(
        f"  {r['entry'].removeprefix('tldw_chatbook.'):<52} "
        f"{r['added_modules']:>4} mods {r['added_loc']:>7} LOC"
        for r in rows
        if r["added_modules"]
    )


def _warmup_snapshot_diff(census: dict, ratchet) -> str:
    """Name what grew: new list entries, and new modules with the entry that pulls each in.

    Args:
        census: The live warm-up census (``entries`` rows with ``modules``).
        ratchet: shared ratchet helper.

    Returns:
        A multi-line report block.
    """
    snapshot = ratchet.load_json_snapshot("first-send-warmup")
    pinned_entries = snapshot.get("entries", {})
    if not pinned_entries:
        return (
            "(no pinned snapshot at boot_budget_snapshots/first_send_warmup.json "
            f"-- regenerate deliberately with `{ratchet.SNAPSHOT_REFRESH}`)"
        )
    pinned_modules = {m for row in pinned_entries.values() for m in row["modules"]}
    brought_by = {m: r["entry"] for r in census["entries"] for m in r["modules"]}
    new_modules = sorted(set(brought_by) - pinned_modules)
    lines = [
        "vs pinned snapshot boot_budget_snapshots/first_send_warmup.json:",
        "listed entries:",
        ratchet.format_name_delta(
            census["listed"],
            snapshot.get("listed", []),
            "listed module",
            added_note="added to FIRST_SEND_MODULES",
        ),
    ]
    if new_modules:
        lines.append(
            f"  NEW modules ({len(new_modules)}) -- these consumed the headroom; "
            "defer them or shed elsewhere (pulled in by):"
        )
        lines.extend(
            f"    + {name} (by {brought_by[name].removeprefix('tldw_chatbook.')})"
            for name in new_modules
        )
    gone = sorted(pinned_modules - set(brought_by))
    if gone:
        lines.append(f"  modules no longer imported ({len(gone)}):")
        lines.extend(f"    - {name}" for name in gone)
    if not new_modules and not gone:
        lines.append("  module set identical to the snapshot.")
    return "\n".join(lines)


@pytest.mark.integration
def test_first_send_warmup_payload_stays_within_budget(tmp_path: Path, ratchet) -> None:
    """The pass's first-send warm-up adds no module and no heavy dependency unseen.

    TASK-33620.15.13: the warm-up runs on the pass's thread after the last
    route (TASK-33620.15.14), so its imports are pass payload too. Counted
    from app + chat, the same start as the route walk: an upper bound on what
    it adds once the routes have run. Red when a module is added to
    ``FIRST_SEND_MODULES`` or a listed module gains a top-level import of
    another tldw module (the message names it and the entry that pulls it
    in), or when the warm-up newly imports one of the boot guard's heavy
    third-party modules.

    Args:
        tmp_path: pytest fixture; isolated dir for the subprocess's profile.
        ratchet: shared ratchet helper (see ``conftest.py``).
    """
    heavy = _heavy_modules()
    census = _run_census(tmp_path, _WARMUP_CENSUS_SCRIPT, json.dumps(heavy))
    print(
        f"\nFIRST-SEND WARM-UP CENSUS: {census['warmup_added_modules']} modules / "
        f"{census['warmup_added_loc']} LOC added beyond app + chat\n"
        f"{_warmup_table(census)}"
    )

    # Anti-vacuity: the warm-up's closure is about ninety modules, and the
    # hooks package a first send runs is in it.
    assert census["warmup_added_modules"] > 60, _warmup_table(census)
    hooks = next(
        r
        for r in census["entries"]
        if r["entry"] == "tldw_chatbook.Agents.hooks_v2.lifecycle"
    )
    assert hooks["added_modules"] > 0, "the hooks package was already resident"

    # Served apps import their relay publisher during construction, before this pass.
    assert not any(
        "tldw_chatbook.Web_Server.served_relay_publisher" in row["modules"]
        for row in census["entries"]
    ), "the native first-send warm-up loaded the served-only relay publisher"

    heavy_rows = [(r["entry"], r["heavy"]) for r in census["entries"] if r["heavy"]]
    assert not census["heavy_added"], (
        f"the first-send warm-up imports heavy dependencies {census['heavy_added']} "
        f"(by entry: {heavy_rows}); defer them behind the call that needs them"
    )

    diff = _warmup_snapshot_diff(census, ratchet)
    refresh = f"Deliberate snapshot refresh: `{ratchet.SNAPSHOT_REFRESH}`"
    assert census["warmup_added_modules"] <= MAX_FIRST_SEND_WARMUP_ADDED_MODULES, (
        f"the first-send warm-up adds {census['warmup_added_modules']} tldw modules "
        f"(ratchet limit {MAX_FIRST_SEND_WARMUP_ADDED_MODULES}). Per entry:\n"
        f"{_warmup_table(census)}\n{diff}\n"
        f"{ratchet.ratchet_policy('MAX_FIRST_SEND_WARMUP_ADDED_MODULES')}\n{refresh}"
    )
    ratchet.emit_headroom(
        ratchet.headroom_line(
            "first-send-warmup",
            [
                (
                    "modules",
                    census["warmup_added_modules"],
                    MAX_FIRST_SEND_WARMUP_ADDED_MODULES,
                )
            ],
        )
    )
