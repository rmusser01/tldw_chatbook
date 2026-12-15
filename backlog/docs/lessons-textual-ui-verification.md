# Lessons: Textual UI verification

Read alongside [the general testing evidence lessons](lessons-testing-evidence.md).

## A widget mounted in a bare App has none of the Console's stylesheet, so a layout pin there passes on a broken layout (TASK-34100.3.1, 2026-11-28)

**Incident.** AC#7 added a line to the dispatch-recovery panel saying why Retry anyway is unavailable. Live at 80x24 the panel (max-height 8) then painted neither button: Discard, the one working action, sat below its fold (`setup-wizard-ux-qa/evidence/g04v6-oai/10-panel-at-80x24.txt`). The first pin mounted `ConsoleDispatchRecoveryRegion` in a bare `App` with `CSS_PATH = TldwCli.CSS_PATH`, and it passed on the broken layout as well. In that host `styles.max_height` was `None` and the region filled the whole screen: the widget's `BUNDLED_CSS` reaches the app through the generated widget-default sheets, and the `ds-panel` border and padding come from the Console. Remounted on the real Console screen (`_ready_host` plus `_mounted_console` from `Tests/UI/test_console_dictation.py`), the pin was red at 80 columns on the old layout (`{'discard': 0, 'retry anyway': 0}` painted rows) and green after the fix.

**What to do.** Assert geometry (fold, clipping, what fits at a width) only on the real screen the widget lives in, and count what the compositor paints (`screen.find_widget(w)`, then the region intersected with its clip), not what the widget tree holds. Before trusting such a pin, run it once against the layout it is meant to catch, and read `styles.max_height` (or the property in question) to confirm the stylesheet actually loaded.

**Update, review r1 (2026-11-28).** The remounted pin was still too weak: it asserted that each widget painted at least one row, and passed with the reason clipped to 1 of its 3 rows ("Retry anyway is unavailable because", `g04v6-oai/11`). Its gateway also lacked `cached_context_window`, so the Console's 0.25 s readiness poll failed it from a timer under load (2 of 6 paired runs). Assert painted rows equal the widget's height, give the mounted Console a gateway that answers what the screen polls, and wait for layout instead of one `pilot.pause()`; the fixed node passed 40 of 40 serial runs at load 21-34.

## Scratch UI diagnostics need the existing fixture plugin and an actual input-delivery witness

**Post-PR3207 book audit, 2026-10-22.** Two scratch audiobook probes outside
`Tests/` failed private-profile admission with `unsafe_parent: missing_parent`.
The decorator alone did not load the bootstrap fixtures. A scratch-local
`conftest.py` with `pytest_plugins = ["Tests.conftest"]` admitted the existing
native private profile without weakening any storage or ACL check. Those first
runs are setup failures, not product evidence.

The same audit then treated `Pilot.press()` task completion as key delivery
while a parent widget callback was deliberately held. Both controls failed that
oracle, although their child TextAreas already contained the typed `x`.
Pilot was still waiting for pump settlement. The qualified probe instead
witnessed the actual live child text before releasing the callback: the normal
import control passed and the later-edit retention assertion failed, with real
read/Generate content recorded. When holding a pump, prove the specific child
input was delivered rather than requiring the whole Pilot operation to settle.

## Replacing selected Input text in queued-message probes

**TASK-36361, 2026-10-22.** Three queued-input Settings probes used
`Input.insert_text_at_cursor` as if it replaced selected seed text. Their setup
assertions failed because the old text remained. Calling the actual control's
`Input.replace(later, 0, len(field.value))` supplied the intended replacement
while its `Changed` message remained queued. The three corrected baseline
cases then failed at the intended raw-draft retention assertions with unchanged
production source. The first three setup failures were excluded and both runs
were retained separately. Check the resulting live control text before treating
a failed race probe as product evidence.

## A flow that passes on the factory app can stall on the real app

**TASK-38970, 2026-11-10.** The User Guide driver re-ran the mounted Watchlists
UAT's flow on a real `TldwCli` instead of `Tests/UI/app_factory._build_test_app`.
It stalled three ways before completing. The real context meter called
`cached_context_window` on the scripted gateway, which the factory app never
did. Plain chat's light tool surface offered no Watchlists tools, so
`load_tools` failed and an approved call came back "Tool not permitted"; the
fix was `[tools] full_agent_tools_enabled = true`. An approval loop that marked
a round done when it pressed **Allow once** stalled because the first press
landed while the button was still disabled, and `Button.press()` on a disabled
button does nothing. Before reusing a factory-app flow on the real app, list
what the factory configures, and press a control only once `disabled` is
False.

## At 80x24 the voice chip's real budget is 28 cells, not WARMUP_MESSAGE_MAX_CELLS (TASK-33621.21, 2026-11-21)

**Incident.** The still-preparing note was first written as "Still preparing… keep
waiting or Cancel" ("◐ " + 39 = 41 cells). The chip itself painted whole at
80x24, and only a compositor-cell check of the mic button caught that Cancel was
gone: `_painted_cells` returned `''` for it. A throwaway probe of the real
ChatScreen measured why. While preparing, the chip is exempt from the width cap
and the draft is already at 0 cells, so every extra chip cell pushes the action
row off the right edge: a 28-cell chip ("◐ Still preparing… or Cancel") keeps
all 11 cells of Cancel, 29 clips its padding, 31 clips the label, 41 removes it.
`WARMUP_MESSAGE_MAX_CELLS = 40` (written for an older 42-cell chip) would allow
copy that hides Cancel, and the busy copy's full-width presentation offers 41
cells at 80 columns. At 100 columns the 41-cell copy fits.

**What to do.** For any preparing-chip copy, assert the mic button's painted
cells at 80x24 (`_painted_cells(screen, mic)`), not just the chip's own render
line. Keep chip copy within 28 cells including the glyph. "◐ Downloading speech
model… 1.2 GB" (36 cells) is already over it; only a test-only download probe
reaches it today, so check it again when TASK-33621.110 adds real progress.

## A modal's `_closed` "set too late at Unmount" was Textual's own flag, set before any child leaves (TASK-47111, 2026-12-15)

**Incident.** TASK-47106's survey filed `ConsoleSessionSwitcherModal._request_is_current` as racing a removal: it checks `self._closed`, which the modal sets in `on_unmount` (and to `False` in `__init__`), and Textual drops a screen's children before Unmount. The removal-window test (`hold_exit` on the probed query Input, `dismiss(None)`, release the History page once the results list had gone) passed on the unfixed code. A debug print in the window showed `_closed` already `True` with only the held Input left: `_closed` is `MessagePump._closed`, which Textual sets when the screen's queue reads the close sentinel. That happens in the screen's own loop, before its `_message_loop_exit` asks any child to leave, so a screen's `_closed` covers the whole window; `on_unmount` only repeats it. Swapping the check for a flag set at Unmount turned the test red with the exact crash (`WorkerFailed: NoMatches('#console-switcher-results')`), so the test stays as a pin.

**What to do.** Before calling a removal guard late, check whether its flag is a Textual attribute (`_closed`, `_closing`, `_pruning`, `_running` all live on `MessagePump`/`DOMNode`), and run the removal-window test on the unfixed code first: a test that passes there is evidence the site is already defended, not that the test is weak (prove the test's teeth with a negative control). Any node's children leave only after its own queue closes, so its own `_closing`/`_closed` covers lookups into its subtree; a lookup outside it (`self.screen.query_one(...)`) can find a node that left first and needs `_pruning`, which `App._prune` sets on the whole removed subtree at once. `self._pruning or self._closing` (TASK-47106's pattern) covers both.
