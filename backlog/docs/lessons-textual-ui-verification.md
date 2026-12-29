# Lessons: Textual UI verification

Read alongside [the general testing evidence lessons](lessons-testing-evidence.md).

## Verify focus before sending a Settings shortcut (TASK-659.5, 2026-12-13)

In the Console budget keyboard journey, two compact runs still showed
“staged” after a combined Escape and S. One expected an invalid wall-clock
message and the other expected a simulated write failure. The wide runs
spent their 300-second timeout tabbing back through unrelated controls.

Release the input with Escape, let Textual process focus, and check that
the input has lost focus before pressing S. Count calls to the failing
writer to distinguish a missed shortcut from a persistence failure.
Exercise Tab through the fields under test and focus a field directly
when revisiting it for a separate correction.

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

## A Mac does not show what Linux sends when a terminal closes (TASK-48440, 2026-12-23)

Closing the terminal quit Chatbook cleanly in every macOS run and in the
pseudo-terminal test. The review then found that the Linux kernel sends a
SIGCONT along with its SIGHUP, and that Textual answers SIGCONT by starting its
output and input threads again, even in the middle of a quit. Sending SIGCONT to
the macOS app by hand, ten times a second, showed the damage: the quit was cut
off at its deadline, the local model server stayed behind and four write-ahead
logs kept their rows.

With another profile open inside it, the app quit cleanly too, as long as it had
been started from a shell: a shell passes the hangup on to its whole job. The
kernel gives it only to the program that owns the terminal. Started directly,
the app waited until its deadline for a child that had not been told.

When a change depends on a signal or on the terminal:

- Look up what the other platform sends (a shell script with `trap` under
  `script` in any Linux container shows it), and send that yourself in the test
  and in one live run.
- Run it both below a shell and as the terminal's own program.
- Leave the test's terminal unread before you close it: an app that is blocked
  on its full output queue never reaches its quit steps, and a terminal that is
  read to the end hides that.

## A CSS negative control in a widget's `BUNDLED_CSS` changes nothing at runtime (TASK-46522, 2026-12-14)

**Incident.** A pin that three recovery buttons are painted whole at 80 columns needed a control showing it can see clipping. The first control raised `min-width` in `ConsoleDispatchRecoveryRegion.BUNDLED_CSS`, and the pin still passed: the app reads the generated `css/widget_defaults_self.tcss`, not the class attribute, until the bundle is rebuilt. The same edit in `widget_defaults_self.tcss` clipped Discard to 12 of its 30 columns, and the pin failed.

**What to do.** Make a CSS control in the sheet the app loads (`css/widget_defaults_self.tcss` for a widget's defaults), check that it changed what the test measures, and restore the file from git afterwards.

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

## In a removal window the failing lookup is timing, so a "no crash" test cannot pin every guard (TASK-47123, 2026-12-14)

**Incident.** Personas' single-delete test held the backend delete, popped the screen with the footer's exit held, and released once the Inspector had left. The same test on the same code ended the app at `NoMatches('.personas-character-tts-profile')` in one run and at `NoMatches('PersonasPreviewPane')` in the next: the removal keeps dropping children while the worker resumes, so which lookup fails first depends on how far it got. The bulk-delete repaint test likewise failed at `.loading-text` or at `#personas-library-rows` depending on what it waited for. A one-guard mutation pass then showed the cost: with the guard right after the backend delete removed, all 13 new cases still passed, because a later guard (after the repaint's preview reset) caught the same leave in those runs. Only an added assertion that nothing repaints after the leave (no `preview.reset` call while the screen is `_pruning`) made that mutation fail both times.

**What to do.** Put the removal check right after the await, before the first DOM work, not just before the lookup the traceback named. To pin a guard that a later guard can mask, assert what must not run after the leave (a call recorded while `_pruning`), not only that the worker did not ERROR; then confirm it with a mutation that removes just that guard.

## A removal-window caller list found by reading over-counts: two of four were already fenced (TASK-47508, 2026-12-14)

**Incident.** TASK-47508 named four Personas callers that start a character-list refresh after their own awaits with no removal check. Two did crash on dev with `NoMatches('.loading-text')`: the Duplicate under the Discard guard's worker, and the Actor Pack worker's stale-commit refresh. The other two could not reach the refresh on a screen being removed. `_land_import`'s landing check asks `self.app.screen is self`, which turns False inside `pop_screen()`, before the removal starts, and nothing awaits between that check and the refresh (TASK-47123 guarded `_run_guarded`'s drain). `_after_character_save` runs only while `_character_save_authority_is_current` holds, and that asks the editor's `display`, which `DOMNode.display` reports False for any `_pruning` node. A probe (a character save held in its persist, Personas popped in the window, the unfixed overlay) confirmed it: `_after_character_save` never ran, no refresh started, the app kept running. Separately, the root fix in the shared overlay alone moved the Duplicate's crash one step on, to `_select_character`'s `NoMatches('PersonasPreviewPane')`.

**What to do.** Before writing a removal-window test for a site found by reading, trace back from it to the last await and list every check in between. `app.screen is self` (false from the pop) and a widget's `display` (false while pruning) are already removal-aware; `is_mounted` and `is_attached` are not. Test the paths that survive and record the check that fences each of the others. After a root fix in a shared helper, re-run every caller's test: a caller that queries the DOM after the helper returns needs its own check.
## A modal's `_closed` "set too late at Unmount" was Textual's own flag, set before any child leaves (TASK-47111, 2026-12-15)

**Incident.** TASK-47106's survey filed `ConsoleSessionSwitcherModal._request_is_current` as racing a removal: it checks `self._closed`, which the modal sets in `on_unmount` (and to `False` in `__init__`), and Textual drops a screen's children before Unmount. The removal-window test (`hold_exit` on the probed query Input, `dismiss(None)`, release the History page once the results list had gone) passed on the unfixed code. A debug print in the window showed `_closed` already `True` with only the held Input left: `_closed` is `MessagePump._closed`, which Textual sets when the screen's queue reads the close sentinel. That happens in the screen's own loop, before its `_message_loop_exit` asks any child to leave, so a screen's `_closed` covers the whole window; `on_unmount` only repeats it. Swapping the check for a flag set at Unmount turned the test red with the exact crash (`WorkerFailed: NoMatches('#console-switcher-results')`), so the test stays as a pin.

**What to do.** Before calling a removal guard late, check whether its flag is a Textual attribute (`_closed`, `_closing`, `_pruning`, `_running` all live on `MessagePump`/`DOMNode`), and run the removal-window test on the unfixed code first: a test that passes there is evidence the site is already defended, not that the test is weak (prove the test's teeth with a negative control). Any node's children leave only after its own queue closes, so its own `_closing`/`_closed` covers lookups into its subtree; a lookup outside it (`self.screen.query_one(...)`) can find a node that left first and needs `_pruning`, which `App._prune` sets on the whole removed subtree at once. `self._pruning or self._closing` (TASK-47106's pattern) covers both.

## Check the first and last painted lines after keyboard focus

**TASK-47560.18, 2026-12-16.** At 100×30, Tab skipped a disabled
**Create audio script** button. Making the explanation focusable brought it
into view, but the global focus outline covered its first and last lines.
The focused widget contained “Optional scripts” while the terminal frame
omitted it. A left border and focus colors kept the text visible.
`Tests/Watchlists/test_briefing_reading.py` now tabs to the explanation,
waits for scrolling and checks the words in the rendered cells.

## A screen pushed during the app's start-up shares its rows with the main container

**TASK-55219, 2026-12-28.** A layout test for the audiobook pane built the app
with `_build_test_app()`, pushed `STTSScreen` at once and measured it at 200×60.
The pane had 49 rows at first and 21 a moment later, so a widget that fits on
the real screen was reported as cut. When the splash screen closes, `app.py`
mounts `Container#screen-container` with `self.mount(...)`, which puts it on the
screen on top. That was the pushed one, and each took half of the free rows.
Letting the app open the screen itself (`_build_test_app("stts")`, then waiting
until `app.screen` is that screen) gave 49 rows in every look.

**What to do.** For a test that counts rows, make the screen the app's start
screen and wait for it. When a region is smaller than expected, print the
children of the screen and their regions before changing any CSS.
