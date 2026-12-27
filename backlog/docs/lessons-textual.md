# Lessons: Textual UI, Lifecycle, Focus & CSS

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-textual-archive.md](lessons-archive/lessons-textual-archive.md)
- See also: [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md), [lessons-console-wiring.md](lessons-console-wiring.md)

> Rules for `super().on_mount()`, container `.clear()`, mutable `reactive([])` defaults, exclusive worker `"default"` group cancellation, timer-path `Static.update()` / `Content.__eq__`, and self-awaited surface swaps are now enforced mechanically — see [lessons-index.md](lessons-index.md).

## Lifecycle, Mount & MRO Dispatch

- **Do not call `super().on_unmount()` (TASK-31418).** Just like `on_mount`, Textual walks the MRO for message handlers; calling `super()` runs the base teardown twice.
- **Base private `_on_*` handlers also run in the MRO walk — and run LAST (TASK-32251).** Inline state tweaks in a subclass handler can be undone by the base's `_on_*`.
- **Overriding an `@on`-decorated handler by name does not replace the base's handler (TASK-40132).** Both run unless the base hook is designed for override; similarly, monkeypatching an `@on`-decorated method on a class does not intercept already-bound dispatch tables.
- **Overriding `watch_<name>` replaces the base watcher.** Unlike message handlers, watchers are plain attribute dispatch — call `super().watch_<name>(...)` when extending one.
- **`is_mounted` is unreliable for both early and late lifecycle gates (TASK-34000.25, TASK-38979, TASK-36527):**
  - Inside `on_mount`, `is_mounted` is still `False`; gating mount-time apply on it turns mount setup into a no-op.
  - A one-shot close gated on `is_mounted` is lost if it lands between `push_screen` and mount.
  - During removal, `is_mounted` and `is_attached` stay `True` while `_pruning` is set; validate cached widget refs against pruning/recompose state, not just `is_mounted`.
  - `is_mounted` never turns `False` again in Textual 8.2.8, not even once the widget is gone, so `if not self.is_mounted: return` after an `await` stops nothing. Backup & Restore's guard (TASK-45308) trusted it and `is_attached`, and leaving while a list was being filled still ended the app; check `_pruning`. A guard around a callback also misses a worker that the callback starts: on the same screen the credential reviews ended the app past the repaired guard until they got the same rule (TASK-49467).
  - Textual still sends `Mount` to a screen it is removing, or one caught mounting past `App._exit`, though its children were never created. Guard the lookups once, in `on_event`, for all three flags: `_pruning`, `_closing`, `App._exit` (TASK-48461).
  - In a test, await what `remove()` returns before asserting a widget is gone: checking after one `pilot.pause()` failed 3 of 3 runs at a load average of 70 (TASK-48461).
  - A guard that drops `Mount` only hides the crash if other code still counts the widget as shown. With it, quick Speech rail presses left a blank Voice Mixer: test the view the user ends up on, not just that nothing raised (TASK-48547).
  - Dropping `Mount` also skips every flag `on_mount` sets. Dictation's "ignore start-up events" flag was one, so leaving mid-mount saved settings nobody had changed. Set such a flag in `__init__` (TASK-48551).
  - While a test holds a widget mid-mount, poll with `until` from `Tests/UI/removal_window.py`. `pilot.pause()` waits for the held widget too, and the test timed out after 300 s (TASK-48547).
  - A child of a widget whose recompose is only queued is not `_pruning` yet, and focus placed on it is lost on recompose (TASK-40293).
- **Do not `await widget.remove()` or `remove_children()` unshielded in an exclusive worker (TASK-48547).** Cancelling the worker cancels the message pumps the removal waits on, and the app's own. Two quick Speech rail presses stopped the app with no traceback. Use `await asyncio.shield(...)`.
- **Never name a widget method `_detach` (TASK-37960).** It silently shadows Textual's internal `_detach`.
- **Shutdown paths must use the module logger, never `self.log`.** Once the app exits, `self.log` raises `NoActiveAppError`.

- **A render that writes an `Input`, `Select` or `TextArea` can undo a change still on its way to the screen (TASK-47537, TASK-47538).** `Changed` needs several message-loop turns to bubble there; in between, a Chunking Lab render put the old value back, and "1" then "2" left "2". Number accepted changes in the widget's `post_message` and stamp the number on the message. Reading the count when the message is handled is too late: it may already include the next key, and the render then writes "1" over "12". An action that drains the edit queue before it saves or runs misses that change too, because the queue is still empty (TASK-47541). Wait on the numbers, with a limit.

## Screens, Modals, Workers & Timers

- **`Screen.dismiss()` pops the TOP screen, and re-pushing a dismissed screen before its pop finishes never mounts it again (TASK-33622.10, TASK-39165).** Verify screen ownership before dismissing and await/coordinate pop completion before re-pushing.
- **A widget mounted after the app stopped never starts and can never be removed (TASK-39072.1, TASK-49460).** `run_test` teardown calls `App._shutdown` without `_exit`, prunes the top screen first, and the screen below keeps rebuilding: one rebuild leaves a dead child, the next raises `DuplicateIds`. It looks like overlapping refreshes but is not: log `app.is_running` first. Guard the rebuild with `app.is_running`. In the shipped app a normal quit sets `_exit` first; only a crash exit has a brief gap.
- **`push_screen_wait` requires a worker context, and `run_worker` does not forward positional arguments.** Wrap callables with `functools.partial` or a closure.
- **Never pass a coroutine that blocks or awaits UI work to `app.call_later` (TASK-33622.16).** It is awaited directly on the app message pump and can freeze keyboard input while mouse clicks appear unaffected.
- **Never call `set_timer(0.0)`.** A zero-second timer silently never fires; use `call_later` or a positive delay.
- **`display = False` does not stop a widget's timers, and `Timer.pause()` cannot cancel an already-woken tick (TASK-38650).** Keep a strong reference to paused timers (or they are GC'd) and guard tick handlers against stale/hidden/recompose states.
- **`exit_on_error=False` hides worker crashes as missing widgets.** Log or surface worker exceptions explicitly.
- **Resumed screens restyle every node unless `ScreenResume` clears `refresh_styles` first (TASK-38950).** Check active category/view in screen-owned workers before mutating shared chrome.

## Focus, Keyboard & Scrolling

- **`refresh(recompose=True)` can orphan `app.focused` and soft-lock keyboard input (TASK-22281), and disabling/hiding a pressed button drops focus to `None` (TASK-34100.14).** Always restore focus to a live surviving control after recomposing or hiding the focused widget.
- **Focus order is visual `(y, x)`, not DOM order (TASK-21142).** Query `screen.focus_chain` instead of guessing from `can_focus` + `display`, and note that a button clipped past a row's edge still accepts Tab (TASK-38757) while a widget in a closed pane cannot be focused (TASK-38982).
- **To tell a user's focus move from Textual's own, watch `Screen._reset_focus` (TASK-49587).** Textual moves focus to a neighbour through it when the focused control is removed, hidden, disabled or blurred; every chosen move goes through `set_focus`. Comparing `screen.focused` before and after a repaint cannot tell the two apart: a Notes repaint either undid the user's click or took that neighbour for their choice. `BaseAppScreen.focus_place` keeps the difference.
- **A key sent again needs the app as its sender (TASK-49587).** A key held back during a repaint was re-posted with `app.post_message(event.copy())` from a callback of the repainted canvas, reached the focused control and then vanished. A message's sender is whatever message pump was active when it was made, here that canvas, and a message does not bubble past its sender. The driver sets the app: `event.copy().set_sender(app)`.
- **`widget.focus()` only queues the move (TASK-49587).** It posts `set_focus` with `app.call_later`, so the move is not made when the call returns. In the real app, `/` right after Enter on a folder reached `on_key` in the same millisecond the list's repaint started: the filter was gone when the queued move ran, `BaseAppScreen.set_focus` refused it, and focus went back to the folder (1 of 11 tries, with the rest of the fix already in). No test had caught it, because each sent its key well before or during the repaint.
- **Textual focuses a clicked widget BEFORE the press bubbles.** Click-outside dismissal must not blindly restore a popup's opener; `Button.press()` never moves focus (TASK-38981).
- **Inside a modal confirm callback, `screen.focused` still sees the modal, not the underlying screen (TASK-40318).** Restore underlying focus after dismissal.
- **Screen's `Tab` binding is not `priority`, and terminal `Alt+<letter>` also delivers the letter to focused inputs.** `pilot.press` hides both; verify in a real terminal when touching keybindings.
- **Until the next layout, a recomposed widget's old children are still under the mouse (TASK-49936).** About 3 in 10 real clicks on the Notes filter around a repaint of the list did nothing. A press on a removed Input or Static raises inside Textual, and `TextSelectionCrashGuard` logs and drops it. One on a removed Button ends in its closed queue, one whose release comes after the repaint makes no `Click`, since it hit two widgets, and a button removed before it has handled its `Click` ignores it (a rebuild that is due, `_recompose_required`, is enough; the keeper of TASK-42150 only rescues a `Pressed` that was already posted). None of the three leaves a log line. `RECOMPOSE_KEEPS_CLICKS` carries a click over. `pilot.click` hides all of this, because it skips `App.on_event`; send events through the driver: `event.set_sender(app); app._driver.send_message(event)`.
- **Two clicks sent on in one go can act in the wrong order (TASK-49936).** `Button.Pressed` climbs one message queue per DOM level, so a click on a row acted before an earlier one on "Select", three containers deep. A key and a click as well: Backspace, Enter and the arrows are bindings, looked up only once the key has come up to the app, and by then the click has moved focus. A letter is safe, the `Input` takes it on the way. Let a frame pass between them.
- **A list row's DOM id is its place, not its record (TASK-49936).** `#library-notes-trash-restore-2` is another note's button once a row above it has gone. Whatever finds a control again after a repaint must compare the record it acts on (`note_id`, or `name`), and do nothing if there is none to compare.
- **Scrolling traps:**
  - `focus()` starts an animated scroll that can override an immediate reveal (TASK-40318).
  - `Collapsible` scrolls itself into view on programmatic `collapsed` changes too.
  - Textual never re-scrolls the focused widget on resize; a clamped scroll restore should watch the scroll owner's `virtual_size` rather than retrying fixed hops (TASK-40299).
  - `allow_vertical_scroll` is `False` until content actually overflows.
  - A rebuilt list is at the top in its first layout, and `scroll_to` before that layout clamps to 0. Restoring the offset "after refresh" showed the top rows of the Notes list for 0.1 to 0.4 s, and clicks met the wrong row. `RECOMPOSE_KEEPS_SCROLL` sets the offset before the first layout. Not so a `TextArea`: it has a range before that, its number of lines. Making it wait for the layout too showed the text of an open note at its cursor's line for a frame (TASK-49936).
  - Before you stop a list from jumping to its top, find out what counts on the jump. The entry to Notes focuses the first note, and a note just created is the first of its folder: both were out of view once the list kept its place. No test had a scrolled list there; a probe that went through every way in, on both builds, showed it (TASK-49936).
- **An `Input` built with a value posts `Changed`, as if the user had typed it (TASK-49936).** The event climbs its parents' queues, and a pane that is rebuilding holds it back. One came 2.3 s late, when the next note was already open, and put the old title into that note's draft. The draft counted as changed, so a note nobody had edited was saved and moved to the top of "Newest" (6 of about 136 pairs of quick clicks). Build the field inside `with self.prevent(Input.Changed):`; that covers the mount too.

## Layout, Geometry, CSS & Widgets

- **Escape user/dynamic strings before putting them in widgets (TASK-34400).** Square brackets are parsed as Rich/Textual markup — unescaped `[Word]` vanishes silently or crashes the app on malformed tags. Use the right escaper for the active parser.
- **Layout & sizing gotchas:**
  - `Widget.size` excludes borders/padding; `outer_size` includes them.
  - `Button.label` repaints without re-laying out, wrapping longer text inside the old box (TASK-34000.22), and `Button` raises at 2 content cells (TASK-38740).
  - An empty `Static` still occupies its row — set `display = False` to collapse it. A `Static` with no width takes the whole row (TASK-38757); `width: auto` on a card container can render blank.
  - `call_after_refresh` is two message hops, not a guaranteed layout pass; measure a surviving container rather than a freshly recomposed child (TASK-34000.25, TASK-32554).
  - Reserve scrollbar gutters on panes whose content just fits so focus borders do not flip scrollbars.
- **CSS cascade traps:**
  - `A:focus-within B` restyles `B` only if `A` carries its own `:focus-within` rule (TASK-33007.3).
  - A one-edge `margin-bottom` replaces the entire `margin` shorthand.
  - Widening `#card > .row` to `#card .row` captures nested groups' rows.
  - Widget `DEFAULT_CSS`/`BUNDLED_CSS` cannot override app-tier rules (TASK-32250).
- **Control-specific traps:**
  - `Select` posts `Changed` on mount when preselected, its constructor choice is not yet its reactive value (TASK-38542), and narrowing options orphans saved values (TASK-33002). `set_options` drops the open list's highlighted row, so a render that calls it every time loses the choice being made: call it only when the options change (TASK-47538). Keep control sentinels outside the saved ID domain (TASK-32776).
  - `DataTable.clear()` posts `RowHighlighted` for row 0 before rows return; never carry a row index across an `await` — capture row identity.
  - `ToggleButton` / `RadioButton` is one row tall even with `text-wrap: wrap`.
  - User-visible hotkeys live in four places (bindings, footer/hints, help/command palette, docs) — sweep all four.
