# Lessons: Textual UI, Lifecycle, Focus & CSS

- Index & mechanically enforced rules: [lessons-index.md](lessons-index.md)
- Full historical incident archive (verbatim): [lessons-textual-archive.md](lessons-archive/lessons-textual-archive.md)
- See also: [lessons-textual-ui-verification.md](lessons-textual-ui-verification.md), [lessons-console-wiring.md](lessons-console-wiring.md)

> Rules for `super().on_mount()`, container `.clear()`, mutable `reactive([])` defaults, exclusive worker `"default"` group cancellation, timer-path `Static.update()` / `Content.__eq__`, and self-awaited surface swaps are now enforced mechanically — see [lessons-index.md](lessons-index.md).

## Lifecycle, Mount & MRO Dispatch

- **Do not call `super().on_unmount()` (TASK-31418).** Just like `on_mount`, Textual walks the MRO for message handlers; calling `super()` runs the base teardown twice.
- **`call_after_refresh` queues on the screen on top, not on the caller (TASK-54387).** Textual's `_on_invoke_later` hands the callback to `app.screen`. Asked for under another screen, it is lost when that screen closes before its next idle. The Console's control-bar run went with a closing Settings, its "scheduled" flag stayed set, and every later full sync waited for it. Flagged work that needs no fresh layout uses `call_later`, which stays with the caller; work that measures layout must clear its flag another way when the screen on top closes.
- **Base private `_on_*` handlers also run in the MRO walk — and run LAST (TASK-32251).** Inline state tweaks in a subclass handler can be undone by the base's `_on_*`.
- **Overriding an `@on`-decorated handler by name does not replace the base's handler (TASK-40132).** Both run unless the base hook is designed for override; similarly, monkeypatching an `@on`-decorated method on a class does not intercept already-bound dispatch tables.
- **Overriding `watch_<name>` replaces the base watcher.** Unlike message handlers, watchers are plain attribute dispatch — call `super().watch_<name>(...)` when extending one.
- **`is_mounted` is unreliable for both early and late lifecycle gates (TASK-34000.25, TASK-38979, TASK-36527):**
  - Inside `on_mount`, `is_mounted` is still `False`; gating mount-time apply on it turns mount setup into a no-op.
  - A one-shot close gated on `is_mounted` is lost if it lands between `push_screen` and mount.
  - During removal, `is_mounted` and `is_attached` stay `True` while `_pruning` is set; validate cached widget refs against pruning/recompose state, not just `is_mounted`.
  - `is_mounted` never turns `False` again in Textual 8.2.8, not even once the widget is gone, so `if not self.is_mounted: return` after an `await` stops nothing. Backup & Restore's guard (TASK-45308) trusted it and `is_attached`, and leaving while a list was being filled still ended the app; check `_pruning`. A guard around a callback also misses a worker that the callback starts: on the same screen the credential reviews ended the app past the repaired guard until they got the same rule (TASK-49467).
  - Textual still sends `Mount` to a screen it is removing, or one caught mounting past `App._exit`, though its children were never created. Guard the lookups once, in `on_event`, for all three flags: `_pruning`, `_closing`, `App._exit` (TASK-48461).
  - In a test, a new screen is `app.screen` before its widgets exist, so wait for `app.screen.is_mounted` as well as for its type. With only `isinstance`, one of 8 runs of a test hung at load 40. Repeating its steps showed why, in 1 of 21 rounds: `NoMatches` on the confirm button. The unanswered dialog then made leaving `run_test()` hang, so the log showed only a time limit (TASK-49543).
  - In a test, await what `remove()` returns before asserting a widget is gone: checking after one `pilot.pause()` failed 3 of 3 runs at a load average of 70 (TASK-48461).
  - A guard that drops `Mount` only hides the crash if other code still counts the widget as shown. With it, quick Speech rail presses left a blank Voice Mixer: test the view the user ends up on, not just that nothing raised (TASK-48547).
  - Dropping `Mount` also skips every flag `on_mount` sets. Dictation's "ignore start-up events" flag was one, so leaving mid-mount saved settings nobody had changed. Set such a flag in `__init__` (TASK-48551).
  - While a test holds a widget mid-mount, poll with `until` from `Tests/UI/removal_window.py`. `pilot.pause()` waits for the held widget too, and the test timed out after 300 s (TASK-48547).
  - A child of a widget whose recompose is only queued is not `_pruning` yet, and focus placed on it is lost on recompose (TASK-40293).
- **Do not `await widget.remove()` or `remove_children()` unshielded in an exclusive worker (TASK-48547).** Cancelling the worker cancels the message pumps the removal waits on, and the app's own. Two quick Speech rail presses stopped the app with no traceback. Use `finish_removal(...)` or `replace_children(...)` from `UI/Navigation/surface_swap_guard.py`.
  - What the user sees depends on the removed widgets (TASK-54907). If one of them has children of its own, the app closes. If all are flat, the next worker repaints and nothing shows, but the area stays blank when no next worker comes.
  - Shield the removal together with the mount, and check after the removal that the replacement is still the newest. The shielded one runs on beside its successor, and both would mount the same ids.
- **A `WaitForScreenTimeout` on an app that is not busy can be a cancelled message pump (TASK-54431).** Pilot waits up to 30 s for one callback per widget, and a widget whose pump was cancelled never runs the callback it accepted. In CI it was Home's calendar: a new visit cancelled the exclusive refresh inside `remove_children()`. It looked like a slow runner, and it also left the list blank for the user. Look for an exclusive worker that awaits a removal before you raise a limit.
- **Never name a widget method `_detach` (TASK-37960).** It silently shadows Textual's internal `_detach`.
- **Shutdown paths must use the module logger, never `self.log`.** Once the app exits, `self.log` raises `NoActiveAppError`.
- **A cancelled `await` on a removal no longer closes the app, but it still leaves the area empty (TASK-55021).** `CancelledRemovalGuard` shields the removed pumps in `App._prune`, and `BaseAppScreen.recompose` finishes a started whole-screen rebuild. A bare `App` in a test has neither. Everything after the `await` is still skipped, so set "already shown" flags after the mount, and do not count on a successor: on `dev`, two quick deep links into Library closed the app in 2 of 3 runs, and with the guard alone they left it without even a navigation bar.

- **A render that writes an `Input`, `Select` or `TextArea` can undo a change still on its way to the screen (TASK-47537, TASK-47538).** `Changed` needs several message-loop turns to bubble there; in between, a Chunking Lab render put the old value back, and "1" then "2" left "2". Number accepted changes in the widget's `post_message` and stamp the number on the message. Reading the count when the message is handled is too late: it may already include the next key, and the render then writes "1" over "12". An action that drains the edit queue before it saves or runs misses that change too, because the queue is still empty (TASK-47541). Wait on the numbers, with a limit.

## Screens, Modals, Workers & Timers

- **`Screen.dismiss()` pops the TOP screen, and re-pushing a dismissed screen before its pop finishes never mounts it again (TASK-33622.10, TASK-39165).** Verify screen ownership before dismissing and await/coordinate pop completion before re-pushing.
- **A widget mounted after the app stopped never starts and can never be removed (TASK-39072.1, TASK-49460).** `run_test` teardown calls `App._shutdown` without `_exit`, prunes the top screen first, and the screen below keeps rebuilding: one rebuild leaves a dead child, the next raises `DuplicateIds`. It looks like overlapping refreshes but is not: log `app.is_running` first. Guard the rebuild with `app.is_running`. In the shipped app a normal quit sets `_exit` first; only a crash exit has a brief gap.
- **A message posted straight to the app can overtake the result of a dialog that has just closed (TASK-49943).** `Screen.dismiss()` queues the result for the app, which reads it only after its next message or once its queue is empty. The PocketTTS journey posted `NavigateToScreen` as soon as the setup wizard was gone: Roleplay opened first, then the setup's own result replaced it with Home. It failed on Linux CI, not on a Mac. A real key or click cannot overtake the result, because it goes through the app's queue. In a test, `await pilot.pause()` after the dialog has closed.
- **A mount that raises `DuplicateIds` leaves its widget in the parent, dead (Textual 8.2.8, TASK-56601).** Catching the error and retrying does not remove it. A second canvas repair in Library ran beside the one Library had already queued: the screen looked right, but every later `pilot.pause()` ended in `WaitForScreenTimeout`. When a pause times out, list the widgets of `screen.walk_children()` that have no `_task`. Before you add a repair, check whether the swap already queues one.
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
- **`widget.focus()` only queues the move (TASK-49587).** It posts `set_focus` with `app.call_later`, so the move is not made when the call returns. In the real app, `/` right after Enter on a folder reached `on_key` in the same millisecond the list's repaint started: the filter was gone when the queued move ran, `BaseAppScreen.set_focus` refused it, and focus went back to the folder. Down three times, or `/` and three letters, sent at once, all reached the control that had focus before the first of them moved it. To act after a key, follow it up: `call_later` on the focused control, then on each ancestor up to the app, and once more for the press that a button's binding posts.
- **The app hands a key to the focused control before the screen sees it (TASK-49587).** Keys held back in the screen's `on_key` during a repaint passed every mounted test. In the real app the text typed into the filter during a repaint still came out wrong in 9 of 9 tries: those keys had gone to the neighbour focus was parked on, and came up to the screen only when focus was back. Hold keys in `App.on_event` (`DetachedFocusGuard` asks the screen's `holds_key`), and check timing with bursts of keys in the real app.
- **A rebuilt `Input` loses the cursor and what the old one still had to type (TASK-49587).** Focus selects all of its text, so the next letter replaces it: focus it with `from_app_focus=True` and copy the old `selection`. And it is made from the text saved when the repaint was asked for, while the old box takes letters until it is removed. Read the old box when the new one is composed: a removed widget first works through its queue.
- **Textual focuses a clicked widget BEFORE the press bubbles.** Click-outside dismissal must not blindly restore a popup's opener; `Button.press()` never moves focus (TASK-38981).
- **Inside a modal confirm callback, `screen.focused` still sees the modal, not the underlying screen (TASK-40318).** Restore underlying focus after dismissal.
- **Screen's `Tab` binding is not `priority`, and terminal `Alt+<letter>` also delivers the letter to focused inputs.** `pilot.press` hides both; verify in a real terminal when touching keybindings.
- **Scrolling traps:**
  - `focus()` starts an animated scroll that can override an immediate reveal (TASK-40318).
  - `Collapsible` scrolls itself into view on programmatic `collapsed` changes too.
  - Textual never re-scrolls the focused widget on resize; a clamped scroll restore should watch the scroll owner's `virtual_size` rather than retrying fixed hops (TASK-40299).
  - `allow_vertical_scroll` is `False` until content actually overflows.

## Layout, Geometry, CSS & Widgets

- **Escape user/dynamic strings before putting them in widgets (TASK-34400).** Square brackets are parsed as Rich/Textual markup — unescaped `[Word]` vanishes silently or crashes the app on malformed tags. Use the right escaper for the active parser.
- **Layout & sizing gotchas:**
  - `Widget.size` excludes borders/padding; `outer_size` includes them.
  - `Button.label` repaints without re-laying out, wrapping longer text inside the old box (TASK-34000.22), and `Button` raises at 2 content cells (TASK-38740).
  - An empty `Static` still occupies its row — set `display = False` to collapse it. A `Static` with no width takes the whole row (TASK-38757); `width: auto` on a card container can render blank.
  - `call_after_refresh` is two message hops, not a guaranteed layout pass; measure a surviving container rather than a freshly recomposed child (TASK-34000.25, TASK-32554).
  - A widget that measures layout behind a "scheduled" flag lists `OwnScreenRefresh` (`console_bounded_section.py`) before its Textual base. Textual queues `call_after_refresh` on the screen on top; one closed before its next idle takes the callback along. With that order forced, both Console rails, their sections and the transcript's trimming stopped for good (TASK-54573).
  - While updates are held (`App.batch_update`) or a screen is covered, `call_after_refresh` runs at idle with no layout, so measure-and-retry loops spin forever — gate retries with `layout_follows_refresh(widget)` and wait on `screen.screen_layout_refresh_signal` (TASK-47241, TASK-55037).
  - `on_resize` can miss a width change: a `region` read between a style change and its layout may rebuild the compositor map, and the layout then sees no change and posts no `Resize`. Text that depends on the width belongs in `render()`, which Textual always runs again at a new size (TASK-53471: a path stayed fitted to 50 cells in 31).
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
