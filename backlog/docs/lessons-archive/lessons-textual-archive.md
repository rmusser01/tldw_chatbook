# Lessons: Textual framework traps

Working knowledge about the Textual version this repo pins (8.x, currently 8.2.8) —
API gotchas that cost a debug cycle when first met. Not decisions (see
`backlog/decisions/`) — these are traps that have actually cost time here, kept so the
next person does not rediscover them.

**Every entry states the incident that produced it.** A lesson without its evidence
decays into folklore, and folklore gets ignored. If you add one, bring the incident.

---

## A pushed modal's buttons are in the DOM before their first layout, so a click sent then hits (0, 0) (TASK-33910.5, 2026-11-30)

**Incident.** A Roleplay frame B3 test of the leave guard waited until `#roleplay-draft-save-continue` existed on the pushed `RoleplayDraftNavigationDialog`, then called `pilot.click` on it. Under load (`-n 8`, load average 30-47, with other test loops and ten `yes` processes running) it failed 4 of 180 runs. Each failure had the button displayed, its region `(0, 0, 0, 0)`, and `get_widget_at(0, 0)` returning the dialog. A pushed modal becomes the active screen and its buttons can be queried before its first layout gives them a region. `pilot.click` aims at the region it reads at the moment it is called, so the click landed on the dialog and returned False. Two more B3 tests had the same shape: Keep Open after Edit, type, Escape, Escape, and the delete modal's buttons. Once the wait also required a displayed, non-empty region, the leave-guard test passed 180 of 180 under the same load and each of the other sites 30 of 30, with no zero-region aim.

**What to do.** Before clicking a button on a modal the test just opened, wait until the button is displayed with a non-empty region, not just until it exists. `Tests/UI/test_roleplay_item_list_keys_app.py::_laid_out(screen, selector)` does this. Assert the click's return value, so a miss fails at the click and not three steps later. A `settle()` or pause between the existence wait and the click only hides the window under light load. Key presses do not aim at a region and are not affected. Dev's own `Tests/UI/test_roleplay_item_list_app.py` has two sites of this shape, found on 2026-11-30: `test_bulk_delete_names_five_and_the_rest_and_deletes_only_the_marked` clicks `#confirm-button`, and `test_also_in_goes_through_the_guard_and_stay_owes_nothing` clicks `#cancel-button`, each right after an existence wait. They exist on dev, and B3 does not fix them; TASK-33910.65 carries them.

## A focus rule on a one-row widget must set `outline: none`, or the global focus outline paints over its only line (TASK-33910.5, 2026-11-29)

**Incident.** Roleplay frame B3 made the header's blocked chip (`#personas-header-blocked`, a one-row `FittedText`) a Tab stop. Its `:focus` rule set only `text-style`. The journey test read the focused chip's computed `text_style` and passed. B3's live capture then showed the focused chip painting `┌──…──┐` over its own words at 120x36, 160x45 and 220x55. The global `*:focus { outline: solid $ds-focus-accent; }` in `core/_reset.tcss` still applies to the chip. Textual paints an outline over a widget's outermost lines (that file's own comment warns of it), so on a one-row widget the outline's top edge replaces the only row.

The fix added `outline: none;` to `#personas-header-blocked:focus`. The test now reads the chip's painted row while it is focused and requires "not ready" in it. Mutation M14-I, which drops the `outline: none`, turns that test red. B3's kind chips got the same `outline: none` in their own focus rule.

**What to do.** For a one-row widget that is not a Button (a `Static`, a `FittedText`, a chip), the app-wide `*:focus` outline erases the content. The widget needs an opt-out from that outline and a focus cue that does not touch the perimeter. Put the opt-out where `core/_reset.tcss` asks for it.
- That file points to the TASK-1160 block in `components/_lists.tcss`, which does both: a type-level `DataTable:focus { outline: none; }`, so none of the ~40 call sites has to opt in, plus a content-safe recolour of cells the table already draws.
- What the comment disfavours is one more screen-local `outline: none`, the placement B3 used (`#personas-header-blocked:focus`, with a `text-style` cue).
- For a widget class that is always one row, prefer a type-level opt-out with a content-safe cue (a recolour or `text-style`) in the component sheet.

Assert focus styling on the painted row, not on the computed style: a computed-style assertion passes while the widget's text is gone.

## A widget `query_one` can find has not necessarily composed its own children

**TASK-36382, 2026-10-23.** `test_unfed_remount_restores_depth_and_running_state`
waited until `screen.query(SkillEvalPanel)` was truthy, then called
`set_options([])` on the panel's generator `Select`. Waiting for the `Select`
itself instead was not enough: under four concurrent loops (load ~50) it still
raised `NoMatches: 'SelectOverlay' on SetSelect(id='skill-eval-generator')`.
Textual registers a mounted widget in the DOM first and composes its children
later, in that widget's own message loop (`MessagePump._pre_process` dispatches
`Compose`, then `Mount`), so each nesting level has its own window. Waiting for
`select.is_mounted` (set after its `Mount`, which needs the composed children)
made 32 of 32 concurrent runs pass. A second error in the same failure,
`NoMatches '#label'` from `Select._on_mount`, came from app shutdown after the
test body had raised; it was not a separate product bug.

When a test calls a method that reaches into a widget's children, wait for
that widget's `is_mounted`, not for a query to find it or its container.

## A poll that reads a child of a recomposing region raises `NoMatches` in the remove-then-mount gap (TASK-41534, 2026-11-17)

**Incident.** `test_settings_lists_a_refused_endpoint_with_its_reason_and_edit_fixes_it`
polled `query_one('#settings-custom-endpoints-status')` every 50 ms after each save. Each
save recomposes the whole `#settings-custom-endpoints` region, the status line included.
`Widget.recompose` awaits the removal of the old children before it mounts the new ones.
`batch()` keeps a user from ever seeing the gap, but a test coroutine can run inside it. A
probe that read the status on every loop turn found it missing for 5 turns per recompose,
6 of 6 times. At load 55-100 the 50 ms poll landed in that gap in 5 of 7 runs, and it
blocked the UI Fast Lane for every PR. The same test passed 10/10 at load 12-30 when it
was written.

**What to do.** When the widget a poll reads lives inside a region that the action under
test recomposes, treat `QueryError` in the poll as "not yet". Keep the final check a real
`query_one`, so a row that never comes back still fails.

## `is_attached` stays True while a removal prunes the widget, so it misses in-flight renders (TASK-36527, 2026-11-03)

**Incident.** The File Notes git panel's worker renders were guarded with
`is_attached`. That guard covers quit, because `App._exit` makes every widget
read as detached. It misses removal, the path every Library recomposition takes.
`App._prune` sets `_pruning` on the whole subtree at once. The children exit
first (`Widget._message_loop_exit` gathers them). The panel's own workers are
cancelled only at its own Unmount, and `_detach` runs after that. So a render
that resumed from `await list_view.clear()` during the removal still read
`is_attached` True. Its `extend` then became a silent no-op, and the next query
raised `NoMatches` (`#file-notes-git-empty`, or
`#file-notes-git-commit-included-selected`). That `WorkerFailed` exits the app.
A deferred `call_after_refresh` focus raised `NoMatches` the same way. The
implementation notes had claimed that "a detach cancels the worker on the
await". Review disproved it with a probe that removed the host or the panel
0 to 8 ticks into a render. With the `is_attached`-only guard (f106a13c58),
16 of 24 runs crashed: 15 with `WorkerFailed` and 1 with a focus `NoMatches`.
Dev also crashed in 16 of 24. The pruning-aware head crashed in 0 of 48. A second
review found the same gap one level out. The workspace's push observer is a
plain `asyncio.create_task`, and workspace workers are cancelled only at the
workspace's own Unmount. Either can call a panel entry point after the panel's
children are gone, so every such entry point needed the guard too.

**What to do.** For "is this widget still live" after an await or in a deferred
callback, use the repo idiom `not self.is_attached or self._pruning`
(`prompt_history_region.py`, `right_rail.py`). It matters most in a `finally`
and in any code that follows a mount, because the mount itself is skipped
quietly while the widget is pruning. To pin it, hold the render, call
`host.remove()` (this sets `_pruning` synchronously), release the render, and
then await the removal. Remove the panel itself when you test a
`call_after_refresh` callback; in this case the host's removal never reached
the callback. For an entry point that a task calls, start `host.remove()` and
then `await asyncio.gather(*(c._task for c in panel.children))`. At that point
the panel is attached, pruning, and has no children, and the panel's own
Unmount has not run yet (`Tests/UI/test_library_file_notes_git.py`).

A third review found the fix had over-reached. Early-return guards at the top
of `return_to_commit_list` skipped the phase assignment as well as the DOM.
The workspace remounts the same panel instance, and `_finish_mount` re-projects
`_commit_phase`. So a commit that settled during a recomposition came back on
its "executing" screen. Record persistent state (phase, operation ids, results)
before the guard, and let the guard skip only DOM projection. Pin that with a
state assertion next to the "does not raise" one.

**It also decides focus (TASK-47105, 2026-12-17).** `App._prune` calls
`Screen._reset_focus` before the removed control detaches, so work that runs in
between still sees the removed control as attached. The Inspector rail's focus
recovery tested only `is_attached`, so two orders lost the next control's slot
and left focus on Textual's previous control ("Timed out waiting for next
recovery target"). First, the replacement's `DescendantFocus` reached the rail
before the detach, and the rail kept no incident. Second, an outer reconcile
finished in the window and kept the removed control as live history with a
control list that already lacked it (`display` reads False while pruning), so
the later recovery had no index. Each failed 3 of 3 under a forced order:
holding the removed control's `_message_loop_exit`, plus the Inspector body's
queue for the second. Neither order reproduced naturally on macOS or Linux, so
TASK-43298's "2 of 4 on Windows" is consistent with them, not shown to be them.
A grep for `is_attached` on a remembered widget finds the next such site.

## Metadata mount echoes can cancel the worker that requested a recompose

**TASK-32755.1, 2026-10-21.** Adding an off-thread transcription readiness
check reused Library's busy-status recompose. Nonempty Title, Author and
Keywords Inputs re-emitted their initial Changed events; their handlers
invalidated the pending submission even when the stored draft value matched.
A mounted canvas regression recorded six cancellations across mount and
recompose; three direct handler checks reproduced the same cancellation.
Returning on unchanged metadata before invalidation made all four checks pass,
while actual edits still cancel the captured submission. Guard mount echoes
before changing worker generations, including for metadata outside option panels.

## Covered screens retain old geometry, and a fixed number of Pilot pauses does not prove quiescence

**TASK-32562 backup UAT, 2026-09-14–15.** Recomposition below stacked backup
screens left the retained Console tray's old positive region in place while its
new children had no layout. A native reproduction on `63756` counted 3,839
height-fit callbacks in 0.25 seconds: requesting another refresh could not lay
out a screen hidden beneath an opaque screen. The reviewed correction waits
once for the owning screen's layout signal and releases the subscription on
delivery or unmount. The analogous bounded-section correction in `2031d` keeps
ordinary scheduling for current/background-visible screens; an initial broader
wait broke an existing visible resize test and was narrowed before publication.

The Windows returned-layout test then passed its geometry, scroll, focus, hint
and allocator assertions but still had a pending callback after three
`Pilot.pause()` calls. The last pause can itself enqueue reconciliation. The
`dc96b` test correction observes completion with a finite two-second wait,
retaining both the earlier covered-screen callback stability checks and the
final callback-count stability assertion. It does not permit an infinite loop.
The exact Windows repeat passed all eight bounded-layout cases, both guidance
cases and the installed plaintext backup/restore/Open journey (59 native and
16 selected product passes overall). See the
[artifact and source audit](../../Docs/Development/backup-uat-remediation-evidence-20260913/windows-dc96b-restore-independent-review-20260915.md)
and [remediation record](../../Docs/Development/backup-uat-remediation-2026-09-13.md).

Use actual screen visibility/layout events to resume deferred geometry work,
and test quiescence as a bounded condition with a separate callback-stability
check. A positive old region or a fixed count of Pilot turns establishes neither.

**PR #3207 / TASK-34974, 2026-10-22.** The response-rule manager's
Disable/Enable test exhausted fifteen Pilot pauses after Disable had committed
but before its reload had enabled the button. The next `Button.press()` silently
did nothing. Holding that real reload reproduced the failed enabled-state
assertion; an independently released three-second delay failed the original
test and passed a bounded wait for durable state, idle modal and enabled current
control. Keep the original selection, revision and CAS assertions; a committed
row alone does not establish readiness for the next action.

**TASK-47241, 2026-12-13: the third state with no layout is held updates.** The
ADR-385 spike hid the application behind a held `App.batch_update()` before its
first show, and Console's Conversations section burned a core: 25,643 to 27,820
passes in 3 s on the real left rail, 1,631 in ten 20 ms idle turns in a bare
harness. Under a hold, `Screen._on_idle` still runs after-refresh callbacks but
lays nothing out, and the section's retry was `call_after_refresh` on the top
screen, the one branch the covered-screen fixes left alone. Two more traps met
on the way:
- Textual lays nothing out when the hold ends. In a bare harness the screen
  still had `_layout_required` 0.5 s after release; before the fix the spin
  itself had woken it. A test cannot show this with `pilot.pause()`, which
  calls `screen._on_timer_update()` and forces the layout; wait with
  `asyncio.sleep` (20 ms or more on Windows, whose loop runs shorter timers at once).
- The same retry spins with updates flowing when a layout comes but cannot
  reach the wanted height: vertical padding, a border or a `max-height` on the
  viewport gave 2,657 to 3,333 passes in 0.4 s. No product rule does that today.

A retry that needs new geometry must be woken by a layout
(`screen_layout_refresh_signal`), and checked against every state in which none
comes: covered screen, held updates, and geometry no layout can produce.

---

## `run_worker` does not forward positional arguments to the callable

**TASK-16314 review round, 2026-08-14 (commit `14373a7ac`).** The trajectory screen's
live poller needed to run `self._live_rebuild_worker(revision)` in an exclusive worker
carrying the revision the rebuild was built for, so a slow older rebuild could be
identified and dropped when a newer revision had since been observed. The natural call
— `run_worker(self._live_rebuild_worker, revision, thread=True, exclusive=True)` —
cannot work: Textual 8.2.8's signature is
`run_worker(work, name='', group='default', description='', exit_on_error=True,
start=True, exclusive=False, thread=False)` with **no `*args` passthrough**. The extra
positional binds to `name` (verified by introspection against the installed 8.2.8),
and the worker invokes the callable with zero arguments — for a method with a required
parameter that surfaces as a confusing `TypeError` inside the worker; for a callable
with optional parameters it would run silently on defaults, which is worse. The pilot
caught it; the fix is a closure:

```python
self.run_worker(
    lambda: self._live_rebuild_worker(revision),
    thread=True,
    group="trajectory-live",
    exclusive=True,
)
```

**What to do.** When a worker callable needs arguments, close over them (a `lambda`
or `functools.partial`) — never pass them positionally after the callable to
`run_worker`; they are constructor parameters of the worker, not arguments of your
function, and nothing warns you. Same discipline for `timer`/`set_interval` callbacks
that need captured state. If the arguments are cheap to recompute inside the worker,
prefer passing a zero-argument method and re-reading state there — it also avoids
holding stale references across `exclusive=True` cancellations.

---

## A mutable `reactive([])` default is one shared object — and reassigning an empty-equal value does not un-share it

**TASK-15771, 2026-08-15.** `reactive([])` / `reactive({})` with a literal default
installs the *same* list/dict object on every instance of the widget class:
`Reactive._initialize_reactive` does `default_or_callable() if callable(...) else
default_or_callable`, and a literal is not callable. Any in-place mutation
(`.append`, `[k] =`, `.insert`, `.clear`, ...) then leaks across every instance and
every future instance, including screen remounts. The package-wide AST sweep found
**41** such declarations — in two rounds: the first sweep reported 27, and the task
review proved it structurally blind to the subscripted-generic spelling
`reactive[list[dict[str, Any]]]([])`, which parses as `Call(func=Subscript(...))`
and slipped past a `Name`/`Attribute`-only function-name match (14 more sites, all
in `UI/Watchlists_Modules/`; runtime-identical bug). An AST detector for a call
must unwrap `ast.Subscript`, or the generically-annotated spelling of the exact
same call is invisible to it. Born-red two-instance tests demonstrated the leak on
`CharacterVoiceWidget.characters`/`voice_assignments`,
`ChapterEditorWidget.chapters`, and `CollectionsTagWindow.selected_keywords`
(`Tests/Widgets/test_reactive_default_aliasing.py`).

The half of the trap that reverses classifications: **"reassigns before use" is not
a defense when the reassigned value is empty-equal.** `Reactive._set` in 8.2.8 only
runs `setattr(obj, self.internal_name, value)` inside
`if always or self._always_update or current_value != value:` — so
`self.chapters = chapters if chapters else []` in `ChapterEditorWidget.__init__`
compared `[] != []`, stored nothing, and the instance kept aliasing the class-shared
default it then `.insert()`ed into. The site read as safe in review; the born-red
test proved it was not. Only a mutation-sites trace plus this mechanism check
classifies correctly.

**What to do.** Always declare mutable reactive defaults as callables —
`reactive(list)` / `reactive(dict)` / `reactive(set)`, or
`reactive(lambda: [seed])` for non-empty defaults.
`Tests/Architecture/test_reactive_mutable_default_inventory.py` pins the package
at zero for the forms it detects — mutable literals, comprehensions, module-level
shared mutables, and `list()/dict()/set()` call results, in both the bare and the
subscripted-generic call spellings. It does NOT see shared mutable *instance*
defaults (`reactive(SomeClass())`; 5 known occurrences at review time) — a green
run is not clearance for that form. If the guard fails, fix the default — never a
"reassign before use" workaround.

---

## Square brackets in widget text are console markup — an unescaped `[Word]` is deleted from the UI without a warning

**TASK-19734, 2026-08-21.** The import wizard's mislabelled tag checkbox was
relabelled to name what it actually does — prefix imported item names with
`[Imported]` — written as the plain string
`'Prefix imported item names with "[Imported]"'`. Textual renders label and
`Static` text as console markup, so `[Imported]` parsed as an (unknown) style tag
and was dropped: the shipped control read `Prefix imported item names with ""`.
The behaviour is silent — no exception, no log line, no styling change — and it
only surfaced because a test asserted the substring was in the rendered label:

```python
>>> str(Checkbox('… with "[Imported]"').label)
'… with ""'
>>> str(Checkbox(r'… with "\[Imported]"').label)   # escaped
'… with "[Imported]"'
```

Escape with a raw string and a leading backslash (`r'\[Imported]'`) anywhere a
literal bracket must reach the user, and **assert on the rendered label**
(`str(widget.label)` / `str(static.render())`), never on the source constant —
a test that checks the constant passes while the UI shows nothing. This bites
hardest on exactly the copy that most needs to be literal: names, prefixes,
placeholders, file globs, `[Imported]`-style markers.

**Correction, TASK-33008.5, 2026-10-04: `str(static.renderable)` is the source
constant here, not the rendered text.** This entry used to recommend it. The
repo's compatibility shim (`tldw_chatbook/__init__.py`) defines
`Static.renderable` as `self.content`, which is what the constructor was handed.
Measured on Textual 8.2.8:

```python
>>> w = Static('with "[Imported]" and ([bold]x)')
>>> str(w.renderable)
'with "[Imported]" and ([bold]x)'
>>> str(w.render())
'with "" and (x)'
```

The incident: the first-run wizard's model-step status line was mounted with
`markup=False` because its copy embeds a typed endpoint, and its copy pins
(twelve calls through one test helper, one more in the live-contract file) read
it through `str(line.renderable)`. Those pins compare the same string with
markup on or off, so none of them could see `markup=False` being removed; a
reviewer found it by reading the shim. With the helper switched to
`str(line.render())` and one case that passes `[bold]x` through the copy,
removing `markup=False` fails that case and only that case. For a `Static`,
read `render()`. `str(widget.label)` on a button or checkbox is rendered text,
as the example above shows.

---

## `Static.update()` lays out the view by default — a one-row repaint is not free

**TASK-21117, 2026-08-23.** The Console Inspector's outer scroll hint is a
pinned one-row `Static` whose copy blanks at the bottom of the rail. Splitting
the pure-scroll path off the geometry reconcile removed every whole-rail
`refresh(layout=True)` from a wheel gesture (8 → 0 over 8 frames), but a probe
counting `Screen._refresh_layout` calls showed the gesture still cost 11 screen
layout passes where it should have cost 9. The residue was the copy repaint
itself: `Static.update(content)` takes `layout: bool = True` and calls
`self.refresh(layout=layout)`, so painting two characters into a slot whose
height is pinned by inline styles still scheduled a view layout — twice per
gesture, once entering and once leaving the bottom.

```python
def update(self, content: VisualType = "", *, layout: bool = True) -> None:
    ...
    self.refresh(layout=layout)          # layout=True unless you say otherwise
```

Pass `layout=False` when the slot's size cannot change (height pinned at
compose time, width container-driven), and keep a test that holds the pinned
geometry to account (`assert hint.region == hint_region` across the gesture) so
the assumption cannot rot into stale geometry. The same applies to the
`Static.content` setter, which is `refresh(layout=True)` with no opt-out — and
note that `content` is also the cheapest way to read back what was last painted,
which is how that repaint skips a no-op write without a shadow copy that every
other writer would have to remember to invalidate.

**Recurred twice more, so it is now a guarded census — TASK-21595, 2026-08-25.**
After TASK-21692 (the composer blink: 396 `Widget.arrange` per 6 ticks on an
*idle* composer) and TASK-21134 item 7 (media-viewer match-nav), a package-wide
AST census of every repeating-clock root found two more: `SplashScreen.
_update_animation`, repainting a full-viewport `Static` at the shipped cards'
0.01–0.1 s `animation_speed` — **10–100 whole-screen reflows per second during
startup** — and `PersonaBuddyWidget._paint_frame` at the pet's own frame rate.
Both measured 20 → 0 `_refresh_layout` / `reflow` / `arrange` per 20 ticks.
`Tests/Architecture/test_timer_path_static_update_inventory.py` now rebuilds
that census on every run and fails any clock-reachable `.update(` that neither
passes `layout=` nor carries a stated exemption. Two things that census taught:

1. **Grepping `set_interval` is not a census.** One of the two clocks is a
   `set_timer` callback that re-arms *itself* — an interval spelled as a chain
   of one-shots. Enumerate roots structurally (including the self-rearming
   one-shot), then walk the call graph; the repaint is usually four to six hops
   from the timer, in a different module.
2. **`layout=False` is only sound where the box cannot be content-sized, and the
   pin may not be in the stylesheet.** The Persona Buddy frame's real pin is
   `frame.styles.width/height = "100%"` assigned *inline* by `_apply_geometry`,
   which beats every sheet — so mutating its CSS to `auto` (even rebuilding the
   generated bundle) left the geometry test green, a surviving mutant that was a
   finding about the test. Prove the claim with an A/B against the layout engine
   instead of reading CSS: paint the content with `layout=True` and record the
   geometry, *scrub* with a deliberately different shape (without the scrub the
   second arm inherits the first arm's geometry and passes vacuously), then
   paint the same content with `layout=False` and compare — carrying sibling
   regions and painted per-row cell widths, not just `outer_size`.

---

## A widget inside a `display: none` ancestor still costs a whole-screen reflow, and `Content.__eq__` ignores styling (TASK-36012, 2026-10-26)

**Incident.** At 160x45 the Console's Inspector rail is collapsed to its
handle (`display: none` on `#console-right-rail`). A headless probe of a send
(wrapping `Widget.refresh` and `Screen._refresh_layout`) still counted layout
requests from inside it on every send: the rail's own outer-fold reconcile,
the rail cascade re-hiding Settings rows the Settings summary had just
re-shown (eleven rows, twice per transition), and on a chat's first send a
whole run-inspector recompose (about 30 mounts). Each one posted a `Layout`
to the screen, and the screen reflowed everything. Textual 8.2.8's
`Widget._check_refresh` posts `messages.Layout(self)` with no `display`
check (only the repaint path checks `self.display`), so a hidden subtree's
requests cost exactly what a visible one's do and paint nothing.

Writing the in-place patch for the Conversations tray turned up a second
trap: `textual.content.Content.__eq__` compares `.plain` only, so a Button
label whose text is unchanged but whose style changed compares equal and an
equality gate would skip the repaint. The patch compares `(plain, spans)`.

**What to do.** When counting layout cost, include widgets under hidden
ancestors: do not assume `display: none` makes a subtree free. Before
skipping a hidden widget's layout, check what reopens it: a rail whose
display flips gets a `Resize` and re-reconciles, but a child's content-height
change written with `layout=False` leaves its ancestors' arrangement caches
stale, so only a fixed box may skip the layout. Gate repaints on the
content's spans as well as its text.

## `Button.label` repaints but does not re-lay out: a longer label written in place wraps inside the old box (TASK-34000.22, 2026-10-20)

**Incident.** The Media reader's Cancel button is relabelled "Discard
changes" in place while the form is dirty (`sync_editor_drafts`, no
recompose, so the field being typed in keeps its cursor). The label
attribute read "Discard changes", the test's `str(button.label)` check
passed, and the painted region read `    Discard`: the compact button was
still the 16-cell box Textual's default `min-width: 16` had given the
6-character "Cancel", and the 15-character label wrapped to its first word
inside a 1-row button. `Button.label` is `reactive(...)` with no
`layout=True` (Textual 8.2.8 `_button.py`), so the write repaints the
button and leaves its `width: auto` size exactly where it was -- the
inverse of the `Static.update()` entry above, which lays out when you
would rather it did not.

**What to do.** After writing a longer `label` to a mounted Button, call
`button.refresh(layout=True)`. Assert the painted text, not the attribute:
a region-cropped `render_strips()` read caught this; `button.label` never
would have.

## `call_after_refresh` is two message hops, not a layout pass — a refresh-counted wait can never see a widget's first `Resize` (TASK-34000.25, 2026-10-09)

`MessagePump.call_after_refresh` posts `InvokeLater` to itself and then `call_later`s
the callback on the app: it runs after the pending messages, with no real time and no
compositor reflow in between. A chain that re-arms itself through it therefore burns
its whole budget inside one frame. Incident: the Media Reader's reading-position
restore (task-31968's `settle(8)`, one `scroll_to(immediate=True)` per hop, re-armed
while the offset clamped short) was moved onto the rail-return path. The Raw view
builds its wrap index on its FIRST `Resize` — delivered by the compositor after a
layout, i.e. a frame later — so all eight re-applies ran on the same unindexed view at
`max_scroll_y == 0`, and raising the budget to 48 changed nothing (the probe recorded 48
of 48 at 0, then 287 rows one `pilot.pause()` later). Routing the hop through
`call_later` was no better: same reason. The fix was a layout SIGNAL, not a count: the
Raw view posts `Indexed` after `_build_index_now`, Textual's `Markdown` posts
`TableOfContentsUpdated` after its last block batch mounts, and
`LibraryMediaContentBody.run_when_laid_out` hands the continuation to whichever applies.
Rule: `call_after_refresh` orders you after *messages already queued*; it says nothing
about layout. To wait for geometry, wait for the event that produces it (`Resize`, a
widget's own "built" message), and keep a refresh-count only as the bound on a body that
is already laid out and merely growing.

**Recurred under a dialog, TASK-33008 capture fix 4, 2026-10-13 -- it is the ACTIVE
screen's refresh.** `_on_invoke_later` hands the callback to `app.screen`. The Console
covered by a `ModalScreen` is still current (`Screen.is_current` counts
`app._background_screens`, which always holds the screen right under the top one) and
lays out under the dialog, but a tick after the dialog's own refresh has already run
the callback: the dialog had nothing to lay out. A probe saw the covered screen report
`is_current` True and its layout signal fire with the dialog still on top, after the
callback had run. So the cost chip's refit (scheduled with `call_after_refresh` when
the Provider and Model chips changed width) read the old chip places: 02c drew
"Ctx 0% · No". In the real Switch model flow the strip syncs after dismiss, from
`push_screen`'s result callback, and that callback can still beat the chips' `Layout`
messages to the Console (red at the base in one of two probe runs). The fix subscribes
to the widget's OWN screen's `screen_layout_refresh_signal` (published at the end of
every `_refresh_layout`) and refits when the chip has moved; the per-change
`call_after_refresh` refits were then deleted, since each one relabelled a second time
and could draw the stale fit for a tick. Rule: for "after MY screen has laid out", use
that signal, not `call_after_refresh`. A change made with a real `ModalScreen` on top
loses the race every time, so that is the deterministic test; without a dialog it is
lost only some of the time. A subscriber that stays subscribed also runs after every
scroll (`reflow_visible`), so read only cached values there (`outer_size`, `display`,
your own flags), never `region`/`size`/`virtual_region`: for a widget outside the
visible map, each such read arranges the whole screen on every scroll frame
(`reflow_visible` invalidates the full map, and `find_widget` rebuilds it). Capture fix 4
round 2 measured 5 full arranges in 5 scroll frames at the base, for a cost chip past the
strip's edge and for a collapsed strip.

**Recurred during TASK-37173 shared-check repairs, 2026-10-28.** Adding the
missing goal-setup quit hook exposed the same visibility/ownership distinction:
launch completion saw `is_current` True under the quit prompt, and plain
`dismiss()` popped that prompt instead of its own modal. The mounted regression
`test_goal_completion_under_quit_prompt_survives_wait[launch]` failed at the
prompt-preservation assertion. Completion now requires `app.screen is self`,
retains its result while covered and retries after `ScreenResume`; configure and
error updates remain owned by the mounted modal. All three covered-completion
cases pass. Use exact top-screen identity for dismissal, never `is_current`.

**It also outlives its own screen (TASK-41501, 2026-11-18).** Because the callback
goes to `app.screen`, a screen navigated away from still runs its queued callbacks,
on the screen that replaced it. The navigation storm node crashed 3 of 3 that way:
Workflows' `call_after_refresh(self._refresh_authoring)` ran on Schedules or Home
after Workflows had unmounted (a probe at the query read `attached=False`,
`pruning=True`, `closed=True`, current screen Home), and its `is_mounted` check, still
True, let it query `WorkflowLibrary`. A callback deferred this way must check
`is_attached and not _pruning` itself; a removed screen's workers need the same check
after each await, since Textual cancels them only at the screen's own Unmount, after
its children are gone.

**At mount it can run inside the startup batch (TASK-42416, 2026-11-23).** A
"first paint" oracle in `test_exact_100_workspace_state_matrix_is_contained` was
queued with `call_after_refresh` and failed about 1 run in 4. A probe found it
running with `app._batch_count == 1` and layout pending in all 64 runs.
- Textual holds `batch_update` while the app starts. Inside it, `Screen._on_idle`
  runs callbacks without checking for pending layout, and `App._display` paints
  nothing.
- So the oracle read regions from an in-batch ScreenResume/Resize reflow that no
  frame showed. It saw a detached `#console-empty-body` at the transcript centre,
  or a rail handle taller than a squeezed grid.

To inspect the first painted geometry, subscribe to `screen_layout_refresh_signal`
and act on the first publish where `app._batch_count == 0`. A signal callback's
exceptions are only logged, so store them and re-raise from the test body.

## A pane whose content just fits flips its scrollbar on focus — reserve the gutter

**TASK-33007.6, 2026-10-04.** Folding the rarely used Providers & Models controls
made the card fit the Settings detail pane at 211x44 (32 rows of content in a 32-row
pane). Focusing the Default model picker opens two more rows. That brings in the
vertical scrollbar, and leaving the picker takes it away. Each flip changed the
content width by one column (122 → 121 → 122) and re-laid out the whole card.

`test_an_invalid_custom_id_is_rolled_back_when_the_field_is_left[focus-moves-away]`
went from 0/12 to 6/12 failures. Its 0.05 s blur timer now fired about 225 ms after
the blur instead of about 85 ms, which is later than the test's `pause(0.2)`.

A CSS bisect pinned it down. Restoring either the card's frame or the Advanced
disclosures' old 3-row frames brought the delay back to about 82 ms. Both only make
the content overflow all the time, so the scrollbar never flips. Removing the new
draft-status refresh hook did nothing (8/10 still failed). `scrollbar-gutter: stable`
on `#settings-detail-pane-body` fixed it: the delay returned to 82–91 ms, and the
test failed 0 times in 12 runs.

A pane whose content sits within a row of its height will meet this sooner or later,
because any focus-driven growth crosses the fold. Reserve the gutter on the scroll
container. Pin the width with a test: measure the card's width at rest and with the
growing control focused. That test failed (121 vs 122) when the gutter was removed.

---

## `set_timer(0.0)` never fires — silently

**TASK-21110, 2026-08-23.** The splash/initial-screen overlap is armed with
`self.set_timer(SPLASH_INITIAL_SCREEN_PREIMPORT_DELAY_SECONDS, ...)`. A/B-ing that
delay, the "0.0 s" arm looked like the best of both worlds: the boot-time win with
none of the splash-animation stutter the 0.2 s arm showed. It was measuring nothing.
Textual 8's `Timer._run` computes `count = int((now - start) / _interval + 1)`, so a
zero interval raises `ZeroDivisionError` **inside the timer's own asyncio task**. Nobody
retrieves that task's exception, so there is no traceback in normal operation, no log
line, and no callback — the arm's `import_on_loop` was still 430 ms, i.e. the pre-import
had never happened at all. Reproduced standalone in nine lines:

```python
class A(App):
    def on_mount(self):
        self.set_timer(0.0, lambda: fired.append("zero"))   # never runs
        self.set_timer(0.2, lambda: fired.append("two"))    # runs
# -> fired == ["two"], plus an un-retrieved ZeroDivisionError task
```

**What to do.** Treat 0 as an invalid `set_timer` delay. If "as soon as possible" is
what you mean, use `call_after_refresh` (or `call_later`); if a constant feeds the
delay, branch on `> 0` rather than trusting whoever edits it next, and keep a test that
the zero case still schedules. And when a perf arm comes back looking free, check that
the thing you were measuring actually ran before you believe it.

**It recurred: TASK-34000.1, found by the whole-branch review on 2026-10-04.** The
Library note autosave got a maximum wait, and its delay was computed as
`max(0.0, min(debounce, burst_start + max_wait - now))`. No constant was zero, so nothing
looked like this entry; the zero appeared only once a burst outlived its max wait (a quit
prompt held open, a rail switch away and back, or a key landing between the deadline and
the callback). The timer callback was also the only thing that ended a burst, so every
later keystroke armed another dead timer: autosave stopped for good under a header that
still said "changes save automatically", and stopping the app raised
`ZeroDivisionError`. The unit test asserted `delays[9] == 0.0`, with the comment "saves
at once", against a fake `set_timer` that recorded the delay and never ran a timer, and
it passed the task's own reviews.

**What to do, in addition.** A *computed* delay is the same trap as a zero constant:
clamp it to a small positive floor where it is computed (`AUTOSAVE_MIN_DELAY_SECONDS`,
0.05 s), not at the call. A fake `set_timer` cannot tell a delay that fires from one that
never will, so at least one test must arm the worst-case delay on a real message pump
(`App().run_test()`, a dozen lines) and assert that the callback ran and that leaving
`run_test()` did not raise.

---

## Monkeypatching an `@on`-decorated handler on the class does not patch it

**TASK-21110, 2026-08-23.** An instrumentation probe wrapped
`TldwCli.on_splash_screen_closed` to timestamp splash close, and recorded the splash
closing at 6.09 s on a boot where it demonstrably closed at 3.53 s. Textual's
`_MessagePumpMeta` snapshots `@on`-decorated handlers as **raw function objects** into
`cls._decorated_handlers` at class-creation time, so a later class-attribute assignment
is invisible to that dispatch — the original still ran. Worse, the naming-convention
fallback in `_get_dispatch_methods` skips a method only when it carries `_textual_on`,
which the replacement did not, so the wrapper was *also* dispatched, a second time,
much later. One handler, two invocations, and a timestamp from the wrong one.

**What to do.** Do not patch a method that is both `@on`-decorated and named
`on_<message>`; instrument the thing it calls, or the message's own sender (here,
`SplashScreen.close`). Calling such a handler directly from a test is fine — it is only
class-level replacement plus framework dispatch that splits in two.

---

## `display = False` does not stop a widget's timers — and a paused Timer you don't hold is garbage-collected mid-pause

**TASK-23022, 2026-08-27.** Six progress widgets mounted `display: none`
(`ModelInstallProgress`'s indeterminate bar on four Lab views + Library, the
Personas CCP overlay's `LoadingIndicator`, plus a seventh found in the audit on
the Console inspector rail) burned **960 of 1018 timer fires / 15 s changing
zero pixels — 88% of the Lab screen's idle CPU**. Textual 8.2.8 gates only the
*repaint* on `is_on_screen` (`dom.py`'s `automatic_refresh`, itself a
`find_widget` raise/catch per fire); the timers themselves —
`Bar.watch_percentage`'s 15 Hz `auto_refresh` when `percentage is None`,
`ProgressBar.on_mount`'s unconditional `set_interval(1, self.update)` (armed
even with `show_eta=False`), `LoadingIndicator._on_mount`'s 16 Hz — run
forever regardless of `display`. Three mechanism facts that shaped the fix
(`Widgets/pausable_progress.py`; guarded by
`Tests/Architecture/test_progress_widget_clock_guard.py`):

1. **You cannot suppress a base class's `on_mount` by overriding it.**
   `_get_dispatch_methods` walks the MRO and dispatches every class's own
   naming-convention handler — subclass and base BOTH run. To govern a clock a
   base arms, intercept `set_interval` itself (every arm flows through it) or
   `event.prevent_default()` away the whole chain.
2. **`Show`/`Hide` events track the LAYOUT map, not the viewport.** The
   compositor arranges with `visible_only=False`, so `display`-hidden subtrees
   leave the map (Hide fires, scrolled-out widgets don't), and a widget
   mounted hidden receives *neither* event — the initial state must be
   "paused until first Show".
3. **A paused `Timer` whose reference was discarded is destroyed by cycle GC
   mid-pause.** Running timers are rooted by the event loop (sleep handle /
   Event waiter); a *paused* one blocked on its own `Event.wait()` exists only
   in the task↔timer reference cycle. With weak tracking the paused ETA timer
   vanished — "Task was destroyed but it is pending!" on stderr, and the clock
   would silently never resume on Show. Hold paused timers **strongly**.
   (`Timer._skip` defaults True, so resume fast-forwards without a fire
   burst, and `Timer.stop()` works from the paused state, so unmount/quit
   teardown is unaffected — both verified by lifecycle tests and a live
   Ctrl+Q walk.)

Fires are the evidence currency here: idle CPU % is load-sensitive, but
fires / 15 s reproduced the review's numbers exactly (1017 vs 1018) across
every interleaved run.

---

## `super().on_unmount()` under MRO dispatch runs the base body TWICE — the teardown-side twin of the `on_mount` trap (TASK-31418, 2026-09-05)

Same mechanism as fact #1 in the `display = False` lesson above, on the
teardown side. `MessagePump._get_dispatch_methods` walks `self.__class__.__mro__`
and calls EVERY distinct implementation of a lifecycle handler for one event.
So a subclass that both overrides `on_unmount` AND calls `super().on_unmount()`
runs the base body twice — once from its explicit call, once from Textual's
own walk.

Probed on the installed Textual 8.2.8 with a two-level `Screen` subclass whose
base and child each append their name: one Unmount event yielded
`['child', 'base', 'base']` — the base fired twice. The identical double-fire
reproduced for `on_mount` and `on_screen_resume`; all three MRO-dispatched
lifecycle handlers are affected.

Harmless while `BaseAppScreen.on_unmount` only logs, but the next
non-idempotent teardown added to a base handler (a close, a release, a
decrement, a dispatch) becomes a double-teardown bug in every subclass still
carrying `super().on_unmount()`, and the symptom surfaces far from the line
that caused it — which is why this was fixed while the base body was still
idempotent rather than after a real corruption.

**Convention (this repo): a subclass handler for a lifecycle event Textual
dispatches by MRO does NOT call `super().on_*()`** — the dispatcher already
runs the base. Every `BaseAppScreen` / `SafeModalDismissMixin` subclass follows
this for `on_mount` / `on_unmount` / `on_screen_resume`, and each site carries a
`# No super().on_*(): the dispatcher already invokes <Base>.on_* separately`
comment naming the base whose handler would otherwise double-fire.

**Is there ever a safe `super().on_*()`? Not to a normally-defined base
handler.** A base `on_mount`/`on_unmount` defined in its own class `__dict__` is
separately MRO-dispatched, so an explicit `super()` call ALWAYS runs it a second
time — there is no "shadowing." The legitimate way to keep a base body that runs
once *and* is invoked explicitly is the `BaseWizard.on_mount` pattern: end the
base handler by calling a PLAIN method (`_post_mount_hook()`), and let subclasses
override *that* plain method instead of `on_mount` — a non-dispatched method runs
exactly once. So the convention reduces to: a subclass never calls `super().on_*()`
for a dispatched handler; a base that needs an explicit call exposes a plain,
non-`on_*` method for it (as `BaseWizard` does).

**The mount side carried the same latent bug (TASK-31822, 2026-09-06,
converted).** All 19 live `super().on_mount()` calls found repo-wide —
including the two Console modals and `change_review_screen.py`'s
`ChangeGitCommitModal`/`ChangeGitPushModal`, whose docstring misdescribed the
mechanism as "ordinary attribute lookup … so defining one here SHADOWS the
mixin's" (it does not — Textual walks the MRO and dispatches both, so that
`super().on_mount()` double-fired `SafeModalDismissMixin.on_mount`) —
classified as redundant: every one resolved to a base (`SafeModalDismissMixin`
in 18 sites, `LibraryAdaptiveReaderShell` in 1) whose `on_mount` is defined in
its own class `__dict__` and therefore already separately MRO-dispatched.
Zero sites needed the plain-method escape hatch; `BaseWizard._post_mount_hook`
remains the only genuine run-once-and-callable case in the repo. One site
(`PersonalContextReviewModal.on_mount`) had no body besides the `super()`
call, so the override was deleted outright rather than left as a dead
pass-through. The two misleading `change_review_screen.py` docstrings were
corrected to describe the MRO walk instead of "shadowing."

One extra check the mount side needed that the unmount side did not:
Textual's `_get_dispatch_methods` walks `self.__class__.__mro__` — most
derived class first — so a subclass's own `on_mount` is dispatched *before*
its base's separately-dispatched `on_mount`. That means removing a leading
`super().on_mount()` does not just drop a redundant call, it also **reorders**
the base's body to run strictly after the whole subclass method returns
(rather than inline, before the subclass's later statements). This is safe
only if nothing later in the subclass method reads state the base's `on_mount`
sets. Audited every site for reads of `SafeModalDismissMixin`'s
`_safe_cancel_pending` / `_safe_opener_focus_ref` / `_safe_opener_focus_id` /
`_safe_mount_generation` / `_safe_backdrop_event_in_attempt` (none found) and
the `LibraryAdaptiveReaderShell` site (base does layout sync + a deferred
`post_message`, subclass queries a static DOM id — no overlap either) before
converting.

Guarded by `Tests/UI/test_on_unmount_mro_convention.py` (unmount) and its
sibling `Tests/UI/test_on_mount_mro_convention.py` (mount, TASK-31822): each
pairs a runtime count test pinning the base handler firing exactly once under
the no-super convention with an AST scan that fails if any screen/modal/widget
re-introduces a `super().on_*()` call to a dispatched handler.

---

## `is_mounted` is still False inside `on_mount` — a guard on it makes the mount-time apply a silent no-op (TASK-34000.25, 2026-10-09)

Textual sets `_is_mounted = True` in the `finally` AFTER `_dispatch_message(events.Mount())`
returns (`message_pump.py`, `_pre_process`), so any method called from an `on_mount` handler
that early-returns on `not self.is_mounted` stores its input and applies nothing. Incident:
`LibraryNotesCanvas.apply_session_state` guards on `is_mounted`; `on_mount` →
`_apply_post_compose_state` called it to set the editor's `display` flags, and the call never
passed the guard — a freshly composed editor kept every surface as composed, with the "This
note changed elsewhere — Overwrite / Reload" callout visible under "Saved". Every other open
path re-synced a moment later and masked it; the rail return to a retained, untouched note did
not, which is the review's "false conflict render" (S-02), reproduced live at 160x45 and in a
Pilot probe that logged `is_mounted=False` at both calls. Widening the guard to `is_attached`
was NOT the fix: the dead apply had been dead since the canvas was written, and two pinned
behaviours (the emptied-blank GC on Back, the compact Preview scroll memory) went red once it
ran. The fix composes the display-gated surfaces from the state in `_compose_editor` itself.
Rule: inside `on_mount`, `is_mounted` is False; a compose must not rely on a later apply to
hide what it composed, and before "repairing" a dead mount-time call, run the pinned suite —
code has grown around its absence.

## A cached widget reference cannot be validated by `is_mounted` — it lags detachment, and `_pruning` marks the corpse first

**TASK-23025, 2026-08-28.** To get Library resize frames and focus changes off
the per-frame DOM walks (71.6 queries/frame), invariant chrome references were
cached and validated with `cached.is_mounted` before use. The existing test
`test_compact_notes_list_keeps_its_scroll_offset_across_a_sync` caught the
hole: a targeted canvas sync REPLACES `#library-notes-list`, and the scroll
restore, resolving its owner through the cache, scrolled the doomed old list
("notes list scroll fell 12 -> 0"). Mechanism, from Textual 8.2.8 source:
`App._prune` marks the whole pruned subtree `_pruning = True` and posts
`Prune()` *synchronously*, but the actual detach (`_unregister` →
`_detach`, which nulls `_parent`) happens later when the message is processed
— so there is a window where the corpse is still attached while `query_one`
(which walks the live tree) already resolves the replacement. (Corrected by
TASK-47110: there is no `_is_mounted = False` flip at all; `is_mounted` stays
True for good, see "`is_mounted` never goes False" below.) Validation that matches what a query
would return is: `not widget._pruning and widget.is_mounted` **and** the
`_parent` chain walks back to the caching screen (a handful of attribute
hops — still ~zero cost next to a DOM walk). With that check the cache is
bit-for-bit equivalent to querying; the mutation arm (validation weakened
back to `is_mounted`-only) re-fails the same pre-existing scroll test.
Related earlier incident: task-2200 ("`is_mounted` ≠ in-the-DOM").

`_pruning` is private Textual state, so recheck its readers on any Textual
upgrade. TASK-33621.20 (2026-10-20) added one more: the Console transcript
region's `sync_recovery` skips a region that is being pruned. Textual prunes
children before their parent, so during a center swap (opening the terminal)
the recovery card was still in the DOM after its title had gone, and a sync
then raised `NoMatches` in the console-sync worker, which exits the app.
`test_a_recovery_sync_during_a_center_swap_never_fails_the_sync` steps the
event loop into that window and fails if the flag stops covering it.
TASK-34000.26 (2026-10-24) added seven more, all at the focus seam:
`UI/Navigation/base_app_screen.py` `BaseAppScreen.set_focus` refuses a `_pruning` or
detached target (Textual 8.2.8's `Screen.set_focus` checks only `focusable`, which reads
`visible` and never `_pruning`, so a write landing after `App._prune`'s mark was kept and the
keyboard died in that widget's closed pump — review S-10); four sites in
`UI/Screens/library_screen.py` — `_library_media_empty_list_fallback_target` returns a
`_pruning` preferred control rather than falling through to a lower-preference one, and
`_focus_library_list_entry` skips `_pruning` rows (retrying when every row the query found is
being replaced), a `_pruning` fallback filter, and a `_pruning` media fallback control;
`Utils/text_selection_crash_guard.py` `DetachedFocusGuard` clears a `_pruning`/detached
`focused` before a key is forwarded; and `UI/Console_Modules/right_rail.py`
`_focus_library_activity` targets only an attached, non-`_pruning` selected-turn heading and
re-attempts after the next refresh while every match is being removed.
`Tests/App/test_detached_focus_guard.py` steps into the window and fails if the flag stops
covering it (its negative control fails the other way if Textual starts refusing the write).
TASK-47105 (2026-12-17) added `UI/Console_Modules/right_rail.py`
`ConsoleInspectorRail._is_removed`, which treats a `_pruning` focus-history target as
removed in the rail's three focus-recovery checks. Two TASK-47105 tests in
`Tests/UI/test_console_inspector_navigation.py` fail if the flag stops covering the
focus-handler and outer-reconcile checks.

---

## Removing menu borders cannot make too many actions fit

**TASK-32033, Copy selection.** Adding the eighth action to the Console
selection menu made its seven-row transcript fixture fail containment:
removing the border and hint still left eight action rows, and clamping the
offset put the last action over the composer. The menu now caps its height
to the owner and scrolls after the existing compacting pass. The regression
checks normal and ANSI modes, including keyboard wrap from the first action
to the last and back, with both focused labels visible inside the owner.

Qodo's follow-up found that the height cap and hidden hint persisted after
the owner grew. Four resize regressions reproduced this for terminal and
transcript changes in both color modes. A capped menu may not resize when
its owner grows, so the fix uses the screen layout signal to detect changed
owner bounds, clears the temporary constraints, and measures again.

**What to do.** When adding an action to a floating menu, exercise an owner
shorter than the action count. Compact styling needs a scrolling fallback
when the actions alone exceed the available rows. Exercise shrink/grow
cycles too; the child's own resize event cannot reliably detect available
space changing around a capped child.

---

## A screen-owned worker must check the active category before updating shared chrome

**TASK-32189 review, 2026-09-09.** The Web Search controller kept an explicit
search test alive while the user opened Overview. Its completion correctly
discarded stale provider evidence, but the generic draft-status callback still
replaced Overview's State banner with Web Search's banner. The callback updated
shared status widgets before checking the active category. A mounted test with
a paused probe reproduced the wrong banner after navigation.

**What to do.** Keep category-specific draft ownership independent of panel
remounts, but gate shared status/inspector updates on the active category. A
background completion may refresh its own rail marker. The regression is
`test_probe_completion_does_not_repaint_another_category` in
`Tests/UI/test_settings_web_search.py`.

## Raw editor async work needs the live document and a lifetime beyond the screen

**TASK-32190 review, 2026-09-09.** The first raw-draft controller passed its
model race tests but lost a real typed character when a status refresh ran
between TextArea's document update and delivery of `TextArea.Changed`. A second
mounted probe removed Settings during a save: cancelling the screen worker did
not stop its file-writing thread, but did skip runtime publication to the app
and leave a copied draft falsely conflicted. Synchronous initial reads also
acquired the config writer's lock during composition.

**What to do.** Read files in workers, capture the editor document before async
revision checks, and avoid assigning stale model text during status-only paints.
Give persistence completion an app-owned worker and retain the live session in
the existing memory-only navigation store. Rebind view callbacks on restoration
and detach only callbacks still owned by the outgoing view. The regressions are
`test_status_refresh_cannot_erase_a_queued_keystroke`,
`test_save_finishes_after_settings_destination_is_recreated`, and
`test_initial_config_read_does_not_block_ui_thread` in
`Tests/UI/test_settings_raw_draft.py`.

**TASK-32191 recurrence, 2026-09-09.** The guided Web Search `Input` controls had
the same pending-event loss, and copied navigation state lost the selected
backend and save result. Retaining the live session fixed those failures, but
review found two event-order traps: a new panel mounted before the old panel's
unmount and took callback ownership, so ownership-guarded invalidation was
skipped; and Clear emitted a refresh that captured old pending text and undid
the clear. Invalidate evidence at the new view boundary as well as teardown,
and capture input before applying explicit Clear/Revert intent. A real-write
fault-injection test also exposed false failure wording after a successful
write followed by reload failure: preserve the committed baseline and report
the disk-write and runtime-refresh outcomes separately. These regressions live
in `Tests/UI/test_settings_web_search_lifecycle.py`.

**PR #2562 Qodo review, 2026-09-10.** The guided editor's committed-write
handling did not cover raw replacement. Six real-file regressions reproduced
stale baselines or false failure wording when snapshot reads, runtime
publication, or the Settings refresh callback failed after replacement, with
and without newer edits. Return the committed snapshot independently of refresh
success. If the snapshot itself is unavailable, report the successful write
and require reload before another save; retain newer edits and tell users to
copy them before restarting. The regression is
`test_committed_raw_save_survives_refresh_failure` in
`Tests/UI/test_settings_raw_draft.py`.
Independent re-review then caught a second use of the missing snapshot: a
remount treated it as a first load and silently adopted an external edit.
Two mounted regressions now keep that state blocked across navigation and
validation until an explicit successful Revert establishes the new baseline.

## Related

- `lessons-testing-evidence.md` — includes the Pilot-harness traps (detached widget
  references after recompose, bare-`App` harnesses that never load the app stylesheet)
- `lessons-live-verification.md` — why a green suite can still miss live-only defects
- `lessons-backlog-hygiene.md` — task IDs, CLI quirks, git plumbing traps

## `refresh(recompose=True)` can orphan `app.focused` and soft-lock ALL keyboard input (TASK-22281, 2026-08-25)

**What happened.** UAT finding F-1: on a cold full-track walk of the first-run
wizard, entering the Speech step killed every key — ctrl+n/ctrl+b, Escape, Tab,
even the app-level ctrl+p palette — while rendering stayed alive. 2/2
reproducible on fresh profiles, 0/2 warm. Diagnosis: `show_step()`'s focus fix
focused a child of the incoming step an instant after the step's first
`on_show` scheduled a `refresh(recompose=True)`; the recompose detached that
child, and **Textual 8.2.8 leaves `app.focused` pointing at the detached
widget**. Key events then dispatch into a dead message pump, so binding
resolution never runs at any level. The wizard soft-locked until the process
was killed. Warm entries skipped the lazy load's recompose (`_loaded` gate),
which is why Resume "fixed" it.

**The rule.** If a widget subtree can recompose while one of its children may
hold focus, focus must be re-anchored after every recompose — a one-shot fix at
the focusing site is re-orphaned by the next recompose (the load-completion
callback recomposed again moments later). The fix that held: `SetupStep`
overrides `refresh()` to `call_after_refresh(self._heal_orphaned_focus)`
whenever `recompose=True`; the heal no-ops if focus is alive or the step is
hidden, else refocuses same-id-in-new-tree → preferred_focus → first focusable
→ nav bar. Regression test: walk the cold path with Pilot and assert BOTH
`app.focused.is_attached` AND that a real `pilot.press("ctrl+b")` still
navigates — the mechanism assertion alone is necessary but not sufficient.

**Diagnostic trap discovered en route.** `logger.info(...)` from wizard code
never reaches the persistent app log — the sink records only the structured
`diagnostics.*` events — and loguru's default stderr sink is swallowed by the
TUI. Instrument with a plain append-to-file probe gated by an env var (or a
diagnostics event); a probe you cannot see is indistinguishable from a probe
that never fired.

## A button that disables or hides itself when pressed drops focus to None (TASK-34100.14, 2026-10-19)

**What happened.** The shared model-download progress widget gained a "Cancel
download" button that disables itself on press, and its host hides the whole
widget when the download ends. On the live recheck, after clicking Cancel in
the wizard's Voice step, Ctrl+N did nothing (three presses; the step stayed
on 4 of 11). Esc still opened "Exit setup?", so input was not soft-locked, and
after that modal closed Ctrl+N worked again. Every Pilot test was green: none
pressed a key after Cancel.

**Mechanism.** `Widget.watch_disabled` blurs a focused widget that becomes
disabled, and `_on_hide` blurs one that becomes hidden. `Screen._reset_focus`
then looks for a replacement. The button is no longer in the focus chain, so
it falls back to the button's *visible focusable siblings*; inside that
widget there were none (a Static, a ProgressBar), so it called
`set_focus(None)`. With focus None, bindings on a container several levels up
(the wizard's Ctrl+N/Ctrl+B) have no chain to resolve through. Screen-level
and app-level bindings (Tab, Esc) still fire, which makes this look like a
flaky key rather than lost focus. The Speech step hid the same bug, because
its recompose runs `SetupStep._heal_orphaned_focus` (entry above).

**The rule.** Before a widget disables or hides its own focused control, hand
focus on (`self.screen.focus_next()`). A host that hides a subtree that may
hold focus re-anchors afterwards (`call_after_refresh(self._heal_orphaned_focus)`
in a `SetupStep`). The test that catches it focuses the control, triggers the
disable or hide, and asserts something attached and on-screen (every ancestor
displayed) has focus. A green press-and-assert-the-outcome test does not.

## Textual's focus order is VISUAL (y, x) order, not DOM order (TASK-21142, 2026-08-25)

**What happened.** To make Tab reach Next before the abandon button, the
wizard footer's DOM was reordered (Next composed first) with dock CSS keeping
the visual convention. The focus chain measurably did not change: Screen's
`focus_chain` sorts siblings by `_focus_sort_key` = `(y - margin_top,
x - margin_left)` from each widget's virtual region. DOM order only breaks
ties. The fix that worked was changing the VISUAL order (Windows-wizard
footer: progress left, right-aligned Back/Next/Exit) so the sort itself
produces the desired traversal.

**The rule.** To change Tab order in Textual, change where widgets sit on
screen (or intercept keys); moving them in compose() while CSS restores the
old geometry changes nothing.

**Sibling trap from the same task (TASK-21148).** A widget hidden only via a
`.hidden` class is display-none ONLY where the app stylesheet is loaded;
bare-App test harnesses have no such rule, so the "hidden" widget keeps its
docked row and shifts every geometry below it. Anything meant to be
invisible in all hosts must also set `widget.display = False` (or carry the
rule in DEFAULT_CSS).

---

## `can_focus` + `display` is not the focus chain — ask `screen.focus_chain`

**TASK-23194, 2026-08-29.** A UX audit of the Console Context rail reported three
zero-size focusable widgets in the Agent and Workspace sections — including a text
`Input` — and concluded that Tab could land on a control painting nothing, filing it
as an accessibility defect. It was wrong, and the wrongness came from the query, not
the rail: the audit enumerated widgets with `getattr(w, "can_focus", False) and
w.display`.

A widget's own `.display` reports **its own** `styles.display`, not whether it is
actually reachable. All three offenders sat under a hidden ancestor
(`console-workspace-context-action-row` had `display=False`; the steering bar was
`display: none`), so each child still answered `display=True` while being unreachable
and painting at region `(0, 0, 0×0)`.

Textual already accounts for this. `Screen.focus_chain` walks the DOM tracking
ancestor visibility, and probing it gave `in_focus_chain=False` for all three. There
was no defect and no fix — the finding was withdrawn and the test rewritten to pin the
invariant that IS user-facing: nothing **in `screen.focus_chain`** may have a zero-size
region.

```python
# Wrong: answers "is this widget itself displayed", not "can Tab reach it".
[w for w in rail.query("*") if w.can_focus and w.display]

# Right: Textual's own reachability answer.
rail_nodes = set(rail.query("*").nodes) | {rail}
[w for w in screen.focus_chain if w in rail_nodes]
```

## `A:focus-within B` restyles B only if A carries a `:focus-within` rule of its own (TASK-33007.3, 2026-10-03)

The Settings Default model picker opens across its row while it holds focus:
`#settings-model-row:focus-within .settings-source-word { display: none; }` and a
matching width rule on the picker. The picker's own `:focus-within` rules
applied, but the live 211x44 capture showed the row's Source word and help still
painted, and the picker squeezed to a third of the row (it now shared `1fr` with
two siblings that should have gone).

`Screen._update_focus_styles` does not re-match every selector. It walks the
focused widget's ancestors from the screen down and restyles the subtree of the
FIRST ancestor whose `_has_focus_within` is set, and `Stylesheet.apply` sets that
flag on a node only when a rule whose selector ENDS on that node uses
`:focus-within`. A descendant selector `A:focus-within B` ends on `B`, so it flags
`B`, never `A`. Here the picker was the outermost flagged node, so only its
subtree was restyled; its siblings in the row never heard about the focus change.

**The rule:** when a `:focus-within` on a container must restyle that
container's other children, give the container a `:focus-within` rule of its
own (any property; `#settings-model-row:focus-within { height: auto; }` here),
and pin the effect with an assertion on a sibling's `display`, not only on the
focused widget's subtree. Related trap from the same task: `Button.press()`
returns without posting `Pressed` while the button is `display: none`, so a test
that presses a focus-revealed button must focus its owner first.

## `Widget.size` excludes borders and padding; `outer_size` includes them

**TASK-23193, 2026-08-29.** Measuring the Context rail's vertical budget, section
headers reported `size.height == 1` while the rendered rail plainly showed two rows per
header. The audit reconciled that by inventing a mechanism — a uniform "2 blank rows +
1 separator" gutter between sections — and recommended collapsing a gutter that does
not exist.

`size` is the **content** region. `.console-rail-section-header` carries
`border-top: solid`, which consumes a row outside the content box, so a header is 1
content row + 1 border row. The rest of the apparent slack was inside section bodies,
not between them. The row totals in the audit were right; the explanation was not, and
a fix aimed at the invented gutter would have missed.

When reconciling a measured height against what a capture shows, compare `outer_size`
(or `region.height`) — and remember a `border-*` rule silently costs a row per edge in
a rail where rows are the scarce resource.

## A widget reference taken before a recompose is stale, and `Button.press()` no-ops on it silently

**TASK-23193, 2026-08-29.** After a default-layout change, two
`test_console_new_workspace` tests failed with "Workspace create modal did not open".
The handler looked broken; it was not. The helper did:

```python
button = console.query_one("#console-new-workspace", Button)   # captured early
rail.activate_section("workspace")                              # tray recomposes here
...                                                             # awaits
button.press()                                                  # presses a corpse
```

`ConsoleWorkspaceContextTray` re-mounts its children when its section opens, so the
captured `button` was detached: `display=False`, `region=(0, 0, 0×0)`. Textual's
`Button.press()` opens with `if self.disabled or not self.display: return self` — it
posts nothing and raises nothing, so the failure surfaces one layer away as "the
handler never ran". Two debugging rounds went into the handler and the message routing
before a probe printed `button.display`.

Re-query after **every** await that could trigger a recompose, and take the reference
the caller will act on *after* the last one — scrolling counts, because
`scroll_to_widget` can itself provoke another reconciliation pass.

## A canvas's own fields run ahead of its mounted children -- stamp what a child was composed for ON the child (TASK-34000.40, 2026-10-26)

Escape in the Notes filter used to lose unsubmitted text, because the
canvas-scoped sync's recompose rebuilt the box from the applied filter. The
first fix carried a "draft" -- the box's text when it differed from the
canvas's `filter_value` and from the incoming filter. dev's
`test_library_shell_filtered_delete_refreshes_list_without_ghost` went red: a
delete from a filtered list clears the filter in TWO syncs before one
recompose. `sync_state` stores its fields and only schedules the rebuild, so on
the second sync `filter_value` was already `""` while the mounted box still
showed the applied `retro`, and `retro` was "carried" over the clear.

**Rule.** To ask "did the user change this child since it was composed?",
compare it with a value stamped on the child at compose time
(`filter_box._library_applied_filter`), not with the container's field: a
second sync before the first recompose has moved the field on. The same
reason `LibraryNotesCanvas._apply_post_compose_state` gates on the mounted
children rather than on `self.mode`.

## Textual focuses the clicked widget BEFORE the press bubbles — a click-outside dismissal must not restore the popup's opener

**TASK-25709, 2026-08-30.** Wiring click-outside dismissal for the Context rail's
conversation action menu, the obvious implementation reused the menu's existing
`Dismissed` handler, which returns focus to the opener asterisk. In Textual 8.2.8
`Screen._forward_event` calls `set_focus(focusable_widget)` on every `MouseDown` and
only then dispatches the event into the widget tree (`textual/screen.py:1607-1610`) —
so by the time a screen-level `on_mouse_down` dismissal runs, focus has ALREADY moved
to the clicked widget. Posting an opener-restore from there yanks focus back to the
rail after the user clicked into the composer. The same applies to an Escape issued
while focus sits outside the menu.

Thread the restore through the dismissal cause: the popup's own in-menu Escape
restores the opener (focus was inside the popup); outside-click and stranded-Escape
paths skip it. The pinned test is
`test_click_outside_closes_the_menu_without_dispatching`, which asserts focus is NOT
the opener after the click.

**The `DescendantFocus` MESSAGE lands the other way round (task-32100, 2026-09-10).**
`set_focus` runs before the press, but the event it posts is a queued message, so a
`DescendantFocus` handler runs AFTER the `Button.Pressed` handler for the same click.
A handler that reads a focus change as "the user took control" therefore revokes work
the press handler started ~20 ms earlier. Library Notes: clicking a note row started a
folder-tree locator, and the click's own focus event then superseded it — abandoned on
every open, traced as `supersede -> 3 / locator start gen=3 / supersede -> 4 / locator
end -> False`. Fence background work on the focus intent only when that work will
actually take focus; work that just repaints has no stake in it. Only the real gesture
reproduces this — calling the same coroutine directly from a test posts no focus event
and passes.

**A list that cannot take focus loses a held click if it closes on blur (TASK-33007.2
review round 1, 2026-10-03).** The Settings Provider combobox kept its list at
`can_focus = False`, so the control stayed the one Tab stop, and closed the list 50 ms after
the control blurred. A press on a row focuses the nearest focusable ANCESTOR instead, here
the scrolling detail pane (`get_focusable_widget_at` walks `ancestors_with_self`). The
control blurs, and the timer closes the list. `OptionList` chooses only on `Click`, which
App builds at `MouseUp`, and only when the same widget is still under the pointer
(`app.py` `on_event`). Measured in tmux with SGR mouse sequences: a 0 s hold chose Ollama,
a 0.1 s hold chose a **wrong** row (Arcee AI), and 0.3 s or 1.0 s holds were lost.
`pilot.click` could never show this: it forwards `MouseDown`, `MouseUp` and `Click`
straight to the screen, so no focus change can come between them. To reproduce it,
post the events through App the way the driver does
(`app.post_message(events.MouseDown(None, x, y, 0, 0, 1, False, False, False, x, y))`,
wait, then `MouseUp`). Then poll for the outcome: the Click, `OptionSelected` and
`Select.Changed` chain is posted after `pause()`'s idle wait starts, so a fixed
`pause(0.2)` flaked under `-n 8`. The fix: when the timer finds that focus went to a
container of the open list and the pointer is over the list, re-focus the control
instead of closing. Guard the lookup with `QueryError`, because the timer can fire
during teardown.

## `Screen`'s Tab binding is not `priority`, so a burst types past it — and `pilot.press` can never show you

**task-32106 / PR #2571 review round 1, 2026-09-10.** A live report said typing
title–Tab–body in one burst appended the body to the title. I could not reproduce it
and closed the criterion, having disproved a mechanism nobody proposed (Textual's
parser has no burst-to-`Paste` heuristic — true, and irrelevant). The real mechanism
is message dispatch: `Screen.BINDINGS`' `Binding("tab", "app.focus_next")` is **not**
`priority=True`, so `Key(tab)` is *posted* to the focused `Input` and bubbles one
message-queue hop per ancestor, while the App keeps dequeuing the following keys and
forwarding each to `self.focused` — still the field the user meant to leave. Stock
Textual 8, nothing from this repo:

```
pilot  elapsed=1268.9ms  title='My first note'      body='hello'
burst  elapsed=   0.2ms  title='My first notehello' body=''
```

**Two lessons, and the second is the expensive one.** (i) A field that must hand focus
over mid-sentence needs its own `priority=True` Tab binding — namespaced (`screen.` /
`app.`), because a bare action resolves against the `Input`, which has no
`action_focus_next`, and the binding then silently never fires. It belongs on every
field of the form, `TextArea` included (a peer hit the same symptom on the note body),
and on a `TextArea` it is correct only while `tab_behavior == "focus"` — assert that
rather than trusting the default. Put it on the FIELDS, not on the screen: a
priority Tab at screen level preempts every `on_key` Tab trap the screen owns (here,
the note delete prompt's). (ii) `pilot.press` is
the OPPOSITE of a burst: `App._press_keys` awaits `wait_for_idle(0)` twice plus the
animator between every key, so the loop fully drains between keystrokes (~200 ms each
here). Any defect whose trigger is "faster than the event loop" is invisible to it, and
a test written with it is green by construction. Post the keys yourself with no awaits
— `ev = events.Key(k, char); ev.set_sender(app); app._driver.send_message(ev)` — then
one `pause()`. A task that says "1 s gaps behave" is telling you the drained-loop
harness cannot see it.

## A terminal's Alt+letter carries the letter, so a focused field types it — `pilot.press` sends none

**TASK-33006.4, 2026-10-02.** Chat settings bound `Binding("alt+m", "change_model")` on
the modal and a pilot test pressed `alt+m` with Temperature focused: green. Live in tmux
(`send-keys M-m`), Alt+M typed an "m" into Temperature and nothing opened. Textual's
xterm parser names the key `alt+m` but passes the letter through as `character="m"`, so
the focused `Input` handles it as text before a non-priority screen binding is reached;
`pilot.press("alt+m")` builds the `Key` with no character, so the test cannot see it (the
composer met the same trap as TASK-1800, `console_composer_bar._is_modified_chord`). A
screen-level Alt chord that must work from a text field needs `priority=True`, and its
test should post the event the driver posts: `app.post_message(events.Key("alt+m",
"m"))`, which failed before the fix and passes after (`test_alt_m_opens_pick_mode_from_a_focused_field`).

## `run_worker(exclusive=True)` CANCELS the group — it never queues behind it

**schedules-redesign PR-3 Qodo round, 2026-09-03.** The Automations pane's in-place
row editors dispatch one `save_definition` worker per commit, and `save_definition`
merges the payload onto the row it reads at entry — a read-merge-write. A first review
found that grouping every commit under one key made a second row's edit cancel the
first mid-flight (fixed by keying the group per FIELD); the Qodo round then found the
mirror bug: per-field groups let two fields of the SAME definition run concurrently, so
the slower one wrote back a snapshot taken before the faster one landed. The pinned
test (`test_two_fields_of_one_definition_both_land_without_a_lost_update`) fails on the
per-field version with `KeyError: 'model'` — the first edit is simply gone.

The obvious fix — key the group per definition and keep `exclusive=True` — does NOT
serialize them. `WorkerManager._new_worker` cancels the group's running workers and
then starts the new one; there is no queue. That version fails the same test from the
other side, with `WorkerCancelled: Worker was cancelled, and did not complete.`
raised out of `pilot.app.workers.wait_for_complete()`.

`exclusive=True` means "only the newest matters" (a live filter, a repaint, a search).
When every dispatch must actually land, that is the wrong primitive: hold an
`asyncio.Lock` keyed by whatever must serialize, and leave the worker non-exclusive.
The group name is then only a label for observability.


**PR #3251, TASK-36931, Superpowers whole-branch review (2026-10-25).** Offloading
inbox SQLite calls exposed the same cancellation boundary in a different form.
The existing exclusive Mark-read/Dismiss worker could lose its awaiter while the
native write kept running. Mounted tests held row A before its UPDATE, allowed
row B's mutation and actual loader to finish first, then released A. Both real
SQLite flags were correct, but A's cancelled continuation never requested the
last refresh, leaving the visible row stale. Both action variants failed that
exact final-table assertion, with no child errors.

Keep each admitted finite mutation's completion-to-refresh path alive; cancelling
its coroutine does not cancel its physical native write. These independent,
idempotent row-flag updates need nonexclusive mutation workers, without another
lock or queue; the shared read loader keeps latest-wins exclusivity. Connection
retirement after physical work is necessary but does not itself publish UI completion.

---

## A `Select` posts `Changed` the moment it MOUNTS with a value preselected — a close-on-first-Changed handler self-destructs

**Schedules redesign PR-3, final review M8/F8 (2026-09-03), re-probed on Textual 8.2.8.**
The detail panes' in-place row editors mount a `Select` with the row's current value
preselected. `Select.value` is `var(NULL, init=False)`, so `_on_mount`'s
`_init_selected_option` assignment is a **real** change from `NULL` — and `_watch_value`
turns it into a posted `Changed`. The handler therefore fires with the current value
before the user has touched anything.

The consequence bit twice. A handler written as "on Changed, commit and close the editor"
closes the dropdown the instant it opens, so the control is unusable; a review ruling that
prescribed exactly that (make a same-owner pick call `end_edit`) had to be adjudicated
**not implementable** for this reason. The docstring at `task_detail.py:1271` records the
probe.

The mirror fact matters as much: a genuine re-pick of the **same** option posts *nothing*,
because `Select._update_selection` assigns only `if value != self.value`. So the
"unchanged value" branch is reachable ONLY from the synthetic mount event.

**What to do.** A `Changed` handler on a preselected `Select` cannot distinguish the mount
echo from a real commit by the event alone — compare against the **stored** value and
no-op when they match (`task_detail.py:1200`, `definition_detail.py:1391`). Never close,
persist, or navigate on the first `Changed` after `begin_edit`/mount.

**`Input` does the same (TASK-33007.2, 2026-10-03).** Settings' one-row Provider control is
an `Input` composed with the chosen provider's name, whose `Changed` handler filters the
provider list. Its mount echo arrived unfocused with the value "Anthropic" and filtered the
resting list down to one row, so the help line read "1 found" before anyone typed. Ignoring
that echo then left the help blank, because the resting copy had only ever been written by
the echo's refresh. Treat a `Changed` whose value equals the committed display text as no
query (`handle_provider_search_changed`), and compose the resting copy directly.

**An echo guard knows only the values it was told about (TASK-33008.2, final fix wave,
2026-10-11).** Settings' Default model field ignores its mount echo by comparing the posted
value with the routed model (`_navigation_model`) and with Settings' own. A route that names
no model was changed to show the routed provider's own saved model: a third value neither
comparison knew. On the real app DeepSeek's page arrived with a draft nobody made (provider
and model staged), no Return to Console and focus on the nav bar's Home button. The same
change for a provider with no saved model passed, because an empty field posts no echo.
When a mounted field gets a new source for its value, make that source the value the guard
compares against (`routed_model` holds the resolved model as the route's own), and test it
with a non-empty value.

---

## `DataTable.clear()` posts a `RowHighlighted` for row 0 before the rows come back

**Schedules redesign PR-4, final review F12.** Every table re-render clobbered the
selection: `clear()` posts a `RowHighlighted` for row 0 *before* the new rows are added, so
the handler re-rendered row 0's detail (overwriting `_selected_row_id` on the way) and only
then did the cursor restore win it back. `move_cursor` back to the restored row then posts
a **second** echo — for a row the render had already fed the detail pane directly.

Both are echoes of the render's own work, not user intent, and both are *stale by the time
they are processed*: the table's live cursor has already moved on.

**What to do.** Guard a `RowHighlighted` handler with two checks (`schedules_workbench.py:1598`):

```python
if event.cursor_row != event.data_table.cursor_row:
    return          # the event is stale — the live cursor moved on
if self._visible_rows[event.cursor_row].row_id == self._selected_row_id:
    return          # already rendered; a refresh's direct feed did it
```

The first is the general rule for any `DataTable` message: **the index in the event is a
snapshot, the table is the authority.** The second is the unchanged-selection discipline
that makes a re-feed idempotent.

---

## Never carry a row INDEX across an `await` — capture the row's IDENTITY

**Three separate occurrences across the schedules handoff and redesign programmes.** Same
class each time: an index that was correct when it was read, resolved against a list that
had changed by the time it was used.

1. **The worst one (PR-4 fix wave F2).** The narrow-width pushed detail pane was fed by
   index. A background refresh that dropped the open row fell through `_render_table`'s
   `target_index = 0` and re-fed the overlay with a **different row's data while its header
   still named the original** — a full-screen pane whose Delete button targeted the wrong
   reminder. Fixed by pinning the pushed pane to `_pushed_row_id` (`UnifiedRow.row_id`),
   feeding it only for that identity, and auto-popping with a notice when the row leaves
   the queue (keyed off what EXISTS, never off what the current filter SHOWS — a filter
   narrowing must not close an open pane).
2. **Audit-view highlight race (task-18940 slice 4).** The run-history pane loads a
   definition's server audit trail on highlight. Two quick highlights raced; the guard is
   that a newer highlight wins, keyed on the definition id the load was started for.
3. **The `RowHighlighted` echoes above** — the same bug in message form.

**What to do.** The moment a handler contains an `await`, treat every index it holds as
expired. Capture the row's stable id before the await and re-resolve after it; when a
worker's result comes back, check the id it was started for against the current selection
before painting anything. `exclusive=True` is not a substitute — see the `run_worker`
entry above for why cancellation is a different primitive from serialization.

---

## A geometry or `.display` test without `CSS_PATH = BUNDLED_STYLESHEET` measures nothing

**Schedules redesign PR-1 task 3 and PR-4 task 6.** Width-driven behaviour in this app
lives in app-tier rules (`css/features/_scheduling.tcss`, reached through the bundle).
`ConsolidatedCSSApp` loads the per-screen sheets but **not** the app bundle, so in a bare
harness every `.compact` rule is simply absent — a test asserting that a pane hides below
84 columns passes or fails for reasons unrelated to the rule it claims to cover.

`Tests/UI/test_schedules_responsive_floor.py` says it outright: without the app tier
"every `.compact` rule is absent and the geometry claims measure nothing."

**What to do.** Any test asserting on `region`, `.display`, or a width breakpoint sets
`CSS_PATH = BUNDLED_STYLESHEET` (see `Tests/UI/consolidated_css.py`). A test that
deliberately runs *without* it — forcing `.display` directly to isolate a non-CSS claim —
must say so in its docstring, as `test_schedules_keyboard_map.py:115` does. And remember
the sibling trap from the paint-over hunt: widget-tier CSS (`BUNDLED_CSS`/`DEFAULT_CSS`)
loses to app-tier rules regardless of specificity.

---

**The reverse trap: a new widget sized only by an app-tier class breaks bare harnesses.**
TASK-33003.5 added an Esc hint to the Chat settings footer as
`Static(..., classes="... w-auto")`. `.w-auto` lives in the app bundle
(`css/utilities/_helpers.tcss`). Most modal tests (`ModalHarness`, `_SettingsCloseHarness`)
mount without the bundle, so there the Static fell back to full width. It pushed the whole
button row past the right edge (`Cancel` at x=211 on a 211-column screen), and
`pilot.click("#console-settings-cancel")` raised `OutOfBounds` in tests that never mention
the hint. The fix was a `Label`: its own `DEFAULT_CSS` is `width: auto`, which every harness
loads. **What to do:** give a widget added to a shared row geometry that holds without the
bundle: the widget type's own `DEFAULT_CSS`, or the owning class's `DEFAULT_CSS`. Then
probe `region` once under a bare harness as well as under `TldwCli.CSS_PATH`.

## A focus walker's geometry guard must PASS OVER an off-screen target, never rule it out

**TASK-34000.8, 2026-10-09.** F6 landed on the Library note editor's Save while
its region sat past the right edge of a 120-column terminal (the header was one
strip shaped from the shell's breakpoint, not the pane's width). The obvious
guard -- in `Widgets/workbench_focus.py`, skip a preferred target whose region is
empty or outside `screen.region` -- fixed that and broke
`test_narrow_f6_reveals_reader_and_returns_through_items_grip` at 50x25: the narrow
Artifacts stage keeps its reader COLLAPSED until F6 focuses `#library-artifacts-body`,
and that focus is what reveals it. An unseen target is sometimes the whole point of
the walk. The rule that holds both: prefer the first preferred target that is on
screen; only when none is, fall back to the first focusable one (focusing it may
reveal its pane). "Empty region" is never disqualifying on its own -- a collapsed
pane's child has one too. And "outside the screen" is not disqualifying either
(review I-1 of the same task): a control a scrollable pane has merely SCROLLED out
of view (`region.y < 0`, `allow_vertical_scroll` True on the pane) must stay the
landing, because `focus()` scrolls it in -- F6 into a scrolled Settings form landed
mid-form before that was pinned. The pass-over applies only to a control that no
scrolling ancestor could reveal: clipped by a non-scrollable ancestor on an axis it
cannot scroll (`_scrolling_could_reveal` in `Widgets/workbench_focus.py`). Measure
visibility against the compositor's clip (`screen.find_widget(w).clip`), not
`screen.region`: a control past its own pane's edge is inside the screen and still
unseeable. And "a scrollable ancestor clips it" is not the end of the walk (PR #3055
review, Important 2): the first version returned True at the first scrollable
clipping ancestor, so a control scrolled out of a pane that was ITSELF laid out past
a non-scrollable parent's edge counted as revealable and F6 landed on it
(`test_workbench_focus_passes_over_a_scrolled_out_control_whose_pane_is_itself_clipped`).
Scrolling brings the control into that pane's content region at best, so continue the
walk with that region in hand: every clipping ancestor has to be scrollable on the
overflowed axis.

Two measurements from the same task worth keeping: (1) a content-sized compact
`Button` is `len(label) + 4` cells on the wide stage -- `padding: 0 1` plus
Textual's `line-pad: 1` on both sides -- and horizontal sibling margins COLLAPSE
to the larger one (a `margin-left: 4` after a `margin-right: 1` costs 4, not 5),
so derive a row's one-line minimum from the labels and measure the chrome once;
(2) to keep a sibling from moving when a control comes and goes, hide the control
with `visible = False` (cells reserved, dropped from `focus_chain` and
`get_widget_at` in 8.2.8), not `display = False` -- it replaces a hand-measured
`min-width` that was only ever right at one size.

---

## `allow_vertical_scroll` is False whenever the content fits -- a scroll-owner test needs overflow

**TASK-34000.7, 2026-10-08.** The fix gave the wide `#library-notes-list` `overflow-y: auto`,
and the gated test pinned it with `lst.allow_vertical_scroll is True` at 120x36 and 160x45
(green). The extended sibling asserted the same at 200x50, 235x52, 100x50 and 119x40 and all
four failed on the FIXED tree with `allow_vertical_scroll` False, `overflow_y=auto`. Textual's
property is `is_scrollable and show_vertical_scrollbar`, and the scrollbar is shown only when
`virtual_size` exceeds the container -- the 22-row first page simply fit those panes, so there
was nothing to scroll. The assertion was measuring the fixture, not the rule.

**What to do.** Assert the rule's intent (`styles.overflow_y == "auto"`) separately from the
geometry, and make the content overflow before asserting `allow_vertical_scroll`, `scroll_y` or
a reveal -- here by pressing the real "More notes" pager twice (which also proved the pager
reachable). A `max_scroll_y > 0` sanity assertion first turns "fits" into a readable failure
instead of a false RED. And re-resolve the list after any reload: the pager press replaces
`#library-notes-list` (see the recompose entry above), so the pre-press handle has no children.

## A reveal-on-open is not a reveal-on-resize -- Textual never re-scrolls the focused widget

**TASK-34000.13, 2026-10-08.** The Library Notes delete prompt got its fix in two halves: an
app-tier `height: auto` (it had been a `1fr` child squeezed to the one leftover row inside Info's
`VerticalScroll`) and a `call_after_refresh` reveal that scrolls the whole prompt into Info and
focuses Cancel in place. The gated arms were green. The extended arm that opened the prompt at
160x45 and resized to 120x36 was RED on the FIXED tree: `max_scroll_y=3`, `scroll_y=0`, both
buttons below Info's fold, Tab still trapped inside the prompt -- the review's blind-Enter shape
again, one resize later. Textual re-lays out on resize but does not scroll a focused widget back
into view; `focus()`'s `scroll_visible` happens once, at focus time.

**What to do.** A "scroll X into view when it appears" fix needs a second owner for "keep X in view
while it is open". The cheapest durable one here was the destination widget's own `on_resize`
(`LibraryNotesCanvas._keep_delete_prompt_in_view`: if the prompt is displayed,
`call_after_refresh(prompt.scroll_visible, immediate=True, force=True)`, no focus change -- the
user may be on Delete by then), which also keeps the screen's already-breached size ratchet
untouched. And put the resize-while-open arm in the extended sibling of any reveal fix: it is the
one arm the open-time test cannot stand in for.

## A one-edge `margin-bottom` rule replaces the whole margin, not just its edge

**TASK-33003.1, Chat settings disclosures, 2026-09-28.** A collapsed Chat
settings section measured `margin (0, 0, 1, 0)` even though its own class,
`.console-settings-modal-section { margin: 1 0 0 0; }`, asks for a top
margin. The winner was the leaked `Collapsible.-collapsed { margin-bottom: 1; }`
from the retired evals sheet: at (0,1,1) it outranks the (0,1,0) class, and
Textual stores `margin-bottom` as a full `margin` spacing whose other edges
are 0. It does not merge per edge the way browser CSS does. A toy app
confirmed it: `.sec { margin: 1 0 0 0 }` plus `Static.x { margin-bottom: 2 }`
gives `(0, 0, 2, 0)`. Expanding the section switched the section's spacing
from below to above, because only then did the class rule win.

**What to do.** Read a one-edge `margin-*`/`padding-*` declaration as
"margin: 0 ... <edge> ...". A higher-specificity rule that means to adjust
one edge silently zeroes the other three that a lower rule set. Restate every
edge you need in the winning rule, and measure `styles.margin` rather than
reading the sheets. The same effect makes a `margin-bottom: 0` that sits next
to `margin-left: 1` in the same rule redundant (`#remote-variant-sort`).

## Widening `#card > .row` to `#card .row` also catches nested groups' rows

**TASK-33007.6 fix round 1, 2026-10-04.** Task 6 moved two compact-workbench
rows into Advanced disclosures, and it changed
`#settings-providers-models-card > .settings-input-row` to a descendant selector
so the rows still stacked at <=100 columns. That selector also matched Catalog
refresh's per-provider rows and Custom endpoints' edit rows. Neither had matched
before, and both have compact rules of their own. Each provider row gained the
rule's `margin-bottom`, and the open catalog group grew from 71 to 96 rows at
100x40. Full-screen captures cannot show this, because the rule applies only at
<=100 columns. The fix names the containers that received the moved rows. When a
selector follows rows into a new wrapper, list every row it matches before and
after, by layout, height and `styles.margin`, at the width where it applies.

## An empty Static still takes its row: hide it, don't just clear it

**TASK-33003.8, Chat settings choice rows, 2026-09-30.** Each provider-choice
row (Reasoning effort, Reasoning summary, Verbosity, Thinking) ends with a
recovery-copy `Static` that is empty unless a restored value is obsolete. The
modal only ever called `update("")` on it, so it stayed displayed. With no
width it took the whole row, the `1fr` Select beside it resolved to 0
columns, and all that painted was the Static's thick error edge, `█`, plus
its margin row. Reasoning and thinking levels could not be chosen in Chat
settings, and origin/dev 89dd84943a shows the same row (with the old label
"Reasoning"). The tests stayed green because they set and read
`Select.value` and never looked at painted text.

**What to do.** An optional line must set `display = bool(copy)` wherever its
copy changes, including at compose. A note that shares a row with a control
should be a `Label` (its own `DEFAULT_CSS` is `width: auto`), not a `Static`.
Prove a row paints with `screen._compositor.render_strips()` text at the
control's region, after real key presses, not by reading `.value`
(`test_console_settings_choice_rows_paint_their_select`). Live-driver trap:
a mouse click opens a **blank** Select's list with **nothing** highlighted, so
the first Down lands on the blank prompt and a second Down reaches the first
choice. Opening it with Enter highlights the blank prompt row, so a single
Down is enough, as the pilot tests do. A Select that already holds a value
highlights that value whichever way it opens. (Textual 8.2.8: a click only
toggles `expanded`, whose watcher calls `overlay.select(None)` for a blank
value; only `action_show_overlay`, bound to Enter/Down/Space/Up, then calls
`action_first()`. Reproduced in a pilot probe on the modal's own Select
construction; see the task-33003.8 Implementation Notes and the live captures
in Docs/QA/model-config-p3-2026-09-28/task-8/.)

## A gap that is only spare column width is gone when the column fits its text: make it padding

**TASK-33641.3, Settings backend rows, 2026-10-10.** Image Gen and Video Gen
name each backend in a label that is followed directly by its status. A
`Static` wraps inside its column, and a one-row label shows the first line, so
a column can come out exactly as wide as what it paints. The rider was filed
for "SD.cpp videoNot configured": 12 cells, and "SD.cpp video" is 12. The
first fix made the column 24 cells from 150 columns (the longest name is 23,
so one cell was spare). A review round then made it `1fr` capped at 24, so
that a long probe result could shorten the name instead of pushing Test out of
the row. The width now depended on the status text, and at 151 columns a
31-cell result left "SwarmUI (local)" exactly its 15 cells: "SwarmUI
(local)Unreachable: connection refused". The tests ran at five sizes and
passed, because at rest the column was always 24. The 12-cell column below 150
columns still painted "SD.cpp videoNot configured" as well: its nodes asserted
the column's width, not what was painted.

**What to do.** Put the gap in the label's own `padding-right`. Padding is
inside the width, so no column and no control moves. Assert the cell painted
just before the neighbour (crop `screen._compositor.render_strips()[y]`), not
region widths. Once a width is `fr` or `auto` it is a function of its
siblings' content: sweep the content states and the columns between the sizes
the criteria name. One scratch app per width over 150 to 171 columns, with ten
status texts on each row, ran in about 35 seconds on six workers; run before
the review, it would have shown the flush names.

## A Collapsible's background paints only its title row: the body is `Contents`

**TASK-33003.3 follow-up, Chat settings Advanced generation, 2026-09-30.**
TASK-33003.1 set `ConsoleSettingsModal Collapsible { background:
$ds-surface-panel }` to drop the global $surface band. The expanded body still
painted $surface, because the app-wide `Collapsible > Contents { background:
$surface }` (components/_widgets.tcss) styles the `Contents` child, and the
child's own background covers the parent's. $surface is also the Chat settings
field fill, so TASK-33003.3's 12-column number fields read as full-row fields
behind a one-column edge (painted field and body both (30,30,30),
1.00:1). The width test stayed green: it measured `region.width`, which was 12.
The shipped captures showed the defect, and nobody measured their colours.

**What to do.** To restyle a disclosure's body, style `<scope> Collapsible >
Contents` as well as the Collapsible. Prove that a sized field reads as sized
by painted colour, not by region width: compare the compositor cell just past
the field's right end with the field's own fill
(`test_console_settings_disclosure_fields_read_as_sized`, red on three themes
before the fix).

## Target CSS by CLASS on the subject — never an ancestor-scoped bare type

**TASK-25810's ratchet, enforced at `Tests/Performance/test_textual_css_fastpath.py`.**
Textual indexes each rule under its **rightmost** selector only. So `#panel Button` is a
candidate for **every** `Button` in the app — all ~110 of them — and each pays a full
selector evaluation before the ancestor filter rejects it. Measured 2026-08-30: rules of
this shape were **93% of all per-node candidate work** on a 502-node Console.

`MAX_ANCESTOR_SCOPED_BARE_TYPE_RULES` is a ratchet under ADR-097's discipline: pinned at
274 (measured 264 + 10 slack), and **never raised**. On a breach the fix is to re-key the
new rule — give its subject a class carried only by the intended widgets,
`#panel Button` -> `Button.panel-action` — not to widen the budget. When re-keying work
lands, the constant is LOWERED so the freed headroom is banked.

The same discipline governs the boot-parsed CSS byte budget (`MAX_BOOT_PARSED_CSS_BYTES`),
whose comment records the reason both are ratchets rather than limits: *"the CSS byte
budget's history is three cycles of silent regrowth."*

**What to do.** Write `Widget.purpose-class`, not `#container Widget`. Check both ratchets
before opening a PR that adds CSS, and attribute any growth to the segment that caused it —
the failure message names segments and sources precisely so that attribution is not
guesswork.

## `DEFAULT_CSS` -> `BUNDLED_CSS` moves bytes onto the boot parse, and the boot budget can refuse it (TASK-35649, 2026-10-22)

The allowlist ratchet (`test_class_level_css_stays_within_the_allowlist`) prescribes one
fix: rename `DEFAULT_CSS` to `BUNDLED_CSS` and rebuild. That trades one live stylesheet
source per class for bytes in `widget_defaults_{self,scoped}.tcss`, and those sheets are
parsed before first paint. Converting six small declarations (padding, `height: auto`,
two modals) took the headroom under `MAX_BOOT_PARSED_CSS_BYTES` from 2,363 B to a 94 B
breach. The constant itself never moved. The per-segment diff charged 2,457 B to the six:
each lifted class pays a `/* ===== WIDGET: X (path) ===== */` banner in every stream it
lands in, about 75 B, and the class body's indentation and blank lines are copied
verbatim. (Since TASK-36386, 2026-10-23, the generator dedents each block, so only the
blank lines and the CSS's own indentation are still copied.) Rewriting the two modals'
blocks as one-line rules recovered 267 B, but that left only 173 B, which is the near-zero
headroom ADR-097's Context warns about. Review then kept the quit-only
`SessionSummaryDialog` on `DEFAULT_CSS` with a reasoned allowlist entry, which left 775 B.
Screenshots were byte-identical throughout.

**What to do:**
- Run `Tests/Performance/test_boot_css_byte_budget.py` with the allowlist test whenever
  you convert a declaration, and write the moved block compactly.
- An allowlist entry is sound only where the class's own source registers when no later
  first mount can pay the parse-cache cliff: a quit-only dialog imported only at quit.
- For a mid-session modal, per-class `DEFAULT_CSS` deferral was rejected (TASK-31500
  AC#3). The repo's deferral mechanism is `MODAL_OWNED_SPLIT_SHEETS` in `build_css.py`:
  a sheet the modal loads through its own `CSS_PATH` on first open (TASK-33628.2's
  Console Delete receipt). Those rules load as app CSS, not widget defaults, so render
  before and after.

## A UI-thread owner method must never take the owner's stop lock (TASK-31826)

`MeetingSessionOwner._stop_lock` is held across `session.stop()`, which blocks on
`call_from_thread` (the ingest submit runs on the UI thread). A controller ruling had the
learning-offer release path take `_stop_lock` "so nothing closes a worker under a batch pass";
the re-reviewer's probe deadlocked the app: a "Not now" press on the UI thread waited for the
lock while the stop worker waited for the UI thread. The phase-1 final review found the same
shape (C2, the session RLock across the ingest submit). Rule: any owner method a screen may call
on the UI thread takes only a short pointer-swap lock and runs `close()` outside every lock; the
structural guarantee ("the retained slot is written only after `session.stop()` returned") is
what prevents the mid-batch close, not a lock.

## A class flip restyles the flipped node's ENTIRE subtree — `update=False` is the escape for query-only markers (phase C task 2.5, 2026-09-08)

`node.add_class` / `remove_class` / `set_class` / `toggle_class` call
`DOMNode.update_node_styles()` by default, which is
`App.update_styles(node)` -> `stylesheet.update_nodes(node.walk_children(with_self=True))`
— **one `Stylesheet.apply` for every descendant**, not one for the node. The
same is true of the `disabled` reactive, because `:disabled` is a pseudo-class.
So a marker class set on a container is priced by the size of that container's
subtree, and setting two markers on the same node pays it twice.

**The incident.** Library phase C put a route marker
(`.library-media-route` / `.library-notes-route`) on the browse shell, with
`apply_route` as its single writer — a good design that kept ~35 route probes
honest. Instrumenting `Stylesheet.apply` by trigger
(`Helper_Scripts/library_restyle_attribution_probe.py`) showed those two
`set_class` calls were **238 of the 423 apply calls on a rail switch, 43 ms of
its 86 ms of restyle** — the largest single originator, bigger than every
widget mount on the switch put together. Neither class appears in any
stylesheet rule, so every one of those applies recomputed the same styles.

**The fix, and the guard that makes it honest.** `set_class(..., update=False)`
is Textual's own opt-out. It is only correct while no rule depends on the
class, so pin that rather than assume it — scan the PARSED stylesheet
(`app.stylesheet.rules`, each `RuleSet.selectors`), not the `.tcss` sources,
because widget `DEFAULT_CSS` is part of the same stylesheet and a grep of the
css directory misses it. `Tests/UI/test_library_phase_c_switch_storm.py::
test_route_marker_classes_have_no_stylesheet_rules` is the worked example; it
fails the moment a rule starts depending on a marker and names the seam to
restore. Visit the routes that mount the relevant widgets BEFORE scanning — a
widget's `DEFAULT_CSS` only joins the stylesheet once that class has been
mounted.

Corollary worth knowing: `Stylesheet.rules_map` is keyed by each rule's
RIGHTMOST selector only, so "is this class in `rules_map`?" does NOT answer
"can this class affect anything" — a rule like `.marker Button {}` is filed
under `Button`. Scan the whole selector text.

**Two more ways one state flip pays several restyles (TASK-36571, 2026-10-30).**
A status swap written as one `set_class` per candidate class restyles twice
per flip (one removal, one addition): the Console's Workbench header did that
on every run start, over its 26-node subtree (the speech controls live inside
it), 3.8 ms of thread CPU per flip in the harness. And assigning
`Button.variant` runs Textual's `watch_variant`, which removes the old
`-<variant>` class and adds the new one: two more restyles before the
button's own state classes pay theirs (Stop paid four for one availability
flip). Batch the swap with `update_classes`; for a class no rule uses on a
descendant, restyle just the node (`update_classes(..., update=False)` then
`app.stylesheet.update_nodes([node])`, with a parsed-rule guard as above).
That is safe only while the class's rules set nothing the node's children
read from it: a child caches its rendered style (`_visual_style_cache`,
`_rich_style_cache`) keyed on its OWN pseudo-classes and clears it only when
it is itself restyled, so a status rule setting `color`, `background`,
`text-style`, `opacity`, `tint` or a `link-*` style would leave the children
painting the old value. Have the guard reject those properties too (the
Workbench status rules set only `border-title-color`, which the node paints).
For a variant, set the reactive with `set_reactive` and fold the watcher's
two classes into the same batch, and pin the watcher's source in a test so
a Textual upgrade cannot change what you are mirroring
(`Tests/UI/test_console_projection_restyles.py`).

## Focus on a container, and a screen's first lazy CSS load, restyle whole subtrees too (TASK-33628.5.1, 2026-10-05)

The entry above, "A class flip restyles the flipped node's ENTIRE subtree", has two
twins that cost far more in a long Console chat.
`Widget.watch_has_focus` calls `update_node_styles()`, so a focusable scroll container
restyles every descendant each time it gains or loses focus. The Console's focus cue
was a class on the transcript region, the ancestor of every row, so each focus change
restyled every row twice. With 3,000 rows mounted, one change restyled 72,165 nodes and
held the loop for 29-37 s. Even when the restyle is scoped, a `scrollbar-color` change
inside it refreshes every descendant, because colours inherit: 7.2 s live with a
scrolled-back window. The other twin is `App._load_screen_css`: the first push of a
screen whose `CSS_PATH` is not loaded yet reads the sheet and then runs
`stylesheet.update(app)`, which restyles every node of every screen. The first Delete
receipt cost 9.3 s that way with 3,000 rows mounted.

**What to do.** Count restyles by spying on `Stylesheet.apply` around the action, and
count refreshes by spying on `Widget.refresh`; wall-clock hides which node paid. Scope a
focus restyle to the nodes its rules can actually match:
- override `watch_has_focus` to call `stylesheet.update_nodes((self,))`;
- set an ancestor's cue class with `update=False`, then update that ancestor and the
  one child its rule paints.
To skip the colour refresh, `ConsoleTranscript.watch_has_focus` shadows its own
`styles.base.refresh` with a `children=False` wrapper for the length of the update. That
leans on Textual 8 internals, so recheck it on any Textual upgrade
(`test_a_focus_change_restyles_no_transcript_row` fails if rows start refreshing again).
Read a lazy sheet before the push with `stylesheet.read()` + `reparse()`. Each shortcut
is exact only while no rule reaches another node, so pin that with a fidelity test.
`Tests/UI/test_console_long_chat_bounds.py` has both: one walks every loaded rule, the
other restyles the whole subtree and compares every computed style.

**Third instance (TASK-33620.15.1.4, 2026-10-27).** The Console's edge focus cue
(`console-edge-region-focused`) was still a plain `set_class` on each rail, so every
focus move into or out of the Inspect rail restyled its ~160 nodes (the Context rail
~140, conversation browser included). Live at 235x52 that was a median 47 ms of wall
(39 ms CPU) per rail open and 62 ms of wall (43 ms CPU) per close, up to 293 ms of wall
in one callback at load 12-16, found only by timing `sync_console_focus_paint` around
Alt+I. The fix is the same two-node update, now one shared helper in
`UI/Console_Modules/frame.py` (`_set_class_restyling_only`) that both cues call;
`Tests/UI/test_console_edge_focus_restyle_scope.py` pins it and its fidelity. When you
scope one cue, grep the same helper for its siblings, and route a fourth through that
helper rather than writing the pattern by hand again.

**Fourth instance: geometry utility classes (TASK-36511.1, 2026-11-05).** The Console attach's allocation batch restyled 158 nodes. Each `add_class("h-auto")` on a just-mounted rail section restyled its subtree, and `ConsoleInspectorMore._apply_open` removed its `h-*` class and added the same one back: two subtree restyles for no change. A remove-then-add of one class always pays twice, even when the classes end where they started. `set_height_class` (`Widgets/Console/console_bounded_section.py`) swaps an `h-*` class in one batch and restyles only the node. Use it for `h-*` flips; its rule guard is in `Tests/UI/test_console_projection_restyles.py`.

## A batch of new widgets is laid out two or three times; pace by settled layout, not by size (TASK-33628.5.1, 2026-10-09)

**Incident.** After the Console stopped mounting every later row, Undo of a
3,000-message Delete still blocked the loop for 196-316 ms (harness, 160x48),
and the same at 60 messages. It mounted one load-shaped window, 64 rows and
about 520 widgets, in one batch. Counting arrange-cache misses per
`Compositor.reflow` (wrap `textual.widget.arrange`) showed three passes of
400-466 misses each. The first was the batch's own layout. The second was the
relayout each new widget's `virtual_size` asks for: it is a `layout=True`
reactive that `_size_updated` sets inside the pass. The third came after the
transcript's scrollbar reappeared and changed its width. A relayout with
nothing new cost 6-7 ms at 1,074 widgets. Mounting a screenful per batch
helped only once each batch waited for the passes of the one before it.
Gated on "the last row has a size", one pass still re-arranged two batches
(158 ms, 299 misses), because the relayout requests were still in flight.

**What to do.** To spread a large mount, start each batch only when nothing
is pending: no `_layout_required` on the container's nodes or its screen,
seen at two checks a poll apart. A widget clears its flag only as it posts
the request to the screen, and by the next poll the screen holds it.
`Tests/UI/test_console_undo_restore_pacing.py` records the flags at each
mount; dropping the check fails it. Two more traps:
- `call_after_refresh` queues on `app.screen`, the top screen. While a modal
  is up, a transcript's callback waits on the modal's idle, not on the
  screen being laid out.
- The app's own `event_loop_stall` records start at 250 ms, so they cannot
  show a block moving from 240 to 120 ms. A thread that pings the loop with
  `call_soon_threadsafe` every 5 ms measures what input would wait, and it
  holds no frames.

## A node's `@on` handlers run BEFORE its `on_<message>` method — `event.stop()` cannot un-run either (phase C task 3, 2026-09-09)

Phase C moved 16 canvas-origin `@on` rows from `LibraryScreen` onto
`LibraryMediaCanvas`. That canvas already carried a residency gate from task 2:

```python
def on_button_pressed(self, event: Button.Pressed) -> None:
    if not self.display:          # parked off-route: refuse
        event.stop()
        event.prevent_default()
```

The gate looked like it would cover the migrated rows too. It does not, and
the reason is dispatch ORDER inside a single node. `MessagePump._get_dispatch_
methods` walks the MRO and, per class, yields that class's `_decorated_handlers`
FIRST and the naming-convention method (`on_button_pressed`) SECOND. So the
`@on`-decorated handler runs before the gate. And `event.stop()` only sets
`_stop_propagation`, which `_on_message` reads AFTER the whole dispatch loop —
it stops BUBBLING, it cannot cancel another handler on the same node.
`prevent_default()` is no better here: `_no_default_action` is only checked at
the top of each `for cls in MRO` iteration, so it skips PARENT classes, never
the rest of the current one.

Verified with a 20-line spike before designing around it (a `Vertical` with one
`@on(Button.Pressed, "#b")` and one `on_button_pressed`; the order list came
back `['decorated', 'gate']`), then reproduced on the landed code: with the
migration in place and the refusal removed, pressing Sort on the HIDDEN
resident Media canvas opened its chooser while the user was reading Notes.

**The rule:** a same-node guard implemented as `on_<message>` protects only
handlers on ANCESTOR nodes. The moment a region widget starts catching its own
messages with `@on`, the guard has to move inside those handlers — one shared
seam they all call first, not a separate method that merely runs later.

**And the trap inside the trap:** the existing pin for that gate
(`test_hidden_resident_media_canvas_does_not_process_row_presses`) stayed GREEN
through the whole hazard, because the row it presses (`.library-media-row`) was
NOT one of the migrated handlers. A guard's pin only covers the handlers that
route through the guard; migrating a handler out from under one silently
narrows what the pin proves without changing the pin's result.

## `@on` handlers must live on the ChatScreen — `Console_Modules/message.py` is a controller, not a mixin (TASK-32312, 2026-09-10)

**TASK-32312.** Wiring a `ConsoleThinkingEditRequested` event handler for the
thinking-block edit feature, I added `@on(ConsoleThinkingEditRequested)` to a method
in `UI/Console_Modules/message.py` — and the handler silently never ran (no modal, no
toast, test timeout). That module's methods are not screen methods:
`ChatScreen` constructs exactly one `ConsoleMessageController` in `__init__` (kept at
`self._message`) and delegates specific methods into it. A plain controller object is
not a Textual message pump, so `@on` tags on it are inert, and the controller has no
`query_one` — `self.query_one(...)` inside it raises `AttributeError`, which a broad
`except Exception` then swallowed into a misleading `None` return. The second trap:
my first fix probed `hasattr(console, 'on_console_thinking_edit_requested')` via an
**instance-attribute spy**, which stayed empty — Textual dispatch walks
`type(self).__mro__`, so instance-attr replacement is invisible to delivery and
"handler not called" conclusions from it are unreliable.

**What to do.** Put `@on(...)` handlers on `ChatScreen` itself
(`UI/Screens/chat_screen.py`) and delegate one line into
`self._message.<controller_method>(event)`. Inside the controller, reach the DOM and
screen through `self._screen` (`self._screen.query_one(...)`), never `self.` — the
module's own header says "never a back-door through `self.screen`". When probing
message delivery in tests, replace the handler on a subclass or count side effects
(posted modals, store writes), not via instance attributes.

## A toast belongs to the screen that is current when it FIRES, and it docks over that screen's bottom chrome (task-32266, 2026-09-11)

`App.notify()` hands the notification to `self.screen`, and Textual's
`ToastRack` is `dock: bottom; align: right bottom; layer: _toastrack`. So a
toast raised from an ASYNC completion does not land on the surface that asked
for it — it lands on whatever is current a second or two later, on top of that
surface's docked footer.

The incident: the first-run wizard's Voice step saves TTS settings by posting
`STTSSettingsSaveEvent` to the app while the user presses Next. The shared
handler announced the publication with "Settings saved successfully!". By the
time the write settled the wizard had advanced one or two steps, so the toast
painted over the Protect step's buttons, and — walking at normal speed — over
the Summary's docked exit actions, "Write your first note" included. Nobody
who read `FirstRunSetupWizard.py` would find it: the emitter is
`Event_Handlers/STTS_Events/stts_events.py`, three modules away, and the
wizard's own `notify()` calls are all unrelated. Three reviewers filed it as
"the wizard's completion toast" — the wizard never raised one.

**The rule:** a component that posts a work request to an app-level handler and
then AWAITS the result renders its own outcome; the handler's toast is
duplication that will land somewhere else. Give such requests an explicit
opt-out (`notify_outcome=False` here) rather than repositioning the rack —
scoped CSS only relocates a message that should not exist on that screen.

**Reproduction note:** the default toast timeout is 5 s, so a scripted walk
with 2.5 s between steps can easily capture the toast on one step and miss it
on the next. Reproducing the Summary case needed the step advances tightened to
~1.3 s. A single clean capture is not evidence the toast cannot reach a later
screen.

## A widget's BUNDLED_CSS cannot override an app-tier rule, and build_css.py will not put it in the screen sheet for you (task-32250, 2026-09-11)

**What happened.** The Import once review collapses a run of interchangeable
rows into one `Collapsible`, and the pager budgets a page by RENDERED rows, so
that disclosure has to be one line. `tldw_cli_modular.tcss` styles every
`Collapsible` app-wide (`min-height: 3`, a round border, a 3-row
`CollapsibleTitle`, a bottom margin) — five lines of chrome for one summary.
A `LibraryNoteImportCanvas .note-import-run { ... }` rule in the canvas's own
`BUNDLED_CSS` changed nothing, despite far higher specificity: widget-tier CSS
loses to app-tier CSS in Textual regardless of the selector.

The obvious next move — "Library rules go in the screen-owned sheet" — does
not work by hand either: `screen_agentic_library.tcss` is GENERATED, and
`check_bundle_sync.py` fails the moment you edit it. Running `build_css.py`
after adding the rule to a WIDGET's `BUNDLED_CSS` routes it to
`widget_defaults_self.tcss`, i.e. straight back to the tier that already lost.
Only a rule in the SCREEN's own `BUNDLED_CSS` reaches the screen sheet.

**What to do.** To beat an app-wide type rule from inside a widget, either move
the rule into the owning screen's `BUNDLED_CSS` and regenerate, or set the
properties as inline styles on the instance (`widget.styles.min_height = 1`),
which is the one tier above app CSS. Verify by rendering, not by reading the
selector: the first attempt here looked correct and did nothing.

---

## User-visible hotkeys live in four places, not one — sweep all of them

**TASK-32458, 2026-09-10 (nav renumbering).** Rebinding the shell-destination
F-key tail (F7–F11 → F2/F3/F4/F5/F7) and re-seating Artifacts touched the
shortcut map in `shell_destinations.py`, the label scheme in
`UI/Navigation/main_navigation.py`, and the strip order — the easy part. A
review pass initially claimed "no code UI copy teaches these keys" off a
quoted-string grep, and that was wrong: the Console settings modal teaches
"F9 Settings > Console behavior" (`Widgets/Console/console_settings_modal.py`,
asserted by `test_console_context_controls.py`), other modules ship
"...or in F9 Settings, before sending." style copy in multi-line constants the
quote-anchored regex missed, and `Docs/` carries the key in 20+ files. The
missed modal copy would have shipped a dead key in a user-facing message; it
surfaced only because a second, looser sweep (`grep -rn "F9"` minus
hex-color/review-round noise) ran during implementation.

**What to do.** A key that users are taught (nav hotkeys, F1-help entries,
footer hints) exists in up to four layers: (1) the binding, (2) label/copy
strings in Python — including multi-line constants, so grep for the bare
token, not `"quoted"` patterns, (3) tests that assert on those strings,
(4) `Docs/`. Sweep all four with one loose grep for the token and filter
noise by eye; a quote-anchored regex is not evidence of absence.

---

## The MRO walk also runs the BASE's private `_on_*` handler — and it runs LAST, so an inline effect in a subclass gets undone (task-32251, 2026-09-11)

The `super().on_mount()` lesson above is about a base body running *twice*.
The same dispatcher has a second, sharper consequence for the private
`_on_<event>` handlers Textual's own widgets use: the base implementation
runs for the event **whether or not you call `super()`**, and because
`_get_dispatch_methods` walks `self.__class__.__mro__` most-derived-first,
it runs **after** yours. If the base handler's job is to SET something your
override wants to set differently, you lose.

The incident: `PathInput` (the picker path field) needed the click that
focuses it to select the pre-filled directory, so typing an absolute path
replaces it instead of appending — the defect was a field holding
`/Users/me/Users/me/.cache/...` after a click and a type. The obvious
override was

```python
async def _on_mouse_down(self, event):
    await super()._on_mouse_down(event)
    self.action_select_all()          # <- never survives
```

and it failed the first test run with the typed text spliced in at the click
offset. `Input._on_mouse_down` sets `self.selection = Selection.cursor(...)`;
the dispatcher called it again after the override returned and collapsed the
selection to the click point. Calling `super()` was not merely redundant here,
it was misleading — deleting it changed nothing.

**The fix that works: defer past the dispatch.** `self.call_next(
self.action_select_all)` runs after every MRO handler for that message has
been invoked. `call_after_refresh` works too where a layout pass is wanted.

**Corollaries.**
- A subclass `_on_focus` / `_on_key` that only records state is safe (nothing
  to undo) and still must not call `super()`.
- `self.has_focus` inside `_on_mouse_down` is always `True` and tells you
  nothing: `Screen._forward_event` focuses a clicked widget BEFORE forwarding
  the `MouseDown` to it. So "was this the click that focused me?" has to be
  reconstructed from event ORDER — `set_focus` only posts `Focus` when focus
  actually moves, so the focusing click always arrives as `Focus` then
  `MouseDown`.
- **Necessary is not sufficient, and the first cut shipped the difference.**
  A flag armed on `Focus` and consumed by the next `MouseDown` also fires for
  a Tab focus followed much later by a deliberate click-to-place-the-caret —
  the review reproduced it: Tab in, click at offset 3, whole value selected,
  next keystroke wipes it. What separates them is the pointer: a deliberate
  click needs a `MouseMove` across the widget AFTER the focus, and a genuine
  click-to-focus cannot have one, because there the move PRECEDES the focus
  (Textual forwards `MouseMove` without touching focus; only `MouseDown`
  focuses). So disarm on `_on_mouse_move` as well as on `_on_key`.
- `Pilot.click` posts `[MouseDown, MouseUp, Click]` and **no** `MouseMove`,
  while `Pilot.mouse_down`/`mouse_up` each post one. A test that only clicks
  is therefore not exercising the terminal's own event shape — `pilot.hover`
  first, or the pointer-derived half of your logic is untested.
- `Input.select_on_focus` defaults to `True` already; the reason click-to-
  focus behaved differently from Tab-to-focus is entirely this ordering.

## A recomposed child has no width yet — measure the container that SURVIVES the recompose (task-32554, 2026-09-14)

The Import once confirmation had to render a selected folder's path whole when
the pane could hold it and middle-elide only when it could not, so the canvas
composed the line at a compact floor and widened it afterwards from the
mounted width, scheduled with `call_after_refresh` from `on_mount`,
`_after_recompose` and `on_resize`.

A widget-level pin at 190 columns went green. The live app at 235x52 still
showed `/Users/…/w4-imp…vault` — the 48-character floor — and only snapped to
the full path when the terminal was resized.

- **`refresh(recompose=True)` remounts the CHILDREN.** The `Static` the fit
  measured was a brand-new widget on every recompose, and inside the
  `call_after_refresh` that the recompose itself scheduled it was still
  unmeasured: `content_size.width == 0`. The guard for "not laid out yet"
  then returned, and nothing re-armed until a `Resize` arrived — which is why
  a manual terminal resize "fixed" it and no code path did.
- **The canvas that OWNS the child keeps its width across the child's
  recompose.** Measuring `self.content_size.width` (less the scrolling body's
  own chrome) and falling back to it whenever the child reads 0 makes the
  first pass correct.
- **A bare single-widget host cannot show this.** There the widget mounts
  once, is laid out once, and the child is measured by the time the callback
  runs. The defect only exists where the widget is remounted by a parent's
  sync — so the pin has to run on the real screen route, not only on a host
  app. Both pins are kept: the host for the copy rule, the screen for the
  measurement.

## Library Notes replays a captured focus after every canvas sync — fix the ROLE, not the timing (task-32540, 2026-09-14)

After "Select folder", Import once's confirmation pane left focus on the
stepper's back button, several Tab stops past the three actions the pane had
just offered. The obvious fix — focus the pane from the picker's dismiss
callback — did not hold, and neither did doing it from `call_after_refresh`,
nor doing it *before* the snapshot landed.

- **Every canvas-scoped Notes sync captures a portable focus IDENTITY before
  recomposing and replays it after** (`_capture_library_notes_focus_identity`
  → `_restore_library_notes_after_targeted_sync`). Whatever you set
  imperatively is overwritten by that replay, which runs last. Tracing it
  needs a `set_focus` wrapper that prints a stack — the symptom alone
  ("focus is on the back button") names neither the writer nor the ordering.
- **The replay resolves a semantic ROLE, and an unresolvable role falls back
  per phase.** Here the SELECT-phase fallback named `#note-import-add-source`
  — a button the FOLDER branch of that phase never composes — so the chain
  fell through to the back button. Registering the pane's own scroll owner as
  a role (both halves: widget id → role, role → selector) and inserting it in
  that fallback chain fixed it at the seam, with no timing to lose.
- **Corollary:** a focus fallback that names one branch's control is a latent
  defect for every other branch of the same phase. Prefer a target the phase
  always composes.

## Library Notes' "focus region" is the open VIEW, not the focus — a key gated on it fires from the list (TASK-34000.40, 2026-10-27)

`_library_notes_focus_region()` answers `editor` / `preview` / `context`
whenever a note is open (`_library_notes_view == "editor"`), wherever focus
actually is; in the three-pane reader the Notes list, its filter and the folder
tree sit beside that note. `check_action("library_notes_save")` is built on it,
so the first cut of the one Ctrl+S binding (TASK-34000.40) saved from the list:
with the note's focus test removed, the Pilot pin reads `Ctrl+S on
LibraryRailSearchInput(id='library-notes-filter') wrote the note open beside
it`. The skill editor had the same shape since task-424: the old
`library_skill_save` gate ("a save is available", focus anywhere) saved the
open skill from the Skills filter (`Ctrl+S on Input(id='library-skills-filter')
saved the skill open beside it`).

- A key that must act only where the user is (ADR-299 rule (d)) needs a FOCUS
  test — an id on an ancestor of `screen.focused`
  (`LibraryScreen._library_focus_within("library-note-work-pane")`, the
  `_library_note_work_pane_owns_tab` idiom) — on top of any view flag.
- The Notes footer tier follows the same region, so with focus on the tree
  beside an open note it still reads `esc back to notes`; a chip that must
  follow focus has to ask focus itself (`_library_ctrl_s_chip`).

## Textual's own focus reset looks exactly like a user focus move (TASK-34000.28 fix rounds 1-2, 2026-10-25)

Enter on the Notes tree's "more" pager loaded the next page and left focus in
the filter, where the next printable key typed into it. The hand-off that
should have focused the first added row already existed, and its mounted
Pilot pins were green.

- **Trace (a `set_focus` wrapper plus an `on_descendant_focus` wrapper that
  records `focus_intent_generation`).** The loading-state recompose pruned the
  focused pager. Textual's `Screen._reset_focus` then moved focus to the
  Library grip. The screen counted that `DescendantFocus` as the user's own
  move (generation 25 → 26). That vetoed both the canvas's pager retention
  and the page's hand-off, and the identity restore fell back to the filter.
- **Why the pins stayed green.** Every widget has its own message pump, so
  the screen can read a queued `DescendantFocus` while another widget's
  recompose is still mounting. The existing pins (a folder pager in
  `LibraryHarness`) won the race: the canvas's `_after_recompose` ran first.
  The root pager under the production stylesheet, at load ~35, lost it on
  every run.
- **Fix (final design).** Do not let Textual reset focus at all. The pager
  press runs the loading sync, which captures the pager and only schedules
  the recompose. It then parks focus itself, before the prune, through the
  public API:
  - mark the Library grip as `_library_notes_programmatic_focus_target`;
  - call `screen.set_focus(grip)`;
  - record the grip as the parked widget.

  The landing is classified programmatic, so no generation bump happens, and
  Textual's reset finds nothing focused to move. The hand-off holds while
  focus is still on the pager or exactly on the parked widget, with the
  generation unchanged.
- **Two first cuts that failed review.**
  - **A generation-only ownership check stole a user's move.** The user moved
    to the filter, and in `LibraryHarness` that move never bumped the
    generation, so the regression pin caught the hand-off taking focus back
    (`test_mounted_pager_completion_does_not_steal_moved_focus[success]`).
    The fix was keying the check on the parked widget.
  - **Overriding the private `Screen._reset_focus` worked, but was ruled
    out.** It changed every prune and blur landing screen-wide: Media and
    Conversations read the same generation. A Textual rename would also have
    silently dropped the override. (TASK-42473 later overrides it only to
    record where the reset lands, leaving the landing itself alone; see that
    entry.)
- **Rule.** Any "has the user moved focus since X?" counter must not count
  Textual's reset after a removal, which every recompose of the focused
  control produces and which looks exactly like a click. Prefer parking focus
  yourself (public `set_focus`, marked programmatic) before the recompose,
  scoped to the flow that needs it, over reclassifying the framework's reset
  globally.
- **Two more incidents (PR #3259 CI fix round 1, 2026-10-26).**
  - **A generation stamp at Back went stale with no key pressed.** Back's
    hand-off to the row the note came from waits for the list's source
    snapshot, and a `/` in that window had focus taken back to the row
    (`focus_intent_generation` stamped at Back looked like the fix). The
    editor's prune reset focus to the Library grip, the stamp was stale
    before any key, and the no-move control went red. The fix withdraws the
    hand-off from the real-input sites T5-a already uses (`on_key`, mouse,
    wheel, the priority focus actions, suspend), never from
    `on_descendant_focus`.
  - **A restore's own queued event disarmed the arm made right after it.**
    The Notes filter's Down landing restored focus to the box and then armed
    the list-entry focus, whose first attempt runs after the next refresh.
    When the box's queued `DescendantFocus` was handled first, it read as
    the user leaving the list and disarmed the landing (1 of 10 runs under
    CPU load; certain once the attempt is held). Landing at once, while the
    rows are known to be mounted, takes the race away.
- **A third incident (TASK-41600, 2026-11-18).** A Notes canvas sync was
  changed to leave a pane grip focused when the repaint had not replaced it,
  so a user's grip click survives the rows arriving. The first cut kept any
  grip. Import once's picker return then stayed on `#library-browse-items-grip`
  (`test_tab_from_the_selection_pane_cycles_the_three_actions`): Textual's
  reset had parked focus there before the sync, and the sync's restore used
  to heal it. The fix keeps only a widget a click (`get_focusable_widget_at`)
  or Tab (`action_focus_next`/`_previous`) focused, recorded on the screen
  and cleared when focus moves anywhere else. "Is it still focused?" cannot
  tell the user's choice from the framework's.
- **A third, the same week (TASK-34000.29 polish-1b Task 8, 2026-10-27).**
  The Notes Trash's landing after a page or a Restore was first guarded by
  a `_LibraryNotesRestoreGuard(focus_generation=...)` taken at the press.
  Every reload recomposes the trash list, prunes the focused control, and
  Textual's reset onto the Library grip bumped the generation, so the
  `then=` landing was vetoed on EVERY run -- a `set_focus` + capture trace
  showed `LAND ... gen=10` against a guard of 9 each time. It looked fine
  unloaded only because the automatic role replay did the work; under
  8-way load a later sync captured the grip and replaced that replay, and
  18 of 24 runs ended on the first row. The owed landing is now a role that
  the real-input withdrawal clears, and the Trash region's fallback resolves
  that role. If a landing has to survive its own reload, no generation the
  reset can move may veto it.

## A focus identity captured during a prune, or after a running action disabled its button, names the wrong control (TASK-34000.29, 2026-10-26)

Returning focus to Info's Export Markdown after a cancelled export passed 7
runs in 8; the eighth left focus on the Info region. A cancelled export with
no fix at all always left it on Delete.

- **Two landings that are not the user's place.** (1) The running export
  disables its own button; Textual blurs it, and focus moves to the next
  enabled stop, Delete. (2) Closing the file dialog resumes Library, and the
  resume starts a burst of Notes tree syncs. Each sync recomposes the Info
  pane, which prunes the focused button, and Textual parks focus on the
  Library grip until the replay runs.
- **Any sync captured in either window records that landing as the user's
  place.** Delete has a real role, so its replay put focus back on Delete.
  The grip has no role, so its replay fell back to the Info region. An
  explicit-`then` sync REPLACES the pending callback, so the earlier good
  capture is lost. A `set_focus` wrapper plus a wrapper on
  `_capture_library_notes_focus_identity` that prints role, focus and
  operation phase showed it: `CAPTURE role='' focus=library-browse-items-grip`
  ran right after the prune.
- **Remove the first landing; fix the capture for the second; and do not
  leave focus on a landing that no replay claimed.**
  - The control that started the operation now stays enabled while it runs,
    so focus never moves to Delete.
  - While a recompose is pruning the focused control, the capture uses that
    control (`LibraryNotesCanvas.focus_before_prune`). It does so only while
    focus is still on the landing Textual's reset picks, as predicted by the
    base class's pinned `_predicted_reset_target`, or on nothing. A user's own
    move inside the window is captured as made. Review R0 I-1 caught a first
    cut that substituted for any focus without a role.
  - Once an editor-mode resync's follow-ups have run, focus that is still on
    that landing goes to the same-id replacement, with no stand-in.
    Transitions such as opening a note, Create or a delete are excluded,
    because they own their own landing.
- **Evidence.**
  - The first cut used an "operation origin" capture rule while the button
    stayed disabled, plus the role substitution. The cancelled export still
    left focus on the Info region 2 runs in 24, and the round before it 1 in
    24.
  - The failing trace showed why. The operation ended while a resync had
    pruned the displaced Delete. The automatic tree-slice restores were
    vetoed (Textual's reset counts as a user move, the TASK-34000.90 shape),
    so focus stayed on the grip and the next sync captured it.
  - With the button kept enabled and the same-id refocus added, the result
    was 72 runs out of 72.
  - Deterministic pins enter the window through the work pane's `compose`,
    which runs after the prune and before the remount. Each mutation fails
    every run: deleting the substitution, deleting the refocus, or disabling
    the origin again.
- **Rule.** When a test of a focus return passes most runs but not all,
  record every capture and every focus write before changing any timing.
  The replay that wins is usually one captured in a window you did not know
  about.
- **The same shape in the LIST canvas, three more ways (TASK-34000.29 N-14,
  polish-1b Task 7, 2026-10-27).** Select mode's bulk Move/keyword dialogs
  left focus in the filter after both Escape and a successful move, from 1 to
  4 runs in 8, and Escape wiped the whole selection.
  - **A dialog closing over Library reloads the whole Notes tree**
    (`_refresh_library_visit_surfaces` on every `ScreenResume`). For a moment
    no row is rendered. Select mode's reconcile pruned the selection against
    that empty projection: 3 checked notes, 0 visible, all gone. The reconcile
    now waits for the reload (`_library_notes_rows_reloading`).
  - **The toolbar's Select is disabled while no row is rendered**, so every
    replay onto it was refused. The `set_focus` wrapper printed
    `disabled= True focusable= False` four times, then `FALLBACK role='' ->
    library-notes-filter`. Four fixes: Select is now blocked only once the
    tree has answered; a bulk action refreshes its loaded slices in place
    with the rows kept; the resume reload does not start while a Notes
    mutation holds the interlock; and the same-id refocus also covers
    list-to-list resyncs for non-row controls. Rows have positional ids, so
    their own replay is left alone.
  - **`Widget.focus()` is deferred (`call_later`).** Focusing the opener and
    pushing a modal in the same callback let the modal's
    `SafeModalDismissMixin` record the stale focus as the opener. Dismissing
    the modal then returned focus there. Use the public `screen.set_focus`,
    marked programmatic, before `push_screen`.
  - After the fixes: 10 runs out of 10, and every later run. Keeping the bulk action's own button
    enabled while it runs was the Task 6 transfer-origin fix again.
- **Textual's reset landing is counted as user intent, and other code leans
  on that (Task 7 fix round 1, 2026-10-27).** Review R0 M-3 gated the list
  canvas's same-id refocus on `focus_intent_generation` ("only if the user did
  not move"). With the gate on, the bulk Move picker's Escape failed on the
  first looped run: a silent in-memory log (no prints, which hid the race)
  showed `SET library-browse-library-grip` from `_reset_focus`, then `BUMP
  library-browse-library-grip` -- `on_descendant_focus` took the framework's
  landing for a user move, and the gate vetoed the very refocus it guards.
  Taking the landing out of intent in `on_descendant_focus` fixed that run and
  broke another: leaving a blank note then left focus in the filter 4 runs in
  8 (`test_a_refused_escape_names_the_field…`), because that landing's bump
  was what vetoed an older deferred restore. The fix keeps the bump and tells
  the pruning canvas (`reset_landing_intents`), which discounts it in its own
  gate only. A second race in the same arm, 1 in 24: the entry reconcile
  detaches focus on purpose (`_capture_library_entry_focus`'s
  `set_focus(None)`), and a tree slice landing inside that window captured an
  empty role and replayed to the filter. Before narrowing who counts as "the
  user", grep for every reader of the generation you are changing.

## Keep control choices outside the saved ID domain (TASK-32776, 2026-09-18)

The real Persona service accepts `none` and `auto` as IDs. The workspace Select
used those same strings for its None and automatic-create controls: no-edit Apply
cleared a saved `none` Persona, and Create replaced a saved `auto` Persona with a
new identity. Plain Enum control values fixed both without rejecting legitimate
stored IDs. Preserve those values through form snapshots and recomposition;
calling `str(Select.value)` erases that distinction and breaks control dispatch.
Real-service regressions
and four native cells verified exact saved IDs, labels and memory confirmation.

## Narrowing a Select's options orphans the value already saved (TASK-33002 final review C1, 2026-09-27)

TASK-33002.1 removed "minimal" from Settings' Reasoning effort Select for
llama.cpp, because the request drops it. Compose and sync used the narrowed list,
so a profile that had already saved "minimal" was mapped to `Select.NULL` and
showed "Inherit default". Two failures followed, and both passed the task review
and its tests:
- **Revert** still mapped against the full list and assigned `select.value =
  "minimal"` to a Select that lacked the option. Textual raises
  `InvalidSelectValueError`. The `try` caught only `QueryError`, so the error
  escaped a button handler and the app exited.
- **An unrelated Save** rebuilt the profile from the widget. NULL became "",
  and the saved value was deleted. Save had touched only Temperature.

Both reproduced only with a value saved *before* the list shrank, and no test
seeded one.

**What to do.** When a Select's option list narrows by provider, model or family:
- Route every writer (compose, sync on identity change, Revert) through ONE
  options helper.
- Have that helper keep a saved, still-legal value as a labelled option, as
  `_model_profile_enum_options` in settings_screen.py does with "minimal (not
  supported here)". Silently mapping it to NULL is the bug.
- Test the three paths that change the option list under a saved value: open
  with it saved, switch identity and then Revert, and Save an unrelated field.
  Assert the value that is written.

## `is_mounted` never goes False, and `push_screen_wait` needs a worker (Qodo review of PR #2799, 2026-09-23)

Two Textual facts that turned three "crash guard" fixes into no-ops. Both were
found only by mounting a real app; both were invisible to the `__new__`-plus-fake
unit tests that shipped with the fixes.

- **`widget.is_mounted` is sticky True.** In Textual 8.2.8 `_is_mounted` is
  assigned `False` once in `MessagePump.__init__` and `True` in exactly one
  other place (`message_pump.py:612`); nothing ever clears it. A removed widget
  and a popped screen both still report `is_mounted is True`. Measured:
  after `await widget.remove()`, `is_mounted=True`, `is_attached=False`,
  `is_running=False`. **`is_attached` is the liveness predicate** — it walks
  `_parent` to the DOM root. `SchedulesWorkbench._run_sync`'s `finally:` guard
  was entered on the very teardown it was written to skip, raised `NoMatches`,
  and was swallowed by the `except` under it. (There are ~40 more
  `is_mounted`-as-liveness reads in `FirstRunSetupWizard.py` alone; they were
  left alone as out of that PR's scope, but they are the same class.)
  **`is_attached` misses the removal window, though** (TASK-47110, 2026-12-14):
  it stays True from `remove()` until the node detaches, after its children
  have left. Five workers that resumed in that window queried dropped
  children past `is_mounted`/`is_attached`/currency-token guards (MCP
  recovery review, audio.cpp lifecycle, Studio TTS save, project index card,
  first-run provider check). Ask "is this widget leaving or gone" with
  `widget._pruning or widget._closing`: set at removal, never reset (only
  `App._register` clears them on a re-mount), so they cover the window and
  everything after it. Corollary: a widget's own `post_message` returns False
  once `_closing` is set (a `_pruning` widget whose queue is still open, such
  as one inside a removed ancestor that has not reached it yet, can still
  post), so a result a leaving widget must still report goes to the parent it
  had when the work started.
- **Removing a node cancels that node's workers** (`Widget._on_unmount` →
  `WorkerManager.cancel_node`), and the cancellation lands ON the await — so a
  worker's post-await DOM code never runs on the dismiss path at all. The
  corollary matters for testing: you *cannot* reproduce "dismiss the wizard
  mid-await and watch the app exit" by removing the widget. A screen's OWN
  worker is different — cancellation propagates through `finally:`, so a
  `finally:` body still runs against a detached DOM. That is the case worth a
  test.
- **`App.push_screen_wait` raises `NoActiveWorker` outside a Textual worker.**
  `VoiceCloningWindow._delete_profile` is reached from `on_button_pressed` (the
  message pump) and from `action_delete_profile` (a bare `asyncio.create_task`)
  — neither is a worker. The fix that replaced a compose-time `AttributeError`
  with `push_screen_wait` therefore still showed no dialog and deleted nothing;
  a unit test whose fake app defined `push_screen_wait` asserted the dialog's
  `message` and hid it. Use the `push_screen(dialog, callback)` form unless you
  are already inside `@work`.

**The method lesson:** a fake that lets you *set* the state under test
(`step._is_mounted = False`, `app.push_screen_wait = ...`) is asserting about a
state production may never reach. For a guard whose whole subject is the Textual
lifecycle, mount it. Mutation-check the new test too: two of the four mounted
journeys added here stayed green when `exit_on_error=False` was deleted, because
the cancellation above makes that path unreachable — the AST pin is what actually
holds that kwarg.

## A keyring read measured on macOS is not what the UI loop pays on Linux (TASK-32921/32922/32924, 2026-09-23)

A Fedora user reported random multi-second UI lag that nobody could reproduce
on the macOS dev machines. The cause that best fit: keyring reads on the UI loop,
repeated per item. Every send and every Chat visit computed a trust status for
**each installed skill**, and each one re-read a keyring entry (`load_marker`).
Server mode re-read one on **every API call**, and the Image/Video Gen panels
did up to 7 per `compose()`. The costs recorded in the code comments were macOS
numbers (11.3–18.2 ms, Keychain via ctypes). On Linux each read is a
SecretService round trip over D-Bus to gnome-keyring, and a **locked**
keyring can block on an unlock prompt. N skills meant N prompts per send.

- Treat any `keyring.get_password` reachable from a handler, timer, `compose()`
  or send path as a potential multi-second call, whatever the macOS timing says.
- Cache in the store's **read method**, the one place every caller routes
  through. Have the store's own writes clear the cache (after the write, with a
  generation bump so an in-flight read cannot re-cache the old value). Cache
  failures only briefly (2 s here), so one pass raises once but a user's Retry
  still reads fresh; `skill_trust_service.py:240-258` explains why failures
  must never be latched.
- A cached rollback marker is safe **only** because verification is an exact
  match (generation plus digest): staleness can fail closed but never accept a
  rolled-back manifest. Re-check that property before caching any other
  security anchor.

## Read the stall record's frames before theorising about lag (TASK-32920, 2026-09-23)

The first diagnosis of that Fedora report ranked six causes by reading code.
Measurement demoted two of them: the quadratic thinking-delta capture costs
0.2 ms per delta, and the per-tick store walk costs 3.7 ms at 1,000 messages.
It also missed the keyring reads entirely. This machine's own log held 42
`event_loop_stall` records, up to 9.6 s, and none could be attributed:
`active_timers` lists what was *scheduled*, not what was *running*. The
2-minute `footer-db-size-periodic` timer appeared in every record without
being the cause. Stall records now carry the loop's sampled stack: `leaf_*` is
the innermost frame, often a library; `site_*`/`caller_*` are the two deepest
tldw_chatbook frames. **Ask for those lines first.** One sample marks where
the loop was when it crossed the threshold. That pinpoints a single long call
(keyring, locked SQLite write). For a long run of short calls it is only a
representative point: the first live capture named
`Backup_Recovery.native_files.pinned_directory` during boot, which is cheap
syscalls inside a longer synchronous stretch.


## A raising `exit_on_error=False` worker surfaces as a missing widget, not an error

**TASK-33081, settings category swap, 2026-09-23.** An off-loop config
refresh added to a pane-swap path passed `reload=True` POSITIONALLY through
`asyncio.to_thread` to the keyword-only `get_image_generation_config` -- a
`TypeError` raised inside an `exit_on_error=False` worker. The worker's
`finally` still cleared the swap-pending flag, so the swap looked settled,
the panes simply never recomposed, and 16 settings tests failed with bare
`NoMatches` while captured logs showed no traceback at all. Surfacing it
required calling the worker's coroutine DIRECTLY outside the worker and
reading the raise.

**What to do.** When a worker-driven rebuild silently produces nothing,
invoke the worker's coroutine directly in a repro before reading anything
into the compose path. Treat `asyncio.to_thread(fn, <scalar>)` as a smell
for keyword-only APIs, and give test doubles the real keyword-only
signatures. Any awaited off-loop work inserted into a swap/compose chain
also needs helpers to WAIT for the swap's settle flag rather than assume a
single pause covers it.


## `Screen.dismiss()` pops the TOP screen, and the popped screen's waiter is never resolved (TASK-33622.10, 2026-09-30)

**Incident.** Making Ctrl+Q a priority binding let the quit flow push its
prompt over any open modal. A real-`TldwCli` Pilot test that then had the
COVERED modal call a bare `self.dismiss()` from its own timer -- what an
async poll or a worker callback does -- left the quit worker waiting forever:
`_quit_in_progress` stayed `True` and every later Ctrl+Q was a no-op for the
session. The same red reproduced for the Console quit prompt, a dirty form's
discard prompt and Settings' theme-leave prompt.

**Why (Textual 8.2.8).** `Screen.dismiss()` resolves ITS OWN result callback
and then calls `app.pop_screen()` unconditionally, which pops whatever is on
top -- not the caller. `App.pop_screen` calls the popped screen's
`_pop_result_callback()`, which discards the waiter without resolving it, so
`push_screen_wait` on that prompt never returns. The caller is left on top as
a zombie whose callback already fired: measured with a two-modal probe, its
SECOND `dismiss()` raises `asyncio.InvalidStateError` (the waiter's future is
already done) -- inside a timer that is an app-level exception.

**Review follow-up: the zombie is the real crash.** Two reviewer probes drove
the REAL `VideoPlayerScreen` under the quit prompt: both of its own closes ran
a bare `self.dismiss(None)` -- `_notify_and_dismiss` (reached from activation,
pump and seek failures) and the stream time box in `_refresh_status` (a
0.25 s interval). Each popped the prompt; the quit flow correctly ended as
Stay; then the player's next close -- the user's `q`, or with no user action
at all the time box's next tick -- raised `InvalidStateError` and the app
exited with code 1, skipping the approved quit cleanup. Treating the vanish
as Stay had fixed the hang and left the crash.

**What to do.** Async self-closing (timers, polls, worker completions) must
dismiss only when `self.app.screen is self` (ADR-299). That is now enforced at
the shared primitive: `SafeModalDismissMixin.dismiss` refuses (logs at debug,
returns a completed awaitable, delivers nothing) while the modal is covered or
already popped, which covers the switcher, the video player and the other
mixin modals without per-site guards. Before trusting a refusal in a primitive
121 modal classes inherit, it was measured: a temporarily instrumented refusal
branch, run over every test file naming a mixin class (and again with the
bootstrap profile forced for the files the per-test sandbox fails closed on),
recorded refusals in only the four tests written to cause them. A periodic
caller needs one more line so it does not act on a refused close every tick:
the time box returns early while covered and closes on its first tick back on
top. Plain `ModalScreen`s are not covered by that (about two in five of the
app's modal classes); for those, `await_quit_prompt` finishes the zombie's
interrupted close once its prompt vanished -- a top screen whose newest
`ResultCallback.future` is resolved (not cancelled) yet still stacked can only
be one whose pop went astray. Every prompt the quit flow owns goes through
`await_quit_prompt`, and
`Tests/Architecture/test_quit_flow_prompt_choke_point.py` fails on a
`push_screen_wait` / `wait_for_dismiss=True` in any `confirm_quit` /
`prepare_for_quit` path. Do not "fix" the hang by cancelling the orphaned
future: a late `dismiss` would then raise inside the prompt. Still open: a
plain modal that self-closes under some OTHER covering screen -- one that
background code pushed, since Ctrl+Q is the only priority app binding, so the
only key that opens a screen over a modal -- is repaired by nothing. A static
scan for plain modals that dismiss from a timer or worker found one:
`LibraryCharacterRepairDialog._apply_owned`, which dismisses when its repair
worker finishes (the quit prompt over it is handled; nothing else is).

## A name shaped like markup exits the whole app, and one escaper fits only one parser (TASK-34400, 2026-10-04)

**Incident.** A Roleplay character named `[/]` (an imported card can carry it) made the
app exit as soon as the Inspector showed it: `Static.update(f"Selected: {name}")` on a
markup-on `Static` raised `MarkupError` while the screen was drawn. TASK-32533's
keep-alive (`app_lifecycle._handle_exception`) only covers exceptions inside a widget's
message handler; render, compositor and tooltip-timer errors still go to Textual's
default, which exits. A sweep of the Roleplay code then found about 30 more sinks of
the same kind, and `[@click=app.quit]x` turned names into live click actions.

**What parses a `str` as markup on Textual 8.2.8** (all measured): `Static`/`Label`
(construct and `.update`), `Button` labels, `Select` option prompts (the current label
and the dropdown), `OptionList`/`Option` and `SelectionList` prompts, `RadioButton` and
`Checkbox` labels, `DataTable` string cells (at render), `border_title`, tooltips (the
tooltip is a `Static`), `Collapsible` titles, and `notify()` unless `markup=False`.
Literal forms: `markup=False` on an owned `Static`, `textual.content.Content(text)` or
`rich.text.Text(text)` for prompts, labels, cells and tooltips.

**The escaper trap.** `Utils.input_validation.escape_markup` is correct for Textual's
parser (`Content.from_markup`), including backslashes. It is **wrong** for Rich's
`Text.from_markup`: Rich reads `\\[` as an escaped backslash plus a live tag, so
`a\[/]b` (or an ordinary LaTeX reply `\[x^2\]`) crashed the preview transcript, which
escaped with `escape_markup` and then parsed with Rich. `textual.markup.escape` is
wrong on Textual 8.2.8 for `[/` and `[TODO] y`. Prefer building literal `Text` or
`Content` over escaping; escape only into a shared markup-on widget you do not own.

**The test trap.** A markup sink crashes only when it is drawn. A hidden widget, a
clipped dropdown label or an unopened dropdown never parses, so a test that only
"sets the value" passes on the broken code. Paint the surface (open the dropdown,
render the tooltip text through `Static.update` the way the tooltip timer does), or
assert the literal type (`Text`/`Content`) when the surface cannot be painted in the
test, and prove the test red on the unfixed code. Tests:
`Tests/UI/test_roleplay_hostile_names.py`, `Tests/UI/test_roleplay_hostile_text_surfaces.py`.

## A coroutine handed to `app.call_later` is awaited on the app pump: Enter froze every key, a click did not (TASK-33622.16, 2026-10-03)

**Incident.** Found live during TASK-33622.15: after **Enter** sent
`/generate-video` to MiniMax, the "Generate video?" confirm ignored Escape, F1
and Ctrl+Q, and so did the storage choice after it, until the paid generation
resolved; a click on **Send** did not freeze. An await-chain probe of each
pump's task in a mounted test on dev (`01a2020981`) showed the APP pump parked in
`MessagePump.on_callback` → `_send_console_message_from_visible_action` →
`_dispatch_console_command` → `_console_command_generate_video` →
`Worker.wait()` (the confirm's `push_screen_wait` worker). On the Send route
the app pump was idle and the Console's own pump was parked in
`on_button_pressed`, so the composer's Stop button was dead for the whole paid
run. TASK-33621.28 had fixed this exact freeze for the send's hook review
only. The same send also awaited every slash command inline, so the freeze came
back through `/generate-video`.

**Why (Textual 8.2.8).** Enter schedules the send with
`app.call_later(coroutine_function)`, and `MessagePump.on_callback` AWAITS a
coroutine callback on the pump it was posted to. That is the app pump, which
dispatches every key. A `Button.Pressed` handler is awaited on the screen's
pump instead. So "click works, Enter freezes" means the send awaited
something user-paced.

**What to do.** A send path reached from a key must not await anything with a
user-paced lifetime (a modal, a remote job). Hand it to a worker, as
`UI/Console_Modules/command_handoff.py` does for every slash command. When you
fix "pump parked by awaiting X", list everything else that path awaits. Second
trap, found live on the fix build: Ctrl+Q under the confirm quit the app, and
shutdown cancelled the confirm's waiting worker. `Worker.wait()` then raised
`WorkerCancelled` through the command's own worker, and that showed up as an
`unhandled_exception` on the way out. A worker that waits on a modal must
treat `WorkerCancelled` as "over", not "broken". Test it with keys delivered
the way the driver does (`_key`), and use a bounded `_pump_runs` poll on BOTH
pumps (`Tests/UI/test_console_video_send_freeze.py`). Do not use Pilot here:
its idle wait never returns while a pump is parked.

**Third trap: unfreezing a flow makes its "nobody can act now" code
reachable (checkpoint review of the same fix).** Once the hand-off kept the
Console live during a generation, the user could type, switch chats or press
Stop -- and `/generate-video`'s failure path, written when none of that was
possible, ran `composer.clear_draft()` then pasted the saved command back. A
review repro on the fix build (Enter the command → Generate → type "what about
a sailboat?" → Stop) wiped the typed text with no undo, and after a chat switch
it wiped the OTHER chat's draft, because every Console chat shares one
composer. The pasted-back command was also unusable: a draft holding a paste is
never parsed as a command, so Enter sent it to the model as chat. Five mounted
tests went red on exactly that. `/generate-image` had the same code. The fix
(`UI/Console_Modules/command_draft.py`): take only the revision the send
captured (`commit_captured_draft`), and put it back only into the same draft
scope while that is still empty. A chat switch, a load or another send always
advances the composer's draft generation; typing does not. Restore with
`restore_stashed_draft`, which brings back the original segments, so the draft
is not marked as a paste. **When a fix lets the user act during something that
used to block them, grep that flow for every save/clear/restore of shared UI
state and ask what happens if they typed in between.**

**Fourth trap: the same holds for "the active chat", in every handler, not
just the one you fixed (PR #3006 review).** Handing every slash command to a
worker made all of them run with the Console live, and most handlers resolve
"the active session" or clear "the composer" after an await -- written when
the send parked the pump, so nothing could change in between. A mounted repro:
`/system Terse`, prompt search parked, switch to a new chat, release -- the
prompt applied to the NEW chat and wiped its typed draft. An audit of all 17
handlers found four more that answered after an await (`/doctor`, `/skills`,
`/fewer-permission-prompts`, `/stream-video`), and live, `/stream-video`
against a loopback server holding the request posted its error into the chat
switched to. The fix binds the command to its origin in the worker
(`command_handoff.COMMAND_ORIGIN`): refuse at start and after an await when
that chat no longer shows, and post awaited answers with an explicit
`session_id`. **Making a call asynchronous changes the contract of everything
it calls: list each handler's awaits and what it re-reads after them.**

## A `Collapsible` scrolls itself into view on every `collapsed` change -- programmatic ones too

**TASK-34100.6, 2026-10-04.** Arrowing through the first-run Provider list from a
keyed row (its Authentication section expanded) to a keyless one (collapsed) scrolled
the step so far that the focused list left the screen (list at y=-11 in a viewport
starting at y=9). Nothing in the app scrolled: Textual 8's `Collapsible._watch_collapsed`
ends with `call_after_refresh(self.scroll_visible)`, whoever set `collapsed`. It only
showed once the list grew taller than 7 rows. Fix without private API: a subclass whose
`scroll_visible` is held while the step sets `collapsed` and released by a
`call_after_refresh` queued after the Collapsible's own
(`first_run_provider_key_entry.AuthCollapsible`). A focus that relied on that scroll then
needs to wait a refresh too (`call_after_refresh(field.focus)`), so focusing scrolls to
the field's expanded position. Pinned by
`test_arrowing_between_keyed_and_local_rows_keeps_the_list_in_view`.

**Correction (review round 1, 2026-10-05): one refresh is not a layout.** Live at
120x40 a mouse click on OpenAI (a click highlights and picks in one go) focused the key
field below the fold. Temporary logging showed the after-refresh focus ran while the
field's `region` was still `Region(0, 0, 0, 0)`: the expanded section had not been laid
out, and `scroll_to_widget` reads `virtual_region_with_margin` at call time, so the
focus scroll aimed at nothing (no `scroll_y` change at all). Pilot always laid out
first, so the pilot test passed on the broken code. The fix focuses with
`scroll_visible=False` and calls `scroll_visible(animate=False)` only once
`widget.region` is non-empty, re-queuing `call_after_refresh` until it is
(`first_run_provider_key_entry._reveal_after_layout`). The test that reproduces it runs
the pick's first scheduled callback synchronously -- the live frame order --
(`test_a_clicked_keyed_row_brings_its_key_field_on_screen`, RED at the live region).

## Expanding a Collapsible scrolls it into view, so a "not on screen yet" precondition can come true by itself (TASK-34100.71, 2026-12-13)

**Incident.** `test_focus_scrolls_offscreen_widget_into_view_when_step_overflows` expands the Provider step's Authentication `Collapsible` and renders eight endpoint rows. It then asserts that the key Input is not on screen yet, the overflow the focus-scroll check needs. Dev's frame gives the step only 2 rows at 100x18, so the test moved to 100x24, and there the precondition failed: the Input sat at rows 13-15 of 24. Textual's `Collapsible._watch_collapsed` runs `self.call_after_refresh(self.scroll_visible)` on expand, so the step had already scrolled to Authentication. TASK-34100.12's branch met the same thing independently and added a `scroll_home` with the comment "opening the Authentication section (which scrolls itself into view) can already show the key Input".

**What to do.** If a test measures "off screen" after expanding a `Collapsible`, let the expand's own scroll land first (`await pilot.pause()`). Then reset the scroll (`scroll_home(animate=False, immediate=True)` and another `pause()`), or measure before expanding. Don't assume a scroll container stays at 0 across an expand.

## A wizard step's `on_show` runs twice per arrival, so "shown while busy" is not a re-show (TASK-34100.71 code review, 2026-12-14)

**Incident.** `WizardContainer.show_step` calls the incoming step's `on_show()` by hand, and because `on_show` is also Textual's `Show` handler, Textual calls it again a refresh later. (`on_hide` is called twice the same way; `ModelStep.on_hide` already guards on `is_active` for it.) TASK-34100.71's r1 fix made `SummaryStep.on_show` owe a second render whenever it found its render still running, to catch Back, a change and Next inside a slow render. That made every ordinary arrival render twice: two forced config reloads, two install probes and two RAG resolves. Its unit test could not see this, because it mounted the step visible: Textual's Show event started render 1 and the test's own `on_show()` already set the flag. A full-app test that re-showed with a bare `on_show()` came to depend on the over-broad flag, and failed in reversed node order once the flag was narrowed.

**What to do.** Treat a second `on_show` as part of the same arrival unless `on_hide` ran in between. Record "left while busy" in `on_hide` and act on it in `on_show`. Work that starts while the step is hidden counts as "left" too: the re-review found an owed render that began hidden, read the config, and then dropped the next show's change because starting it had cleared the mark. Unit tests that drive a step should do what `show_step` does: toggle the `hidden` class (with a `.hidden { display: none; }` rule in the host) and call `on_hide`/`on_show`, so Textual's own Show/Hide events also arrive. A full-app test re-shows a step with `container.show_step(index)`, never a bare `on_show()`.

## Overriding `watch_<name>` replaces the base class's watcher -- call `super()`

**TASK-34100.6 review round 2, 2026-10-05.** Round 1 added
`ProviderChoiceList.watch_highlighted` to keep the browsed row inside the step's
viewport. It never called `super()`. Textual 8 resolves a reactive's watcher with
`getattr(obj, "watch_highlighted")` (`reactive.py`, `_check_watchers`), so the override
*replaced* `OptionList.watch_highlighted`, which is the code that calls
`scroll_to_highlight()` and posts `OptionHighlighted`. Arrowing past the 14-row list
viewport at 120x40 kept selecting providers while the highlighted row sat below the
list's own fold (two reviewers, a probe and a live capture: `scroll_y=0`, highlighted
line 26). No test arrowed past the viewport, and the tests that existed scrolled
explicitly. A Textual watcher is not a hook that chains: an override that adds
behaviour must call `super().watch_<name>(...)` first. Pin it with a test that drives
the base behaviour you kept (here: Down past the viewport, then assert the row's line is
inside the list's scroll window). Pinned by
`test_arrowing_past_the_lists_viewport_scrolls_the_list`.

## `text-wrap: wrap` on a RadioButton only moves the cut -- ToggleButton is one row tall

**TASK-34100.6 pass 2, 2026-10-06.** At 80x24 the Provider step's exported-key option
read 'Use ANTHROPIC_API_KEY from your environment (found; no…', clipping the words the
AC requires. The obvious fix, `text-wrap: wrap; height: auto` on the button, removed the
ellipsis and still showed one row ('… (found; not'): Textual 8's
`ToggleButton.get_content_height` returns 1 whatever the style says, so the wrapped
second line is laid out into no space. A test that checked only for the missing `…`
would have passed. The fix is a subclass that measures the wrapped label
(`Widget.get_content_height`) when the stylesheet wraps it
(`first_run_provider_key_entry.KeySourceRadioButton`), with a test that reads the
button's rendered lines for the whole phrase, not just for the absence of an ellipsis
(`test_the_env_choice_label_is_never_cut_short[80x24]`).

---

## A handler that awaits the removal of its own ancestor never returns -- and `asyncio.wait_for` cannot get you out (TASK-34000.4, 2026-10-04)

**Incident.** Library ▸ Media ▸ "Export…" froze the whole app (review finding
L-01): no repaint, no key read, Ctrl+Q dead, 0% CPU, no traceback anywhere.
`LibraryMediaCanvas` owned the `@on` row for the button and was the one
`async` forwarder of its sixteen, so the press ran on the CANVAS's pump:
canvas handler → controller → `_open_library_export_canvas` →
`_apply_library_open_item_surface` → `await self.recompose()` on the screen.
An await-chain probe of every pump's task on the reproduced freeze showed two
pumps parked on the same removal, not one: the canvas at `recompose:1713`,
and the APP pump in `_flush_next_callbacks → AwaitRemove.__call__`, because
`App._prune` always hands the removal to `app.call_next` as well. The app
pump reads every key, which is why Ctrl+Q died; `Screen.recompose` also holds
`App.batch_update` across the removal, which is why nothing painted.

**Why (Textual 8.2.8).** `remove_children` / `recompose` return an
`AwaitRemove` over the pump tasks of the removed ROOTS, leaving out only the
current task. Each removed widget, as its loop exits, gathers its CHILDREN's
pump tasks (`Widget._message_loop_exit`), with no timeout. So code running on
the pump of a widget BELOW a removed root waits for the root, the root waits
for its children, and the chain ends at the pump doing the waiting.

**Which awaits hang -- measured, one process per shape, against a plain
`Screen`.** Never landed: a handler on a descendant awaiting the screen's
recompose; the same coroutine via the descendant's own `call_later`; a
widget inside an outgoing child awaiting `host.remove_children`. Completed:
the removed ROOT awaiting its own removal; `screen.call_next` /
`screen.call_later` / `screen.call_after_refresh`; the descendant's own
`call_after_refresh` (Textual runs it on the screen's task);
`refresh(recompose=True)`; a screen-owned worker. A worker owned by a removed
widget is a third outcome: it is cancelled when its owner unmounts, between
the removal and the mount, and leaves the surface empty.

**What to do.** A region widget forwards an event and returns; it never
awaits the screen or the controller it forwards to. The controller hands a
surface swap to the screen's pump (`self.call_next(...)`, already bound to
the screen) or to a screen-owned worker. `BaseAppScreen.recompose` and
`BaseAppScreen.children_safe_to_await_removing` now refuse the hanging shape
with `SurfaceSwapSelfAwaitError` before anything is torn down
(`UI/Navigation/surface_swap_guard.py`), and the Library wires the second at
every awaited canvas-host child removal (projection, repair loop, snapshot
reconcile, browse route swap); they do NOT cover the worker shape. A seam
that already has a safe fallback may take it for a refusal -- the Library's
open-surface seam logs the refusal at ERROR by widget name and schedules the
whole-screen refresh on the screen's own pump, so the user still gets the
surface; letting the error reach the handler instead had Textual close the
offending canvas's pump, which blanked the Items pane behind the keep-alive
toast. If you write such a check yourself, compare TASKS (`node._task is
asyncio.current_task()`), not `textual._context.active_message_pump`: that
variable names the pump that SCHEDULED the code, and it read "the canvas" on
two of the shapes that complete.

**The test trap, which cost a ten-minute hung run.** A red freeze test hangs
the suite in three places unless you plan for each: Pilot's idle wait stops
on the parked pump; `run_test`'s exit waits for the pump tasks; and
`asyncio.wait_for` cannot cancel its way out -- `Task.cancel()` cancels the
awaited future, a `gather` cancels its children, each child is a pump task
awaiting the next `gather`, and around a wait CYCLE that recursion ends in
`RecursionError` inside the timeout callback while the await stays parked.
`Tests/UI/pump_probe.py` has the working recipe: poll on wall clock, read the
pump tasks' `cr_await` chains to say who is parked and where (the failure
message then names the handler), cut the cycle at one edge on a red run
(`unpark`), and keep `@pytest.mark.timeout` as the outer bound -- SIGALRM is
the only one that holds whatever the loop is doing.

## `self.log` raises NoActiveAppError once the app has exited — shutdown paths must use the module logger

**PR #3016 review round, 2026-10-06.** Surfacing an ignored retention result
in `LibraryFileNotesWorkspace.shutdown()` (Qodo finding 10) added
`self.log.warning(...)` on the result-failure path. Sixteen workspace tests
that end with `await workspace.shutdown()` AFTER `run_test()` exits (e.g.
`test_folder_files_save_copy_keeps_editor_editable`) failed with
`textual._context.NoActiveAppError` from `message_pump.py`: the DOM logger
resolves the `active_app` ContextVar, which no longer exists once the app
unmounted. The pre-existing exception branch had the same latent hazard but
only fired on thrown errors; a result-level failure (`replica-error` from
`replica=None`) is routine, so the trap fired on every such test. Confirmed
by file-swap A/B (HEAD pass, fixed fail, bisected to the workspace file).
Fixed by logging through the module-level loguru `logger`, which needs no
app context. **What to do:** any code that can run during or after app
teardown (shutdown, workers outliving the app, `call_from_thread` stragglers)
must not use `self.log` / DOM logging — use the module logger, and treat
"16 tests suddenly fail with NoActiveAppError" as this exact signature.

---

## `width: auto` on a card container renders blank, and screenshot words
are non-breaking (issue #365, 2026-10-07)

Bisected a blank `ModalScreen` card property by property: every declaration
was innocent except `width: auto` on the card `Container` — children
measured 0×0 and the whole dialog exported as empty space, while the skip
and auto-dismiss tests PASSED vacuously (`app.screen is not dialog` was
true because nothing rendered). The repo's working `ConfirmationDialog`
sizes its card with a FIXED `width` (`width: 60; height: auto`) — auto
width on these containers is the trap, not the norm. Separately,
`App.export_screenshot()` emits styled words as separate SVG `<text>`
spans joined by `&#160;` (non-breaking space), so multi-word copy
assertions like `"Session summary" in svg` fail on fully-rendered text.
**Card modals: fixed width. Screenshot asserts: normalize `&#160;`/`\xa0`
to spaces first, and pair any screen-popped assertion with a render
assertion so it cannot pass vacuously.**

---

## A widget method named `_detach` silently replaces Textual's own, and closed widgets stay "attached" (TASK-37960, 2026-10-29)

**Incident.** The Console's conversation- and workspace-row action menus named
their memoized removal helper `_detach`. Textual already has a
`MessagePump._detach` (it sets `_parent = None`), and
`Widget._message_loop_exit` calls it at the end of every removal. The menus'
version returned their `AwaitRemove` instead. So a closed menu left the DOM
but kept its parent. Their registries (`*_action_menus_on_screen`, which skip
`parent is None`) went on reporting it as open, and ChatScreen's Esc
"dismissed" the ghost instead of returning focus to the composer. The ghost
lasted for as long as anything referenced the menu: a young object went away
at the next collection, a long-lived one at the next full GC. That is why
nobody saw it. The tests that opened and closed these menus dropped their
references, and live use usually outlived the ghost. It surfaced only when a
test held its `menu` variable across an Esc (TASK-33622.3's fold test). The
Personas widgets had already been bitten once: `personas_character_dictionaries.py`
names its handler `_detach_pressed` with a comment saying why. `MeetingsScreen`
still defines `_detach` (TASK-37622).

**What to do.** Before giving a widget or screen a private `_name`, check that
Textual does not already use it (`grep -rn "def _name" .venv/lib/python3.12/site-packages/textual/`).
`_detach` and `_close_messages` (on `MessagePump`) and `_refresh_styles`
(on `Widget`) are all called by Textual itself. A registry that decides "still open"
from `parent is None` depends on `_detach` running. A test of a dismissal
path should hold a reference to the dismissed widget and assert
`widget.parent is None`, because dropping the reference lets GC hide this
class of bug.


## A focus cue can exist in its renderable but be cropped after Terminal release (PR3299, 2026-10-31)

The PR3299 review repair suppressed the composer's Escape cue while Terminal owned Escape and repainted it on capture/release. With a draft exactly one row wide, leaving the composer removed its reserved caret row. Release restored a two-row draft-plus-cue renderable into the remaining93x1 surface; asserting only `renderable.plain` missed the cropped hint. The mounted RED r-7915a649 inspected `render_line` strips within the widget's actual content height and reproduced the missing paint. Refreshing measured draft geometry on cue ownership changes fixed both release and Terminal-to-Help transitions; cursor ticks keep their layout-free path. Those controls and the existing ordinary focus-height test passed in r-68903920. Check both content and available painted rows when a cue can return without its widget regaining focus.

The same current-dev integration retained a newer U report shortcut but initially scoped only the incoming Y shortcut to transcript mode. A mounted prose-first U case reproduced report dispatch from Help. The fix applies the existing ADR299 ownership rule to both actions and moves U's footer/F1 hints with its scope. During a rebase, compare newly added base bindings against the branch's interaction contract as well as preserving their action implementations.

## `Timer.pause()` cannot stop a screen tick that is already woken, so a queued recompose can lose to it (TASK-38650, 2026-11-03)

**Incident.** A Console Inspector rail opened after a collapsed first send failed TASK-37000's painted-frame check once in 44 loaded runs. Its first two frames showed the rows from before the send. Another 130 loaded runs on dev did not reproduce it, and a reading of the opening said it could not happen. The cascade's `rebuild_if_deferred` queues `_check_recompose` with `call_next`, which wakes the widget's pump during the opening, and that pump enters the recompose's `App.batch_update` without suspending. The screen paints only from its update timer, and `Pilot.pause()` pauses that timer right before the test opens the rail. The gap is that `Timer.pause()` only clears an `asyncio.Event`. If the screen's idle had resumed the timer earlier in the same loop pass, the timer task's wait had already resolved. The task ran its tick in the next pass anyway, ahead of the widget's pump, because the event loop runs ready tasks in the order they were woken. That one `Screen._on_timer_update` calls `_compositor_refresh` twice, once from `_refresh_layout` and once for the repaint, which is why the failure showed exactly two stale frames. Calling `resume()` then `pause()` on the screen's `_update_timer` just before the opening reproduced the recorded frames in 4 of 4 full-app runs.

**Second incident, same task: ending the hold with a timer.** The first fix held paints with `app.delay_update()` (50 ms). The review found that this made an existing widget test flaky, 3 of 32 whole-file runs. While a batch is open, `Screen._on_idle` runs `call_after_refresh` callbacks before any layout, so the bounded sections reconciled against a (0, 0) viewport and settled after the test's three fixed pauses. The review then asked for the smallest positive delay, and that would have frozen the app. `set_timer` (which `delay_update` uses) builds a `Timer` with `repeat=0` and `skip=True`. `Timer._run` skips the only tick when its first two clock reads are further apart than the delay. A probe showed the result: `delay_update(1e-6)` left the batch open for good, so the app never painted again. `delay_update(0.05)` did the same under a patched 60 ms stall between those reads.

**What to do.**
- A rebuild that must land before the next paint cannot rely on `call_next` ordering. Hold paints from the moment it is queued until it has run.
  - The fast path: `app._begin_batch()` when queuing the rebuild, and an end-once release queued right behind it with `widget.call_next(release)`, so the widget's own pump ends the hold.
  - A pump-ended batch needs a safety net that depends on neither that pump nor a Textual timer: also `asyncio.get_running_loop().call_later(1.0, release)`.
  - The pump can drop its release. When a callback on it raises, `MessagePump._flush_next_callbacks` reports the error and `break`s, discarding the callbacks queued behind it. TldwCli keeps the app alive after a widget pump's error (TASK-32533), so the batch stays open and nothing paints again, not even the error toast; the second review's probe showed exactly this. A pump whose mount raised never runs its callbacks at all.
- Never end a batch with Textual's `set_timer` or `delay_update`. Their one-shot timer never fires when a stall between its first two clock reads outlasts its delay. A zero delay fails another way, covered by the `set_timer(0.0)` entry above. asyncio's `call_later` has no skip logic.
- In a test, wait for a settled condition rather than a fixed number of pauses: no batch open, no reconcile pending, and the witness unchanged across two pauses.
- To test a "before the first paint" claim, queue the screen's tick ahead of the change with `loop.call_soon(screen._on_timer_update)`, instead of hoping load produces the interleaving.
- A frame recorder patched onto `Screen._compositor_refresh` sees two calls for each tick that has both a layout and a repaint pending.

## A Button label raises at two content cells, and no CSS rule fixes it without moving labels (TASK-38740, 2026-11-05)

**Incident.** TASK-38710 crashed File Notes with `ValueError: range() arg 3 must not be zero`. Button's `line-pad: 1` a side leaves a fold width of 0 when the content box is 2 cells, and both Textual's no-wrap fold (`range(0, length, width)`) and Rich's `chop_cells` raise at 0. The audit first looked for Button rules with `min-width: 0`. The two crashes it then found on dev had no such rule: Settings' Workspaces row at 44 columns and Console behavior's jump button at 46. Both keep Textual's `min-width: 16`, but `max-width: 100%` of a 2-cell parent won, because max is applied after min. A grid's auto row ignores `min-width` as well. The Settings Theme list (an OptionList) raised the same way at a zero-width box.

Two app-wide CSS fixes were then measured against dev:
- `Button { text-overflow: ellipsis; }` stopped every raise. But in the wrap path Textual truncates a line that is not folded to the full content width and only then adds the line-pad. A word longer than the label budget painted two cells wider than its Button and shifted the rest of its row. The Research pane handles (`<---` in 4 cells) did this at every width, and 13 Settings buttons did below 62 columns.
- Adding `text-wrap: nowrap` stopped that, but no-wrap ignores line-pad, so 2,013 of 4,610 painted labels at 211x44 and 235x52 moved one cell.

The first overflow probe reported no overflow at all. `Strip.cell_length` gave the region width (4) for a strip whose text was 6 cells; `cell_len(strip.text)` found the overflows.

**What to do.**
- Do not fix this per rule or in CSS. The package's Textual shims guard `Content._wrap_and_format`, which every height and paint calls. At the zero fold width it renders one no-wrap, clipped line; every other width renders as upstream does (`Tests/Architecture/test_zero_width_fold_guard.py`).
- To find a narrow-width crash, sweep each sub-view (each Settings category, each Library rail view) from about 100 columns down to 40, at heights 20 and 30. The default view of every destination, at heights 16 to 44, never reached it.
- To check how wide a widget paints, measure `cell_len(line.text)` over its `render_lines` output, not `Strip.cell_length`.
- Compare painted labels at wide sizes (211x44, 235x52). At 100x30 and 80x24, two dev runs of the same capture differed in 1,163 of 4,563 labels.

## A queued screen tick paints nothing unless a layout is pending, and a collapsed rail marks only the children it had (TASK-38698, 2026-11-05)

**Incident 1: the tick alone.** TASK-38698 drove the Console's other render-on-open deferrals with TASK-38650's trick, `loop.call_soon(screen._on_timer_update)` before the opening. On the Character section's disclosure, the test passed on the unfixed build. `Screen._on_timer_update` lays out only when the screen's own `_layout_required` is set. The disclosure sets no screen-level layout in the same callback, because its layout requests travel as `Layout` messages, so the queued tick had nothing to paint. TASK-38650's test passed because the rail cascade calls `screen.refresh(layout=True)` itself. The test then added `screen.refresh(layout=True)`, standing in for the layout that made the screen's idle wake the timer. With it, the base build painted two frames of old chats in 16 of 16 runs.

**Incident 2: the first open.** A natural first open of the Inspector first painted "Checking workspace…", then the unbound rows. That frame was true. The Environment controller does not poll while the rail is closed, so its snapshot really was pending. The defect was a header-only frame, painted before the opening's landing rebuilt the section, and only a comparison of each frame's painted row ids with the ids the section held at that paint showed it. The first fix landed the snapshot before the cascade, so the hidden section would defer its rebuild to the cascade's held one. It passed 8 of 8 runs at load 10, then failed 17 of 24 under eight-way parallel load. A probe showed why. In the failing runs, the first rail sync ran before the right rail had mounted its sections, so the collapse cascade marked nothing. `hidden_by_console_rail` was False for every section, and nothing deferred. The kept fix holds paints for whatever rebuild the opening's landing queues (`recompose_count` before and after), whether or not the section was ever marked.

**What to do.**
- When you queue the screen's tick ahead of a change, also make sure a screen layout is pending (`screen.refresh(layout=True)`), unless the code under test sets one itself. Check that the unfixed build goes red before you trust a green result.
- Judge each recorded frame against what the widget holds when it paints (`section.rows`, `browser.state`), not against the settled end state.
- `CONSOLE_RAIL_PRIOR_DISPLAY` exists only on descendants that were present when the collapse cascade ran. A widget that mounts later inside a collapsed rail is not "hidden by the rail". Do not let a fix depend on that mark, and stress the test under parallel load before you call it fixed. (TASK-38946, 2026-11-06: `hidden_by_console_rail` now marks such a widget on its first ask, by finding the rail's `CONSOLE_RAIL_COLLAPSED` flag among its ancestors. Code that reads the raw attribute instead of asking the helper still sees no mark on a late mount.)

## A Static with no width takes its whole row, and a button pushed past the row's clip still takes Tab (TASK-38757, 2026-11-05)

**Incident.** The File Notes navigator's header is a `Horizontal` holding the "Folder files" `Static` and the **New** button. The Static sets no width, so it took the full row, and Button's default `min-width: 16` put New just past the row's right edge. Its region was 16 cells wide at x=33 at 40 columns, x=59 at 120 and x=94 at 211 in the real Library screen, and its clip ended exactly where it began. New painted nothing at any width, but it stayed in `screen.focus_chain`, so Tab could focus it. The existing tests asserted `new.region.width > 0` and `new.display`, and both pass for a button nobody can see. It came to light only when TASK-38757's width sweep checked each focusable widget's visible cells against its clip.

**What to do.**
- In a `Horizontal` that pairs a title with controls, give the title `width: 1fr`, and give each control a width that fits (`width: auto; min-width: 0`, or the compact group the pane already uses).
- To check that a control can be seen, measure the cells of its region inside its compositor clip: `clip = screen.find_widget(w).clip`, then `min(region.right, clip.right) - max(region.x, clip.x) > 0`. `region.width > 0`, `display` and `in focus_chain` do not show it is visible.

## Focusing a widget in a closed shell pane does nothing, and `Button.press()` never moves focus (TASK-38982, TASK-38981, 2026-11-06)

**Incident 1.** File Notes' ‹ Files hides itself in the navigator view, so the fix moved focus to the files tree first. On the real Library screen focus still fell to None at every width from 40 to 79. The Library screen re-resolves the shared shell a message after the view switch, and until then the Files pane is closed. `AdaptivePaneShell.sync_layout` sets `pane.disabled = not open`, and `Widget.focusable` rejects a disabled ancestor, so `screen.set_focus(tree)` returned without doing anything. Back's own hide then reset focus to None. The working fix parks focus on the Files grip, which is never disabled, before the switch, and hands it to the tree once the pane shows (`_focus_once_shown`).

**Incident 2.** The TASK-38981 Library sweep closed and reopened lists with `shell.items_grip.press()`. On Media, focus sat on `nav-home` at every width, outside the destination altogether. The real user path never ran: `Button.press()` posts `Pressed` but does not focus the button, so the shell's grip-focused branches (automatic reopen into the pane, and the return into the work pane) were never taken. `pilot.click(grip)` focuses the grip and then presses it, as a user does.

**What to do.**
- Before handing focus to a widget in a pane the layout is about to open, check `widget.focusable`. If it is False, park focus on something that is focusable now, and move it once the pane shows.
- Drive grips, and anything whose behaviour depends on what holds focus, with `pilot.click`, and put focus where the user would have it first. A green test that uses `.press()` says nothing about focus.

## A screen learns of a click only after the focus it caused; `get_focusable_widget_at` runs before it (TASK-39050, 2026-11-06)

**Incident.** Library clears `resize_settling` only on real input, and it reads a focus change while settling as programmatic. TASK-38957's first test clicked the editor after a resize, and it stayed red after the fix. A click's focus reaches the screen before the click does. `Screen._forward_event` calls `set_focus(target)` and only then forwards the MouseDown. The target's `DescendantFocus` and the MouseDown then bubble the same hops, in that order, so the screen's `on_mouse_down` always runs second. The first click after every resize was classified as programmatic: the focus generation stayed 1 -> 1, and the compact transition's settled restore took the click back, in Database Notes and in Folder files. Tests that "simulate" a user's focus with `_mark_library_notes_user_interaction()` followed by `.focus()` cannot see this.

**What to do.**
- To know about a click before its focus lands, override the public `Screen.get_focusable_widget_at`. Textual 8.2.8 calls it only in that MouseDown branch, synchronously, just before `set_focus`. Mark the input there and return `super()`'s result. Do not override `_forward_event`.
- Pin any "the user moved focus" rule with `pilot.click`, not with a mark plus `.focus()`. `pilot.click` calls `screen._forward_event` directly, so it takes the same path.
- TASK-32185’s source-switch review found that a settled MouseDown on the
  Folder Files button replaced the browse focus before the switch captured
  it. To test that order, let `pilot.mouse_down` settle before activating the
  button. Capture the outgoing Items target from its own live pane and keep
  the exact placement when one note has several rows.
- The same task’s hosted wide-editor case moved to the Items filter while
  the open-note callback was still waiting after the body mounted. The
  callback then focused the body before the test even switched sources.
  Wait for the editor to arm and receive focus before choosing a different
  pane during test setup.

## A resumed screen restyles every node unless its own `ScreenResume` handler clears `refresh_styles` first (TASK-38950, 2026-11-06)

**Incident.** Every return to the Console restyled all of its nodes: 546 of 546 in the send harness, 94-162 ms of CPU per return at load 33-36. `switch_screen` and `push_screen` post `ScreenResume()`, whose `refresh_styles` defaults to True, and `Screen._on_screen_resume` restyles the whole screen while that flag is set. A height change across 24/25 rows then restyled all 555 nodes again: `Screen._on_resize` flips the `VERTICAL_BREAKPOINTS` class with `update_classes`.

The fix patches nothing of Textual's.
- **Resume.** The dispatcher walks the MRO most-derived first, so a subclass's own `ScreenResume` handler runs before Textual's private one and can clear `event.refresh_styles`. Textual's handler still does everything else: the suspended class, `stack_updates`, notifications, auto-focus, and the relayout after a size change.
- **Breakpoints.** A screen whose `VERTICAL_BREAKPOINTS` is `[]` makes Textual skip its own breakpoint code. Its `on_resize` then sets the class itself, with `update=False`, and restyles only the nodes in the matching rules' `selector_names`, the key `rules_map` matches nodes by, plus their subtrees.

**What to do.**
- **What can go stale.** A class or pseudo-class change on any node restyles it at once, even on a suspended screen, because `App.update_styles` handles non-App nodes immediately. So a screen that is off the stack misses only two things:
  - a reparse of the rules (a theme change, or a sheet another screen loaded). `stylesheet.rules` is a new list after every parse, so compare it by identity;
  - a change to the App node's classes or pseudo-classes. `_watch_app_focus` restyles only `app.screen`, and `App.update_styles(app)` restyles only the screens on top.
- **Keep the inputs conservatively.** Record the rules at each full restyle, and the App's classes and pseudo-classes at both the restyle and the suspend.
- **Do not ignore a pop.** Every `pop_screen` posts `refresh_styles=False` (Textual 8.2.8 `app.py:3112`), not only a modal's, and Textual then restyles nothing. The first version learned nothing from it, and review r11c-rev1 found the gap: an App class that changed under a pushed screen left the nodes stale, and the next return skipped. On such a resume, compare the App's classes and pseudo-classes with the suspend record, and if they moved, drop the restyle record so that the next return restyles in full.
- **Pin each check with its own input.** A theme switch moves the rules and the App classes together, so it cannot show that either check is needed on its own. Review r11c-rev1's mutants that dropped one check each passed the first suite.
  - Give each input a case of its own: an `add_source` rule while away (the rules check), and an App class set while the screen is current and cleared while it is away (the suspend check).
  - Compare every node's `_css_styles.get_rules()` with a forced `app.update_styles(screen)` (`Tests/UI/test_console_projection_restyles.py`).
- **The same shape elsewhere.** `#console-shell`'s `-console-compact` class restyled all 528 shell nodes at each crossing of 34/35 rows (160x40). TASK-39132 moved it onto the same helper (`apply_scoped_breakpoints` takes any node; an empty class name means no class at or above its threshold). Its rules set padding, margin and border on six nodes, and their descendants read none of those, so the helper now restyles a target's subtree only when the rule sets a property in `frame.ANCESTOR_READ_RULES`: six nodes per crossing.
  - **A reader of the class can undo the scoping.** After TASK-39132 merged, dev read 28 nodes per crossing: `ChatApprovalCard._sync_control_layout`, which the same resize handler calls, derives `approval-compact` from the shell's class and sets it with `set_class` (a whole-subtree restyle, 22 nodes) even while the card is `display: none` with no approval pending. The scoped test had passed only by accident: before PR #3036 the hidden card's width was 0, so `width < 55` kept it compact and it never flipped. A derived-class reader that skips itself while hidden (`set_batch`'s `ready()` reflows it on show) restored six.

## A one-shot close gated on `is_mounted` is lost when it lands between push and mount (TASK-38979, 2026-11-06)

**Incident.** `test_dialog_validation_is_coalesced_owned_and_drained[close]` hung in 4 of 19 serial runs, and once past `--timeout` it kept pytest alive in teardown for 26 minutes. `PortraitRegionEditor.retire()` dismissed only `if self.is_mounted`. `push_screen` puts the editor on the stack (`app.screen` is the editor) at once, but its Compose and Mount run later on its own task, so a `controller.close()` that landed in that window set `_retired`, skipped the dismiss, and left the editor on top for good. The regions worker stayed parked in `push_screen_wait`, and `close()` (awaited on a runtime-backend change and on Personas unmount) waited on that worker forever. A class-level async stand-in for `on_mount` that awaits an event holds the editor in exactly that window, and made the hang deterministic: 4 of 4 cases red in 5 s each.

**What to do.** A retire or close that may run before the modal mounts must not drop its dismissal. Queue it to run after mount (`self.call_later(self.retire)`: the Callback message is handled after `_pre_process` sets `_is_mounted`), rather than gating on `is_mounted`. To test the window, hold `on_mount` on the class (Textual dispatches it from `cls.__dict__`), wait with plain `asyncio.wait(..., timeout=...)` rather than Pilot, and dismiss a leftover modal in the cleanup so a red case still ends.


## Trace the coroutine allocation and follow stored refresh aliases (TASK-39435, 2026-11-05)

The native mounted workflow warning printed textual/cache.py, but coroutine
origin tracking and tracemalloc identified ChatScreen's finally replay as the
allocation site. An uninstrumented run passed, while actual Textual cancellation
before worker entry deterministically left three eager native refresh coroutines
unawaited. Pass async callables for view-refresh work; Textual invokes them only
inside its worker. Synchronous lambdas returning coroutines need an async
late-binding forwarder, preserving the original result.

The first review found another exact native callback stored as
ConsoleContextReadSnapshot.refresh. Name-only searching missed it. Its real-worker
cancellation case failed before the same one-line correction and passed afterward,
with a separate admitted-publication control. Follow the callback binding and
consumer, capture warnings/GC inside child processes, and preserve distinct failed
and passing source epochs; the printed warning receiver is not allocation proof.

## Re-pushing a dismissed screen before its pop finishes never mounts it again (TASK-39165, 2026-11-10)

**Incident.** `test_stale_review_validation_cannot_mutate_or_commit_after_remount` dismisses its modal, waits one `pilot.pause()`, pushes the same instance again and asserts that `on_mount` bumped `_safe_mount_generation`. Under load (round-13 runs at load 54-106) a bounded wait on that generation ran out in 2 of 20 cases: the re-push never mounted. `App._get_screen` registers and mounts a pushed screen only when it is not `is_running`; a screen whose pop is still in flight is reused as is (`AwaitMount(screen, [])`), and no Mount follows. Waiting for `not modal.is_running` before the push was not enough either: it failed the same way in one whole-file run at load ~70, so the pump stops running before the pop's removal is over. Waiting for the pop itself (`popped = modal.dismiss(None)`, then a bounded wait on `popped.is_done`) passed 10 of 10 whole-file runs at load 75-93.

**What to do.** Before pushing a dismissed screen instance again, wait for the `AwaitComplete` that `dismiss()` (or `pop_screen()`) returned: `is_done` lets a test bound it without awaiting it from a handler. Neither one `pilot.pause()` nor `is_running` marks the end of a pop.

---

## Overriding an `@on`-decorated handler by name does not replace the base's: both run, and the base's error wins (TASK-40132, 2026-11-10)

**Incident.** `PluginAuthorityDialog(PasswordDialog)` overrides `on_submit`, and both
classes decorate it `@on(Button.Pressed, "#submit-button")`. `_get_dispatch_methods`
walks the MRO and yields each class's own decorated function, so after the subclass
awaited a failed unlock, cleared the fields and showed its error, the base
`on_submit` ran too, found the field empty and replaced the error with "Password
cannot be empty". Every failed plugin unlock showed that text. The existing test
asserted only `error.has_class("visible")`, which was true either way; the review
round that asked for a test of the new restore-mismatch copy found it.

**What to do.**
- A subclass handler that must replace the base's takes the event and calls
  `event.prevent_default()` first; that stops dispatch to base classes.
- Pin dialog errors by their text, not their visibility.

## The post-await lookup census counts source order, so a new `elif` branch inherits its siblings' awaits (TASK-40308, 2026-11-13)

**Incident.** TASK-40308 added a "Review rebind" branch to `PluginStatusModal._button`. The branch looked up its widgets before its own first `await`. Preflight's worker contract still reported new post-await lookups for `plugin_review_modal.py::_button`: 20 in the census, 26, then 25 after the lookups moved above the branch's own await.
- W002 (`scripts/check_textual_worker_contract.py`) treats a `query_one` as post-await when any `await` precedes it in the function's source, including one in an earlier sibling `elif` branch. It counts by module and function name, so every `_button` in the module shares one row.

**What to do.**
- Move a new branch's body into its own `async def` helper that looks up its widgets before its first `await`, and have the handler call it. The count went back to "none new" with no census re-pin.
- Do not re-pin with `--write` for a lookup that only looks post-await because of where it sits in the source.

## A pane rebuilt inside a modal's confirm callback finds the modal's focus, not the screen's (TASK-40318, 2026-11-12)

**Incident.** After a confirmed archive in Settings ▸ Workspaces, focus never reached Undo archive, which sat clipped below the pane at 80x24. The task's diagnosis was a missing entry in the swap's replacement map (`"settings-workspace-archive"` had none), so the obvious fix was one map line. With only that line, `test_workspace_lifecycle_feedback_is_visible[archive]` stayed red, under `run_test` and under the eager task factory alike. `ConfirmationDialog` awaits `confirm_callback()` before it dismisses itself, and the archive commits inside that callback. So the pane swap reads `app.focused` while the dialog is still on top: it is a dialog button, `_focused_id_in_category_panes` returns None, and nothing is parked or restored. The map is never consulted. Textual then resets the covered screen's focus when the Archive button goes.

**What to do.** When a confirm callback rebuilds the screen underneath, name the landing explicitly: queue it behind the rebuild (`_after_category_panes(self._restore_category_pane_focus, "<id>")` here). `Screen.set_focus` works on a covered screen (it sets that screen's `focused`), and the resume's own same-category rebuild then restores that control and scrolls it into view. Prove a focus fix with the real dialog, not by calling the completion directly.

## `focus()` starts an animated scroll that outlives your immediate reveal (TASK-40318 review r14set-rev1, 2026-11-12)

**Incident.** After a folder failed to bind, the workspace create dialog focuses its Retry folders button and then reveals the retry error, the dialog's last child, with `scroll_visible(animate=False, immediate=True)`. At 80x24 the three `test_partial_create_keeps_the_committed_workspace_clear` cases failed at `-n 4` and passed serially: the error sat one row past the clip, with `scroll_y` 13 and `max_scroll_y` 14. I first blamed the long temp path in the error. Review measured paths of 133 to 455 characters and found the reveal reaching the clip's last row at every length. A `watch_scroll_y` trace showed the real cause. The reveal did scroll to 14, and then timer `_tick`s carried `scroll_y` back down to 13. `retry.focus()` makes `Screen.set_focus` queue `scroll_to_center(widget, origin_visible=True)`, which animates. It aimed at 13 before the error's final layout, and an immediate scroll does not stop a running animation. Under load the reveal landed mid-animation, and the animation had the last word.

**What to do.** When code focuses a control and then reveals something itself, focus with `focus(scroll_visible=False)` so that only one scroll owns the pane. To find what moved a scroll offset, patch `Widget.watch_scroll_y` in the test and print each change with its stack: the animator's changes come from `_tick`, and a direct scroll comes from your own call.

---

## A child of a widget whose recompose is only QUEUED is not `_pruning` yet, and focus put on it is lost (TASK-40293, 2026-11-13)

**Incident.** Entering Library Notes landed entry focus on `library-notes-tree-note-1`,
and 100 ms later focus sat on the Library grip with the entry channel disarmed. The
Notes canvas's `apply_pane_width` had called `refresh(recompose=True)` a few
milliseconds BEFORE the channel focused the row. That call only sets
`_recompose_required` and queues `_check_recompose` with `call_next`; nothing is
`_pruning` until the recompose actually runs. So the channel's "skip rows a recompose
is removing" check (TASK-34000.26, `_pruning`) passed the row, the queued recompose
then pruned it, Textual's `_reset_focus` moved focus to the grip, and the screen's
`on_descendant_focus` read that as the user leaving the list. The four entry-focus
nodes had been red for weeks; a `set_focus` wrapper with a short stack, plus a log of
`refresh(recompose=True)` on the canvas, found the ordering in one run.

**What to do.**
- Before focusing a widget you expect to survive, check its ancestors'
  `_recompose_required` as well as its own `_pruning`; either means it is about to be
  replaced. Retry once the recompose has run (Textual clears the flag before it
  recomposes, so a post-recompose callback reads False).
- When focus "lands, then moves to a grip", look for a queued recompose of an
  ancestor, not for a second writer.

## A clamped scroll restore cannot wait out a late layout by retrying hops -- watch the owner's `virtual_size` (TASK-40299, 2026-11-13)

**Incident.** The compact Notes Preview lost its remembered offset after a compact -> wide -> compact round trip on a busy machine. A probe of every `_restore_library_notes_scroll_offset` call showed the whole restore chain (`call_later` and `call_after_refresh` hops) running while the Preview was still 0 wide with `max_scroll_y` 0, so `scroll_to(y=2)` clamped to 0; the Preview laid out seconds later and nothing restored again. A first fix re-queued the last restore through `call_after_refresh` up to 40 more times: all 40 ran in about 200 ms with the owner still unlaid out (45 of 46 restores at range 0), because a hop with no pending layout returns at once. What worked: when the restore clamps, park it on the owner and `watch(owner, "virtual_size", ...)`; the layout that gives the owner its range fires the watcher and the rerun lands.

**What to do.** When a deferred restore depends on a widget's layout, key it on that widget's own layout signal (`virtual_size`, a `Resize`, or a widget message such as `Markdown.TableOfContentsUpdated`), not on a count of refresh hops. Check whether the restore actually held (`round(scroll_y) == target`) instead of assuming it.

**Notes list follow-up (TASK-32185).** At 170×24 → 100×30, both screen resize restores landed on the old row before the Items toolbar queued its own rebuild. That rebuild moved focus to the grip and reset the list's offset. Run the guarded semantic restore from the Items canvas's actual recompose. When the compact range clamps an offset from 7 to 6, keep 7 in the Files return receipt only while the same browse intent remains current.

## Hiding a subtree that holds focus moves focus to a HIDDEN sibling, not to None (TASK-41129, 2026-11-15)

**Incident.** A Media -> Notes route swap hid the resident Media canvas (`display = False`) while a Media row had focus. Textual's `Hide` handler blurred the row, and `Screen._reset_focus` found it missing from the focus chain and took its first `visible_siblings` entry that was `focusable`: `#library-media-row-0`, in the same hidden list. `visible_siblings` checks each sibling's own `visibility` and `display`, and `focusable` checks `visibility` (inherited), but neither looks at a display-hidden ancestor, so a sibling inside the hidden canvas passes. That landing's `DescendantFocus` looked like a user move and disarmed the Notes entry focus, so keys stayed on a row nobody could see. A `set_focus`/arm/disarm trace showed it in 6 of 6 runs at 120x36 and 235x52. A rail click never showed it, because the click puts focus on the rail row before the swap.

**What to do.** Before you hide (not remove) a subtree that may hold focus, clear focus yourself: `screen.set_focus(None)` when `screen.focused` is inside it, as `LibraryBrowseReaderShell.swap_work` already does for its outgoing pane. Then let the destination's own entry focus land. Drive the test with a switch that leaves focus where it was (`press()`, a code-driven selection). A `pilot.click` on the rail moves focus first and hides the bug.

**A waiting entry is revoked by the app's own focus moves too (same task, review r15lf-rev2).** Once the Notes entry waited for rows still loading, `test_a_genuine_conflict_offers_a_working_refresh` landed in the filter in 4 of 5 runs. A trace showed the arm revoked twice in its window:
- The canvas sync's default restore replayed the removed Refresh's identity, which resolves to the filter. It runs just before the sync's explicit `then` arms the entry, and its `DescendantFocus` reached the screen after the arm.
- Textual's reset off a pruned control landed on a pane grip.

`on_descendant_focus` disarmed on both, as if the user had left the list. A real key or click already disarms in `on_key`/`on_mouse_down`, so the descendant-focus disarm must not count the app's own landings: the programmatic restore target or a grip. With that, 5 of 5 serial runs and 12 of 12 at `-n 4` passed. When you add a "wait for X" focus channel, check every path that can revoke it, not only the user's moves.

## "Can't mount widget(s) before X is mounted" can mean the app is exiting, not that X is unmounted (TASK-41500, 2026-11-18)

**Incident.** TASK-41127 left `test_boot_with_search_default_tab_lands_on_library_rag_canvas` red on `MountError: Can't mount widget(s) before Vertical(id='library-rag-source-scope') is mounted`, raised from the scope recovery mirror worker, and filed it as "mounts into the container before the container is mounted". A probe in the worker showed something else. At the mirror's start the container was mounted and attached, and so was every ancestor up to the app. At the `mount` call, after the worker's awaited `remove()` calls, `app._exit` was True and the container was not attached. Textual's `Widget.mount` raises that message whenever `is_attached` is False, and `is_attached` returns False for every node once `app._exit` is set. `App.exit` sets it, and so does `TldwCli._shutdown` as its first line, before seconds of lifecycle drains while workers keep running. The test body had passed. The worker was still in flight at `run_test` teardown, and its error came back as a `WorkerFailed` from teardown, 3 of 3 runs.

**What to do.** Before reading that MountError as an ordering bug, print `container.is_attached`, `container.is_mounted` and `app._exit` at the failing `mount`. If `_exit` is True, the fix is the liveness check after the await, `if not container.is_attached: return`, not waiting for the container to mount. `mount` already returns without error for a container that is being pruned, so a removed container never raises here. To pin it, hold one of the awaited removals, set `app._exit = True` in that window, release the removal, and assert that the coroutine raised nothing (`test_scope_recovery_mirror_mounts_nothing_once_the_app_is_exiting`).

**The same window also raises `ScreenStackError` (TASK-41702).** Textual's `_close_all` prunes only the screens on the stack, then clears the stack. Installed screens that are suspended, the reused Home and Library here, are not pruned, so their workers and refreshes keep running. Any `self.app.screen` they read now raises `ScreenStackError: No screens on stack`. Review r16lb-rev1 hit it from `HomeScreen._sync_home_triage_after_refresh`. A serial 5-round run of the laned Home visitors then hit it 2 of 5 times from `LibraryScreen._library_emergency_return_eligibility`, which `LibraryScreen.refresh` reaches when a pruned child refreshes its parent. The fence is set before the stack empties, so the same `is_attached` check covers both. Put it ahead of the `self.app.screen` read: `self.is_mounted and self.is_attached and self.app.screen is ...`.

**A Select's `NoMatches 'SelectOverlay'` at boot was a prune, not the exit fence (TASK-41502).** The same round's Prompts boot and route nodes failed on `NoMatches 'SelectOverlay'` (and `'#label'`) from `Select._on_mount`, the error TASK-41141 had gated for `App._exit`. A probe of `App._prune` and `Select._on_mount` showed `_pruning` True at the Select's Mount in 10 of 10 failing runs, and `_exit` False in 9 (the tenth was already shutting down): the Library snapshot reconcile removed the Prompts canvas for its source-error callout while the canvas's own recompose had a new type filter registered but not yet composed. A pruned widget's `mount` mounts nothing, so its `_on_mount` found no children. Print `_pruning` as well as `_exit` at the failing call. For a `Select` that a recompose or a replacement can catch mid-compose, the fix is `PruneSafeSelect`, which skips child setup only once Textual has committed to removing it.

## A repaint that awaits one pane at a time lets a timer put focus in a pane it has not reached yet (TASK-41504, 2026-11-18)

**Incident.** Collections joined the Library list entry channel, which retries its landing every 50 ms. Media -> Collections then ended on `#library-collections-library-grip` in 2 of 10 runs, and 4 of 16 in a `set_focus` trace. The capture loader repaints through `recompose_capture_panes`, which reads `screen.focused` once and then awaits each pane's `recompose()` in turn: scope rows, then Items, then Work. The entry's retry tick ran while the scope rows recomposed. It focused the filter in the old Items pane, and the Items recompose then removed it. Textual's reset parked focus on the grip. The pane's own restore by id did not fire, because focus had been None when it read it. Waiting for the controller's page state did not help either: `load_page` had settled the state before the next repaint began.

**What to do.** When a seam lands focus on content that its owner repaints in several awaited steps, wait until the owner's whole sequence has ended, not until its data is ready. Here that means the loader worker (`group="library_collections_capture_entry"`) has finished. A later repaint then finds focus set and restores it by id.


## A recompose drops a press still queued below the child it removes, and a wait on `_recompose_required` passes mid-recompose (TASK-41703, 2026-11-19)

**Incident.** CI run 43917600414 pressed the Media type opener in `test_library_media_complete_facets_commit_during_initial_recovery[loading-All]` and no chooser opened for 30 s. TASK-41532 worked around it with a re-press and filed TASK-41703 as "a background canvas recompose can drop a pending button press". 132 instrumented local runs (84 with the current wait, 48 with the CI-time one) never showed a recompose between the press and its handler. The cause was in the test's wait. It waited for `not canvas._recompose_required`, and Textual's `_check_recompose` clears that flag when the recompose *starts*. A probe that polled that wait every loop turn found it true while the facet completion's recompose was in flight in 24 of 24 trials. The old opener was still queryable but `_pruning`, so `display` read False and `Button.press()` returned without posting anything (24 of 24 lost). cc58dd5004 had already added `recompose_in_flight` and the pending callback to the wait. The in-transit loss the task names is real too. Textual prunes a recompose's old children top down. A canvas child (the toolbar) closes first, and a button below it that then handles its queued `Button.Pressed` finds `is_parent_active` False. `MessagePump._on_message` does not bubble the press, so it is dropped. A press held in the button until the toolbar is closing was lost 5 of 5 times.

**What to do.**
- To wait for a recompose to finish, check `recompose_in_flight` (`RecomposeCaptureGuard`) or the pending post-recompose callback as well as `_recompose_required`. The flag alone goes False the moment the work begins.
- A press on a widget that a recompose has started removing posts nothing. A press already queued below a removed child is now handed to the nearest ancestor that is not being removed (the recomposing container), which bubbles it on to the screen. It reaches that ancestor and above only: handlers inside the removed subtree do not run for it, a removed child's own `@on(Button.Pressed, ...)` included. For example, when `LibraryNotesCanvas` recomposes, a forwarded press skips `LibraryNoteImportCanvas`'s `#note-import-check` handler and `LibraryNotesAddFromFilesCanvas._button_pressed`, both on children it is removing. TASK-42014 moved the keeper from `PostRecomposeCallback` into `Widget.recompose`, and TASK-42150 moved it again, into `App._prune` (`tldw_chatbook.keep_queued_messages`, installed with the package's Textual shims), so every removal keeps it: a recompose, `remove_children()` or `remove()` then `mount()`, a query's `remove()`. It keeps `Input.Submitted` and `ListView.Selected` the same way as the press. A removed screen's nodes are skipped, since the only ancestor left is the App. It does not keep `Select.Changed`, `Checkbox.Changed` or `Switch.Changed`: they are also posted by a mount echo and by a programmatic `value =`, and review r19rc-rev1's probe showed a removed generation's echo reaching the screen as if the user had picked it (`[(1, False), (2, True)]`). Keeping them would need a sign that the user caused the change.
- A forwarded press runs only the `@on(Button.Pressed, ...)` selectors that the button matches on its own (an id or a class on the button). A selector that names an ancestor, such as `.external-model-actions Button`, needs the button's parent chain, and Textual detaches the button once it has handled the press. When the container's own pump runs the recompose (`refresh(recompose=True)`, a recompose reactive), that pump is busy until the removal ends, so the button is always detached before the container sees the press: in the route pilots `#toolbar Button` matched 0 times in all seven such routes. When another task awaits `container.recompose()`, the container can handle the press before the button detaches, and the same selector matched 6 of 6 times. Review r18lib-rev1 found three handlers that select through an ancestor. `ExternalModelView` and `SpeechTTSSettingsPanel` now select by a class on the button. `WorkspaceCreateModal._remove_folder` is left to drop the press on purpose: its button id is an index into the folder list, so a late press could remove a different folder.
- A hook on `Widget.recompose` runs too late for an override that removes its children itself and only then calls `super().recompose()`, and it never runs for a swap that is not a recompose. TASK-42014 found two such overrides: `SettingsRegion.recompose` (it records Textual's focus reset around its own removal) and the Console tray's kept-filter-row rebuild (`remove_children`, never `super()`). With only the `Widget.recompose` hook, the route pilots in `Tests/Library/test_library_notes_canvas_pending_lookup.py` passed for six routes and dropped the press for exactly those two, so TASK-42014 patched each override and added an AST scan for the next one. TASK-42150 found the same press dropped by plain `remove_children()` or `remove()` + `mount()` swaps (a static scan finds 143 methods in the package that remove and mount; both swap pilots failed on dev). Every removal goes through `App._prune`, which marks the nodes as pruning and posts their `Prune` synchronously, so the keeper now runs there, right after native `_prune` returns and before any removed node handles a message. The per-override calls, the `Widget.recompose` wrapper with its lock and the AST scan are gone: no override can remove a child without passing it.
- A handler that can receive a forwarded or late press or submit must resolve its target from the sender instance of the current rebuild, never from a position in the sender's id and never from the widget's current state. Review r19rc-rev1 found `BenchEditor._on_remove_target_pressed` decoding `evals-bench-target-remove-{index}`. A press on row 1, still in flight while row 0's removal rebuilt the list, then un-staged the target now at index 1, and Save persisted the change (`['warned']` where the user left `['warned', 'blocked']`). The same decoding was in the briefing-preset speaker Remove, the hook review's Revoke and Disable, and the personal-context Apply edit. Map each control to its target in the builder, with a new map per rebuild, and look the sender up with `tldw_chatbook.rendered_target(targets, sender)`, which returns None for a control from an earlier rebuild or one being removed. `MCPRail._row_targets` and `MCPServersMode._detail_action_target` already worked this way. Review r19rc-rev2 found the current-state form: `LibraryMediaViewer`'s speaker legend took the speaker from the Input's id but the item from `speaker_rename_media_id`. Selecting another item resets that and recomposes the viewer, so a kept Enter from item A's "S1" field renamed "S1" on item B and persisted it (the probe's (A, B) renamed was (False, True) against dev's (False, False)). The fix maps each legend Input to the (item, speaker) it was composed for. A static id such as Delete or Save also acts on whatever is current, so the same care applies there.
- To pin the in-transit case, block the sender's pump with `sender.call_later(<awaitable that waits on an event>)` just before the message is posted, recompose or swap, wait for the removed child's `_closing`, then release (`Tests/Library/test_library_notes_canvas_pending_lookup.py`). Drive the real input (`pilot.click`, or Enter on the focused sender) and queue the hold from inside the action it runs (`press`, `action_submit`, `action_select_cursor`), so the hold lands just ahead of the message. A hold queued before the input does not work: the button then handles its Click only after the removal has started, and `press()` posts nothing for a pruning button. Pilot waits for every pump to go idle, so run it as a task beside the hold. Run a swap on the container's own pump (`container.call_later(swap)`), as the container's own method would; from another task the container can see the message before the sender detaches. An unmounted `ListView` is falsy (no children yet), so `sender or default` silently picks the default.

## A DataTable applies `scroll_to` at once but defers `scroll_end`, so a test's own tail scroll can land after its next scroll (TASK-42414, 2026-11-23)

**Incident.** `Tests/UI/test_trajectory_live.py::test_scrolling_up_suspends_follow_until_f_resumes` failed at :263 in 29 UI Fast Lane jobs. The test called `table.scroll_end(animate=False)`, paused once, then called `table.scroll_to(y=0)` and checked follow. `Widget.scroll_end` defers through `call_after_refresh` unless `immediate=True`. `ScrollView.scroll_to`, which `DataTable` inherits, calls `_scroll_to` at once. When one pause was too short for the tail scroll, the reader's scroll applied first. The stale tail scroll then landed in the next pause and put the view back at the bottom before the check. My first diagnosis assumed `scroll_to` was deferred too, and modelled the red by delaying the reader's scroll. That gave the same failure through a delay a DataTable cannot have. The rewritten test, with the screen now opening at the tail, still failed 3 times in 25 soak runs at a later line. Its wait on `scroll_y == max_scroll_y` was already true, so it went on while its own deferred `scroll_end` was still queued. An instrumented probe showed that `scroll_end` landing 14 ms after the reader's `scroll_to(0)`. A live rebuild then read the reader at the bottom and resumed follow.

**What to do.**
- Before you assume a scroll is deferred, check which class defines the method: `type(widget).scroll_to`.
- In a test, give a ScrollView's `scroll_end` `immediate=True`, or wait for that scroll's own completion, before any later scroll.
- A wait on "at the tail" proves nothing when the view is already there.
- To force the order inversion as a control, hold the deferred call and release it from the later scroll. A fixed delay moved the landing past the check in 3 of 3 runs, and the old test passed.

## No row found mid-recompose is not an empty list: the toolbar mounts before the rows (TASK-42422, 2026-11-23)

**Incident.** CI's UI Fast Lane 33 failed `test_each_library_switch_lands_on_its_first_row_never_a_grip[notes-press-resident-media]` 5 times in 140 runs, focus on `#library-browse-library-grip`. TASK-41504 had pinned the switch and seen it green 10 of 10. A `set_focus` / `_reset_focus` / arm / disarm trace caught it naturally once in 40 runs at load ~21. The list entry's retry tick ran while the Media canvas's recompose was mounting: the rebuilt toolbar was mounted, its rows were not, so `query(".library-media-row")` found nothing. The entry took the empty-list branch and landed on `type:`, which checked only `_pruning`. TASK-40293's ancestor `_recompose_required` check guarded rows, not that fallback. The queued page-result recompose then removed `type:`, Textual's reset parked focus on the grip, and its `DescendantFocus` disarmed the Media entry. Nothing re-landed it. The sync's default restore had captured "nothing focused". Its `focus_pending_entry` was gated on the arm's generation, now dead. The page result's own `#library-media-row-0` follow-up healed it unless a later Media sync queued its own follow-up, which `queue_after_recompose` lets replace it. That is why the failure was rare.

**Review incident.** The first fix read the running half from `recompose_in_flight`. Review found two gaps.
- That flag exists only on `RecomposeCaptureGuard` subclasses. The Prompts and Skills list canvases are not, and Prompts mounts its filter before its rows too. A held Prompts repaint landed on `#library-prompts-filter` 8 of 8 with that version.
- The CI-shaped held case (`[notes-press-resident-media-rows-held]`) is caught by either half, because the page result has already queued the next repaint. With the running half deleted it still passed: 7 of 7 in review, then 6 of 6 and 8 of 8 here. Only a variant that also holds the page and facet results, so nothing is queued, needs the running half. That variant failed 8 of 8 with only the queued half.

**What to do.**
- Before focusing anything a list's entry picks, rows or the empty list's control, check the target's ancestors for a queued recompose (`_recompose_required`) and a running one (`lock.is_locked`). This is `_library_entry_target_replaced`. `Widget.recompose` holds the widget's lock through `batch()` until the new children, nested ones included, have mounted. The lock is on every widget, so the check needs no mixin. The walk stops below the Screen: entry attempts run on the screen's own message pump, so they cannot interleave with its recompose (a review probe saw no attempt during a whole-screen mount), and the old mixin flag never covered it. Textual mounts a rebuilt canvas's top-level children in parallel, so one part can be live while another is missing. The same goes for any other landing, such as the Notes window-close fallback.
- Give each half of a guard its own pin. A case that either half catches says nothing about the other.
- To pin a mount-order race, hold the late part's `_compose` on an `asyncio.Event`. While anything is held, wait with `asyncio.sleep`, not `pilot.pause`: Pilot waits for every pump to go idle, and the held one never does (`WaitForScreenTimeout`).
- Assert the state while held (here, nothing focused), not only where focus ends. The end state also depends on which sync queues its follow-up last, so the end-only check was red at base 2 to 6 times in 8. The held-state check was red 8 of 8.

---

## Cancelling a worker that `wait()`s on another worker cancels the awaited one too (PR #3441, 2026-11-08)

**Incident.** Roleplay's mode switch (TASK-33910.39/.41/.43, PR #3441) ran
the kind's read in the exclusive `personas-library-search` worker, which for
Characters awaited the `roleplay-list-window` worker with `worker.wait()`.
A second switch cancelled the first search worker, and the characters window
worker was cancelled with it (a thread cannot be killed: its thread ran on
and its result was discarded). The follow-up
report recorded this as "through `worker.wait()`, the characters window
worker (its thread finishes, its result is discarded)", and a test pinned it.
Nobody had asked for that coupling.

**Cause, read from the installed source (Textual 8.2.8,
`textual/worker.py`, `Worker.wait`).** After its state checks, `wait()` is
a bare `await self._task`, in a `try` that catches `asyncio.CancelledError`,
sets the awaited worker's state to `CANCELLED`, and then raises
`WorkerCancelled`. Awaiting an `asyncio.Task` directly means that cancelling
the awaiting task cancels the awaited one too, with no shield between them.
So cancelling the outer worker cancels the inner, and the outer's own
cancellation reaches its code as a `WorkerCancelled` exception, not a
`CancelledError`.

**What to do.**
- Treat `await other_worker.wait()` as parent and child: cancelling the
  waiter cancels the awaited worker. If the two must have independent
  lifetimes, do not wait on the worker. Await a future or an event it sets,
  or `asyncio.shield` the task.
- Do not catch `WorkerCancelled` around a `wait()` as if only the inner
  worker had been cancelled. It also fires when the waiter itself is being
  cancelled.
- A test that two switches in a row stop the first read should assert the
  awaited worker's state, not only the outer one's.

## `Pilot.pause()` can run the layout itself, so a `call_after_refresh` pass lands after your read (TASK-42460, 2026-11-23)

**Incident.** `Tests/UI/test_trace_responsive.py::test_long_inspector_is_focusable_scrolls_to_painted_bottom_and_full_pane` read the Trace inspector's fold cue after one pause. It sometimes found the cue empty while `max_scroll_y > 0`: once at load 47, and 1 or 2 times in 32 at `-n 4`. A `call_after_refresh` pass and a 10 ms timer set the cue.
- While a layout is pending, `Screen._on_idle` does not run queued callbacks. It resumes the update timer and returns. `_on_timer_update` then lays out and hands the callbacks to `call_next`.
- When that timer is starved, `Pilot.pause()` ends by calling `screen._on_timer_update()` itself. The test then reads the new geometry before the queued pass has run.
- A probe that held the update timer for 0.5 s failed the test 3 of 3, and a sibling at 100x30 too.
- The same probe then failed the test's `end` step. Textual's `end` binding runs a deferred, animated `scroll_end`.
- A sibling test failed 4 in 32 at load ~37. It read the inspector after `end`, and after a deferred `scroll_home`.

**What to do.**
- Set state that must match geometry in the layout that produces it. Subscribe to the screen's `screen_layout_refresh_signal` with `immediate=True` and read only cached values there. Skip a `Static.update` whose text is unchanged: an update lays out again, which publishes the signal again.
- In a test, wait with a deadline for any scroll you did not apply with `immediate=True` (`end`, `scroll_home`, a focus reveal). One pause is not enough on a loaded host.
- To force the inversion, pause the screen's update timer and swap `_Screen__update_timer` for an object whose `resume`, `pause` and `stop` do nothing. Restore it after a fixed time. A permanent hold also blocks every scroll queued behind a refresh, so the test cannot finish.
- To hold one widget's queued work, patch its `call_after_refresh` to collect the calls. Let calls through once you release them, because a released callback can queue its next hop through the same patched attribute. The Trace re-render counts its scroll reset with `table.call_after_refresh(table.call_after_refresh, ...)`. TASK-42458's first test version collected that second hop after the release and never ran it, so `_scrolls_pending` never reached 0.

## A field's mount echo is checked against the form, so one that arrives after the form changed reads as an edit (TASK-41723, 2026-11-23)

**Incident.** `test_library_shell_ingest_canvas_submit_clears_path_and_title_keeps_metadata` failed in 13 of 26 push-to-dev Library shell runs, each time with the submitted path and title back in the form and a second pre-check reporting the file already in the Library. A probe that logged every write to the form's path and title caught it once in 3 runs at load 18. Start's pre-check result was structural, so the screen rebuilt the canvas with the path and title still in the form. The readiness check's result runs as an asyncio callback, and during that rebuild's mount it submitted and cleared both fields. The rebuilt `Input`s then announced the values they had been composed with (Textual posts a `Changed` for a non-empty `value=`). The screen's guard drops an echo only when it equals the form's current value, which was now empty, so it took both as edits and restored them. Holding the screen's recompose after the rebuild and submitting in that hold failed 8 of 8 at base.

**What to do.** Recognise a mount echo by the value the widget was composed with, not by the current model. `LibraryIngestCanvas` drops each form field's first `Changed` when it equals that value. Only the first counts: Clear empties the path without a message, so retyping the same path must still be an edit. A "last value rendered or passed on" record, the rule the option fields use, failed that case 3 of 3.

## "Focus landed on a grip" does not say who put it there; record Textual's reset itself (TASK-42473, 2026-11-23)

**Incident.** Media's list entry was disarmed by Textual's reset onto a pane grip, and Notes is exempt from that. Giving Media the Notes rule (any grip landing in the entry window keeps the entry armed) failed 9 Media tests that passed at base. Media focuses grips itself (the resize hand-off to the Items grip), tests focus grips in code, and a kept window later took focus back to row 0 from a bulk-delete Undo. A second cut, "a grip landing while the control that had focus is being removed", still cleared a test's own `grip.focus()` (2 compact Trash tests): a repaint happened to be removing the old control at that moment. What held: `LibraryScreen._reset_focus` calls Textual's reset unchanged and records where it landed, only when the reset actually moved focus; the handler counts only that landing, once, and only before the entry has landed a row. Each condition has a failing pin when removed. This does not contradict the TASK-34000.28 entry, which ruled out overriding `Screen._reset_focus`: that override changed where the reset lands, screen-wide, and a rename would have dropped it silently. This one only records the landing, and a rename turns the AC#1 test (`test_a_reset_onto_a_grip_inside_the_media_entry_window_keeps_the_entry`) red.

**What to do.** To tell the framework's focus move from the app's or the user's, record the framework's move where it happens, and do not infer it from the state around the landing.

## No row found while the first page loads is not an empty list either: ask the loader, not the DOM (TASK-43527, 2026-11-29)

**Incident.** CI's UI Fast Lane 33 (of 42 shards then; 17 since TASK-43400) failed three different nodes of `Tests/UI/test_library_rail_switch_keeps_reader_and_note.py` in three days (runs 46011044904, 46165046685 and 46306183250). Each was a fresh Library, one press of Media's rail row and a 15 s wait that ended on `#library-media-type-filter`. TASK-42422's guard (a queued or running recompose) did not apply: the canvas had finished repainting. The Media canvas draws its toolbar while the first page is loading. Between that repaint and the page result, an entry attempt found the toolbar live, no row, nothing queued and nothing running, so `_focus_library_list_entry` took the empty-list branch and landed on `type:`. That landing is not a row, so its `DescendantFocus` disarmed the entry. When the rows arrived, the page result's `#library-media-row-0` follow-up gave way to the focused control's own identity (focus inside the canvas wins), and focus stayed on `type:`. A real click and a real Enter on the rail row end the same way on dev when the page is 0.6 s late. Three other readers already told "no rows yet" from "empty": `_library_focus_channel_owns_this_window` for Media (TASK-40293), the entry itself for Notes (TASK-41129) and for Skills. The entry's Media branch did not.

**Forcing it.** Delaying the first page by a fixed 0.3 s failed only 3 of the 5 Media-shaped nodes. In one that passed, the page returned 1.5 ms after the landing, before the landing's `DescendantFocus` had reached the screen: the repaint pruned `type:`, Textual's reset parked focus on a grip, and TASK-42473's rule kept the entry armed, so it landed on row 0 after all. Holding the page until the entry had been disarmed failed 5 of 5. Unforced, one of those nodes (`[tab-media]`) failed once with CI's own text in a serial run of the file on unchanged product code (dev 6d60c2b7b1, a quiet machine), and the same run with the fix passed 31 of 31.

**What to do.**
- "Is this list empty?" is a question for the loader's state (`loading`, a settled result), not for `query(row_class)`. A canvas that draws its toolbar while it loads looks empty to the DOM.
- When two readers answer the same question (here the screen-level focus seam and the entry channel), teach both the new case. Search for the other reader before closing the task.
- That search has to start from the helper that answers "what does an empty list land on", not only from the row query. A review on 2026-12-04 found a reader my search for `query(row_class)` had missed: `LibraryNavigationController._land_route_entry`, run by the resume re-check 2.1 s after a modal closes, calls `_library_media_empty_list_fallback_target` and lands `type:` over a Media list that is still loading (one run each side with the page 3.2 s late: `type:` with and without the change). It is recorded in the task and not changed.
- A wait copied from a sibling needs the sibling's other half. The first version of the fix waited inside the 2 s entry window and left the landing after the window to the page result's own `#library-media-row-0` request. That works for a page with rows. An empty or failed page has no row 0, so a first page slower than the window ended with nothing focused: the review measured 12 of 12 (real click and Enter, page 2.3 s late), where the code before the fix had ended on `type:`. Notes pairs its wait with a landing when the window closes (TASK-41129); this branch's Media wait had none. The fix arms the entry again when a late page settles with no row and nothing holding focus, as the Media controller already does after a bulk delete or an undo. (dev then merged its own wait, TASK-43743, which does land at the window's close and keeps waiting up to about 10 s; on that base the re-arm covers a page later than that, and a page after a key that ended the entry without moving focus.)
- Test a window with the product's own length at least once. The first test set the entry window to 10 s so a loaded machine could not close it while the page was held, and so no committed test ever let the real window close. The case above was plan step 4 ("a page that arrives after the window has closed") and had been checked by hand for rows only.
- "Nothing holds focus" has to leave out what the user chose. A pane grip is where Textual's reset parks focus after a repaint removes the focused control, and it is also something a user can click. The repair first counted any focused grip as nowhere, so a late page with no row pulled focus off a grip the user had clicked during the load (review pass 2: 4 of 4, where the code before the repair kept it), against the rule TASK-42473 pinned. The screen already records the user's own target (`_library_input_focus`), and two other seams use it for exactly this (`_arm_library_list_entry_focus`, `_land_content_focus_if_unfocused`). My first correction read that record from the Media controller and failed the controller's host rule (`test_media_controller_takes_a_typed_host_instead_of_the_screen`): the controller may read the screen only through its host members and named accessors. The repair now leaves any focused grip alone, which needs no such read; no run had reached a parked grip at that point. Before writing a new "is focus stranded" test, search for how the code already tells parked from chosen, and for what the module is allowed to read.
- A size ratchet can live in more than one test file. `library_media_controller.py` has its row in `Tests/Architecture/test_library_modules_size_ratchet.py`, not in `test_module_size_ratchet.py` or `test_screen_size_ratchet.py`. I wrote that the file had no size row, and the reviewer missed it too, until a run of the whole `Tests/Architecture` directory failed it. After changing a product file, grep `Tests/Architecture` for its path. That file's own rule is that the row moves in the same commit as the lines.
- A single unarmed attempt is not a landing. The first repair called the entry once from the page result's follow-up. An entry attempt that finds its target under a queued or running repaint returns without landing, and only an armed entry retries. A test that made one such unarmed call right after the loading repaint ended with nothing focused in 1 of its 2 runs here (which repaint it met was not traced). So the repair arms the entry instead. (That test was removed when the branch was reworked onto dev's TASK-43743, which answers an unarmed call during a load with nothing.)
- To force a "the result arrives late" order, hold the result until the state you need has happened (here, the entry disarmed), not for a fixed time. A fixed delay can end inside the race's own window and pass.
- A wait that keeps a retry tick alive runs the entry once more after it lands. `Screen.set_focus` returns at once for the widget that already holds focus and posts no focus event, so a one-shot mark set before that write (`_library_notes_programmatic_focus_target`) is never consumed. On dev 3fd4756b9f, with only the wait added, the first row kept that mark past the window in 4 of 12 runs with the page 0.5 s late, and the user's next move onto the row would have read as the system's. Set such a mark only for a write that will post an event. Dev gained exactly that guard on 2026-11-30 (1656854919, PR #3423) while this task was open; with it, 0 of 12. Before adding a wait to a retried step, list what the step sets that only an event clears.
- A change in when a flag clears moves every test that waits on that flag. Two `Tests/UI/test_library_shell.py` tests start a first Media page (one held, one failing at once), wait for the list entry to stop waiting, then press a canvas button from code. The entry used to stop early, by landing on `type:`; with the wait it stops when its 2 s window closes, and the tests' next step then ran while the canvas was repainting. `test_library_media_complete_facets_commit_during_initial_recovery[error-*]` failed 9 of 80 runs with the wait and 0 of 80 without it. A probe on `Button.press` showed why: all 5 failures in 96 further runs pressed an opener with `_pruning=True`, and none of the 91 passes did; without the wait, 0 of 48 presses did. Their pre-press wait only checked that the selector matched, which the instance being removed still does. A code-driven `press()` needs the repaint finished first (`_recompose_required`, `recompose_in_flight` and `has_pending_recompose_callback` all false, and exactly one match); with that, 0 of 192 and 0 of 96. It happened a second time on 2026-12-04, when dev's own fix (TASK-43743) kept a loading Media entry armed for up to about 10 s past its window: the same test's wait on that flag then took 15 s or more per call and ran out of its 15 s on a loaded host (33 of its 240 runs on dev at four processes; with dev's wait cut to four ticks in the test, 0 of 120). So after a rebase onto someone else's change to the same flag, time the tests that wait on it again.
- Before writing where CI runs a test file, read the lane's selector. I wrote in the pull request that the UI Fast Lane runs `Tests/UI/test_library_shell.py`. It is in `HEAVY_TEST_FILES` (`scripts/ci/tier_policy.py`): no pull request lane runs it, and with `CI_TIERED_ENABLED` set its job runs only in the nightly dispatch on dev. The two tests changed there had no Linux run before merge, and the description said otherwise until the reviewer and the run's own job list showed it.
- A read taken after `await asyncio.sleep(...)` right after a code-driven `button.press()` can run before the press's own handler: an exploration row read "not armed" 0.35 s after the press on both trees, and the trace showed the arm came later. Pump first (`pilot.pause()`), or wait on the state.

## Where focus sits does not say whether the user moved it: the pressed rail row keeps focus on one route and loses it on another (TASK-43528, 2026-12-03)

**Incident.** A Media page result applied the rail press's own first-row request (`#library-media-row-0`) whenever focus was outside the Media canvas. A user who clicked the rail's search box or pressed Tab while the page loaded was pulled to the first row when the rows arrived: 3 of 3 held-page tests red on TASK-43527's branch, and Back from a deep-linked item did the same. The precedent in the same controller, `_land_library_media_emptied_page`, leaves alone any focus outside Media's panes. A held-page probe (62 runs on unchanged code, varying the press, the user's move, the start and the entry window) showed why that rule could not be copied:
- From a fresh Library the rail press repaints the rail. The pressed row is removed and nothing holds focus while the page loads, after a code press, a real click and a real Enter alike.
- From Notes the same real click or Enter leaves focus on the pressed rail row (13 of 13 runs), and a page that arrives after the 2 s entry window lands on the first row from there (3 of 3 runs the user left alone). On Back from a deep-linked item focus sits on `#nav-home`, and the late page lands from there too.

So "focus is on a live control outside Media's panes" is true for a search box the user clicked and for a visit nobody touched. A location-only mutant passed every fresh-Library test and failed only the pin that starts from Notes. Textual gives a second reason: `Screen._reset_focus` moves focus to the previous control in the focus chain when the focused one is removed, so focus can be "somewhere else now" with no user at all.

**What held.** The request is withdrawn by the user's own input, recorded where it happens: the screen's real-input funnel (`_withdraw_library_notes_pending_focus_handoffs`: keys, mouse, wheel, the priority focus actions, suspend) and, for a click, `get_focusable_widget_at`. A withdrawn request still lands when nothing holds focus, and when only a pane grip does that no click or Tab chose.

**A first cut that kept any live control.** It would have left focus on a grip Textual had parked it on, where the old code landed the row. No run showed it: it was found while reading a load-round failure that unchanged code has too (a resident-Media case ending on the Library grip). TASK-41600's first cut for Notes made the same mistake ("kept any grip"). The landing now counts a grip as held only when it is the control the user's click or Tab chose (`_library_input_focus`), behind one host member, `library_focus_is_held`.

**What to do.**
- Before copying a "leave alone focus held outside X" rule to a landing that the user's own press asked for, find out where that press leaves focus on every route into it. Probe at least one start that repaints the pressed control and one that does not.
- A click's `on_mouse_down` reached the screen 31 to 47 ms after Textual had moved focus for it (three traces; the loop clock here ticks every 15.6 ms). `Screen._forward_event` focuses first and the event bubbles afterwards, so a withdrawal made only in `on_mouse_down` is late. `get_focusable_widget_at` runs before the focus write.
- Give each withdrawal site its own pin. Tab reaches only the funnel. A click whose `on_mouse_down` is kept from the screen until the page has landed reaches only the click site. A plain click is caught by either: each single-site mutant failed exactly its own case.
- `pilot.click` on a control whose container is mid-repaint clicks the screen's origin. The search box had no region yet, and the click landed on `#nav-home` in 2 probe runs. Wait until the widget under the box's own centre is the box, and assert the value `pilot.click` returns.
- A Tab from a control picked out of `focus_chain` is not a fixed gesture. The first "Tab onto a pane grip" case started from the control before the Library grip; a rail control mounted in between and the Tab landed on it (1 failure in a run at six workers, none in 13 runs at two and four processes). A second version started from the Media canvas's last stop: the focus write itself repainted the canvas, and 3 of 4 Tabs started from nothing.
- A pane grip sits at its pane's edge, so it moves when the pane gets its width. The Library grip was laid out at x=2 and moved to x=38 once the reader layout resolved, which in 2 of 4 traced runs was 0.11 s after the Media canvas had settled in its loading state. A real click aimed in between missed the grip in 2 of 12 runs, and a bare mouse press in 2 of 6. With a wait for the rail's own search box to be hittable first, the click hit 8 of 8.
- One identity can carry two meanings at one seam. With focus on the first row, the Media sync rewrites any request's identity to `#library-media-row-0` in order to restore that row after the repaint. The guard was keyed on the identity, so it caught the restore too, and after any input it would have skipped it whenever Textual's reset had left focus on a control other than a grip. It was found by reading the follow-up after it was merged with TASK-43527's review round, not by a run: at 170x48 the reset lands on the Library grip. Before guarding a branch on a value, list every path that can produce that value.
- A write added to the input funnel reaches every stand-in screen that a test hands to one of the funnel's callers. A search for the funnel's own name found two such tests. Four more nodes reach it through `getattr(LibraryScreen, site)` for the two focus actions and the two wheel handlers; they failed with the change in 2 of 2 runs and passed without it, and only the covering run over 73 files showed them. Search for every caller of a function before adding a write to it, and run the files that name those callers.
- A fix that lands on dev in the same seam can change what a hand-driven step of a test means, with no textual conflict to say so. On 2026-12-04 dev merged TASK-43743: `_expire_library_list_entry_focus()` no longer ends a fresh Media visit's entry while its page loads, it keeps the entry armed one tick at a time for about 10 s. This branch's rebase over it conflicted in one size-ratchet row. The `fresh` pin closed the window with that call and then expected the entry to be over; on the rebased tree it failed 1 of 1 on "The entry window never closed". The call the entry's last tick makes is `_expire_library_list_entry_focus(loading_retries=0)`. After a rebase over a change to a function a test calls by hand, run the branch's own test file before reading the clean merge as agreement.

## A follow-up that may have nothing left to do must not replace one that will act (TASK-45086, 2026-12-04)

**Incident.** Three resident-Media cases of `test_each_library_switch_lands_on_its_first_row_never_a_grip` ended on the Library pane grip now and then (5 to 14 runs in 144 at four pytest processes, measured by TASK-43528; about 8 % at six, by TASK-43527). Twelve saved histories showed the order of events but not what dropped the restore. A probe that named every follow-up queued on the Media canvas, and what each one replaced, showed it in 3 of 3 forced runs:
- A return visit focuses the retained first row. The page result's sync queues the restore of that row (`_media_restore('#library-media-row-0', focus_first_row_or_arm_entry)`) and repaints. The repaint removes the row, and Textual's reset parks focus on the grip.
- The facet result's sync runs before the grip's focus event reaches the screen. The entry is still armed, so the sync passes the entry's re-request (`focus_pending_entry`) as an explicit `then`, and `queue_after_recompose` puts it in place of the restore.
- The grip's event then disarms the entry: a row had landed, so by TASK-42473's rule this is no reset to wait out, and repaints restore focus by identity from then on. The re-request is tied to the entry's generation, so it does nothing when it runs. The restore it replaced was the only thing that would have acted.

The same sync already queued the entry's re-request a second time as a default (`_re_request_armed_list_entry_focus`, TASK-21242), which runs ahead of a pending follow-up and leaves it in place. Only the copy passed as `then` replaced. `_sync_library_canvas` now takes `then_composes`, and the Media browse sync sets it for the armed entry's re-request. In alternating rounds at four and six processes the three cases then failed 21 of 432 runs on unchanged code and 0 of 432 with the change, and all 11 failures recorded on unchanged code with the event plugin held the replacement. TASK-42422's notes had named this replacement in one clause ("unless a later Media sync queued its own follow-up, which `queue_after_recompose` lets replace it") and fixed the entry side only.

**What to do.**
- Before passing a follow-up as an explicit `then`, ask whether it can find nothing to do by the time it runs (a generation that a disarm supersedes, a flag an event clears). If it can, it must join the follow-up already queued, not replace it: `queue_default_after_recompose`, or `then_composes=True` through `_sync_library_canvas`. A follow-up that always acts (a control the action names) may still replace.
- When a trace ends with "nothing put focus back", record the queue, not only the focus writes. A wrapper on `queue_after_recompose` that names the new follow-up and says whether it carries the old one (in a default or closure cell) or replaces it settled in one run what twelve event histories had left as a reading of the code.
- To force "a worker's result lands between Textual's reset and the focus event it posts", hold the result's sync and run it with `loop.call_soon` from a wrapper around the screen's `_reset_focus`. The reset's `Focus` event goes to the grip and its `DescendantFocus` bubbles to the screen one queue hop per ancestor, so the next loop pass comes first: the probe saw the sync 2 to 5 ms after the reset and the screen's handler 2 to 3 ms after that, 6 of 6. Assert the state at the held sync (entry armed, focus on a grip, canvas repainting) so a changed hop order fails the test instead of passing it.
- Tell the facet result's sync from the request's by its caller (`sys._getframe(1).f_code.co_name == "_load_facets"`): both call the same `_sync(None)`, and only the result's is the late one.
- A guard flag asserted at the end of a new test can catch a different leak. `assert not screen._library_notes_restoring_focus` failed once in a node that never armed the entry: a first Media visit had left the flag set. Forced (the page result applied in the loop pass after the facet result's sync), it stays set in 6 of 6 runs with this change and 5 of 6 without: the page result's explicit follow-up replaces the entry's re-request, which is the only thing that clears the flag. Real input clears it (`_mark_library_notes_user_interaction`, TASK-32171): in all 12 runs that left it set, a Down key then moved to the second row, selected it and cleared the flag, so no user-visible effect was found. Code-driven focus in a test would still read as programmatic until then (not run). Not changed here. Assert such a flag only where the test itself has run the code that clears it.
- A fix that stops dropping a follow-up makes a landing that used to vanish arrive, sometimes late, and a test that clears focus to set up its precondition then meets it. On 2026-12-06 CI failed pull request 4003 on the every-route resume walk (`_clear_focus`: "a parked restore re-landed focus on 'library-prompts-sort'"). A probe counting Media syncs that ask to compose found none in that group, so this change was not the cause there: the walk had cleared focus while Prompts' page load was still running (in other runs, Notes' trash load). In the group that visits Media, though, the walk failed 3 of 12 with the change and 0 of 12 without: the rail press's owed first-row landing, which the dropped follow-up used to swallow, now landed Import on the empty page after the clear. A snapshot of what was in flight at each clear (unfinished workers, canvases holding a follow-up, the armed entry) named what to wait for. The walk now waits until none is left, and failed 0 of 92 runs against 5 of 90 for the old walk in alternating rounds. Before a test clears focus to set up a precondition, wait for the route's loads and queued follow-ups. After a fix that keeps a follow-up alive, run the tests that clear focus near it.

## Waiting for `app.focused` does not wait for the container's focus handler (TASK-42462, 2026-11-24)

**Incident.** Eight Inspector recovery tests in `Tests/UI/test_console_inspector_navigation.py` focused a control, waited until `pilot.app.focused is control`, then removed it and waited for the rail to recover focus. On base, four of them failed 2 to 6 times in 7 whole-file runs at load 37-80, and a fifth failed 3 times in 6 runs once the rest of the file was fixed. `Screen.set_focus` sets `app.focused` at once, but the rail records the section's focus history in `on_descendant_focus`, a message that reaches it some hops later. Removed first, the control left the rail no history: a probe saw focus stay on Textual's fallback (another section's button) with no recovery incident in 5 of 12 runs. Holding the rail's handler 0.3 s (a class-level async wrapper) made 8 of their 9 cases fail. The file's one test that waited on the rail's own record (`_section_focus_history[...]`) passed under the same delay.

**What to do.** When a test's next step depends on what a container's `on_descendant_focus` does (history, a scroll-owner class, a footer cue), wait for that effect, not for `app.focused`. To prove the race, wrap the handler at class level with an `await asyncio.sleep(...)` before the original: Textual looks handlers up in `cls.__dict__` on every dispatch, so a monkeypatched class attribute is used.

## A rebuild after the app stopped mounts children that never start, so the next rebuild raises DuplicateIds (TASK-39072.1, 2026-12-11)

**Incident.** `Tests/UI/test_console_workspace_lifecycle.py` failed in 2 of 10 whole-file runs on dev with `DuplicateIds: 'console-active-workspace'` from `ConsoleWorkspaceContextTray.recompose`, and was filed as two overlapping recomposes. They cannot overlap: `refresh(recompose=True)` queues `_check_recompose` with `call_next` on the widget's own pump, which runs one at a time, and no Console code calls the tray's `recompose()` directly. A trace of the tray's refresh, `_check_recompose`, recompose entry and exit, and the node already holding the id at the raise showed the real order. `run_test` teardown calls `App._shutdown` directly, which sets `_running = False` but not `_exit`. `_close_all` then prunes the top screen (the archive receipt) and awaits it, while the Console screen under it keeps running its queued rebuilds. `App._register` starts no message pump once the app has stopped (`_start_messages` marks the widget closed instead), so the first rebuild left children with no task and `_closed` True. The next rebuild's `remove()` posted `Prune` to them, which a closed pump refuses, waited on no task, and returned with them still attached; its mount raised on the first id. A modal whose `on_unmount` syncs the tray twice reproduces it every time (`Tests/UI/test_console_workspace_tray_shutdown_rebuild.py`).

**What to do.**
- A `DuplicateIds` from a widget's own recompose where the old node has `_task` None and `_closed` True means a rebuild ran after the app stopped. Print `app.is_running`, `app._exit` and the old node's `_task` and `_closed` at the raise before looking for a race.
- The shipped app does not reach this window: `App.exit()` and `TldwCli._shutdown` set `_exit` first, after which `is_attached` is False for every node and Textual's own `recompose` returns. A plain `App` test host stopped by `run_test` has no such fence, so a teardown-only error there can be harness-only. Check which before calling it user-visible.
- A widget that rebuilds from background syncs should not rebuild once `self.app.is_running` is False; the tray's `recompose` now returns early then.

## A selection made before `is_mounted` turns true is never announced by an `is_mounted`-gated watcher (TASK-46630, 2026-12-16)

**Incident.** The Watchlists Inspector's selector-saving tests failed now and then with the source they had just selected never reaching the Inspector. A trace showed the Sources pane already held the first source before the test selected it, while the screen's `selected_source` and the Inspector's entity stayed `None`; selecting the same row again changed nothing, so the test waited forever. `SourcesPane.compose()` picks the first visible row on arrival, and `watch_selected_source` posts `SourceSelected` only `if self.is_mounted`. Textual sets `_is_mounted` in the `finally` of `MessagePump._pre_process`, after the Compose and Mount dispatches, so a row picked in either is silently not posted. Two paths reach it:
- A pane built with its rows already loaded picks the row in its first compose.
- Rows that land while the pane's end-of-Compose flush is running. The screen's loader sets `sources`, a `recompose=True` reactive, which queues `_check_recompose` with `call_next`. `_flush_next_callbacks` copies the queue before running it, so a request made while the flush awaits (a recompose it started is removing and mounting children) waits for the next flush: the one at the end of the Mount dispatch, after every `on_mount` handler and still before `_is_mounted`. Rows that land earlier, while the Compose dispatch mounts its children, recompose in the end-of-Compose flush, before any `on_mount`. The Mount dispatch itself never awaits here, so the loader cannot land inside it. An `on_mount` that announced the first case missed this one: 5 of 30 loaded runs still failed, and `test_an_arrival_selection_made_while_mounting_is_still_announced` (a subclass whose `on_mount` sets `sources`, which reaches the same end-of-Mount flush) fails against it every time.

Queuing the announcement with `call_later` at the point the row is picked fixes both: the `Callback` message is handled in `_process_messages_loop`, which starts only after `_pre_process` returns. The callback re-checks that the row is still selected.

A second wait in the same tests was too short: `InspectorPane.selected_entity` is `recompose=True`, so after it changes there is a gap before the rebuild runs. An absence check (`not inspector.query("#inspector-noise-selectors")`) made after one `pilot.pause()` failed 2 in 45 loaded runs while the old subject's widgets were still mounted; the trace showed the right entity everywhere and the check came true 0.14 s later.

**What to do.**
- A watcher that posts only when mounted drops any change made during compose or mount, including one made by a recompose that Textual runs in the end-of-Mount flush. If such a change must reach a parent, queue it with `call_later`; `on_mount` is not late enough.
- After changing a `recompose=True` reactive, wait for the rebuilt widgets, not for the reactive: a widget only the new subject renders (its title, say), with every widget in the container mounted. A fresh widget alone is not enough, since other reactives rebuild the container too. Then check for absent ones.
