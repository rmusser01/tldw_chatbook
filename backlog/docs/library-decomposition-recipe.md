# Library screen decomposition — the recipe

Source documents (read these first; this doc assembles their operative
rules into one checklist-shaped reference for whoever runs the next
subsystem series):

- Plan: `Docs/superpowers/plans/2026-09-01-library-decomposition-foundation.md`
- Spec: `Docs/superpowers/specs/2026-09-01-library-screen-decomposition-design.md`
- Parent doctrine: `Docs/superpowers/specs/2026-08-02-screen-decomposition-design.md`
  (approved rev 3) and `DESIGN.md` §7 — the One Rule, the One Home Rule
  (`UI/Library_Modules/`), the Six Migration Rules, and the dependency-naming
  canon this doc cites by example below.

Everything here is Library-specific application of that doctrine, not a
restatement of it.

> **STATUS (2026-09-08): the extraction program is COMPLETE.** All nine
> subsystems landed across eight waves; `library_screen.py` carries no
> generated flat-state shim block for any subsystem. **§25 is the program
> close** — the eight-wave trajectory, the landed architecture, the three
> reusable catalogues, and the phase-C handoff. **§26 is the phase-C MEDIA
> graduation close** (2026-09-09) — the founding click-freeze, before and
> after, for the first subsystem to graduate; read it if you are here to
> graduate the next subsystem. **§27 is the later media BODY-move series**
> (TASK-36952.3, 2026-11-18), which is not §22's wave-7 extraction; read it
> if you are here to take Notes or Prompts bodies off the screen.
> If you are here to start a phase-C graduation,
> read §25's handoff and §26 first; if you are here to run a decomposition on
> some other screen, read §3 (six census spellings, the bypass catalogue),
> §7 (the four-rung disposition ladder) and §24 (evidence discipline), which
> are the parts that generalise.

## 1. The per-subsystem PR series

Each subsystem below (see §8) ships as a small series of pure-move PRs,
always in this order. *(The plan's original enumeration said "eleven"; as
landed it is NINE — search and RAG proved to be one combined series after
wave-2's entanglement gate, and the "final shell pass" row is not an
extraction series. §25 has the as-landed inventory.)*

1. **State PR** — a `Library<Subsystem>State` dataclass in
   `UI/Library_Modules/library_<subsystem>_state.py` holding every field the
   subsystem exclusively owns, moved verbatim (identical defaults; computed
   defaults become constructor arguments so `__init__` evaluation order is
   preserved). The screen keeps every original attribute name alive as a
   generated getter/setter `@property` shim, between sentinel comments,
   pointing at `self._<subsystem>_state.<field>`.
2. **Controller PR(s)** — one controller per PR (Six Migration Rules, rule
   1; never batch two subsystems, never batch two controllers of the same
   subsystem into one PR). Each controller owns a cluster of the subsystem's
   moved methods under their original names; the screen keeps one-line
   delegators for every externally-referenced name (`@on` handlers,
   `action_*`, anything a test reaches directly).
3. **Cleanup PR** — the one PR type allowed to edit tests. Deletes the
   sentinel-wrapped shim block, retargets remaining screen-side references
   to the state object directly, deletes delegators nothing external still
   reaches (prove deadness with `grep -rn "<delegator>" Tests/ tldw_chatbook/`
   per delegator before deleting it), retargets test attribute paths and
   patch targets with **assertions kept byte-for-byte**, and lowers the
   `_BUDGETS` ratchet row (§6) to the post-cleanup measurement.

### The byte-for-byte canon

Moved method bodies are **never edited** — not even to retarget a call or an
attribute. Every name a moved body references that is not the controller's
own state is rebound in the constructor, under the *same name* the body
already used, so the body reads identically before and after the move. Two
binding kinds only (a third kind — "reach through `screen` because the
target has no controller of its own yet" — is retired, not available to
this plan):

1. **Framework services** (`run_worker`, `post_message`, `set_timer`,
   `set_interval`, `is_mounted`, `call_after_refresh`, …) are live-read from
   the screen via `@property` on every access — never snapshotted. A value
   captured once at construction goes stale the instant a test replaces the
   attribute on the screen instance afterward.
2. **Everything else** the body depends on that is not its own state is a
   **named constructor dependency** — a controller's dependencies are its
   signature, discoverable by reading the constructor, not by reading every
   `@property` on the class. Each is a callable the *caller* (the screen)
   constructs to close over the screen's own attribute lookup at *call*
   time, not at construction time — this is exactly why a monkeypatched
   name keeps working after the move: the lambda re-reads `self.<name>`
   (or the successor controller) on every invocation.

The canonical worked example is `ConsoleDictationController.__init__`
(`tldw_chatbook/UI/Console_Modules/dictation.py:659`), whose own docstring
states this rule in the words above. Read it before writing the first
Library controller constructor — every Library controller's constructor
should be recognizable as the same shape.

## 2. Field ownership — the authoritative script, and the ≥2-subsystems rule

**Do not hand-list which fields belong to a subsystem.** Compute exclusive
ownership mechanically, per subsystem, with this script (verbatim from the
plan's Task 6 Step 1 — swap the `conv_fields`/`OTHER_SUBSYSTEM` prefixes for
the subsystem in hand):

```python
.venv/bin/python - <<'PY'
import ast
from collections import defaultdict
src = open("tldw_chatbook/UI/Screens/library_screen.py").read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "LibraryScreen")
methods = [m for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
def attrs(m, store_only=False):
    for node in ast.walk(m):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
            if not store_only or isinstance(node.ctx, ast.Store): yield node.attr
init = next(m for m in methods if m.name == "__init__")
fields = set(attrs(init, store_only=True))
conv_fields = {f for f in fields if f.startswith(("_library_conversation", "_conversation"))}
OTHER_SUBSYSTEM = ("_library_notes","_library_media","_library_prompt","_library_skill","_library_ingest","_library_export","_library_collections","_library_rag")
for f in sorted(conv_fields):
    users = [m.name for m in methods if m.name != "__init__" and f in set(attrs(m))]
    non_conv = [u for u in users if "conversation" not in u]
    tagged = [f"{u} ({next((p.lstrip('_') for p in OTHER_SUBSYSTEM if p in u), 'shell/plumbing')})" for u in non_conv]
    print(f"{f}: non-conversation users={tagged or 'NONE'}")
PY
```

Classification of the output:

- `NONE` → moves into the subsystem's state object.
- Non-subsystem users that are **shell/plumbing methods** (rail switch,
  snapshot apply, shell-state build) → still moves; shims keep them working
  and that subsystem's cleanup PR retargets them.
- Non-subsystem users belonging to **another subsystem** (name matches
  another subsystem's prefix) → **stays on the screen as shared shell
  state**, accessed via a named dependency callable, never forced into a
  subsystem state object. Record each such decision in this doc's
  per-subsystem table entry when that subsystem's series lands.

**The ≥2-subsystems rule:** a field referenced by two or more subsystems is
shared shell state by definition and is never moved by an extraction PR.
Known examples from the spec: `_library_selected_row_id` (226 refs),
`_library_lifecycle` (83), `_library_snapshot_state_generation` (35),
`_pending_library_source_open` (29).

**The read/write refinement, and it is load-bearing — the rule above is
about WRITERS.** Read as an unqualified ban on cross-referenced fields, the
sentence would have blocked media's own `view`, the prompts series'
`_library_prompts_mutation_in_flight`, and all twelve of the notes series'
cross-tagged fields — and the first two moved, three and two waves ago
respectively, and are load-bearing precedents today. What four waves have
actually applied, and what wave 8 made explicit rather than leaving to be
re-derived from precedent, is:

> **An other-subsystem-named WRITER blocks a move; an other-subsystem-named
> READ is a route guard and does not.**

A reader is asking "is the Library currently showing notes?" before it acts
— a question, answered through the shim or (after cleanup) through the
dotted path, with no ownership claim attached. A writer is a second owner,
and two owners is the condition the ≥2-subsystems rule exists to catch. Per
subsystem, state the split with the field names, not just the counts: the
notes series' own decision was **12 cross-tagged → 2 BLOCKED / 10 MOVE**,
the two blocked being `_library_notes_programmatic_focus_target` and
`_library_notes_restoring_focus` (the only two with a media-named writer);
the other ten were read-only from media and moved. Media's own wave-7
decision was 1 BLOCKED (`_library_pending_list_entry_media_return`, a member
of a four-field shell family whose writers span Media/Notes/Prompts/Skills
— when a blocked field belongs to a FAMILY, the family stays screen-owned
whole, or the next wave will move its twin alone and split an invariant
across two objects).

## 3. Monkeypatch-name routing — do not move a patched name until cleanup

**Any name a test monkeypatches on `LibraryScreen` keeps its whole call
graph routed through the screen** until that subsystem's cleanup PR
retargets the tests. This prevents the "monkeypatch bypass breaks tests
inside a pure move" failure: a moved internal call silently starts
resolving free names through its *new* module's globals instead of the
screen's, so a test's `monkeypatch.setattr(LibraryScreen, "<name>", ...)`
stops reaching the call it used to intercept.

**Write the GOVERNING rule into every exclusion's justification, never a
stronger condition you have not checked per name.** The rule above is the
conservative one — *patched, therefore screen-routed* — and it needs no
demonstration that any particular mover would actually bypass the patch.
It is tempting to justify the class with the sharper-sounding "a mover
calls it, so the patch is bypassable", and the media series' controller
docstring shipped a draft that did exactly that for all 16 of its
instance-attribute-monkeypatch exclusions. A caller map re-derived at the
parent tree showed it was true for **9** and FALSE for **7** — every
in-cluster caller of those 7 is itself excluded, so nothing a moved body
does can reach past their patches today. **The exclusion set was correct;
only the stated reason was wrong** — and a wrong reason is worse than a
thin one, because the next series inherits it as precedent and re-derives
the wrong test. The corrected docstring states the governing rule AND the
9/7 split, which is also what makes the 7 legible as future MOVE
candidates (see §22 for their re-evaluation, and for why "movable once the
fixtures retarget" is not a prediction that a cleanup PR will make it so).
The general form: **an exclusion's justification is a claim, and it is held
to the same evidence standard as a test-passing claim; if you assert the
narrow condition, verify it name by name, otherwise cite the broad rule
that actually governs.**

**The known list is four names, not three** (PR 0a's execution corrected
the plan's draft "trio" framing once the tests were actually read):
`_list_local_source_snapshot`, `_refresh_local_source_snapshot`,
`_apply_local_source_snapshot`, `_refresh_library_note_detail`. These stay
screen-routed for the reason the spec gives — the trio (plus the note-detail
refresh) is shared shell infrastructure feeding notes+media+conversations
counts, has dozens of internal call sites, and is monkeypatched directly
across `Tests/UI/test_library_entry_compose_once.py`,
`Tests/UI/test_library_prompts_canvas.py`, and `Tests/UI/test_library_shell.py`.

**A second, distinct failure mode surfaced by PR 0a: module-globals
coupling.** `_INGEST_OPTIONS_CACHE_ATTR`, `_read_library_ingest_options_from_config`,
and `_library_ingest_options_for` are module-level `FunctionDef`s that read
each other via Python's ordinary free-variable resolution — which binds to
the *defining* module's `__globals__`, fixed at definition time, not to
wherever the function is later re-exported. `_library_ingest_options_for`
internally calls `_read_library_ingest_options_from_config`; several tests
(`Tests/UI/test_library_ingest_options_cache.py`,
`Tests/UI/test_library_screen.py::test_load_ingest_options_from_config`, the
three `test_task_33*_options_round_trip_persisted_config` tests) patch
`get_cli_setting` / `_read_library_ingest_options_from_config` **on the
`library_screen` module object**. While both functions live in
`library_screen.py` the patch reaches the internal call; move only
`_library_ingest_options_for` (or move both to a *different* module and
leave a bare re-export) and the internal call keeps resolving the free name
through its own module's globals — the patch is silently bypassed and 5
tests fail deterministically. The fix is not a shim: both functions had to
stay together, in `library_screen.py`, permanently (see
`tldw_chatbook/UI/Screens/library_screen.py:755` and
`tldw_chatbook/UI/Library_Modules/screen_helpers.py`'s module docstring for
the full trace).

**The general rule this generalizes to:** before moving any function (not
just a method — this bit module-level `FunctionDef`s, which the per-method
"@on stays, everything else can move" mental model does not cover), `grep
-rn "<name>" Tests/` for direct monkeypatching of it or of any name it
reads from module globals. A hit on either means: keep the whole
call-graph on its current module until that surface's cleanup PR proves the
patches have been retargeted.

**Three more bypass shapes, found by the conversations exemplar (§11 has
the full incident write-ups): unbound fake-`self` calls, an instance-
attribute monkeypatch on a real object, and — the one that isn't a test at
all — a shared helper resolving a subsystem's attribute name at RUNTIME
via `getattr(screen, f"...")`/a dict-of-name-strings. None of these are
"monkeypatching a name" in the literal sense this section's `grep`
recommends, so that grep alone will not find them. §11's per-shape fix
recipe (leave the method real, retarget the fixture to match, or route the
dynamic lookup through `operator.attrgetter`) is the accommodation for
each.**

**One more shape, and its exception to "defer to cleanup": a hardcoded-
file-path census, not a monkeypatch bypass, ships red.** A test that
AST-walks a specific source file by path (e.g. `library_screen.py`) for a
call/name it expects to still live there is not a monkeypatch-routing
hazard in the sense above — it does not silently pass while checking
nothing, it goes loudly RED the moment the move lands, because the census
over the old file now finds zero matches. That distinction matters for
timing: every other bypass shape in this section is deliberately left for
the subsystem's cleanup PR to retarget, because until then the test still
*passes* (just without exercising what it thinks it does). A path-census
guard has no such grace period — it is red at the very commit boundary
that moves the code, so the no-red-ships precedence wins: retarget the
census in the SAME PR-stage that moved the code (to the new file, or to
whichever set of files best expresses the invariant), not deferred to
cleanup. Cleanup still handles the rest of that subsystem's routing work
as usual.

**A sixth bypass shape, found by the skills series (wave-4 task 2): bare
`self` used as an IDENTITY-COMPARED or SCREEN-IDENTITY argument, not
merely as an attribute-lookup receiver — and its close cousin, an
unbound-attribute escape that silently takes a `getattr` default.** Every
prior shape in this section either fails loudly (a real exception) or is
a test-only bypass safely deferred to cleanup. This shape is neither: it
is a genuine, silent, PRODUCTION behavior change a pure move introduces,
found only by running the full battery (a same-name-forwarding regex and
a byte-for-byte body diff cannot see a semantic identity bug or a
literal-string `getattr` that never resolves).

- *Identity-compared/screen-identity `self` — FIVE exclusion-worthy forms
  as of the media series (A–C skills, wave-4 task 2; D–E media, wave-7
  task 2). Skip to Form D's own paragraph for the generalized census that
  subsumes all five; the per-form detail below is why each was needed:*
  - **Form A — a framework API's own identity filter.** Textual's
    `WorkerManager.cancel_group(node, group)` filters `worker.node ==
    node` by identity. A moved body calling `self.workers.cancel_group(
    self, ...)` compares the CONTROLLER against workers actually
    registered with the SCREEN as their node (since `run_worker` always
    forwards to `self._screen.run_worker(...)`) — permanently `False`,
    silently making the cancellation a no-op. Found by reading the
    framework's own source before moving, not by a test failure.
  - **Form B — a shared shell helper's own screen-identity check.**
    `_library_screen_is_current(screen)` (`screen_helpers.py`) returns
    `screen.is_attached and screen.app.screen is screen` (since TASK-42012;
    it used to read `getattr(screen.app, "screen", screen)`). A moved body
    forwarding bare `self` makes
    this permanently `False` (`real_screen is controller` can never be
    true), silently no-opping every guarded branch. Found the hard way —
    a first draft moved four such names, the wiring/ratchet battery
    stayed green, and two real Pilot-driven UI tests (each pressing a
    real button and asserting a real DOM mount) failed, confirmed via a
    paired baseline (both pass on the pre-move tree, fail on the
    four-moved draft).
  - **Form C — the identical Form-B shape, inlined instead of routed
    through the shared helper.** `self.app.screen is self`, found the
    same way — a SECOND draft moved a method carrying this exact
    comparison inline; 8 `Tests/Skills/` tests (the wave's own
    fourth-root trap) failed, confirmed genuine via the same
    paired-baseline method.
  - **Form D — screen identity in a MEMBERSHIP test, which the `is`/`is
    not` census structurally cannot see (media series, wave-7 task 2; 4
    sites in one cluster).** `self in <widget>.ancestors` /
    `self not in <widget>.ancestors`. `Widget.ancestors` is the DOM parent
    chain up to the screen, so a moved body's `self` — the controller — is
    never a member: the guard flips to permanently `False` (or permanently
    `True` negated) and silently changes behaviour, exactly like A/B/C.
    The census that should have caught it did not, and reported a
    confident zero: Forms A–C are `ast.Compare` nodes with `Is`/`IsNot`
    operators (plus bare `self` passed as a call ARGUMENT), and this shape
    is an `ast.Compare` with `In`/`NotIn` — so a first pass over all 251
    media candidates returned **zero identity hits**. The move shipped into
    the battery and produced **19 failed / 144 passed** in the
    return-settlement cluster against a **2 failed / 161 passed** isolated
    baseline (17 branch-unique, all `AssertionError: assert
    'layout-settlement-failed' == 'exact-settled'`); after excluding the
    three carriers the same three files measure 2/161, name-for-name
    identical to the baseline.

    **The standing correction, and it is both stronger and cheaper than
    enumerating operators: census EVERY bare `self` `ast.Name` in a moved
    body that is not the receiver of an attribute access.** That form is
    exhaustive by construction — it cannot be defeated by a comparison
    operator, a call shape or a container the next framework introduces.
    Run over media's then-current mover set (the three `ancestors` methods
    still in it) it returned **10** occurrences: 3 `getattr(self,
    "<literal>")` reads, 4 `_sync_library_canvas(self, ...)` duck-typed
    forwards, and the 3 membership tests it exists to catch. Re-run over
    the final 140 movers it returns **7** — the same 3 `getattr` reads and
    4 canvas forwards, every one of them bound. **Both figures belong in
    the record**: 10 is what the census found, 7 is what survived, and
    quoting only the second makes an instrument that fired look like one
    that found nothing.

    **A corollary about how common the shape looks.** Media carries FOUR
    membership sites, not the three it had to newly exclude: the fourth,
    `_library_media_settlement_tree`, was already excluded under the
    instance-attribute-monkeypatch class, so its exclusion is
    over-determined and the "newly excluded" count understates the shape's
    real frequency by 25%. **Count the shape over ALL candidates, not over
    the methods the finding forced you to reclassify** — otherwise the next
    series reads "3 sites" and under-budgets the census.

  - **Form E — CALLBACK identity, where the method to exclude is the
    CALLER, not the callee (media series, wave-7 task 2, fix round 1;
    1 site).** `_exit_library_media_viewer` schedules its continuation as
    `self.call_next(self._apply_library_media_list_return, None)`, and
    `Tests/UI/test_screen_navigation.py:3109` asserts `continuation ==
    screen._apply_library_media_list_return` on a REAL screen. Moved,
    `self` is the controller, so the captured callback is the
    CONTROLLER's bound method and the equality fails. **Excluding the
    CALLEE does not fix it** — the controller's late-binding property
    returns the injected `lambda`, a third object again; the CALLER is
    what has to stay, so `self.<name>` resolves to a screen-bound method
    whose `__self__`/`__func__` match the assertion's own. Census: every
    cluster name referenced as a BARE attribute on any receiver (not the
    func of a call, not an assignment target) across `Tests/` — media's
    run returned 10 names, 9 already excluded on other grounds.

  All five exclude the carrying method(s) entirely (keep them
  screen-resident, full-bodied, untouched — no accommodation exists,
  unlike duck-typed attribute access, because identity can never be
  satisfied by a proxy object). Named late-binding dependencies (the
  usual binding-kind-2 shape) cover any remaining mover that calls the
  excluded method.

- *Unbound-attribute escape via `getattr(self, "<literal>", default)` —
  found by a THIRD draft's own post-landing review, not the move's own
  battery.* `getattr` with a literal string name and a default is
  invisible to the recipe's own `self.<attr>` `ast.Attribute` census (the
  name never appears as a literal `self.<name>` expression) AND produces
  no exception when unbound — it just silently returns the default,
  forever. A controller missing the corresponding framework-service
  property (here, `focused`) degrades a real behavior — permanently,
  quietly — with no red test anywhere in the standard battery, because
  `has_focus`-shaped DOM assertions can be satisfied by an UNRELATED
  Textual default-focus fallback landing on the same widget by
  coincidence (confirmed empirically: a `.has_focus`-only assertion
  passed identically whether the property existed or not). **Any future
  subsystem's controller-PR sweep should grep the WHOLE moved-body
  source for `getattr(self, "<literal-string>"` (not just `self.<attr>`
  accesses) and confirm each literal name actually resolves on the
  controller** — a repeat scan after adding a name is cheap and closes
  the whole class for that controller, per the skills series' own
  precedent (found exactly one instance, `focused`, confirmed by re-scan
  after the fix). The covering test for a finding in this class needs a
  signal PROVABLY tied to the code path (e.g. a spy on the exact
  `query_one`/method call the fix's own logic makes), not a bare DOM
  end-state assertion — the same false-negative risk (an unrelated
  framework fallback satisfying the assertion) applies to writing the
  test as it did to finding the bug.

- *A battery-found hazard shrinking the mover set legitimately amends the
  RED tuple — expected, not a smell.* When a controller-PR's own
  verification battery (not the static census) surfaces one of these
  shapes after the RED wiring commit already pinned a cluster-name tuple,
  correcting that tuple (and the accompanying "N of 127" counts) in the
  same commit that lands the fix is the expected shape of the work, not
  evidence the RED commit was wrong when it was written — the census that
  produces the RED tuple is necessarily static, and these shapes are, by
  definition, only found by running code. Re-deriving the exact final
  counts (movers, exclusions, per-category tallies) after every such
  correction — not just patching the number that changed — is what keeps
  the tuple and its own docstring narrative from drifting apart.

**A seventh bypass shape, found by the ingest series' own state PR
(wave-5 task 1) — and unlike every shape above, one a STATE PR can trigger,
not only a controller PR.** A test builds a screen via
`object.__new__(<Screen>)` or `<Screen>.__new__(<Screen>)`, skipping
`__init__` entirely, then hand-sets a flat `_library_<subsystem>_<field>`
name as a PLAIN instance attribute. This is safe before that subsystem's
state PR lands (no property exists yet, so the assignment just creates an
ordinary instance attribute) — but the instant the state PR's generated
`@property` shim exists, the SAME assignment invokes the property setter,
which reaches for `self._<subsystem>_state` to route the value into. A
bypassed-`__init__` instance never had that attribute constructed, so every
such test fails immediately: `AttributeError: '<Screen>' object has no
attribute "_<subsystem>_state"`.

This is categorically different from every prior shape in this section.
Shapes 1–6 above are all either a real exception (caught immediately, at
the point the flawed assumption fires) or a TEST-ONLY bypass that stays
silently green until a CONTROLLER-PR's own method move reaches it later —
which is exactly why the recipe defers fixing them to that subsystem's
cleanup task. This shape fails at the STATE PR itself, for every affected
test, the moment the shim installs — deferring it is not an option; the
no-red-ships rule requires fixing it in the SAME commit that installs the
shim. The fix is mechanical and minimal: one line inserted immediately
after the bypassing construction (`screen._<subsystem>_state =
<StateClass>()`), zero assertions or other lines touched. The ingest
series found 27 such sites across 6 files (`Tests/App/test_submit_library_
ingest_job.py` [5], `Tests/integration/test_library_ingest_flow.py` [2, the
`<Screen>.__new__(<Screen>)` spelling], `Tests/UI/test_library_ingest_
canvas.py` [16], `Tests/UI/test_library_ingest_inline_consent.py` [1],
`Tests/UI/test_library_ingest_retry_last.py` [1], and — the one this
series' own first sweep MISSED and a later review caught —
`Tests/UI/test_parakeet_v2_install_ui.py` [2]); a 7th file,
`Tests/UI/test_library_screen.py`, uses the identical `object.__new__`
STRING in its own docstring prose (describing a PRIOR, already-fixed
bypass, task-3022) but its actual fixture constructs a real
`LibraryScreen(MagicMock())` — a false positive, confirmed by reading the
fixture body, not the grep hit alone.

**The filter-blindness lesson this shape's own miss teaches: the census for
this shape must be a CONTENT grep across the WHOLE `Tests/` tree, never a
`-k <subsystem-name-substring>` name-based sweep.** `Tests/UI/
test_parakeet_v2_install_ui.py` touches `_library_ingest_form` directly
(two Parakeet-v2-install-result tests stage ingest form state to assert it
survives an install completion) but its own filename, its own test names,
and its own `-k` keywords contain neither "ingest" nor "library" — every
`-k "ingest and library"`/`-k "ingest"`-shaped sweep this task ran
collected ZERO tests from it, so the file was never exercised post-move
until a dedicated reviewer pass grepped by CONTENT (`object.__new__(
LibraryScreen)` OR `LibraryScreen.__new__` co-occurring with
`_library_ingest_` — or the equivalent for whichever subsystem is moving —
across every file in `Tests/`, not a keyword-filtered subset) and caught
it. **Any future subsystem's state-PR fix pass for this shape must run
that content-grep repo-wide as its OWN closing verification step**, exactly
the way this entry's own worked example does above — a name-based test
filter is a discovery aid, never a completeness proof, for a shape whose
defining characteristic is that the affected file need not mention the
subsystem's name anywhere a keyword filter would see it.

**A related, separately-recorded process lesson from the same task: an
in-place `git checkout <base-commit> -- tldw_chatbook Tests` baseline
overlay of the CURRENT worktree is interruption-unsafe for any
long-running background sweep.** This task's own first pristine-baseline
attempt used exactly that overlay; a session-usage-limit interruption's
recovery step restored the shared worktree back to `HEAD` while the
overlay's sweep was still reading files in the background, silently
invalidating every result it would have produced with no error of its own.
Redone with an isolated `git worktree add <scratch-path> <base-commit>`
plus its own `uv venv`/`pip install -e ".[dev]"` — a directory no other
recovery action in the SAME worktree can touch. See §7's own sweep-evidence
entry for this task's full before/after numbers; the standing rule this
generalizes to: **an isolated worktree, not a same-tree checkout overlay,
is the default method for any baseline comparison expected to run
unattended for more than a couple of minutes**, regardless of which
subsystem's task is running it.

**RULED at the wave-6 close: the "short foreground run" carve-out is
DROPPED, not written down. The isolated worktree is now UNCONDITIONAL for
every baseline comparison, of any length.** The rule above said "expected
to run unattended for more than a couple of minutes", and TWO tasks read
the gap in it as a licence, three times between them: wave-6 task 1
overlaid the tree for a 2m40s prompts-file baseline, and wave-6 task 2 did
it twice more (§9.3/§9.4 of its own report, ~2m20s and ~1m50s). All three
completed intact and their evidence stands — and wave-6 task 3, next in
the same series, went isolated for every one of its own paired checks
without being told to, naming the editable-finder trap as its reason. The
practice was already converging on isolation; only the written rule
lagged. But task 2 ALSO recorded that it then hit a session usage
limit mid-task — the exact interruption class that produced wave-5's
incident — and escaped losing anything only because by then its long
sweeps were already isolated. The failure mode is live in this
environment, not historical, and it is silent: an overlay clobbered
mid-run produces no error of its own, just numbers that mean nothing.

**Why DROP rather than write the carve-out down with a bound.** The wave-6
close measured what the "expensive" alternative actually costs, rather
than assuming it: a `git worktree add` of this repo (12,866 files) plus
`uv venv` plus `uv pip install -e ".[dev]"` provisions a fully usable
isolated baseline in **5 seconds end to end (3s checkout, 2s venv + install), measured at this close**, of which uv's own share is 2.2s
(1.00s resolve, 1.01s prepare, 177ms install — 101 packages, warm cache);
disk cost is 535 MB. More decisive than the absolute number: **a task
creates ONE baseline worktree and reuses it for every check it runs**, so
the MARGINAL cost of the rule after the first check is zero. The carve-out
was therefore buying nothing that needed buying. Against that, a
five-condition exception ("≤5 minutes, foreground, targeted selection,
no session-limit exposure, verified clean after") is itself a judgement
call in every task's head — and the evidence is that an unwritten version
of exactly that judgement already drifted across two consecutive tasks
without anyone flagging it. A flat rule with no exception is cheaper to
follow than a bounded one, and here it is also nearly free.

**The rule, restated with no exception:** any baseline comparison — a
whole-root sweep, a nine-file paired battery, or a single node id — runs
against an isolated `git worktree add <scratch-path> <base-commit>` with
its own `uv venv`/`uv pip install -e ".[dev]"`. Verify the isolated venv
resolves its OWN tree (`python -c "import tldw_chatbook; print(tldw_
chatbook.__file__)"` must print a path under the scratch worktree — the
editable-finder trap makes a shared venv resolve the wrong tree), create
it once per task, reuse it, and remove it at task close. `git stash -u`
and `git checkout <base> -- <paths>` are no longer baseline methods at any
duration.

**The rule creates a new hazard nobody had written down, and the wave-7
close tripped over it in the worst available way: `uv venv` builds whatever
interpreter you ask for, and "whatever you ask for" is not automatically the
branch's.** That close created its baseline with `uv venv --python 3.11`
(the project floor, and the version CLAUDE.md's own setup snippet suggests)
while the branch worktree's long-lived venv runs **3.14.2**. Both sweeps ran
to completion and looked plausible — and one of the two sweeps' six
baseline-unique failures were all parametrizations of
`Tests/Architecture/test_python_floor_syntax.py::test_detector_matches_the_
pinned_floor_verdicts`, an f-string-nesting detector whose cases parse
differently before and after PEP 701. That is a *legible* tell; the same
mismatch could just as easily have produced a plausible-looking Library
failure with no such signature. **Both baseline halves were discarded and
re-run against a rebuilt 3.14.2 venv.**

A quieter version of the same class sits underneath it: the fresh baseline
venv is also a package SUPERSET of a long-lived branch venv. Measured at the
same close, after the interpreters were matched: baseline **106** packages
vs branch **103**, the extras `html5lib`, `tinycss2` and `webencodings` —
drift the branch venv had accumulated by being old, not anything either
tree's code asked for. Its observable was a collection
`ModuleNotFoundError` on the BRANCH only, in a non-Library file
byte-identical across the wave. Resolved by re-running
`uv pip install -e ".[dev]"` in the branch worktree, after which both sides'
`uv pip list` outputs are IDENTICAL (that resync also moved the branch's own
editable `tldw-chatbook` metadata from `0.1.8.0` to `0.2.0`, i.e. the venv
had been stale for some time).

**The rule: before reading a paired sweep's counts, prove the two
environments match — `python -V` on both, and `uv pip list | awk '{print
$1}' | sort` diffed between them.** Three commands, and they belong beside
§7's existing "reconcile the collection-count asymmetry before reading the
failure diff" step, for exactly the same reason: an unexplained
baseline-unique failure is worth an hour of investigation, and an
environment difference will happily supply one.

**An eighth bypass shape, found by a coordinator review of the ingest
controller PR (wave-5 task 2, fix round 1) rather than by the task's own
battery: a moved body's bare MODULE GLOBAL (an ordinary
`from module import name` in the pre-move file, not a `self.<name>`
attribute) can be patched at the `library_screen`-scoped path by a test
whose OWN ASSERTIONS still pass after the move — a green-but-vacuous
test, never a red one, because the coincidence that makes it pass is
readily available (an unrelated, independently-true condition that
would make the assertion pass whether or not the patch is actually
observed).** This is the SAME underlying mechanism the module-globals-
coupling shape (this section's own oldest entry, and the ingest
series' own `save_setting_to_cli_config`/`_library_ingest_options_for`
precedent) already describes — the free name resolves through the
DEFINING module's `__globals__`, fixed at definition time, so a move to
a different module silently repoints any test patch aimed at the old
module — but this instance was never caught by the standard "read every
test that monkeypatches this name" check the recipe's own §3 opening
already prescribes, because nobody ran that check exhaustively: the
ingest controller PR's own battery (RED→GREEN wiring, characterization,
both ratchets, `-k` sweep, full `Tests/Architecture/`, and a full
sequential xdist paired-baseline sweep) passed cleanly with the hazard
already shipped, because the ONE test it silently defeats
(`Tests/UI/test_library_shell.py::test_library_shell_ingest_canvas_
invalid_path_notifies_and_submits_nothing`) asserts a warning fires and
zero jobs submit for an INVALID path — and a bare nonexistent tmp path
fails the REAL validator identically to how it would fail the intended
STUB, so the assertions read as passing either way. Only a review pass
that mechanically re-derived the census (rather than trusting the
battery's own green result) caught it.

**The mechanical census this shape requires, and the method that found
it (recipe-timed at roughly one minute per subsystem once the mover set
is final):**

1. For every method that MOVED (not the excluded ones — their bodies
   never left their original module), walk its body's `ast.Name` nodes
   with `Load` context, excluding `self`, local variables/parameters,
   nested-function names, and builtins, and keep only the ones that
   match a name the NEW module imports at module level (`from x import
   name` / `import x`) — these are the moved body's own bare module-
   global reads, exactly the shape binding kind 1 (framework services)
   and kind 2 (named dependencies) do NOT cover, because both of those
   apply only to `self.<name>` attribute access, never a bare free name.
2. For every name that census produces, grep ALL of `Tests/` — never a
   `-k`-filtered subset, per this section's own filter-blindness rule —
   for every shape a test can spell a `library_screen`-scoped patch
   target in: the direct-attribute form (`library_screen_module.<name>`
   or `library_screen.<name>`), the fully-qualified string-patch form
   (`"tldw_chatbook.UI.Screens.library_screen.<name>"`, the target
   `unittest.mock.patch`/`patch.object` takes), AND the two-argument
   `monkeypatch.setattr`/`patch.object` form (`library_screen_module,
   "<name>"` or `library_screen, "<name>"` — a STRING literal argument,
   not a dotted attribute access, and the one shape the ingest series'
   own first attempt at this exact census missed entirely, undercounting
   3 real patch sites to 0 before the pattern was widened to catch it).
3. For every name with at least one hit, read the hitting test(s) and
   determine whether ANY of them exercises the SPECIFIC moved method's
   own call path (not just the same free name from an unrelated
   caller) — the same "read the test, don't infer from the grep alone"
   discipline every other bypass shape in this section already requires.
4. Classify each finding: an ACTIVE collision (a hitting test's own
   assertions depend, even coincidentally, on the patch reaching the
   moved body) requires excluding the method, exactly like every other
   module-globals-coupling entry in this section; a LATENT collision
   (every hit belongs to an unrelated caller/subsystem, confirmed by
   reading each one) is a documented, deliberate "keep" — record which
   test files were checked and why none applies, so the next reviewer
   does not have to re-derive it from scratch.

**The ingest series' own worked example of both outcomes from the same
census pass:** `_resolve_ingest_source` reads the bare names
`validate_path_simple`/`validate_url`; the census found exactly one
ACTIVE collision (`test_library_shell_ingest_canvas_invalid_path_
notifies_and_submits_nothing`, confirmed genuine by an EXISTING-file
probe — the reviewer's own proposed check, and the general form any
future subsystem's fix should use: temporarily make the stub reject a
path the REAL validator would accept, so the assertion can only pass if
the patch is actually observed, then confirm it fails pre-fix and
passes post-fix; the probe itself is never committed, only its result)
— excluded, reverted to the screen byte-for-byte, its one mover caller
rebound through a named late-binding dependency. `_apply_library_
ingest_backend_save` reads the bare name `_sync_library_canvas` (the
shared cross-subsystem canvas-sync dispatcher every one of the six
controllers to date imports the identical way); the census (task 2) found
~20 hits across 7 files, ALL confirmed LATENT (none reaches this mover's
own call path, each read to confirm) — kept as a mover, verdict recorded
in the controller's own module docstring, and the SAME shape's likely
presence in the other five controllers flagged as a cross-wave follow-up
census, not fixed retroactively in this task (each of those five
controllers' own battery already passed; re-opening five landed PRs to
chase a shape found by inspection, with no confirmed active collision, is
exactly the "don't fix cross-wave here" the review scoped this to).
**Correction (wave-5 task 3, the ingest cleanup PR, carried forward from
task 2's own re-review as a recorded minor):** the 7-file/~20-hit count
undercounted by 3 files whose patch sites used a variable name other than
`library_screen`/`library_screen_module` — a fixed-string grep for those
two exact identifiers cannot see an import aliased to something else
entirely. `test_library_canvas_scoped_sync.py` (`library_screen_module`
inside a multi-line `patch.object(...)` call a single-line-oriented grep
does not span), `test_library_notes_reader.py` (`library_screen_module`,
patched via `monkeypatch.context()`'s own `patcher.setattr(...)` rather
than a bare `monkeypatch.setattr(...)`), and `test_review_set_walker.py`
(imports the module under the alias `screen_module`) bring the true count
to **10 files, 38 sites** (**"site" defined, post-review fix round 1**:
one match, one line, of this section's own 3-shape pattern set — direct-
attribute form, fully-qualified string form, or the two-argument
`monkeypatch.setattr`/`patch.object` form — deduplicated by line number
within a file; the reproducible per-file breakdown summing to 38 is
recorded in `library_ingest_controller.py`'s own module docstring) — all
still confirmed LATENT with respect to
`_apply_library_ingest_backend_save`'s own call path (one test in
`test_library_canvas_scoped_sync.py` DOES exercise an Ingest-named
handler, `handle_library_ingest_option_value_changed`, but that method is
one of the 9 unbound-fake-self EXCLUSIONS — never moved — so its own bare
`_sync_library_canvas` call still resolves through `library_screen.py`'s
own globals regardless; not a collision with anything this controller
owns). No verdict changes; the correction is to the recorded evidence
only. **The lesson this adds to the census's own method (step 2 above):
a fixed-string grep for `library_screen`/`library_screen_module` is
insufficient by construction — the census must first find every name a
test file imports `tldw_chatbook.UI.Screens.library_screen` (or `from
tldw_chatbook.UI.Screens import library_screen`) AS, then search for
THAT alias, not assume the two conventional spellings are the only ones
a test will use; a `monkeypatch.context()`'s own `patcher.setattr(...)`
and a bare `mock.patch.object(...)` are both equally valid call shapes a
single `monkeypatch.setattr(` -anchored search will miss.** **The general
rule: this census is a MANDATORY step of every future subsystem's
controller-PR sweep, run to completion (not stopped at the first hit,
not skipped because the ordinary battery came back green) — an ordinary
green battery proves nothing about this shape's absence, precisely
because a green-but-vacuous test is indistinguishable from a genuinely
passing one without reading it.**

**A census SPELLING the `monkeypatch.setattr`-anchored search misses: the
patch-target TABLE row.** This is not a ninth bypass shape — the shape
catalogue above stands at eight — it is a fourth SPELLING that every one
of those censuses has to search for, and the one an obvious regex cannot
see. A test can hold its patch targets in a data structure and apply them
at a distance:

```python
for target, name, key in (
    (screen, "_load_library_reader_preference_snapshot", "snapshot"),
    (screen, "_request_library_prompts_browse", "load"),
    (rail, "refresh", "rail_refresh"),
):
    monkeypatch.setattr(target, name, probes[key])
```

The exemplar is `Tests/UI/test_library_shell.py:5146`. The method name
appears **only** as a bare string literal inside a tuple, many lines above
the single `monkeypatch.setattr(` that consumes it — so a search anchored
on `monkeypatch.setattr` (or on `patch.object`, or on `setattr(screen,`)
scores it ZERO, and so does a `<name>\s*\(` call-shaped regex. The three
spellings §3 already enumerates (direct-attribute, fully-qualified string,
two-argument `monkeypatch.setattr`) all assume the name sits on the same
line as the call. This one does not.

**The rule:** every census in this section — the monkeypatch-routing check,
the module-globals census, and the cleanup PR's delegator-prune census
alike — must search for each candidate name as a **bare quoted string
anywhere in the file**, independent of what call surrounds it, then read
the hits to see whether a distant `setattr`/`patch` consumes them. The
prompts series ran it and got a real hit
(`_request_library_prompts_browse`) which happened to already be one of
its 22 exclusions, so nothing changed — a clean result from a census that
was actually run, not a census that was skipped because the obvious
spelling came back empty.

**A FIFTH spelling, found by the media series (wave-7 task 3): the name that
is never spelled at all — a COMPUTED attribute name in a shared dispatcher.**
The four spellings above all assume the flat name appears somewhere in the
source, as an attribute, a bare quoted string, a kwarg, or a table row. This
one does not. `canvas_sync.py:219` (as landed, `5dd2e71cf`; the dotted
media branch is at `:217`) builds `f"_library_{kind}_row_selection"`
and resolves it with `operator.attrgetter`, so `_library_media_row_selection`
occurs NOWHERE in that file and every spelling above scores it zero. The
conversations series had already special-cased its own dotted path there
(`"_conversations_state.row_selection" if kind == "conversations" else ...`)
and left a comment predicting that future extractions would hit the same
shape; media is the second, and notes will be the third.

Missing it is a silent PRODUCTION defect, not a test-only one: the computed
name stops resolving, and `_apply_library_row_toggle`'s own `try`/`except`
swallows the failure into a full-screen recompose — the exact fallback the
targeted-sync performance work exists to avoid — with no exception and no red
test anywhere.

**The census:** walk `ast.JoinedStr` nodes (and any `%`/`+`/`.format()`
string building, though only f-strings have appeared) over `tldw_chatbook/`
and all of `Tests/`, and keep those whose literal fragments could compose one
of the subsystem's flat names. Media's run returned exactly two hits — the
production one above, and one in a test
(`test_library_media_return_settlement.py:1745` builds
`f"_library_media_{signature_kind}_signature"`, a METHOD name whose two
possible values were both exclusions, so it needed nothing).

**A guard was added for it** (fix round): `Tests/UI/test_library_selection_
updates.py::test_media_row_toggle_resolves_the_dotted_state_path`, the
~15-line media analogue of the conversations `refresh`-raises double that
already sat in that file. Mutation-verified both ways — reverting the media
branch reds it with `AssertionError: fallback recompose must not fire`, and
the conversations precedent stays green under the same mutation. Notes
inherits this shape. Two hits is a
tractable read; zero hits is a real answer only if the sweep was run.

**And the fix needs a GUARD, not just a census — the conversations precedent
already had one and nobody looked.** `Tests/UI/test_library_selection_
updates.py::test_toggle_preserves_markup_escaped_titles` builds a ~35-line
`_Screen` double whose `refresh` raises
`AssertionError("fallback recompose must not fire")`, which is precisely what
turns this shape's SILENT degradation into a red test. The media analogue
(`test_media_row_toggle_resolves_the_dotted_state_path`, same file) is
~15 lines and was mutation-verified both ways: reverting the media branch
makes it fail with that exact fallback assertion, while the conversations
precedent stays GREEN under the same mutation — i.e. the existing test could
never have caught it. **Every future subsystem that takes the dotted form
here should add its own three-line sibling**; without one, the census is a
one-time check rather than a standing invariant.

**The fifth spelling has a SECOND dimension the first two kinds hid: the
RECEIVER. Census a shared dispatcher's receivers, not just its spellings.**
Found by the notes series (wave-8 task 3), and it cost the media series a
live production defect that shipped for two days.

A dotted retarget is only correct *for the receiver it was written against*.
When a subsystem's movers forward a bare `self` into a shared dispatcher,
that dispatcher is handed a CONTROLLER as often as a SCREEN — and the two
resolve the two spellings in opposite directions:

| Spelling | on the SCREEN | on the CONTROLLER |
|---|---|---|
| flat `_library_<kind>_<field>` | dead after cleanup | **still resolves** (the controller's own permanent shim loop) |
| dotted `_<kind>_state.<field>` | resolves | **raises**, unless the controller declares a `_<kind>_state` accessor property |

So the mechanism is the INVERSE of the natural reading. It is not that the
flat name stops resolving on the controller; it is that the NEW dotted
spelling never resolved there in the first place, and the dispatcher's own
`except Exception` swallows the `AttributeError` into the whole-screen
recompose. Silent, live, and green on every test.

Notes met this first and handled it: `LibraryNotesController` gained a
`_notes_state` accessor property (no moved body spells it — the accessor
exists solely for the shared dispatchers), and the guard is **parametrized
over the receiver**, with both legs mutation-verified
(`test_notes_row_toggle_resolves_the_dotted_state_path[screen|controller]`).
The `[controller]` leg subclasses the REAL controller class, overriding only
the framework-service properties a double cannot assign over, so the
accessor under test is the production one.

Running the same question at the sibling MEDIA branch found the defect
wave 7 had already shipped: `_sync_library_canvas`'s media leg assigns
through `screen._media_state.selected_media_id`, and
`handle_library_media_select_all` / `handle_library_media_select_clear` —
both movers — call it with a controller `self`, while
`LibraryMediaController` declared `_media_state_accessor` and no
`_media_state` property. Every media "Select all"/"Clear" press took the
full-screen recompose the Tier-1 design exists to avoid. Fixed at the
program close (`66e572868`) with the symmetric accessor property and a
`[controller]` leg on the media guard, mutation-verified both ways: removing
the property reds only `[controller]`, reverting the dotted branch reds only
`[screen]`.

**The census to run, and it is one line of `ast`:** for the dispatcher's own
parameter (`screen`), walk every call site and resolve the first argument's
STATIC type — a `LibraryScreen` method's `self` is a screen, a controller
method's `self` is a controller. If any call site is a controller, the
controller needs the accessor property and the guard needs a second leg.
Report the two numbers separately: notes measured **31 call sites across 26
distinct movers**, and the load-bearing one is the METHOD count, because
what needs a resolvable receiver is the method's `self`.

**A SIXTH spelling, found by the notes series (wave-8 task 2): an unbound
`LibraryScreen.<name>` reference inside any enclosing expression.** The five
above all assume the name is reached through an INSTANCE — `self.<name>`, a
string a `setattr` consumes, a kwarg, a `def`, or a runtime-composed
attribute. None covers the class-level reference:

```python
partial(LibraryScreen._restore_library_notes_browse_return_receipt, self, …)
```

which is the instance that task's battery hit. A variable assignment, a list
literal, a decorator argument or a default parameter value would behave
identically: the method is fetched off the CLASS and handed its `self`
explicitly, so moving the body to a controller makes the expression raise
`AttributeError` at the moment it is BUILT — and if it is built inside a
`try`, or lazily, it is silent.

**The census is exhaustive by construction and takes one `ast` walk: every
`ast.Attribute` whose `value` is `Name("LibraryScreen")`, anywhere in
`library_screen.py`, whatever encloses it.** Do not anchor it on `partial`,
on `functools`, or on any call shape — the enclosing expression is exactly
what varies. Notes ran it over the parent tree and got 27 targets, 22 of
them notes candidates; run again over the LANDED tree it returns **zero for
the movers and 196 for the exclusions**, which is the answer the census
exists to produce: the 196 are the population the shape lives in, and they
are why 19 of that series' 100 exclusions exist.

**A cleanup-PR census this section did NOT previously require: the deleted
FIELD names' own prose sweep.** Every cleanup PR to date censused the
PRUNED METHOD names for stale prose. None censused the DELETED FIELD
names, even though the shim-block deletion makes all of them dead in
exactly the same way and at exactly the same commit. The gap produced a
review finding in the prompts series: `library_export_controller.py:375`'s
constructor docstring still said the accessor "Reads
``LibraryScreen._library_prompts_mutation_in_flight``" — an attribute that
no longer exists on any object — in a file belonging to a DIFFERENT
subsystem, which is why no prompts-scoped file sweep could reach it. This
class is invisible to every automated guard in the battery: nothing
imports or executes a docstring.

**The census, and the one distinction that makes it usable:** tokenize the
tree (COMMENT and STRING tokens only, so a live attribute access cannot
masquerade as prose), search for every deleted flat field name AND every
pruned method name, over `tldw_chatbook/`, all of `Tests/`, `Docs/`,
`backlog/`, `scripts/` and `Helper_Scripts/`. The prompts series' run
returned 54 field-name occurrences; almost all were legitimate. **A raw
count is useless without separating three classes**, and only the third is
a defect:

1. **Self-labeled relocated references** — the prose names the old flat
   spelling but immediately says so ("``_library_prompt_detail`` and
   ``_library_prompt_block_state`` ... two of the moved
   ``LibraryPromptsState`` fields", `test_library_prompts_
   characterization.py:268-269`). Correct as written; leave alone.
2. **Past-tense incident narrative, comparative prose from other
   subsystems, and the wiring test's own literal-string pins** — all
   correct by construction; leave alone.
3. **Present-tense mis-attributions** — prose that says the name lives on
   `LibraryScreen`/`library_screen` today. These are the defects, and the
   fix is always one phrase, always line-neutral.

A bare name-count cannot tell class 1 from class 3 — the two spell the
identical name — so the sweep must read each hit. Narrowing to hits with a
screen attribution within ±3 lines is what makes that reading tractable:
the wave-close run over BOTH name sets (43 fields + 39 pruned methods, vs.
the cleanup task's own field-only pass that returned the 54 above) cut
**145 raw prose lines to 8 candidates, of which 6 were real defects**.
Four of those 6 were disclosed by the cleanup task's
own review (two in-scope, two forward-noted as out-of-scope); the other
**two were found only by the wave-close sweep, in files no task's ruled
file scope had ever covered** (`tldw_chatbook/Library/library_shell_
state.py:44` and its mirror `Tests/Library/test_library_shell_state.py:371`,
both "the screen distinguishes ... by view state (`_library_prompts_view`)").
That is the argument for making this a standing census rather than a
review's incidental catch: two of six defects lived outside every file
scope any task in the series had reason to open.

**The wave-8 close ran the same census and found ELEVEN class-3 sites, of
which only THREE were known** — the cleanup's own forward-noted survivors,
which its ±3-line attribution filter had structurally dropped. Two of the
other eight are worth the extra sentence because they are shapes the filter
cannot see by design: a state module cross-referencing its OWN sibling field
by that field's pre-move flat spelling (`library_notes_state.py:542`/`:552`,
where the field is defined ten lines away under its new bare name), and a
docstring in the widget the subsystem paints through
(`library_notes_canvas.py:190`). **And one shape must be LEFT:** the
controller's moved bodies carry comments spelling the flat names, and those
bodies are frozen by the byte-for-byte canon (§1) — the flat names still
resolve there through the controller's own shim loop, so the identical
phrase is a defect in the state module and correct in the controller. A
census that "fixed" both would have broken the canon.

### The two holes every RECEIVER census in this program has had

Both were found by the notes cleanup (wave-8 task 3), both by a PAIRED
BASELINE rather than by a census, and together they hid **four of that
task's six `_notes_state` seeds**. They generalise to any cleanup PR:

1. **A census that enumerates receiver NAMES under-counts when the same name
   binds a different object in a different scope. The count to trust is per
   binding SITE.** One file reported `recv=self` (an `__init__`) and
   `recv=app`; both were resolved, both belonged to classes of the same
   shape — and the file had a SECOND `App` stand-in class, seeded at the
   call site rather than in `__init__`, which the name-keyed census could
   not distinguish from the first.
2. **The dotted-shape census `<recv>._<kind>_state.<field>` cannot see a
   `getattr` RECEIVER,** and a cleanup creates many: `getattr(self._notes_
   state, "<field>", <default>)` puts the `_notes_state` node in a `Call`'s
   argument list, not as the value of an enclosing `Attribute`, so a census
   keyed on the dotted shape scores it ZERO. Notes created 43 of them on the
   screen; one is driven unbound by a MEDIA fake, which reds three tests.

**The generalized census is the same shape the sixth spelling took, for the
same reason: walk EVERY `<recv>._<kind>_state` `ast.Attribute` node,
whatever encloses it.** Over the notes tree it separates cleanly —
`library_screen.py` shows 573 dotted accesses, **43 `Call` receivers**, 1
`Lambda` and 1 `Assign`, and the 43 are exactly what the narrow census
missed. The complementary census — for every screen method whose body now
spells `self._<kind>_state` in ANY form, find every unbound
`LibraryScreen.<name>(<first-arg>, …)` call across `Tests/` and resolve the
first argument — returned 25 (file, receiver) pairs across 12 files,
**including five files the cleanup never edited at all**. A cleanup PR's
blast radius is not its changed-file set.

And: **fixing the first instance of a shape does not close the shape.** The
first media-trash seed fixed ONE of that file's three branch-unique names;
the other two needed their own fakes, and only a SECOND paired round
established that. Re-pair after a fix round rather than assuming the class
is closed.

### The thread hand-off spelling set — ten spellings, not one

The move-task question "is any mover reached from a non-UI thread through a
name this move deletes?" is a census, and it is only as good as the
spellings it searches. Wave 8's first pass swept the `call_from_thread`
attribute alone (**296 sites** across `tldw_chatbook/`) and reported zero.
That is not an answer; it is one spelling failing to contradict a
hypothesis. **All ten spellings hand work across a thread boundary and nine
are invisible to a `call_from_thread` grep:**

`asyncio.to_thread` · `App.call_from_thread` · `threading.Thread` ·
`threading.Timer` · `Executor.submit` · `loop.run_in_executor` ·
`loop.call_soon_threadsafe` · `asyncio.run_coroutine_threadsafe` ·
`_thread.start_new_thread` · `apply_async`

Re-run over all ten the sweep finds **1,478 sites** (`to_thread` 867,
`call_from_thread` 296, `Thread` 100, `Timer` 77, `submit` 59,
`run_in_executor` 48, `call_soon_threadsafe` 23, `run_coroutine_threadsafe`
7, `apply_async` 1) and the same **zero** whose ±5-line neighbourhood names
a cluster member — an answer worth having, unlike the first one. (An
independent re-derivation with a slightly different spelling set measures
1,419 and the same zero: the instrument differs, the answer does not, which
is what makes it an answer.) The widened sweep is cheap; run it, and quote
the site count so the next reader can tell a real zero from an unrun one.

## 4. The transform whitelist

An extraction PR may contain **only**:

- Verbatim block moves (method/function bodies byte-for-byte, per §1's
  canon).
- Import-path changes.
- Constructor/property bindings — the two binding kinds in §1, plus
  generated controller-local `@property` accessors for the subsystem's own
  state fields (same generator shape as the state-PR shim generator, §1
  step 1, applied to the controller instead of the screen).
- Screen-side delegator one-liners for externally-referenced names
  (`@on`-decorated / `action_*` / `on_<message-handler-name>` / anything a
  test reaches directly) — the `@on(...)` decorator line stays on the
  screen, copied verbatim. The three framework-dispatched classes are
  enumerated below; they are the ones a reference census cannot see.

Nothing else. No renames, no logic edits, no cleanups, no "while I'm here"
fixes — those land as separate, attributable changes. Receiver
normalization (direct `self._state.` access, dropping screen-routed
same-subsystem hops) is explicitly deferred to that subsystem's cleanup PR;
it never happens in a move PR.

This whitelist supersedes an earlier draft idea from this plan's own
drafting — a bespoke "receiver-rewrite transform whitelist" that would have
permitted rewriting internal call sites during the move itself. It was
dropped in favor of the stricter byte-for-byte body discipline the
dictation extraction (§1) demonstrated: bodies unedited, names rebound only
in the constructor. See the spec's "Relationship to the parent doctrine —
deltas, declared" section for the full list of drafting ideas that lost to
doctrine precedent.

### The delegator-prune whitelist — THREE members, not two

Every cleanup PR prunes the screen delegators whose names have zero
references anywhere in the repo. A **whitelist of framework-dispatched
names is exempt from that census outright**, because the framework calls
them and no source line ever spells them. Through the ingest series that
whitelist had two members. **It has three.**

1. **`@on`-decorated handlers.** The decorator registers the method in
   `cls.__dict__["_decorated_handlers"]`; nothing names it.
2. **`action_*` handlers.** Textual resolves these from binding/link
   strings, not from Python call sites.
3. **`on_<message-handler-name>` NAME-dispatched handlers.** *(New in the
   prompts series; this is the one that will bite media and notes.)*
   Textual computes `Message.handler_name` as `f"on_{name}"` at class
   creation (`textual/message.py:86`) and `MessagePump._get_dispatch_
   methods` walks `self.__class__.__mro__` looking that exact string up
   (`textual/message_pump.py:743-758`; measured against the installed
   Textual 8.2.8). Such a handler carries **no decorator at all**, so a
   decorator-driven whitelist misses it, and **no source line anywhere
   spells `screen.on_<...>`**, so a reference-count census reports it as
   zero-referenced and marks it PRUNE.

**The incident.** The prompts cleanup's census marked all six
`on_prompt_block_editor_*` handlers PRUNE on a genuine zero-reference
count. Deleting them would have silently unhooked `LibraryScreen` from six
live messages — and, worse, **the deletion would have stayed GREEN**: the
`PromptBlockEditor` canvas widget defines its own two same-named handlers
one level down and keeps handling those two messages, and a harness in
`Tests/UI/test_prompt_block_editor.py` defines one for each of the six. A
naive census that counts "the name appears in the repo" therefore finds
hits — 8 same-named `def`s across the two files — but every one is a `def`
in a DIFFERENT class, which is the exact opposite of a caller. Neither the
presence nor the absence of hits told the truth here.

**The rule:** before pruning any moved name matching `on_[a-z]`, resolve it
against the framework's NAME-based dispatch, not against the reference
census — construct the `Message` subclass it would receive and confirm
`handler_name` matches, or confirm no `Message` in the subsystem's own
widgets produces that string. Treat a same-named `def` in another class as
evidence of NOTHING; a caller is a call site, not a definition. The
symmetric question is worth asking too: the class is not Textual-specific
— any framework that dispatches by computed name (a `visit_<Node>` walker,
a `handle_<verb>` router) defeats a reference census the same way.

## 5. Rollback, not fix-forward

A landed extraction implicated in a regression is **reverted**, not fixed
forward. Pure moves revert cleanly, and single-candidate attribution — "this
one commit changed nothing but where code lives, so it is the only
candidate if behaviour changed" — is the property the pure-move policy
exists to buy. Fixing forward reintroduces exactly the ambiguity the policy
was designed to remove.

## 6. Measure after final rebase, lower budgets in the landing PR

This plan's Global Constraints state it directly: **this file churns ~14
commits/day.** Never trust a line-count or method-count number carried over
from an earlier point in planning or review — every task locates its
material and re-measures with the provided scripts at execution time.
**Rebase onto latest `origin/dev` immediately before each PR's final
measurement**; budgets (`_BUDGETS` in
`Tests/Architecture/test_screen_size_ratchet.py`) are measured *after* that
rebase and lowered *in the landing PR itself*, never in a follow-up. Console
wave 3 landed red twice from stale-base numbers before this rule was
adopted — see that file's own module docstring for the incident this
mechanism exists to prevent.

**A re-pin has THREE places the number lives INSIDE the guard file, and a
passing guard proves only ONE of them — plus a fourth, outside it, that can
never be corrected.** The enforced `_BUDGETS` row, the arithmetic
derivation in the comment above it, and the narrative prose line at the top
of that same comment block are three independent copies of the same figure;
nothing in the battery reads the last two. The fourth is the commit
message. Wave-6 got two of the four wrong, in two consecutive commits.

*Incident (wave-6 task 2).* A late fix — a 4-line function-local import
added to a static-method delegator — moved the screen's measured line count
from a first draft's 37718 to the true 37722. The row was corrected. The
`-4061 + 333 + 3 + 88 = -3637` derivation in the same comment was
corrected. The narrative line three lines above that derivation
(`test_screen_size_ratchet.py:503`, "Fresh `_measure()`: 41359/1321 ->
37718/1321") was NOT, and shipped stale eighteen lines above a row pinned
at 37722, with the guard green the whole time. Review caught it, not the
battery. **When a measurement changes mid-task, `grep` the guard file for
the OLD number before committing** — correcting two of three sites and
assuming the third feels identical to correcting all three.

*Same wave, one commit later:* `6fd2b753a`'s COMMIT MESSAGE states
"37722/1321 -> 37576/1282 … line delta -146" for a commit whose row, whose
comment, whose report and whose live `_measure()` all say **37574/1282,
delta −148**. It was written against an intermediate measurement taken
before the commit's own final edit and never re-derived. It is deliberately
NOT amended: `.git-blame-ignore-revs` records that literal hash, and
amending would orphan the entry (§10). **A commit message is a fourth place
the number lives, it is immutable once pushed, and it is the one place a
correction cannot be applied — so re-derive it LAST, after the final edit,
not from the draft you started the commit with.** The correction of record
lives in the task report and the PR body instead.

**The same discipline applies to LINE RANGES, and a "re-verified" claim
that overrides a correct value is worse than no claim at all.** *Incident
(wave-6 task 2, fix round):* a review note cited
`test_library_modal_dismissal.py:520-526` for the `_SUPPORTED_OWNER_SCOPES`
tuple; the fix round's own "re-verification" replaced it with `:518-524`,
a range that spans two blank lines, misses the fifth `_OwnerScope` entry
and misses the closing paren. The original was right. Two independent
readers had to re-check the live file to overturn the correction. A range
is a measurement — read it off the file at the moment you write it, and
never on the strength of having "just looked."

**And a range is only ever true of a stated revision.** That same tuple
sits at `:528-535` TODAY, because the prompts cleanup added a sixth
`_OwnerScope` and shifted the block. Both `:520-526` and `:528-535` are
correct; neither is correct without saying which tree it was read from. A
line range written without its revision is a number with a silent
expiry date — cite the commit, or cite the symbol and let the reader find
it.

## 7. Sweep evidence — xdist + paired baseline, not the literal CI command

The full regression net for a Library change is `Tests/UI -k "library"`
(4,200+ tests). **The literal single-process command,
`.venv/bin/python -m pytest Tests/UI -k "library" -p no:randomly -q`, is
CI's job, not this recipe's per-task evidence requirement** — a
single-process attempt of the full sweep runs for roughly an hour or more
(observed: ~59 minutes before hitting a session's own time budget, still
genuinely executing the whole way per stack-sample profiling, not hung).
Waiting on that per task makes the recipe unusable for the fast, frequent
PRs this plan calls for.

**The accepted per-task evidence is an xdist sweep paired with a
pristine-baseline comparison**, run at execution time:

```bash
.venv/bin/python -m pytest Tests/UI -k "library" -p no:randomly -q -n 8 --dist worksteal
```

(the exact invocation used for PR 0a's Task 1 evidence; `-n 8 --dist
worksteal` is already available in the worktree venv). Procedure:

1. Run that command on your branch; capture the pass/fail counts and the
   set of failing test names.
2. Run the **identical** command against the pristine merge base in §3's
   isolated baseline worktree (`git worktree add <scratch-path>
   <base-commit>` with its own `uv venv`) — same `-n`/`--dist` config, so any
   parallelization-only flakiness is present in both runs equally.
3. Diff the two failure-name sets. `pytest-xdist` itself introduces
   real, non-deterministic ordering/parallelization flakiness in this
   suite (CSS-geometry and terminal-size-sensitive Pilot tests are not
   uniformly safe under heavy parallel load) — expect a handful of tests to
   flip in *both* directions between any two xdist runs, baseline included.
   **Only failures unique to your branch's run (absent from the baseline
   run) count against the task.** A failure present in both runs, or only
   in the baseline run, is pre-existing or run-to-run noise, not evidence
   of a regression.
4. For each failure unique to your branch, re-run it directly,
   single-process, in isolation and combined with the other unique
   failures, before concluding it is a real regression rather than
   xdist-specific ordering/shared-state flakiness that happened to land on
   your branch's run and not the baseline's.

**The disposition rule for step 4 — "passes in isolation" is not a
disposition unless it is n>1 AND paired against the parent.** This has cost
this program twice, in both directions, and the rule is now stated as a
hard requirement rather than as advice:

* Wave-6 close: a name passed its isolated BASELINE run 6 times out of 6,
  which reads exactly like "green on the baseline, red on the branch" — a
  deliberate matched batch of 10 isolated runs per tree showed branch 5/10
  red and baseline 4/10 red. Indistinguishable.
* Wave-7 task 3: a branch-unique name was dispositioned "both PASS in
  isolation on the branch (`2 passed`)" off a SINGLE two-node selection.
  Re-run singly it was **5 failed / 5 runs** on the branch — and **2 failed
  / 3 runs** at the isolated parent, which is what actually established the
  not-a-regression verdict. The original claim did not merely under-report;
  it asserted the OPPOSITE of the truth, and the correct conclusion
  survived only because someone re-measured.

  Concretely: (i) run the node ALONE, not in a selection — a multi-node
  selection that happens to pass proves nothing about either node; (ii) run
  it at least 3 times, and 10 if the failure is timing- or geometry-shaped;
  (iii) run the SAME batch at the parent, in the isolated worktree, and
  compare rates, not single outcomes; (iv) report BOTH rates. A test that
  fails 5/5 on the branch and 2/3 at the parent is pre-existing; a test
  reported as "passes in isolation" off one run is undispositioned.

**And a THIRD level, which the wave-7 close needed and which reverses
conclusions the second level gets wrong: a matched batch is only matched if
the two trees' runs are INTERLEAVED, not run back-to-back.** Wave-6's close
established the 10-run matched batch; wave-7's close ran one and got branch
**5/10** vs baseline **2/10** on
`test_library_skills_canvas.py::test_library_skills_manual_items_priority_
survives_compact_layout_sync` — an asymmetry pointing the wrong way, on a
test in a file the close had itself edited, i.e. the worst-looking result
available. Re-run as **10 rounds ROUND-ROBIN across three trees inside a
single load window** (branch, the wave tip without the close's edits, and
the wave start), the numbers came out **branch 2/10, wave tip 1/10, wave
start 5/10** — the direction fully reversed, and the *baseline* was the
worst tree. Nothing about the code changed between the two experiments; only
the interleaving did. Sequential batches, even 10-run ones, sit in different
load windows, and for a geometry- or timing-shaped test the load window
dominates the tree.

  So: **for any timing/geometry-shaped disposition, alternate trees within
  the loop** (`for r in 1..10: for tree in (branch, parent): run`) rather
  than finishing one tree before starting the other. It costs nothing —
  same number of runs — and it is the difference between "the branch is
  worse" and "the machine was busier". Adding a THIRD tree (the wave tip
  without the current task's own edits) is what separates "the wave did it"
  from "this task did it", and it costs one more `git worktree add` + `uv
  venv` (~5 s, §3).

**The ladder is now COMPLETE, and the wave-8 close added the rung that
closes it: a BIDIRECTIONAL unique split is not a disposition. It is a reason
to run the third level.** Until wave 8 the folklore was that unique failures
in *both* directions (some on the branch, some at the parent) are xdist's
own signature, because a real regression can only point one way. That
reading is wrong, and the wave-8 cleanup measured how wrong:

> Batch: branch **52 failed / 760 passed** vs. parent **47 / 765** — 46
> shared, **6 branch-unique, 1 parent-unique**, concentrated in exactly two
> files, neither of them the subsystem being extracted, each carrying only
> one or two of the task's 1,031 retargets, and all seven names
> failure-path / stale-state / focus-survival tests. Every surface feature
> said noise.
>
> Run through the third level (each node ALONE, n=3, trees INTERLEAVED),
> the seven split: four at 0/3 on both trees — noise, as predicted — and
> **three at 3/3 on the branch against 0/3 at the parent. A real,
> deterministic, three-test regression the shape had disguised.**

The mechanism is ordinary: a bidirectional split is what you get when a real
regression lands INSIDE an xdist-noisy batch, which is the normal case for a
batch of any size. The shape tells you the batch is noisy; it tells you
nothing about any individual name. **Every unique name gets the third level,
whichever direction it points, and the parent-unique names get it too** —
one of them turned out to be flaky on both trees across two instruments,
which is only visible once you measure it rather than filing it under
"points the wrong way, therefore noise."

**And the corollary that makes this cheap: a paired sweep is structurally
blind to "already documented".** A red that is BOTH pre-existing and inside
your batch is absorbed into the shared backdrop and never surfaces as
branch-unique at all — which is correct behaviour for finding regressions
and useless for triage. §7's own documented-failures list below is the
authority on what is pre-existing, and it has to be consulted BY NAME,
deliberately; it will not fall out of the sweep.

`test_library_selection_updates.py::test_tier1_toggle_falls_back_to_
recompose_on_query_one_failure` is the standing proof. It is recorded below
(found by wave-1 Task 9), re-recorded in the wave-6 close's own list, and
counted among wave 7's documented reds — and it has now been reported as
NEW **three separate times**, by wave-7 task 3, by wave-8 task 2, and the
second of those happened *after* the entry that exists solely because of the
first. Each time the stated reason was some variant of "an earlier task in
this wave did not run this file", and that reason is precisely the error:
**the set of files an earlier task happened to run is not evidence about
anything.** A parent-tree re-run proves a red is not YOUR regression; it
never proves the red is undocumented.

**An instrument note that costs an hour if you learn it the hard way:
`grep -r` skips dot-directories, and this program's own evidence lives in
one.** Task reports, briefs and progress ledgers sit under `.superpowers/`,
so a repo-wide `grep -rn "<name>" .` silently misses every prior task's
record of that name — including the report that already dispositioned it.
Use `command grep` (or an explicit path) when searching there, and treat a
zero result from a plain recursive grep as "the instrument did not look",
not as "the name is new".

This is the same technique and the same command PR 0a's Task 1 used to
surface and confirm a real, deterministic regression (7 tests, 100%
reproducible in every combination) against a backdrop of ~330+ ordinary
xdist-noise failures neither run's raw pass/fail count could have
distinguished on its own. Report both counts and the diffed unique-failure
list as the task's evidence; a CI run of the literal single-process command
remains the authoritative confirmation once time permits, but is not
required per-task.

**Batch composition is not a style choice when the backdrop is
timeout-shaped.** These suites' pre-existing failures are largely DOM-mount
pollers that each burn a **30-second timeout** before failing
(`#library-notes-row-0 never mounted within 30.0s`), so a batch's wall time
is dominated by its FAILURE count, not its test count. A wave-8 batch of 21
files run single-process reached **22% in 75 minutes** and was abandoned;
the same files under this section's own prescribed `-n 8 --dist worksteal`
finished in **3m14s**. The xdist prescription is not a nicety for large
batches — for a batch containing timeout-shaped pre-existing failures it is
what makes the batch finish at all.

### Repaired modal inventory — 2026-09-14

TASK-31815, commit `b3109ba5cf`, restores the complete bidirectional Library
modal inventory: 35 launch edges across ten supported owner scopes and 21
concrete dialog types. The skill chooser and review-set picker now have the
shared dismissal contracts, and five stale presenter edges name their current
owners. The modal file plus both dialog-specific files pass **198 tests**.
The inventory is no longer a standing failure or an excuse to verify a moved
row only in isolation. Historical wave reports below retain their baseline
results; current changes must pass the complete inventory.

### Documented pre-existing failures (do not re-derive these)

Tests confirmed, by at least one Library-decomposition task, to fail
identically on a pristine baseline (§3's isolated worktree at the pre-task
tree; older entries below record the `git stash -u` method §3 has since
retired) and therefore not attributable to any extraction/cleanup PR. Check this
list before spending time re-proving one of these is pre-existing; add to
it (with the task that found it) rather than letting the next series
rediscover the same red from scratch.

- `Tests/UI/test_library_content_hub.py::test_library_conversations_empty_state_is_honest_and_blocks_actions`
- `Tests/UI/test_library_shell.py::test_adaptive_routes_never_receive_ordinary_emergency_geometry[browse-conversations-#library-conversations-reader-shell]`
- `Tests/UI/test_library_shell.py::test_library_conversations_reentry_preserves_applied_page_and_query`
- `Tests/UI/test_library_shell.py::test_library_conversations_reentry_does_not_load_when_dirty_editor_vetoes`
  (all four found by Task 7, reconfirmed by Tasks 8 and 9)
- `Tests/UI/test_library_selection_updates.py::test_tier1_toggle_falls_back_to_recompose_on_query_one_failure`
  (found by Task 9; confirmed identical on both HEAD and a pristine
  baseline via `git stash -u` + rerun. **Not selectable by the
  `-k "conversation and library"` filter** — its name contains neither
  "conversation" nor "conversations" — and invisible to the full xdist
  sweep's paired-baseline *diff* specifically because it fails on both
  sides equally, so it's absorbed into the shared ~330+-failure backdrop
  rather than surfaced as a unique-to-branch or unique-to-baseline name.
  Only a direct per-file run surfaces it; run each retargeted test file
  individually, not just the aggregate sweeps, and don't summarize that
  check as "all green" without checking every file's own result.)
- `Tests/Architecture/test_screen_size_ratchet.py`'s two `chat_screen.py`-scoped
  rows (`test_screen_does_not_grow_past_its_budget[chat_screen.py]`,
  `test_task_22507_4_does_not_worsen_chat_screen_base`) — concurrent,
  unrelated `chat_screen.py` growth from other work on `dev`; reconfirmed
  pre-existing by every task in this series via the same `git stash -u`
  method.
- `Tests/Architecture/test_library_modules_size_ratchet.py::test_controller_
  does_not_grow_past_its_budget[library_media_browse_controller.py]` — the
  file is 410 lines against a 371 pin. Found by wave 6's `origin/dev`
  reconciliation merge and confirmed pre-existing in §3's isolated baseline
  worktree at `origin/dev` (`dfe45fbe6`): the SAME 410-line file and the
  SAME 371 pin exist on both sides, and the stale pin already predates this
  wave's merge-base (`7aa048790`), so no Library task introduced it. It is
  dev-side creep, and this test's own guidance forbids re-pinning it to
  green from a passing branch — leave it red and fix it where it was
  written. The sibling failure the same merge surfaced,
  `test_every_controller_file_has_a_budget_row` (dev landed `library_
  navigation_controller.py` and `library_character_repair_controller.py`
  with no `_BUDGETS` rows), IS fixed at that merge, because governing a new
  file at its exact measured size is what that check asks for.
  **Re-measured at wave 7's `origin/dev` merge (`0bb00beaf`, 2026-09-07):
  649 against the same 371 pin.** Dev's creep has more than TRIPLED the
  overshoot in one wave (410 -> 649) while the pin sat still, which is worth
  stating plainly: a red left for its rightful owner does not stay the size
  it was when you left it, and the refusal to re-pin has now been made four
  waves running. It is red on `origin/dev` itself, verified in the isolated
  baseline worktree with proven Python and package parity. Someone on dev
  owns it; the fourth Library wave to leave it alone recorded the number
  rather than the silence.
- `Tests/Architecture/test_library_modules_size_ratchet.py::test_budget_is_
  not_left_slack_after_a_move[library_conversations_controller.py]` — the
  MIRROR-IMAGE failure of the row above, and new at wave 7's merge: dev
  SHRANK the file 1738 -> 1686 without lowering its row, leaving 52 lines of
  slack against the 50-line tolerance. Red on `origin/dev` itself. Same
  disposition and same reason: it is dev's move, so dev lowers the row.
- An `origin/dev` red that is not a ratchet and that wave 7's merge proved
  in the isolated baseline, recorded because it sits inside the
  Library battery every future wave runs:
  `Tests/UI/test_library_screen_reuse.py::test_on_screen_suspend_stops_
  every_timer_in_isolation` (dev added `self._unavailable_navigation.
  clear_character_return(self)` to `on_screen_suspend` without seeding that
  attribute in the test's `LibraryScreen.__new__` fixture — the SAME
  `__new__`-bypass shape every state PR in this program has had to seed, now
  bitten from the dev side). Tracked on TASK-31249.
- `Tests/UI/test_screen_navigation.py` — **32 failed / 110 passed on
  `origin/dev` (`0bb00beaf`), and the SAME 32 names on wave 7's merged
  branch.** Wave 6 recorded ~30 churning failures here and called the file
  flaky; at wave 7 the failing NAME set is stable and identical across the
  two trees, which is a different and worse diagnosis: not flake, a standing
  regression. Any future wave that runs this file should compare name sets,
  never counts, and should not read a green expectation into it.
- Wave-2 Task 2 (export state PR) found 14 more, all reconfirmed identical
  (same 14, no more/fewer) on a `git stash -u` baseline of the pre-task
  tree via a direct node-id rerun (not the xdist sweep):
  `Tests/UI/test_library_export_cancel.py::
  test_cancel_apply_current_run_sets_cancelled_status` (an unbound-fake
  `SimpleNamespace` call into `_apply_library_export_cancelled` hits
  `AttributeError: 'types.SimpleNamespace' object has no attribute
  '_sync_library_emergency_guard_presentation'` — that call was added to
  the method by other work after this fake's flat attribute list was last
  updated); `Tests/UI/test_library_honesty_accessibility.py::
  test_escape_works_on_export_and_staging_canvases`,
  `test_rail_entry_to_export_after_media_origin_does_not_claim_media`;
  `Tests/UI/test_library_per_click_recompose_t21116.py::
  test_export_open_from_media_is_canvas_scoped`; six
  `Tests/UI/test_library_shell.py` tests (the three
  `test_library_shell_note_export_pushes_file_save_dialog` parametrizations,
  `test_library_shell_note_write_export_file_writes_expected_content`,
  `test_library_shell_note_write_export_file_rejects_invalid_path`,
  `test_library_shell_notes_selected_export_opens_exact_selection_scope`)
  and four `test_library_note_keyboard_capability_matrix` parametrizations
  (`multi_select_export`, `export_markdown_text` × two terminal sizes) —
  these all time out waiting for `#library-notes-row-0` (or a sibling
  selector) to mount within its 30s budget, consistent with machine-load-
  sensitive DOM-mount flakiness rather than a logic bug, but confirmed
  100% reproducible (same set, both runs) rather than randomly flipping.
- Wave-2 Task 3 (export controller PR) found 1 more, confirmed identical
  via `git stash -u` (same root cause as the `test_cancel_apply_current_
  run_sets_cancelled_status` row above -- both trip on the SAME stale-fake
  `_sync_library_emergency_guard_presentation` gap, in different completion
  handlers): `Tests/Library/test_library_export_roundtrip.py::
  test_library_export_success_records_a_durable_receipt_with_the_real_path`
  -- its unbound-`SimpleNamespace` fake for `_apply_library_export_success`
  never gained a `_sync_library_emergency_guard_presentation` entry, and
  the method's own `run_id`-staleness guard does not return early before
  reaching that call for this test's inputs (`run_id=1` matches the fake's
  `_library_export_run_id=1`), so it raises `AttributeError` regardless of
  whether the method is a delegator or its original body -- this task's
  own move neither causes nor fixes it. Also newly found by this task,
  affecting `Tests/Library/` specifically (a directory this recipe's own
  `-k "export and library"` per-task check had not previously needed to
  cover, since Task 2 found its 14 entirely within `Tests/UI/`): the
  "unbound fake-self" bypass shape reaches at a much larger scale here
  than the conversations exemplar's own 5-method precedent -- 9 Export
  methods, across 6 test files, 4 of them in `Tests/Library/` rather than
  `Tests/UI/`. See `library_export_controller.py`'s module docstring for
  the full per-name accounting; future subsystems' controller-PR sweeps
  should widen their `-k` search beyond `Tests/UI` before trusting a clean
  result, and should expect this shape to scale with how much a
  subsystem's tests favor unbound-`SimpleNamespace`/`Mock` unit-style
  calls over full-harness ones.
- Wave-2 Task 4 (export cleanup PR) found 1 more, confirmed identical on a
  `git stash -u` pristine baseline of the pre-task tree (same command,
  isolated to the 3 files that carried it):
  `Tests/UI/test_library_choice_strips.py::
  test_media_type_strip_works_in_both_layouts` -- times out waiting for
  the narrow-layout `library-notes-compact` CSS class within its 15s
  budget; reproduces identically on both trees, consistent with the
  machine-load-sensitive DOM-mount-timing flakiness this file's sibling
  rows already describe, not a logic regression. Task 4's own field-
  retarget pass touches none of this test's assertions or the media-type
  choice-strip code path.
- Wave-2 Task 5 (collections state PR) found 3 more, confirmed identical
  on a `git stash -u` pristine baseline of the pre-task tree via a direct
  node-id rerun of `-k "collection and library"` (Tests/UI + Tests/Library,
  361 passed/3 failed on both branch and baseline):
  `Tests/UI/test_library_shell.py::
  test_library_starter_deep_link_opens_hidden_collection_or_note_route`
  (`WorkerFailed: AttributeError("'types.SimpleNamespace' object has no
  attribute 'active_authority'")` -- an unbound-fake-scope-service test
  fixture missing a newly-added attribute the real service now carries);
  `Tests/UI/test_library_shell.py::
  test_library_landing_continue_receipt_accepts_only_authoritative_source_scopes[browse-collections-expected_scope4]`
  (`state["library_continue_receipt"]` is `None` instead of the expected
  receipt dict); `Tests/Library/test_library_collections_service.py::
  test_get_library_collection_supported_types_round_trip_public_ids`
  (`member["source_ref"]` is a real ref string instead of the expected
  `None`) -- none touch a field or line this task's move edited; this
  task's own diff is a pure field relocation plus a 2-line `_BUDGETS`
  update.
- Wave-2 Task 6 (collections controller PR) reconfirmed the same 3
  Task-5 failures identical via the narrow `-k "collection and library"`
  check (Tests/UI + Tests/Library), plus a 4th, flip-flopping name not
  attributable to either tree: `Tests/UI/test_library_prompt_
  collections.py::test_library_screen_membership_load_retry_and_apply_
  retry_are_distinct` failed on the PRISTINE baseline run but not the
  branch run of that same narrow check (360p/4f baseline vs 361p/3f
  branch) -- a Prompts "Prompt Collections" test (the unrelated feature
  this task's own 3 excluded methods belong to), confirmed pure noise by
  a second, independent reproduction in the full xdist sweep's own
  branch-unique set. **New forward note: running the branch and baseline
  full xdist sweeps CONCURRENTLY (two 8-worker invocations sharing one
  machine) measurably amplifies flakiness beyond this recipe's historical
  ~330-340 backdrop** -- this task's own concurrent run measured 349
  failed/3890 passed (branch) vs 344 failed/3895 passed (baseline), both
  above the documented range, with 12 branch-unique and 7 baseline-unique
  names (vs the export/collections-state series' own 2-and-9-ish norms).
  11 of the 12 branch-unique names passed cleanly on a single-process
  combined re-run; the 1 that reproduced,
  `Tests/UI/test_library_media_reader_traversal_t22207.py::
  test_one_megabyte_markdown_document_is_not_reparsed_per_keystroke`,
  passed in TRUE isolation and reproduced identically on the PRISTINE
  baseline under the SAME combined-invocation conditions (a shared-state/
  ordering sensitivity to which OTHER tests ran earlier in the process,
  not to which code version is loaded) -- confirmed pre-existing, not a
  regression, and not Collections-related (Media reader cluster; this
  task's diff touches zero Media-reader code).
  **Correction (fix round 1, post-review): one of the 11 that passed
  cleanly, `Tests/UI/test_library_adaptive_reader_closeout.py::
  test_closeout_single_app_route_cycle`, is NOT unrelated to Collections
  -- its own `DESTINATION_CONTRACT` includes a `"collections"` entry and
  the test cycles every destination, which for "collections" traverses
  the shared reader-shell dispatcher calling two of this task's own moved
  methods (`_sync_library_collections_reader_layout_from_shell`,
  `_mirror_library_collections_reader_preference`).** It was re-verified
  with the strongest available method for a single test: temporarily
  `git checkout bca923b4c -- tldw_chatbook` inside the task's own
  worktree (confirmed via `git diff --stat` that only `library_screen.py`
  changed, i.e. a clean pre-controller-move state), the test run in true
  isolation there, then `git checkout HEAD -- tldw_chatbook` restored
  (confirmed `git status` clean after) -- **passes identically at HEAD
  and at base**, closing the question directly rather than by the flawed
  "the test's name doesn't mention Collections" inference the task's own
  first-draft report used. Any future subsystem's sweep-triage should
  check a failing/flaky test's OWN fixture/contract content (not just its
  name or file) before asserting it is unrelated to the subsystem being
  moved -- a destination-cycling test like this one will touch every
  subsystem's own dispatchers by design. **Future tasks should
  prefer running the branch and baseline full sweeps SEQUENTIALLY, not
  concurrently, when machine time allows** -- the concurrent shortcut
  used here to save wall-clock time cost real investigation effort this
  task's own report accounts for in full.
- Wave-3 Task 4 (search+RAG cleanup PR) found 1 more via the targeted
  regression battery, confirmed identical on a `git stash -u` pristine
  baseline of the pre-task tree (`801c5375e`), reproducing in true
  isolation on both trees:
  `Tests/UI/test_library_canvas_scoped_sync.py::
  test_notes_per_click_updates_keep_screen_and_canvas_identity` -- a
  Notes-only canvas-identity characterization test with no Search/RAG
  interaction; this task's own diff touches none of its assertions or the
  Notes canvas-sync path. Not investigated further (out of this task's
  subsystem scope), but recorded per this section's own mandate rather
  than left for the next task to rediscover.
- The same task's own full sequential xdist paired-baseline sweep found 2
  more among its 5 branch-unique names, confirmed identical on a SECOND
  `git stash -u` to the same pristine `801c5375e` tree, run in the same
  true-isolation combination as the original branch-unique triage:
  `Tests/UI/test_library_shell.py::
  test_library_media_page_error_retains_rows_and_gates_unsafe_controls`
  and `Tests/UI/test_screen_navigation.py::
  test_skills_route_lands_on_library_with_skills_row_selected` -- a Media
  page-error test and a Skills-route navigation test, neither touching
  Search/RAG; this task's own diff touches neither. The other 3 of the 5
  branch-unique names passed cleanly on the same combined re-run
  (ordinary xdist noise, not investigated further per §7's own
  precedent for a name that passes on re-run).
- Wave-3 Task 5 (wave close)'s own full sequential xdist paired-baseline
  sweep (branch 357 failed/3924 passed vs. baseline `a150fc766`, `git
  stash -u`, 349 failed/3932 passed; 347 shared, 10 branch-unique, 2
  baseline-unique) found 4 more, confirmed on a SECOND `git stash -u` to
  the same pristine `a150fc766` tree, combined single-process (2 of the
  10 branch-unique names already matched Task 4's own two entries just
  above, not re-derived): `Tests/UI/test_library_notes_reader.py::
  test_wide_editor_deep_link_keeps_reader_navigation_and_local_back` and
  `Tests/UI/test_screen_navigation.py::{test_generic_library_entry_lands_
  hub_on_first_visit, test_generic_reentry_returns_to_library_landing,
  test_library_screen_round_trip_returns_to_landing_with_rag_draft}` --
  a Notes reader test and three generic screen-navigation tests, none
  touching Search/RAG logic; this task's own diff is docstring/comment-
  only. The last of these, `..._with_rag_draft`, is the SAME name Task
  4's own sweep flagged as BASELINE-unique (§18's sweep evidence) --
  flipping which side it fails on between two different runs is itself
  strong independent evidence of pure run-to-run flakiness, not a
  regression tied to either tree. The other 4 of the 10 branch-unique
  names passed cleanly on the same combined re-run (ordinary xdist
  noise). **Zero real regressions.**
- Wave-5 Task 1 (ingest state PR)'s own full sequential xdist paired-baseline
  sweep (branch `12ba4fb13`, 356 failed/3989 passed vs. an ISOLATED-worktree
  baseline at `9e62dd8f7` -- `git worktree add` + its own venv, not a
  same-tree `git stash`/path-checkout overlay, after a same-tree overlay was
  interrupted mid-run by a session usage limit and had to be discarded and
  redone isolated -- 370 failed/3971 passed; 348 shared, 22 baseline-unique,
  8 branch-unique) found 8 branch-unique names, all resolved without a
  single unexplained one: 4 passed cleanly on a combined single-process
  re-run (`test_audio_cpp_model_library_handoff.py::
  test_audio_cpp_presentation_reveals_slow_load_once_and_keeps_error_retry`,
  `test_library_media_reader_flow.py::
  test_edit_metadata_from_read_routes_to_info_form_actions`,
  `test_library_media_reader_traversal_t22207.py::
  test_one_megabyte_markdown_document_is_not_reparsed_per_keystroke` --
  already documented above, wave-2 task 6 -- and `test_screen_navigation.py::
  test_search_route_round_trips_to_the_library_rag_row`); 2 reproduced
  identically in TRUE isolation on BOTH the branch and the isolated
  pristine-baseline worktree (`test_library_media_reader_no_change_sync_
  t22208.py::test_image_item_traversal_wall_time_probe` -- a new name for
  this list, a wall-clock timing probe by design -- and its sibling
  `test_no_change_traversal_builds_no_preview_and_copies_no_content`,
  already documented above at the wave-2-close entry as a branch-unique name
  that passed cleanly on rerun THERE; this task's own run instead reproduced
  it deterministically on both trees, a stronger and consistent escalation
  of the same "Media reader, load/timing-sensitive" characterization, not a
  contradiction); 1 more,
  `Tests/UI/test_screen_navigation.py::test_library_screen_round_trip_
  returns_to_landing_with_rag_draft`, is the SAME name already documented
  above (wave-3 task 5) as bidirectional run-to-run flakiness, reconfirmed
  reproducing identically on both trees here too; the last,
  `Tests/UI/test_library_shell.py::
  test_library_media_initial_error_is_unknown_and_retry_is_unique`, failed
  once in a combined run immediately following the 3-minute wall-time-probe
  test above but then passed 6 of 7 further isolated re-runs on the branch
  and 3 of 3 on the baseline -- ordinary load-adjacent flakiness with no
  causal link to this task's own field-move diff (Media error-retry logic
  untouched by it). None of the 8 touches Ingest code or this task's own
  diff. **Zero real regressions.** Forward note on method, not just result:
  a same-tree `git checkout <base> -- tldw_chatbook Tests` overlay is FRAGILE
  across a long-running background sweep -- an external restore-to-HEAD
  (session interruption recovery) mid-sweep silently invalidates whatever
  that sweep was reading, with no error of its own. A `git worktree add`
  (its own directory, its own venv) is immune to this class of corruption
  and should be the DEFAULT method for any baseline comparison expected to
  run for many minutes, not merely a fallback for when the overlay method is
  unavailable.
- Wave-5 Task 2 (ingest controller PR)'s own full sequential xdist paired-
  baseline sweep (branch `68a896993`, 358 failed/3992 passed vs. an
  ISOLATED-worktree baseline at `74a6f5774`, 356 failed/3989 passed; 350
  shared, 6 baseline-unique, 8 branch-unique) found 8 branch-unique names,
  all resolved: 6 passed cleanly on a combined single-process re-run
  (`test_library_media_reader_match_nav_t22209.py::test_a_new_document_
  rescans_for_the_same_query`, `test_library_prompt_collections.py::
  test_library_screen_manager_create_search_rename_and_explicit_all`,
  `test_library_prompts_canvas.py::{test_library_prompt_pager_first_and_
  filter_failure_states[size0], test_library_prompt_undo_refreshes_
  applied_page_and_preserves_basket}`, `test_library_shell.py::{test_
  library_media_durable_mutation_gates_and_refreshes_applied_scope[True],
  test_library_shell_blank_note_typed_then_deleted_all_is_gc_from_real_
  db}`); 2 reproduced identically in the same combined re-run --
  `test_library_notes_reader.py::test_wide_editor_deep_link_keeps_reader_
  navigation_and_local_back` is the SAME name already documented above
  (wave-3 task 5) as bidirectional run-to-run flakiness, reconfirmed here
  too, and `test_library_media_reader_traversal_t22207.py::test_loading_
  banner_paints_in_place_without_body_rebuild` is a NEW name, confirmed
  pre-existing by reproducing identically in TRUE isolation on the
  isolated pristine-baseline worktree (a Media-reader loading-banner
  paint test; this task's own diff touches zero Media-reader code). None
  of the 8 touches Ingest code or this task's own diff. **Zero real
  regressions.**
- Wave-5 Task 3 (ingest cleanup PR)'s own targeted battery (16 of the 17
  files this task edited -- the content-grep-derived set, plus `test_
  library_url_ingest_submit.py` for its own false-positive-only mention;
  run together, single process) found 8 new failures,
  confirmed identical on a `git stash -u` pristine baseline of the
  pre-task tree via the same 8 node-ids: `Tests/UI/test_library_ingest_
  canvas.py::test_progress_detail_paints_below_row_without_obscuring_
  actions_or_neighbor[size0/size1]` (a CSS background/foreground
  color-parity assertion between a progress row and its detail line);
  `Tests/UI/test_library_ingest_retry_last.py::test_registry_ticks_only_
  reflow_footer_when_retry_availability_changes` (a footer-shortcut-list
  equality assertion, one extra `("library", ...)` entry present);
  `Tests/UI/test_library_resize_focus_gates_t23025.py::test_tab_focus_
  path_library_query_volume_is_bounded` (a DOM-query-count budget, 4
  observed vs. an asserted ceiling of 1); `Tests/UI/test_library_ingest_
  structural.py::{test_fold_hint_is_pinned_not_scrolled, test_outcome_
  lines_paint_heavier_than_the_tooling_summary, test_every_canvas_
  focusable_changes_at_the_glyph_level_on_focus}` (CSS-geometry/
  focus-styling assertions); and `Tests/Library/test_ingest_preflight_
  egress.py::test_the_probe_reports_a_redirect_as_an_answered_status_not_
  an_error` (an environment-dependent real network-egress-probe outcome).
  None touches Ingest state/controller code or this task's own diff
  (field-retarget, delegator deletion, dead-import removal, docstring
  fixes) -- all 8 reproduce byte-for-byte identically on the pristine
  pre-task tree. **Zero real regressions.**
- The same task's own full sequential xdist paired-baseline sweep
  (`Tests/UI -k "library" -p no:randomly -q -n 8 --dist worksteal`,
  branch then an isolated `git worktree` at `e3d85ad21`): branch 356
  failed/3994 passed (1435.08s) vs. baseline 358 failed/3992 passed
  (1499.26s); 351 shared, 7 baseline-unique (not investigated, per
  precedent), 5 branch-unique, all resolved on a combined single-process
  rerun (`test_library_media_reader_traversal_t22207.py::{test_focus_
  traversal_builds_zero_bodies_for_pass_through_rows, test_one_megabyte_
  markdown_document_is_not_reparsed_per_keystroke}` -- the second already
  documented above, wave-2 task 6/wave-5 task 1, reconfirmed a third
  time; `test_library_prompts_canvas.py::{test_library_prompt_history_
  no_change_keeps_selection_and_retry_available, test_library_prompt_
  pager_first_and_filter_failure_states[size0], test_library_prompts_
  stale_search_cannot_restore_an_old_filter_caret}` -- the pager test is
  the SAME name already documented above, wave-5 task 2, as passing
  cleanly on rerun there too). None of the 5 touches Ingest code or this
  task's own diff (all Media-reader/Prompts-canvas). **Zero real
  regressions.** **New forward observation**: BOTH runs independently
  developed a massive, near-identical burst of `test_library_shell.py::
  test_library_note_*` DOM-mount-timeout failures concentrated in the
  final ~3% of each run (351 of the 356/358 total failures overlap,
  almost entirely from this cluster) -- `pytest`'s own `fd_leak_sentinel`
  plugin reported "open file descriptors grew by 274 over the test
  session (start=14, end=288, limit=200)" on an unrelated standalone
  single-file rerun of `test_library_shell.py` during this same task's
  own verification, suggesting file-descriptor exhaustion accumulating
  over a long single test session -- not this diff -- is the likely
  mechanism behind the late-run failure cascade both trees share
  identically. Recorded as a lead for whichever future task next
  investigates `Tests/UI`'s own sweep-flakiness backdrop, not chased
  further here (out of this task's own scope, and already proven
  non-diff-attributable by the baseline pairing).
- Wave-5 Task 4 (wave close)'s own full sequential xdist paired-baseline
  sweep (branch `5b9c7bdf4`+close, 356 failed/3994 passed vs. an ISOLATED
  worktree baseline at `9e62dd8f7`, 356 failed/3985 passed; 351 shared, 5
  baseline-unique, 5 branch-unique) found 1 more genuinely new name among
  its 5 branch-unique (the other 4 all matched names already documented
  above -- wave-5 task 2's own `test_loading_banner_paints_in_place_
  without_body_rebuild` entry, wave-3 task 5's `test_wide_editor_deep_
  link_keeps_reader_navigation_and_local_back`, and wave-4 close's/wave-5
  task 1's own two flaky-on-rerun entries):
  `Tests/UI/test_library_shell.py::test_library_note_compact_deep_link_
  intent_opens_notes_stage[context2-#library-note-body-editor-False]` --
  a Notes compact-layout deep-link test, confirmed pre-existing by
  reproducing identically (the same 30s DOM-mount-timeout signature) in
  TRUE isolation on BOTH the branch and the isolated pristine baseline
  worktree (not merely a combined-run artifact -- an initial combined
  baseline run alongside an unrelated Media test showed it passing, which
  a follow-up true-isolation rerun on the SAME baseline tree overturned,
  underscoring that a combined-run result is not sufficient evidence on
  its own for a timing-sensitive DOM-mount test). This task's own diff is
  doc-only (recipe, a `.git-blame-ignore-revs` addition, a backlog
  filing); it touches neither Ingest nor Notes code. **Zero real
  regressions across the whole wave-5 span.**
- **A standing row this list should have carried since task-31203 and did
  not**, named here rather than left for a seventh series to re-derive:
  `Tests/Architecture/test_library_modules_size_ratchet.py::
  test_controller_does_not_grow_past_its_budget[tldw_chatbook/UI/Library_
  Modules/library_media_browse_controller.py]`. It is the controller-ratchet
  twin of the two `chat_screen.py` screen-ratchet rows already listed above
  — concurrent, unrelated growth in a file no Library extraction series
  touches — and every wave-6 task dismissed it as "the documented
  pre-existing row" while §7 in fact documented only the `chat_screen.py`
  pair. Proven pre-existing by construction, the same way those two are:
  no Library extraction PR has ever edited that controller or its budget
  row.
- **Wave-6 Task 1 (prompts state PR) found 17 more, all in prompt-named
  test files, all reconfirmed byte-identically on a pristine baseline at
  the wave-6 RED commit (`a41cbe8c6`, screen untouched — 18 shared
  failures of which the 18th, `test_library_choice_strips.py::
  test_media_type_strip_works_in_both_layouts`, was already documented
  above at wave-2 task 4).** They are a dev-state backdrop the wave
  inherited, in four clusters:
  - **5 CSS-bundle-parity `_css_block` assertions** reading
    `tldw_chatbook/css/tldw_cli_modular.tcss` + `_agentic_terminal.tcss`
    for `#library-prompts-*`/`.library-prompt-row` blocks that now live in
    the per-screen bundle `screen_agentic_library.tcss`:
    `test_library_prompt_row_class_matches_notes_row_visual_parity`,
    `test_library_prompts_header_filter_empty_have_css_blocks`,
    `test_library_prompt_editor_field_css_blocks_match_notes_editor_parity`,
    `test_library_prompt_field_hint_css_block_matches_field_label_parity`,
    `test_library_prompts_import_row_css_blocks_match_filter_status_parity`.
    (The CSS moved; the assertions still read the old bundles. Not a
    Library-decomposition concern.)
  - **4 `test_library_prompt_history_geometry_uses_only_the_outer_editor_
    scroll[dirty-size0..3]`** — CSS-geometry parametrizations.
  - **4 `test_library_prompt_bulk_delete_focus_and_refresh_are_exactly_
    once[…]`.**
  - **4 others**:
    `test_library_prompts_unmount_revokes_late_apply_before_workspace_
    shutdown`, `test_library_shell_create_prompt_save_creates_and_
    increments_count`, `test_library_prompt_import_blocks_undo_until_
    import_settles`, `test_cancelled_prompt_import_retains_writer_
    ownership_until_commit`.
- **Wave-6 Task 1 also proved 15 `Tests/Architecture/` failures
  pre-existing NAME-FOR-NAME at the wave-6 base**, by re-running the
  identical 15 node-ids at `a41cbe8c6` (15 failed / 166 passed / 1 skipped)
  — worth listing because three of them key on `(file, line)` tuples and
  are therefore the shape a pure move is most likely to break, so a future
  series will otherwise spend the same time re-deriving them:
  `test_console_realtime_controller_boundary` (1),
  `test_console_review_selection_controller_boundary` (1),
  `test_console_wave6_closeout_inventory` (1),
  `test_console_wave6_inventory` (3), `test_default_timeout_session_guard`
  (1), `test_persistent_diagnostic_inventory` (2),
  `test_progress_widget_clock_guard` (1),
  **`test_timer_path_static_update_inventory` (3 — the `(file, line)`-keyed
  `CLASSIFIED_SITES` census)**, `test_worker_exclusive_group_inventory` (2).
  Independently: neither `test_timer_path_static_update_inventory.py` nor
  `test_worker_exclusive_group_inventory.py` contains a single reference to
  `library_screen`, so no `(file, line)` key of theirs could have gone
  stale from a Library move at all. Wave-6 task 2 re-ran the same 15 (plus
  the 3 ratchet rows = 18) at ITS parent and `diff`ed the sorted name lists
  to **IDENTICAL**.
- **`Tests/Performance/test_ui_ready_module_census.py` flaps against a
  ZERO-headroom pin, identically on trees that do not contain the change.**
  The pin is 972 and the warm-boot measurement IS 972; under load it
  measures **974** and fails with byte-identical assertion text on the
  branch and on an ISOLATED baseline worktree at the parent. Wave-6 task 3
  characterized the flap properly rather than by a single lucky run: **8
  passed / 2 failed over 10 isolated single-node runs on a quiet machine**
  (3 competing processes) — so it is NOT purely load-gated. Zero of the 25
  modules the failure names is a Library module (14 are
  `tldw_chatbook.Chat.console_*`; the rest are DB, LLM_Calls, Scheduling,
  Navigation, Console_Modules and Widgets), and the Library work only ever
  REMOVES modules from the first-paint window via the born-lazy controller
  import. **Report this one as a red when it fires** — an earlier draft of
  the wave-6 task-3 battery reported only the lucky 46/3 outcome as if it
  were "the" result, which is the failure mode a flapping guard invites.

  **Read the guard's own policy before proposing a fix, because it forbids
  the obvious one.** Its module docstring states: "RATCHET (TASK-23029 /
  ADR-097, `backlog/decisions/097-boot-budget-ratchets.md`):
  `MAX_TLDW_MODULES_AT_UI_READY` **never rises**. On a breach, defer the
  new mount-leg cost or shed equivalent cost elsewhere in the same PR; the
  only other path is an explicit owner exception recorded in the ADR's
  exception ledger." So "raise the pin with some headroom" is not a
  conforming resolution at all. And the same docstring documents the
  tolerated run-to-run wobble as **±1 module** — the observed breach is
  **+2**, which is outside it. This is therefore a genuine ADR-097 breach
  owned by whatever work added those residents, not a guard that merely
  needs slack. Filed as **TASK-31816** (dev-owned; dev's own `06acf148f`,
  "perf: defer Library and Settings runtime pre-import payload", is the
  precedent for the paydown direction); remove this entry when that lands.
- **Wave-6 Task 4 (wave close) found 2 more in `Tests/Library/`**, surfaced
  by widening the paired sweep to that whole root and confirmed by the
  pairing itself — both fail on an ISOLATED worktree at the wave-6 start
  commit with byte-identical node names, in the same run that produced 22
  shared / 0 branch-unique / 0 baseline-unique:
  `Tests/Library/test_agent_chunk_student_story.py::test_student_story_
  chapter_notes_from_stored_chunks_only` and
  `Tests/Library/test_library_skills_state.py::test_shadow_name_set_stays_
  in_sync_with_real_sources`. Neither touches Prompts code. They are listed
  here because `Tests/Library/` had only ever been swept in narrow,
  subsystem-filtered slices before — the first unfiltered run of the whole
  root is what made them visible.
- **Wave-7 Task 1 (media state PR) found 3 more**, each proven at the wave-7
  start commit `83e17323e` in an ISOLATED `git worktree` with its own `uv
  venv` (verified resolving its own tree), not by argument:
  - `Tests/UI/test_library_media_return_settlement.py::test_viewer_return_
    waits_for_geometry_then_scrolls_before_row_focus` and
    `::test_authoritative_recompose_rearms_before_replacement_geometry`.
    Both fail with the **byte-identical** `assert (0, 45) == (0, 42)` — a
    scroll-offset geometry comparison — and the whole file measures **2
    failed / 42 passed on the branch AND 2 failed / 42 passed on the
    isolated pristine baseline**, same two names. **These are worth more
    than an ordinary flake entry precisely because they sit INSIDE the
    cluster the wave moves** (`return_settlement`,
    `last_exact_settlement`, `successful_focus_ownership`) — the first
    thing a reviewer suspects — so they are proven pre-existing rather
    than argued to be. Re-confirmed by wave-7 tasks 2 and 3.
  - `Tests/Architecture/test_persona_visual_runtime_boundary.py::test_
    persona_visual_modules_stay_outside_other_runtime_and_ui_boundaries` —
    1 failed / 2 passed at `83e17323e` in the isolated worktree, identical.
    A Persona-visual module-boundary check with no Library relationship;
    it surfaced only because task 1 ran the whole `Tests/Architecture`
    root rather than a Library-filtered slice.
- **Wave-7 Task 3 (media cleanup) surfaced two more names; both earn their
  place for the METHOD they illustrate, not only for the name.**
  - `Tests/UI/test_library_selection_updates.py::test_tier1_toggle_falls_
    back_to_recompose_on_query_one_failure` is **already documented above**
    (found by Task 9, wave 1) — recorded here only because wave-7 task 3
    met it as an apparently NEW red and had to re-derive it. It fired for
    the first time in this program's wave batteries because that file had
    never been in one: the wave-7 fix round added a media guard to it
    (`test_media_row_toggle_resolves_the_dotted_state_path`, §3's fifth
    spelling) and running the file for the first time surfaced its
    neighbour. Paired: branch **1 failed / 6 passed** vs isolated parent
    **1 failed / 5 passed** — the delta is EXACTLY the new passing guard.
    **The lesson is the one this entry's own original (Task 9's, above)
    already warns about, now with a second incident: a red that fails on
    BOTH sides of a paired sweep is invisible to the sweep's DIFF, and only
    a per-file run finds it.**
  - `Tests/UI/test_screen_navigation.py::test_media_route_round_trips_to_
    the_library_media_row` — a route-landing race, `assert 'Screen' ==
    'LibraryScreen'`. **5 failed / 5 runs alone on the branch; 2 failed / 3
    runs alone at the isolated parent `78186d159`**, same assertion. It is
    the same family this file already contributes to this list across waves
    3 and 5 (`test_search_route_round_trips_to_the_library_rag_row`,
    `test_library_screen_round_trip_returns_to_landing_with_rag_draft`,
    `test_generic_library_entry_lands_hub_on_first_visit`, …), and in the
    run that surfaced it a RAG-named sibling was the BASELINE-unique name
    while this media-named one was the branch-unique — §7's own
    bidirectional signature of run-to-run flakiness. Filed as
    **TASK-31881**; remove this entry when that lands.
- **Wave-7 Task 4 (wave close) found 1 more, deterministic on both trees:**
  `Tests/UI/test_study_origin_navigation.py::test_home_origin_does_not_leak_
  into_later_library_entry` — **10 failed / 10 isolated runs on the branch
  AND 10 / 10 at an isolated worktree on the wave-7 start commit
  `83e17323e`**. It surfaced as branch-UNIQUE in the paired sweep, i.e. it
  PASSED in the baseline's xdist run, on a tree where it is 10/10 red alone;
  the isolated verdict governs because it is the one identical on both
  trees. A Home-origin navigation-leak test; this wave's diff touches
  neither.
- ~~Wave-7 Task 4 (wave close) — `test_row_toggle_patcher_rebuilds_marker_
  label_both_directions`~~ **CLOSED by TASK-31880 (2026-09-08, phase C's
  opening move); entry removed per its AC#4.** Verdict: the ASSERTION was
  stale, not the label — task-30043 (2026-09-03) deliberately renamed
  media's select-mode bulk actions to the short words "Export"/"Delete" for
  the ~40-col items pane and did not update this test. A second, quieter
  staleness sat behind it: task-28007 (2026-09-04) added an in-place
  "Analyze" flip that calls a SCREEN method the test's duck-typed app
  stand-in never had, so the dispatcher's blanket `except` had silently
  rerouted every toggle here onto the full-recompose fallback. Both fixed
  test-side; the real-row media `_apply_library_row_toggle` coverage this
  list said the red was blocking is live again, and the test now pins
  widget IDENTITY across each toggle so a silent fallback fails loudly.
  The lesson it produced — **ask what a pre-existing red is BLOCKING before
  filing it as "pre-existing, not mine"** — is kept at §22 lesson 6.
- **Wave-8 Task 1 (notes state PR) found 3 more:**
  - `Tests/UI/test_library_recompose_ratchet.py::test_library_screen_whole_
    screen_recompose_count_is_ratcheted` — *"statement-level whole-screen
    recompose sites: 66 found, 63 allowed"*, **byte-identically on the
    branch and at an isolated worktree on the wave-8 start `889e12b86`**.
    Dev-side creep against a stale pin; no Library extraction PR added a
    recompose site (a state PR moves fields only, and the method count was
    unchanged at 1290 when it was found). Measured identically by tasks 1,
    2, 3 and this close. Dev's row; dev re-pins it.
  - `Tests/UI/test_library_file_notes_workspace.py::test_production_compact_
    folder_files_disclosure_and_states_are_painted` — a paint settle race
    (`assert 'Export exact copy' in 'Saved'` on
    `Button(id='file-notes-save-copy')`), red on BOTH trees with the
    identical assertion: **6/10 branch, 3/10 isolated parent** in a matched,
    interleaved batch. BOTH rates recorded, per the disposition ladder — the
    branch's 6/10 is not soft-pedalled, it is simply higher than the
    parent's 3/10 on a test that is red on the parent too.
  - `Tests/Notes/test_notes_sync_cutover.py::test_library_screen_has_no_
    legacy_timer_worker_or_mutating_handler` — red at `889e12b86`, and
    **turned GREEN by the notes state move for a reason the guard did not
    intend**. It AST-walks `library_screen.py` for any `ast.Attribute` whose
    name starts with `_library_notes_auto_sync_timer`; after the cleanup the
    field is spelled only `self._notes_state.auto_sync_timer`, whose `attr`
    is `auto_sync_timer`, so the census can never see it again, in any file,
    at any revision. The guard is now **passing, permanently vacuous with
    respect to the field it was written to catch, and not naively
    retargetable** (pointed at `library_notes_controller.py` its method-name
    prefix census reports exactly one violation,
    `_library_notes_sync_controller` — the WIRING binding accessor, a false
    positive). Disclosed rather than banked at every step; the product
    decision is filed (§25).

## 8. Subsystem order (spec, "Order of work")

Sequenced cold-to-hot so the conversations exemplar never fights rebases,
and hot subsystems migrate in short, fast series once the recipe above is
rehearsed. Churn = commits touching `library_screen.py` in the trailing 30
days whose subjects name the subsystem (measured 2026-09-01):

| Order | Subsystem | Churn | Notes |
|---|---|---|---|
| 1 | **conversations** (exemplar) — **complete** (Tasks 6–9) | 10 | 68 methods, 19 fields (2026-09-01 estimate); see §11 for the series' actual, as-landed numbers |
| 2 | **export** — **complete** (wave-2 Tasks 2–4) | 3 | 13 fields moved; 22 of 51 "export"-named method candidates moved / 29 excluded (18 other-subsystem, 2 `@work` framework-decorator self-type-assertion hazard, 9 unbound-fake-self/silent-Mock test bypasses); see §12 for the series' actual, as-landed numbers |
| 2 | **collections** — **complete** (wave-2 Tasks 5–7) | 6 | 26 fields moved (1 wiring field stayed); 64 of 67 "collection"-named method candidates moved / 3 excluded (Prompts-owned); see §13–§15 for the series' actual, as-landed numbers |
| 2 | **search + RAG** — **complete** (wave-3 Tasks 2–4, task-31203) | 6 + 16 | Deferred from wave-2 (search alone was BLOCKED at the entanglement gate, wave-2 Task 8) into ONE combined series once RAG's own pool was folded in. 20 fields moved to `LibraryRagSearchState`; 42 of 50 combined "search"+"rag"-named method candidates moved to `LibraryRagSearchController` (3 Prompts-owned + 7 Media-owned excluded from the raw 60 name matches before the 50-candidate cluster is even formed; of the 50, 8 excluded: 3 `@work` framework-decorator hazard, 1 module-globals-coupling, 4 instance-attribute-monkeypatch test bypass); 12 of 42 screen delegators pruned at cleanup. See §18 for the series' actual, as-landed numbers |
| 3 | **skills** — **complete** (wave-4 Tasks 1–3) | 15 | 36 fields moved to `LibrarySkillsState` (a three-way prefix split: 26 `_library_skill_*` singular + 9 `_library_skills_*` plural + 1 bare `_selected_skill_name`, resolved by a single `skill_state_shim_attr()` function rather than two independent frozensets); 86 of 127 "skill"-named method candidates moved to ONE `LibrarySkillsController` (41 excluded: 6 merely-delegate-to-existing-controller properties, 27 unbound-fake-self, 1 instance-attribute monkeypatch, 1 module-globals coupling, 6 bare-self-as-identity-argument hazard — plus 1 CRITICAL unbound-attribute-escape (`getattr(self, "focused", None)` with no corresponding property) found by post-landing review rather than the pre-landing battery, fixed with a fail-without/pass-with covering test); 16 of 86 screen delegators pruned at cleanup. This series' own two battery-caught regressions (§3's sixth bypass shape) and the review-found seventh instance widened that bypass catalogue for every subsequent subsystem. See §19 for the series' actual, as-landed numbers |
| 3 | **ingest** — **complete** (wave-5 Tasks 1–3) | 23 | 20 fields moved to `LibraryIngestState` (single `_library_ingest_` prefix, no plural variant); 56 of 78 "ingest"-named method candidates moved to ONE `LibraryIngestController` (22 excluded: 4 `@work` framework-decorator hazard, 3 module-globals-coupling, 9 unbound-fake-self/`object.__new__`-bypass, 6 instance-attribute-monkeypatch); 6 of 56 screen delegators pruned at cleanup. This series' own state PR found the "seventh bypass shape" (an `object.__new__`-bypassed fixture's flat-name seed breaking the instant the state shim installs, not deferrable to cleanup) — a review-found CRITICAL: 2 tests left RED at HEAD in `Tests/UI/test_parakeet_v2_install_ui.py`, the one file whose filename and test names contain neither "ingest" nor "library" and which the task's own `-k`-filtered sweep therefore could not see, a no-red-ships violation (the same task's separate 24-vs-27-site count error in its own report was a distinct Important finding, not this CRITICAL) — and its controller PR's post-landing review found a SECOND review-found CRITICAL, the "eighth" bypass shape (a moved body's bare module global patched at the OLD module path by a green-but-vacuous test, `_resolve_ingest_source`) — both widened the bypass catalogue for every subsequent subsystem. See §20 for the series' actual, as-landed numbers, and §20's own "Wave-5 close" subsection for the wave-level pin trajectory, verification battery, and lessons |
| 4 | **prompts** — **complete** (wave-6 Tasks 1–3) | 41 | 43 fields moved to `LibraryPromptsState` (a three-way prefix split, the skills precedent: 31 `_library_prompt_*` singular + 11 `_library_prompts_*` plural + 1 bare `_selected_prompt_id`, resolved by a single `prompt_state_shim_attr()`; 3 further prompt-named `__init__` attributes are WIRING — live `LibraryPromptHistoryController`/`LibraryPromptBrowseController`/`LibraryPromptCollectionsController` instances — and stayed on the screen); 139 of 161 "prompt"-named method candidates moved to ONE `LibraryPromptsController`, the largest single move of this program (22 excluded: 14 unbound-fake-self, 3 instance-attribute-monkeypatch, 2 screen-identity, 2 module-globals-coupling, 1 merely-delegate-to-existing-controller property); 39 of 139 screen delegators pruned at cleanup (~28%). This series' cleanup found a genuinely NEW delegator-prune hazard the prior five did not: Textual's `on_<Message>` NAME-dispatched handlers (`MessagePump._get_dispatch_methods` resolves them off `Message.handler_name`, not off `@on`), which a reference-count census reports as zero-referenced and whose deletion would silently unhook the screen from six messages — folded into §4's transform whitelist as its THIRD member, since media and notes both almost certainly own name-dispatched handlers too. See §21 for the series' actual, as-landed numbers, and §21's own "Wave-6 close" subsection for the wave-level pin trajectory, verification battery, sweep evidence and lessons |
| 4 | **media** — **complete** (wave-7 Tasks 1–3) | 55 | 82 of 85 media-named attributes moved to `LibraryMediaState` (TWO prefix families, not three: `_library_media_*` for 81 + the bare `_selected_media_id`; "media" is already singular and plural, so no plural constant exists. The other 3 are 2 WIRING — live `LibraryMediaBrowseController`/`LibraryMediaTrashBrowseController` instances — and 1 BLOCKED, `_library_pending_list_entry_media_return`, a member of a four-field shell family whose writers span Media/Notes/Prompts/Skills); 140 of 251 media-named method candidates moved to ONE `LibraryMediaController` (**111 exclusions**, the largest exclusion set of this program: 73 unbound-fake-self, 16 instance-attribute-monkeypatch, 8 `inspect.getsource` source-census, 4 module-globals-coupling, 3 screen-identity in a MEMBERSHIP form — `self in <widget>.ancestors`, which §3's own `is`/`is not` census cannot see — 2 class-monkeypatch, 2 bypassed-construction lifecycle, 1 callback-identity, 1 shared shell helper, 1 generic dispatcher). At **44%** of the cluster that is by far the highest exclusion rate of the program, and the cause is TEST DEBT, not entanglement: **89 of the 111** are unbound-fake-self (73) or instance-attribute monkeypatch (16) — fixture shapes, each removable by retargeting a test — against just 4 module-globals-coupling and 5 genuine screen-identity/lifecycle couplings. **7 of the 16 monkeypatch exclusions have ZERO mover callers today** (`_analyze_one_library_media_item`, `_exit_library_media_select_mode`, `_focus_library_media_grip_if_current`, `_library_media_unanalyzed_ids`, `_notify_library_media_analysis_warning`, `_request_library_media_type`, `_start_library_media_analyze`), i.e. they are held by §3's conservative opening rule rather than by a demonstrated bypass, and are the named MOVE candidates for a later, separately-motivated PR — re-evaluated at the cleanup and DECLINED, see §22. 22 of 140 screen delegators pruned at cleanup (15.71%). Media owns ZERO `on_<message>` name-dispatched handlers, so §4's third whitelist member is inert here. Its cleanup is the largest of the program — 36 CHANGED `Tests/` files across four roots (UI 32, Architecture 2, Live 1, Media 1; zero in `Tests/Library`, whose only hit was prose), driven by a boundary-matched census of the 82 moved field names measuring 1,214 occurrences across 36 files at task 1 and 1,204 across 34 at the wave close's own re-derivation. The two 36s are DIFFERENT file sets whose roots do not coincide (census: UI 31 / Library 1 / Architecture 1 / Live 1, zero in `Tests/Media`); the "five roots" figure quoted earlier in this program is their union — see §22 — and added a FIFTH census spelling to §3: a COMPUTED attribute name (`ast.JoinedStr`) in a shared dispatcher, invisible to all four prior spellings and a silent production defect if missed. See §22 for the series' actual, as-landed numbers |
| 4 | **notes** — **complete** (wave-8 Tasks 1–3) | 72 | The FINAL extraction wave. 100 of 105 notes-named `__init__` attributes moved to `LibraryNotesState` — FOUR prefix families, one more than any prior subsystem (73 `_library_notes_*`, 21 `_library_note_*`, 5 `_library_file_notes_*` and the bare `_selected_note_id`), because notes owns TWO reader destinations (`"notes"` and `"notes_files"`) and the Folder-Files family must keep its marker or all three reader-preferences pairs collapse onto one field. The other 5 are 3 WIRING (live `LibraryNoteImportController`/`LibraryNotesSyncController`/`DatabaseNoteSessionCoordinator` instances) and 2 BLOCKED (`_library_notes_programmatic_focus_target`, `_library_notes_restoring_focus` — the only 2 of 12 cross-tagged fields with an other-subsystem-named WRITER; the other 10 are read-only from Media and moved, which is the read/write refinement of §2's ≥2-subsystems rule this series made explicit). 185 of 285 notes-named method candidates moved to ONE `LibraryNotesController` (**100 exclusions** across 11 disjoint classes: 57 unbound-fake-self, 11 in-file `LibraryScreen.<x>(self, …)` targets, 8 callers of that shape, 8 instance-attribute-monkeypatch, 5 not-notes-owned, 4 `_library_note_session` projection-property family, 3 shared shell helper, 1 class-monkeypatch, 1 module-globals-coupling, 1 `partial(LibraryScreen.<x>, self, …)` target found by the BATTERY, 1 test-bound-and-captured). Notes owns ZERO `on_<message>` name-dispatched handlers — its 93 `@on` methods carry 36 Message-typed decorators over 35 names and NOT ONE `Message.handler_name` equals its method's name — so §4's third whitelist member is inert here too, proven both directions and pinned by `test_no_notes_handler_is_name_dispatched_by_textual`. 26 of 185 screen delegators pruned at cleanup (14.05%). The cleanup is the second largest of the program — 1,031 attribute retargets across 26 `Tests/` files in THREE roots (`Tests/UI` 24, `Tests/Live` 1, `Tests/ProductionApp` 1 — zero in `Tests/Architecture`), 12 fixture nestings, 571 screen-side retargets and 43 `getattr` receiver fixes. (**That breakdown shipped once as "26 files in four roots (UI 22, Live 1, ProductionApp 1, Architecture 2)" — a fourth, non-existent set**, splicing the RETARGET set's total onto the CHANGED set's roots. The changed set is 32 files in four roots: UI 27, Architecture 3, Live 1, ProductionApp 1. This is §22's own two-36s lesson recurring inside the very series that recorded it, and it is left visible here rather than quietly deleted: **when two derived counts describe overlapping file sets, name which set every component of a breakdown belongs to, or the breakdown will end up describing neither.**) It added a SIXTH census spelling to §3 (an unbound `LibraryScreen.<name>` `ast.Attribute` inside any enclosing expression, from task 2's `partial` incident) plus the first DUAL-RECEIVER form of §3's fifth spelling: notes hands the shared `canvas_sync.py` dispatchers a bare controller `self` from 26 moved bodies at 31 call sites, so a dotted `_notes_state.…` spelling that resolves only on the screen is half a fix, and the guard has to exercise both receivers or it passes vacuously (mutation-verified both ways). See §23 for the series' actual, as-landed numbers |
| 5 | final shell pass | — | residual focus/lifecycle plumbing, delegator table tidy, `compose_content` reduced to the region-yielding skeleton — NOT part of the eight-wave extraction program, which closed at wave 8 |

**All nine subsystems are landed.** Roughly 35–50 small PRs were planned;
every intermediate state shipped (no feature freeze, per the plan's Global
Constraints — never two subsystems' extraction PRs in flight at once).
**§25 is the program close**: the whole-wave trajectory, the landed
architecture, the reusable artifacts, and the phase-C handoff.

Phase C (region ownership — moving canvas-origin `@on` handlers and state
into the already-existing canvas widgets) is a separate, later, explicitly
behaviour-changing series per subsystem, gated on that subsystem's phase-A
series being fully landed including cleanup, dense mounted coverage, and a
concrete motivating change. That gate is now open for every subsystem.
**First motivated candidates: media and notes**, motivated by the measured
139–380 ms rail-mode-switch main-thread freeze (§9's probe is that fix's
before/after acceptance evidence). **Media has since GRADUATED** (2026-09-09,
four tasks on `feat/library-phase-c-resident-canvas`): the switch now blocks
the main thread for 51–78 ms with the whole-screen recompose eliminated — the
full close is **§26**. Notes is the next candidate (spec §"Notes-graduation
readiness"). See the spec's "Phase C — region ownership" section and **§25's
phase-C handoff** — which names the probe baseline, the mount-storm
acceptance target, TASK-31880 as the coverage gate, and `canvas_sync.py` as
the first surface — before starting; out of scope for this recipe's pure-move
PRs.

## 9. Probe usage — before/after evidence

`Helper_Scripts/library_click_probe.py` boots the real `LibraryScreen`
headless, clicks through the rail modes, and reports per-click settle time,
max main-thread gap, recompose/full-update counts, and widget mount/removal
counts. Headless numbers exclude terminal-write cost (paint-to-terminal
bytes are not produced without a real terminal) — this is a main-thread
compute-and-DOM instrument, not end-to-end latency; that framing is honest
noise-tolerance, not a limitation to work around.

```bash
.venv/bin/python Helper_Scripts/library_click_probe.py
```

Run it and keep the report table before starting a controller-move PR
(Task 7/8-shaped work, not the state or cleanup PRs, since only a
controller move touches code that runs during a click) and again after, as
the PR's "a pure move must not move these numbers outside noise" evidence.
A pure move changing *where* code lives must not change the click-latency
numbers; a checkpoint that drifts is a signal the move was not pure and is
grounds to stop and investigate before merging, not to update the recipe.

**The media row-open rows (TASK-41761).** After the rail clicks the same run
opens media rows 0 and 1 in turn, six times each, and leaves the viewer
between opens. Two columns at the end of the table are new: `paint`, the time
from the press to the first frame that holds that item's text in the reader,
and `wrcmp`, every `Widget.recompose` that ran (`recmp` sees only a screen's
`refresh(recompose=True)`, §26). The lines under the table give each row's
median without its first open, which pays the one-off costs. The argument
(`0` or `1`) is the row opened first.

A move must run these rows, as the same order-swapped pair, when it touches
the row-open path: `handle_library_media_row`, the detail load
(`_refresh_library_media_detail`) and its arrival projection, the viewer or
its content body, or the reader layout. **They do not time the exit back to
the list:** `_exit_library_media_viewer` runs between two opens, outside
every column. §26's teardown probe and the rail rows never press a media row,
so a move judged on them alone leaves this path untimed (that is how
TASK-36952.3.3 and .3.6 moved it). Judge it like the rest of the table:
`mnt`, `wrcmp`, `recmp` and `full` are the verdict, `paint` is the context
(about 3 ms of it is the probe's own check), and `full` reads 0 here because
a row open paints by partial update.

The probe runs in the test suite's sandbox profile, set up before any app
import, and refuses to start if a profile path resolves outside it. The
command above therefore never opens the caller's own profile. §26's teardown
probe and the restyle-attribution probe import the same setup
(`Helper_Scripts/library_probe_sandbox.py`).

**Run it as a PAIR on the same machine, and run the pair TWICE with the tree
order swapped** (added at the wave-6 close, §21, which was the first close to
actually do it). "Before" means the isolated baseline worktree the sweep
already requires, probed minutes apart from the branch — not a comparison
against a band some earlier close recorded on a different machine under a
different load, which is what §16/§19/§20 each fell back to and which cannot
separate a code effect from a machine effect. The order swap is not
optional: wave-6's round 1 showed the branch slower on all sixteen
wall-clock measurements, and reversing the order moved the whole penalty
onto the baseline — a first-run warm-up artifact that a single pair would
have reported as a uniform regression. Read the load-INDEPENDENT columns
(`recompose`, `full-update`, `nodes`) as the verdict and the wall-clock
columns as context; a real per-frame regression shows up in the former.

**And probe the BRANCH from a scratch worktree too — both sides must sit at
the same KIND of checkout location.** Added at the wave-8 close (§23), which
spent 118 probe runs across five trees discovering that its one drifting
wall-clock row was caused entirely by WHERE the tree was checked out. §3
puts the isolated baseline at a scratch path; the branch is the working
worktree under the user's home directory. That means every probe pair this
program ran for eight waves compared two different checkout locations.
(**Erratum, added at the reconciliation merge:** this rule was first written
as "two different *filesystems*". It is not — `~/Documents/...` and
`/private/tmp/...` are the same APFS volume, `/dev/disk3s5` mounted at
`/System/Volumes/Data`, `stat -f %d` identical on both. The MEASUREMENT
below is unaffected and the rule stands; only the stated cause was wrong,
and §24's own rule is that a wrong reason is worse than a thin one, because
the next series inherits it as precedent. Candidate mechanisms, none of them
yet established: per-path Spotlight importer scope, directory metadata and
tree density under a large home-directory checkout, and endpoint/AV scanners
that scope on user-data paths. One candidate is already ELIMINATED on the
machine that took the readings — `~/Documents` is a plain local directory
there, not a "Desktop & Documents" iCloud file-provider root — so do not
inherit that explanation either.) Measured: the
IDENTICAL HEAD source (`git worktree add --detach <scratch> HEAD`, `diff -r`
against the working tree empty) came out **+23 ms** in the working worktree
and **−6 ms** in a scratch worktree, against the same baseline, on the same
row — a 30 ms swing and a visibly dirtier distribution (max 702 ms vs
490 ms) from location alone.

The order swap protects against warm-up. Nothing protected against this,
and the two are not distinguishable from the numbers: wave-6's "branch
slower on all sixteen measurements", read then as a warm-up artifact, is
equally consistent with it. **One extra `git worktree add --detach <scratch>
HEAD` plus a `uv venv` (~5 s) is what makes the wall-clock columns mean
anything at all.**

The elimination order that finally isolated it, recorded because each step
looked like the answer: the order-swapped pair (still directional) → an
interleaved n=6 pair (narrowed to ONE row) → a third tree at the wave tip
(non-monotonic in commit order, so not the wave) → a fourth tree bisecting
the close's own commits (the whole delta attached to a step containing
twelve comment lines and two backlog files, which cannot cost 20 ms) →
rotating the run order (unchanged) → the same source in two locations. **A
cheaper explanation is not a disposition either.**

## 10. `.git-blame-ignore-revs` — one-time setup and the per-PR rule

Every pure-move commit's hash is appended to `.git-blame-ignore-revs`, in
the **same PR** that makes the move, so `git blame` keeps resolving lines to
the author who actually wrote the logic rather than to whichever PR most
recently relocated the file it lives in.

**One-time, per clone**, so `git blame` actually consults the file:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

This is a local git config setting (not committed, not inherited from the
repo) — every clone/worktree that wants blame-through-moves needs to run it
once. `git blame` and `git blame --ignore-revs-file` both work without it,
but plain `git blame`/most editor blame integrations only honor the
ignore-file automatically once this config is set.

## 11. The conversations exemplar, as landed — actual numbers and lessons

The exemplar series (Tasks 6–9: state PR, two controller PRs, cleanup PR)
is complete. This section replaces the plan's 2026-09-01 estimates with
what actually landed, and records what the rehearsal taught the recipe
above — read this before running the next subsystem (export, churn 3, per
§8).

### Methods/fields moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 6 | State | 28 fields → `LibraryConversationsState` (0 methods; a programmatic property-shim block, not per-field getters, to fit the line ratchet — see the shim's own sentinel-comment history for why) | 45134 → 45134 lines (net zero; shim added what `__init__` lost), 1300 methods (unchanged) |
| 7 | Controller 1 | 21 methods → `LibraryConversationReaderController` (5 `@on` handlers + 16 plain) | 45134 → 44715 lines, 1300 methods (pure move: 21 bodies out, 21 one-line delegators in) |
| 8 | Controller 2 | 40 methods → `LibraryConversationsController` (10 `@on` handlers + 30 plain), 7 more excluded (see below) | 44715 → 44060 → 44084 lines (a review-fix round added +24 lines of documentation, no logic change), 1300 methods (unchanged: pure move) |
| 9 | Cleanup | Shim block deleted; every remaining screen-side field reference retargeted to `self._conversations_state.<field>` (90+12 occurrences via one mechanical AST-driven pass, plus 4 methods excluded from Task 8 that had to be retargeted and then had their TEST fakes retargeted to match, per §3's monkeypatch-routing doctrine); 18 of the 61 screen delegators deleted (repo-wide census: zero references anywhere outside their own one-line body); 11 of the ledger's 12 dead imports removed + 1 dead controller import removed (the ledger's 12th, `LIBRARY_CONVERSATION_READER_MAX_CHARS`, turned out to be pinned by PR 0a's re-export contract — see the lesson below — and was restored) | 44084 → **43974 lines, 1282 methods** (18 fewer `FunctionDef`s — exactly the 18 pruned delegators) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`45134/1300 → 44715/1300 → 44060/1300 → 44084/1300 → 43974/1282` (final).

**61 screen delegators, not 68 methods**: the 68-method 2026-09-01 estimate
included the 7 methods Task 8 found could never move (shell-owned, or
reached by a test through a bypass shape a pure move can't survive — see
below); 21 (reader) + 40 (browse) = 61 delegators actually landed, of
which 15 are `@on` handlers, 6 are cross-controller wiring-lambda targets,
22 more have a genuine external reference (another screen method, a test,
or a production caller), and **18 had none** and were deleted in the
cleanup PR.

### Lessons

**Lower the ratchet in the SAME PR that moves the code, never deferred.**
Task 7's own execution first followed the plan's (wrong) instruction to
defer lowering to the cleanup task, producing a real gate slip
(`test_budget_is_not_left_slack_after_a_wave` red between Task 7 and Task
9) before a mid-series correction reversed it. Every move task in this
series ended up lowering its own pin in its own scope; Task 9's lowering
is the *last* one, not the only one.

**The `startswith` enumeration trap.** A discovery script that filters
"already-handled" names with `name.startswith(("_library_conversation",
"_conversation"))` silently swallows any OTHER name that happens to share
that prefix but isn't actually a cluster method or a state field —
Task 7's `_conversation_records`/`_conversation_record_id` (general
browse-cluster helpers) were missed this way and only caught by
re-deriving the bind list without the shortcut. Any enumeration script for
a future subsystem should cross-check its "internal, already covered"
filter against the actual state-field list and the actual cluster list,
not a prefix guess.

**Three, now four, distinct test-bypass shapes a pure move can silently
break** — the recipe's §3 documented the first (class-level
`monkeypatch.setattr`); this series found three more, each requiring a
different accommodation:

1. **Unbound fake-`self` calls** (Task 8, exclusions #2–6): a test builds a
   bare `SimpleNamespace`/hand-built fake with only the flat attribute
   names the ORIGINAL method body needed, then calls
   `LibraryScreen.<method>(fake, event)` unbound. A moved body would reach
   for a `_conversations_controller` the fake doesn't have. Fixed by
   leaving the method real and full-bodied on the screen (not moved) — and
   in Task 9, when the field-retargeting pass touched these same methods'
   *field* references (a cleanup-PR-legal edit the move PR couldn't make),
   the fakes needed a matching retarget: flat kwargs became a nested
   `_conversations_state=SimpleNamespace(...)` constructor argument. This
   is squarely inside the cleanup PR's "retarget test attribute pokes"
   mandate — not a new exception, just the mandate reaching a fixture
   builder instead of a bare attribute assignment.
2. **Instance-attribute monkeypatch** (Task 8, exclusion #7): a test does
   `screen.<method> = lambda: payload` on one REAL, fully-constructed
   instance, expecting an internal sibling call to observe the patch. Once
   both methods live on the controller, the sibling's `self.<method>()`
   resolves against the CONTROLLER instance, which never saw the patch
   applied to the SCREEN instance. Only the full paired-baseline xdist
   sweep (§7) caught this — narrower suites never touched the failing
   test file.
3. **Dynamic `getattr`/dict-string dispatch** (Task 9, new this task): a
   shared, multi-subsystem helper builds an attribute NAME as a runtime
   string (an f-string like `f"_library_{kind}_row_selection"`, or a
   `{destination: "_library_<x>_reader_preferences"}` lookup dict) and
   resolves it with plain `getattr`/`setattr`. Neither the byte-for-byte
   body diff nor an AST literal-attribute-reference retarget script can
   find this shape — the attribute name never appears as a literal
   `self.<name>` expression anywhere. Two independent instances surfaced
   in this one cleanup task: `canvas_sync.py`'s `_apply_library_row_toggle`
   (whose `AttributeError` was silently swallowed into a
   `logger.debug` + `screen.refresh(recompose=True)` fallback — a full
   recompose masquerading as normal operation, caught only by a stale
   captured-widget-reference check, not an exception) and
   `library_screen.py`'s own `_replace_library_reader_preference`/
   `_persist_library_reader_preference` (a 7-destination dict of
   attribute-name strings). Both were fixed the same way:
   `operator.attrgetter("_conversations_state.<field>")(screen)` for
   reads (it resolves a dotted path and a flat name identically, so it's
   a transparent passthrough for the other, not-yet-extracted,
   destinations) and a small `_assign_...attribute(owner, path, value)`
   helper for writes. **Any future subsystem's cleanup PR should grep for
   `getattr(screen,` / `getattr(self,` (and their `setattr` siblings) with
   an f-string or dict-literal argument before deleting that subsystem's
   shim** — a plain "does this literal name still resolve" check is not
   enough.

**"Dead within this file" is not the same question as "dead."** Task 7's
report listed `LIBRARY_CONVERSATION_READER_MAX_CHARS` among nine names it
called dead imports — true in the narrow sense that nothing in
`library_screen.py`'s own logic reads it — but PR 0a's own
`test_screen_still_re_exports_every_moved_name` (§10's sibling contract
test, `Tests/Architecture/test_library_support_layer_surface.py`) pins
`library_screen.py` to keep re-exporting every name Task 1 moved to
`Library_Modules/`, specifically so other modules can keep importing
support names FROM the screen rather than needing to know they moved.
Deleting that one import broke the contract test; it had to be restored.
**Before deleting an import a prior task's report calls "dead," check
whether the name is a member of any `_SURFACE`-shaped re-export contract
first** — a single-occurrence `grep` (the import line and nothing else)
proves the name is unused HERE, not that nothing depends on it being
importable FROM here.

**The static-method delegator pattern.** A moved cluster method that was a
bare `@staticmethod`/`@classmethod` on the screen (no `self` in its own
signature) can't dispatch through `self._controller.<name>(...)` the way
an instance method does — Task 7's first pass on
`_conversation_reader_record_version` dropped the decorator to gain a
`self` to reach the controller through (harmless there — no external
caller used it as a static method — but a latent risk). Task 8 established
the corrected shape instead: keep the decorator, and forward straight to
the CONTROLLER CLASS object (`return LibraryConversationsController.<name>(...)`),
which needs no instance at all. Task 9's strengthened wiring-test regex
(`test_screen_delegates_*_handlers`) accepts either forwarding spelling
(`self._controller.<name>(` or `ControllerClass.<name>(`) for exactly this
reason.

**The `_safe_text` class-binding pattern.** A moved `@classmethod` body
that calls `cls._safe_text(...)` needs `_safe_text` to exist on the
CONTROLLER class, but `_safe_text` is a general, non-Conversations-owned
`@staticmethod` that stays on the screen. Task 8's fix: one module-level
class-attribute assignment, `LibraryConversationsController._safe_text =
staticmethod(LibraryScreen._safe_text)`, executed from `library_screen.py`
(not the controller module, to avoid a circular import) after both
classes are defined. The gotcha a review caught: a plain class-attribute
assignment always REPLACES whatever was previously on the class under
that name — an earlier draft that also defined a `_safe_text` `@property`
on the controller (backed by an injected constructor parameter) had that
property silently and permanently overwritten the instant this module
loaded, making the property, its parameter, and its backing attribute
dead code with a misleading docstring. The corrected version carries only
the one class-level binding, documented in-place with this exact
incident.

## 12. The export series, as landed — the recipe's first non-exemplar rehearsal

Export (churn 3, §8) is the first subsystem to run this recipe after the
conversations exemplar wrote it. Its series (wave-2 tasks 2–4: state PR,
controller PR, cleanup PR) is complete. This section records what actually
landed and what the rehearsal changed or reconfirmed about the recipe
above — read this before running the next subsystem (collections/search,
also churn 6, per §8).

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 2 | State | 13 fields → `LibraryExportState` (0 methods; a programmatic property-shim block, one prefix — no plural-name split needed, unlike Conversations) | 43965 → 43930 lines (net -35: the shim block added less than `__init__` lost, unlike the conversations exemplar's net-zero), 1282 methods (unchanged) |
| 3 | Controller | 22 methods → `LibraryExportController` (of 51 "export"-named candidates: 18 belong to other subsystems, 2 excluded for a NEW bypass shape — "framework-decorator self-type assertion", `@work`'s `isinstance(self, DOMNode)` runtime assertion — and 9 excluded as unbound-fake-self/silent-Mock-auto-attribution, found only by running the battery) | 43930 → 43432 lines, 1282 methods (unchanged: pure move, 22 `FunctionDef`s out, 22 delegators in) |
| 4 | Cleanup | Shim block (13 properties) deleted; every remaining screen-side field reference retargeted to `self._export_state.<field>` (42 literal `self._library_export_<field>` occurrences via one mechanical regex pass, AST-verified against the same census the conversations exemplar used, plus 1 dynamic-dispatch site — see below); 1 of the 22 screen delegators deleted (repo-wide census: zero references anywhere outside its own one-line body); 5 named dead imports removed, each verified single-occurrence and checked against `_SURFACE` first | 43432 → **43413 lines, 1281 methods** (1 fewer `FunctionDef` — exactly the 1 pruned delegator) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`43965/1282 → 43930/1282 → 43432/1282 → 43413/1281` (final).

**22 screen delegators, not 51 methods**: the 51-method naive census
(matching name substring `"export"`) is the same trap §2's `startswith`
lesson warns about, applied to methods instead of fields — Task 3's own
report reads every one of the 51 bodies rather than trusting the name
match, and finds only 22 genuinely Export-owned AND movable. Of those 22,
**21 have a genuine external reference** (mostly the screen-resident
round-2/round-3-excluded siblings calling back into the delegator, plus 5
`@on` handlers and one `action_*`) and **1 had none**
(`_library_export_is_server_mode`, reached only by the controller's own
internal `self.<name>()` calls) and was deleted in the cleanup PR. This
21-of-22 keep ratio is sharply higher than the conversations exemplar's
43-of-61 (18 pruned) — not a sign of a shallower census, but a direct
consequence of Export's own round-2/round-3 exclusions: 11 of the 51
naive candidates stayed screen-resident specifically because a test or a
framework decorator reaches them unbound, and every one of those 11
still calls its sibling delegators internally (`self.<delegator_name>()`),
which is exactly the shape that keeps a delegator alive. Conversations
had no round-2/round-3-shaped exclusion class this large, so its moved
cluster called itself controller-to-controller far more often, orphaning
far more of the screen-side one-liners.

### Lessons

**A fourth bypass shape, new to this series: "framework-decorator
self-type assertion".** Textual's `@work(...)` decorator wraps a method in
a closure that asserts `isinstance(self, DOMNode)` at CALL time (read from
`textual/_work_decorator.py` via `inspect.getsource`, not assumed). A
plain controller object is not a `DOMNode`, so a moved `@work`-decorated
method would raise `AssertionError` on every call, not just under test —
this is not a test-bypass shape at all, but a permanent runtime contract
the framework itself enforces. Two methods
(`_run_library_export_counts_worker`, `_run_library_export_worker`) stay
on `LibraryScreen`, UNMOVED, decorator and body byte-for-byte untouched.
Add this to recipe §3's catalogue alongside the class-level monkeypatch
and the conversations exemplar's three: **before moving any `@work`- (or
similarly self-type-asserting-decorator-)wrapped method, read the
decorator's own source**, not just its name, to confirm it does not bind
`self` to a concrete type the target controller cannot satisfy.

**The "unbound fake-self" bypass shape scales with a subsystem's test
style, sometimes far past the exemplar's own precedent — and can require
widening the sweep root.** Conversations' Task 8 found 5 methods reached
this way, in one test file, entirely within `Tests/UI/`. Export's Task 3
found 9, across SIX test files, FOUR of them in `Tests/Library/` — a
directory the recipe's own canonical `-k "library"`/`-k "export and
library"` sweep commands do not cover by default (they scope to
`Tests/UI`). None of the 9 were caught by static analysis (free-name
resolution, byte-for-byte diff, or a read of the moved bodies); every one
surfaced only by running the verification battery and reading a
traceback. **Any future subsystem's controller-PR battery should
deliberately widen its `-k` search beyond `Tests/UI` before trusting a
clean result** — this recipe's §7 sweep-command documentation has been
updated with this forward note since Task 3 landed; Task 4's cleanup
confirmed the same 2 files needed touching again for the field-level
retarget (`Tests/Library/test_library_export_execution.py`,
`Tests/Library/test_library_export_roundtrip.py`).

**The dynamic-dispatch bypass shape (recipe §11 lesson 3, generalized) can
share ONE helper across two unrelated dispatch mechanisms.** Export's
cleanup found exactly one dynamic-dispatch site touching its own state:
`_library_open_choice_strip`/`_close_open_library_choice_strip` (a
FOUR-subsystem-shared, not Export-exclusive, converged Escape-handler)
returns/consumes a visibility-attribute NAME as a plain string, resolved
with `setattr(self, visibility_attr, False)`. Media/Prompts/Skills still
keep flat screen attributes for their own visibility fields; only
Export's moved to `self._export_state.quality_choices_visible` (Task 2).
Rather than write a SECOND `_assign_...attribute(owner, path, value)`
helper duplicating the shape, this task reused the conversations
exemplar's own `_assign_library_reader_preferences_attribute` (already a
generic dotted-vs-flat passthrough, `owner`/`attribute`/`value` in shape,
with no reader-preferences-specific logic in its body) for the SECOND,
unrelated call site, extending its docstring to document both callers
rather than asserting the reuse silently. **Before writing a new
`_assign_...attribute` helper for a newly-found dynamic-dispatch site,
check whether an existing one is already fully generic in behavior** — the
shape (write through a possibly-dotted path, flat-name passthrough
otherwise) is likely to recur exactly, and one documented helper serving
two call sites beats two near-identical ones.

**The screen-shim wiring test's own retirement, confirmed a second time.**
The state PR's `test_state_object_fields_match_the_shim_surface` (pinning
that every `LibraryExportState` field has a matching generated property
shim on `LibraryScreen`) was deleted wholesale in the cleanup PR, exactly
as the conversations exemplar's Task 9 first established for
`LibraryConversationsState`'s equivalent test — there is nothing left on
the screen for that assertion to check once the shim block is gone. The
controller-side `test_export_controller_exposes_every_state_field`
(already added in Task 3, unchanged by Task 4) covers the equivalent job
from the surviving side. Any future subsystem's state-PR wiring test
should expect its own screen-shim-surface assertion to be a cleanup-PR
deletion, not a retarget, from the day it's written.

**Sweep evidence came back cleaner than the exemplar's own, not worse.**
The full xdist paired-baseline sweep (recipe §7) found **zero**
branch-unique failures this time (329 shared with the pristine baseline,
2 baseline-unique — noise in the opposite direction) — cleaner than the
conversations exemplar's own 5+4 split. This is not evidence the sweep
step is skippable for a "small" cleanup PR: the field-retarget pass
touched 13 test files and one dynamic-dispatch site shared across four
subsystems, any one of which could plausibly have broken something the
narrower `-k` checks don't cover. The sweep is the check that would have
caught it if it had.

## 13. The collections series, task 1 (state PR) — as landed

Collections (churn 6, §8) is the second subsystem to run this recipe.
Wave-2 task 5 (state PR, collections series 1/3) is complete; the
controller and cleanup tasks have not yet run. This section records what
landed and what this task's own execution added to or reconfirmed about
the recipe above.

### Cluster enumeration

`ast` walk of `LibraryScreen` for method names containing "collection"
(case-insensitive): **67 methods** (2026-09-02 snapshot, matches the
wave-2 plan's estimate exactly). Of those, **3 are Prompts-owned**
(`handle_library_prompts_collection`, `_apply_library_prompt_collection`,
`_sync_library_prompt_collection_label` -- the unrelated "Prompt
Collections" feature, confirmed by reading each body: they use
`_library_prompt_collections_controller`/`_library_prompt_browse_controller`
and have nothing to do with the Library Collections/captures subsystem),
excluded per the export series' own documented substring-match trap. Of
the remaining 64, 42 carry a distinct `@on` decorator; 41 once the one
Prompts false-positive (`handle_library_prompts_collection`) is dropped.

### Field ownership (recipe §2 script, `_library_collections` prefix)

**27 `__init__`-scoped fields** (not ~28 as the wave-2 plan estimated --
re-derived, not trusted). Unlike Export's `origin_row_id`, no field was
missed by the `__init__`-scoped census: a full class-level `AnnAssign`
scan found zero collections-owned class-level-only attributes. Of the 27:

- **26 are exclusively-owned state** -- MOVE. All non-collection
  `__init__`-scoped consumers found by the script are shell/plumbing
  (`on_unmount`, `save_state`/`restore_state`, `apply_navigation_context`,
  `_build_library_shell_input`, `_select_library_rail_row_after_source_
  admission`, `_persist_library_reader_preference`,
  `request_library_reader_layout_refresh`) or a generic multi-subsystem
  dispatcher whose name happens to contain another subsystem's prefix as
  a substring without being owned by it
  (`_toggle_library_media_reader_pane`, which branches on
  `_library_selected_row_id` across Collections/Conversations/Notes/
  Media -- the same "tagging heuristic is name-based, not body-based"
  caveat the recipe's own script output already carries). No field is
  shared with a SECOND subsystem's OWN methods, so the ≥2-subsystems rule
  never triggers and none is BLOCKED.
- **1 is wiring, not state**: `_library_collections_capture_controller`
  holds a live `LibraryCollectionsCaptureController` instance (the
  `_conversation_reader_controller` precedent the task brief named in
  advance). It stays a plain `LibraryScreen` attribute, constructed at
  its original position, untouched by this move.

**The saved-searches census** (the brief's flagged contested boundary,
"collections vs the search cluster"): `_library_collections_saved_
searches` / `_library_collections_saved_searches_total` are referenced in
exactly 5 places, ALL inside `library_screen.py`, ALL inside
collection-cluster methods --
`_library_collections_capture_presentation` (reads both, for the
render-only presentation object), `_load_library_collections_capture_
entry` (writes both, from `scope.list_saved_searches(1)`), and
`select_library_collection_capture_scope` (reads `saved_searches` to
resolve a pressed saved-search scope row). A repo-wide grep confirms zero
references anywhere outside `library_screen.py`. The `SavedCaptureSearch`
type and `list_saved_searches` method live in `Library/collections_
capture_models.py` and `Library/collections_capture_service.py` --
Collections' own capture-scope service layer, not a generic "search"
module. The "search cluster" the brief warned about is a DIFFERENT,
unrelated feature living in the same file: the Library-wide search rail
and its history (`handle_library_search_changed`, `_load_library_search_
history`, `_persist_library_search_history`, `clear_library_search_
history`, `rerun_library_search_from_history`, …) -- the top search bar's
submit/history mechanism, conceptually adjacent (both are "search") but
architecturally unconnected: none of those methods reference either
saved-searches field, and Collections' saved searches are per-scope
filter presets persisted through the capture repository, not search-bar
history. **Verdict: MOVE, uncontested** -- the census resolves the
brief's flagged ambiguity outright; no BLOCKED condition arose.

**Total: 26 fields moved, 1 field (wiring) stayed, 0 fields BLOCKED.**

### Characterization spot-check

41 `@on`-bound Collections selectors checked with a per-id `grep -rn`
across `Tests/` followed by a manual read of the surrounding lines for an
actual `.press()`/`.click()`/direct-value-assignment/`Input.Submitted`
interaction. **A same-line-only grep undercounts coverage**: one selector
(`retry_library_collection_quick_capture`, `#library-collections-capture-
retry-confirm`) looked unpressed under a same-line check but is genuinely
covered once the press on the line AFTER its `query_one` call is read --
the same multi-line query-then-press shape the export series' own report
already flagged. 24 of the 41 are genuinely covered (23 direct + this
one). The remaining **17 are genuine gaps**, pinned into `Tests/UI/
test_library_collections_characterization.py` across 5 grouped test
functions (mirroring this codebase's own walkthrough-style tests, which
routinely exercise several related handlers inside one continuous Pilot
session). No live bugs found -- all 17 are coverage gaps, not behavior
bugs. See that file's own module docstring for the full per-selector
accounting.

**A new bypass-adjacent gotcha, not from a test but from writing new
characterization tests against this subsystem's OWN async recompose
shape**: pressing a button immediately after a PRIOR async transition's
`_wait_for_condition` resolves true can race that transition's own
trailing `_refresh_library_collections_capture_reader()` call --
`_run_library_collections_capture_transition` schedules its SECOND
recompose only after `await task` completes, and a condition watching
`controller.state` can observe the state mutation before that second
recompose has actually rebuilt the DOM. A widget fetched via
`_wait_for_selector` immediately after such a condition resolves can be
briefly stale, and pressing a toggle in that window can appear to silently
no-op (the flag DOES flip, but the query for the newly-revealed content
made in the same tick sees the pre-toggle tree). Symptom: `NoMatches` on
a selector that "should" exist, or a 30s `_wait_for_selector` timeout on
one that should appear instantly. Fix: a few extra `await pilot.pause()`
calls after the setup condition, before touching DOM elements that depend
on it -- not a code bug, a test-timing gap. Cost real debugging time in
this task (two of five characterization tests needed this fix before they
passed reliably); worth checking for in any future subsystem's
characterization tests that select a row/item and then immediately act on
its detail pane in the same test.

### `LibraryCollectionsState` + shims

`tldw_chatbook/UI/Library_Modules/library_collections_state.py`: a
`@dataclass` with all 26 fields, verbatim defaults, matching the export
precedent's single-prefix shape (`_library_collections_` for every
field -- Collections' own subsystem name is already plural, so unlike
Conversations no field needed a DIFFERENT prefix variant; no
`COLLECTIONS_PLURAL_STATE_FIELDS` constant exists here). Three fields
(`reader_preferences`, `reader_persistence_locks`, `reader_layout`) are
entangled with other subsystems' shared init code exactly like the
conversations exemplar's own trio and keep their original `__init__`
assignment lines untouched.

**A new deviation from the "construct at the position of the first
removed field" default, required by entanglement ordering**:
`reader_preferences` is entangled with a tuple-unpack shared with Media/
Conversations/Notes/File Notes/Prompts/Skills that executes chronologically
BEFORE Collections' other (non-entangled) fields are assigned in the
original `__init__` -- unlike the conversations exemplar and the export
series, where every entangled field's original line happened to sit AFTER
the position their state object was constructed at. Constructing
`self._collections_state` at the "first removed field" position (which
sits after the shared tuple-unpack) would raise `AttributeError` the
first time that unpack's `self._library_collections_reader_preferences`
target tried to route through the not-yet-installed property into a
not-yet-existing object. Fixed by constructing `self._collections_state =
LibraryCollectionsState()` at the SAME early point
`self._conversations_state` is constructed instead -- before the shared
tuple-unpack, not at the first non-entangled field's position. This is
still a pure, behaviorally-transparent move: every one of the 23
non-entangled fields' defaults is a static literal (no field needed a
constructor argument, unlike Export's computed `form` default), so
constructing the dataclass earlier than usual has no observable
side effect. **Any future subsystem whose entangled reader-preferences
field is NOT the chronologically-last thing assigned before its own
non-entangled block should check this ordering explicitly** before
assuming "construct at the first removed field" is safe -- it is only
safe when no entangled field's original line precedes that position.

Shim: mirrors Export's single-prefix generated-property-loop shape
exactly (`for _cos_field in dataclasses.fields(LibraryCollectionsState):
setattr(LibraryScreen, "_library_collections_" + _cos_field.name,
property(...))`), sentinel-wrapped, installed at module end.

### Size ratchet

**The stale-pin gap this task's own brief flagged (43413 pin vs 43412
true measurement) is now closed.** `git show HEAD:...|wc -l` on the
pre-task tree measured 43412, one below the recorded `_BUDGETS` pin of
43413 -- a 1-line slack that had gone unnoticed since the export cleanup
PR. This task's own net change (import +1, field-block removal -23,
early-construction line +2, shim block +20) landed at **43410 lines,
1281 methods** (measured fresh, post-edit) -- both below the stale pin
AND below the true pre-task baseline, so `_BUDGETS` is lowered to
`43410` in this same commit, closing the 1-line gap rather than carrying
it forward. Pin trajectory:
`43413 (stale) / 43412 (true) -> 43410` (methods unchanged at 1281 -- a
pure field move, zero method bodies touched).

### Wiring test -- TDD evidence

`Tests/Architecture/test_library_collections_wiring.py` was written and
run FIRST, before `library_collections_state.py`'s shim installation
existed on `LibraryScreen`:

```
FAILED Tests/Architecture/test_library_collections_wiring.py::test_state_object_fields_match_the_shim_surface
```

RED confirmed (an assertion failure -- the module already existed by the
time the test was written in this task's own execution order, but no
shim property existed on `LibraryScreen` yet). After the screen edit
landed:

```
Tests/Architecture/test_library_collections_wiring.py .            [100%]
1 passed
```

GREEN. Scope matches the export series' own Task 2 precedent exactly
(state-object fields <-> shim surface only; a controller PR in this
series will add the full-cluster/same-name-delegator-forwarding shape
later).

### Sweep evidence — zero real branch-unique failures

The full xdist paired-baseline sweep (`Tests/UI -k "library" -p
no:randomly -q -n 8 --dist worksteal`) found 333 failed/3906 passed on
this task's branch versus 340 failed/3894 passed on a `git stash -u`
pristine baseline of the pre-task tree. Diffing the failure-name sets: 2
unique to branch, 9 unique to baseline only, 331 shared. Both
branch-unique failures
(`test_library_prompt_history_no_change_keeps_selection_and_retry_available`,
`test_library_starter_production_geometry_and_focus_order[size1]`) were
confirmed pure xdist ordering/shared-state noise by a direct single-process
rerun (individually and combined) — both pass cleanly every time, and
neither touches Collections or shares a fixture with this task's diff.
**Zero real regressions** — matching the export series' own Task 2 sweep
result more closely than its Task 3/4 sweeps (which each surfaced genuine
new bypass-shape exclusions), consistent with this task's pure
field-relocation shape.

## 14. The collections series, task 2 (controller PR) — as landed

Wave-2 task 6 (collections controller PR, collections series 2/3) is
complete. Full derivation, cluster table, and byte-for-byte/free-name
verification method are in `task-6-report.md`; this section records the
headline numbers and the one new finding for the next subsystem.

**64 of the 67 "collection"-named candidates move, uncontested** (3 are
Prompts-owned, reconfirmed from task 5's own field-level exclusion). This
is the first controller PR in this recipe's rehearsal with **zero method-
level exclusions** — no `@work` hazard, no class-level or instance-
attribute monkeypatch, no unbound-fake-self/silent-Mock call, found for
ANY of the 64 by a script-driven sweep of the whole `Tests/` tree (not a
sample). Contrast export (29 of 51 excluded) and see §12/§13 for why:
Collections' cluster is small, cohesive, and entirely mediated through one
pre-existing headless engine (`LibraryCollectionsCaptureController`) that
tests exercise through full-harness Pilot sessions rather than unbound
`SimpleNamespace` unit calls.

**The brief's own "browse-controller-delegation exclusion" instruction
named a file that does not exist.** `library_collections_browse_
controller.py` is not a real module; the only pre-existing Collections
controller is `library_collections_capture_controller.py` (a headless
orchestration engine, not a screen-delegation target). A guard test,
`Tests/UI/test_product_maturity_phase39_library_collections.py::
test_collections_route_has_no_generic_container_controller_or_panel`,
asserts the STRING `"LibraryCollectionsBrowseController"` (a retired
container-based design) never appears in `library_screen.py` — this is a
naming-retirement guard, not a live controller. The new controller is
named `LibraryCollectionsController` (matching the state-PR's
`LibraryCollectionsState` and the export series' own naming), which does
not collide with the guard. **Any future subsystem's controller-PR brief
should verify a named "existing controller to check delegation against"
actually exists (`find`/`grep` for the literal filename) before trusting
the brief's own naming** — this one was a stale/confused reference, caught
only by reading the actual guard test instead of assuming the file was
just not yet explored.

Pin trajectory (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`):
`43410/1281 -> 42486/1281` (methods unchanged — pure move, 64
`FunctionDef`s out, 64 one-line delegators in).

**Byte-for-byte verification by TOOLING, not manual diff-reading**: this
task extracted each of the 64 method's exact source segments with an
`ast`-driven script (using the ORIGINAL file's own line offsets, never
hand-retyped), assembled the new controller module from that extracted
text plus a hand-written header/footer, then re-verified with a SECOND
script that re-parsed both the pre-move screen file and the finished
controller module and asserted byte-for-byte identity per method. For a
move this size (64 methods, ~1300 lines), this generalizes past the
"read every body once" discipline earlier tasks used: **write the
extraction and the verification as scripts, not as a sequence of manual
Read/Edit operations**, for any future subsystem whose cluster exceeds
~40-50 methods.

**Correction (fix round 1, post-review) -- a dynamic-dispatch census gap,
new sub-shape**: this task's own module docstring and report originally
claimed a clean dynamic-dispatch sweep (no `getattr`/`setattr` call using
an f-string or dict-literal argument touches a Collections name, beyond
the one pre-existing reader-preferences hit §12 already documents). That
census script only matched a dict-literal/f-string passed DIRECTLY as the
call's own argument. It missed a two-step shape that DOES exist inside
this task's own moved cluster: `retain_library_collection_quick_capture_
input` builds a small DOM-id-keyed dict, `.get()`s a NAME into a local
variable, then calls `setattr(self, attribute, event.value)` with that
variable on a later line. **Safe by construction** (the three dispatched
names are among the 26 fields with a full `property(get, set)` shim, not
read-only), but the census's own claim of completeness was wrong until
corrected in review. **Any future subsystem's dynamic-dispatch census
should also grep for a `dict.get(...)` result assigned to a variable that
later flows into `setattr`/`getattr` within the same function** -- not
just a literal argument passed directly to the call -- to avoid
re-missing this shape.

**Sweep evidence — concurrent branch/baseline xdist runs amplify
flakiness measurably; see §7's updated documented-failures entry for the
full numbers and per-test disposition.** Zero real regressions confirmed,
but the concurrent-run shortcut (both full sweeps launched at once to
save wall-clock time) cost real investigation effort re-running 12
branch-unique names individually/combined and, for the one that
reproduced, against the pristine baseline too. **Future tasks should run
the two full sweeps sequentially when time allows.**

## 15. The collections series, task 3 (cleanup PR) — as landed

Wave-2 task 7 (collections cleanup, collections series 3/3) is complete,
closing out the collections rehearsal (§13/§14). This section records what
landed and reconfirms/extends the recipe's own guidance for the next
subsystem's cleanup PR.

### Dynamic-dispatch census (screen + tests), with the dict.get→variable→setattr guidance applied

Re-derived task 6's own dynamic-dispatch findings before deleting the
shim, plus the NEW two-step "`dict.get(...)` into a variable, then into
`setattr`/`getattr`" shape task 6's fix round added to this recipe:

- **The one screen-side dynamic-dispatch site touching Collections**:
  `_replace_library_reader_preference`/`_persist_library_reader_
  preference`'s 7-destination `{destination: attribute_name}` dicts (the
  SAME shared shell dispatcher the conversations exemplar's Task 9 and the
  export series' Task 4 already fixed for their own subsystems). The
  `"collections"` entry's value string changed from the flat
  `"_library_collections_reader_preferences"` to the dotted
  `"_collections_state.reader_preferences"`, read via the existing
  `operator.attrgetter(...)` calls and written via the existing
  `_assign_library_reader_preferences_attribute(owner, attribute, value)`
  helper -- both already fully generic dotted-vs-flat passthroughs (the
  export series' own lesson: reuse, don't re-derive), so neither needed a
  logic change, only the string value.
- **The SAME dynamic-dispatch shape, independently, inside a TEST fixture**:
  `Tests/UI/test_library_adaptive_reader_closeout.py`'s `DESTINATION_
  CONTRACT` dict (a `{destination: (rail_selector, shell_selector, ...,
  preferences_attr, layout_attr)}` table used by a battery of
  cross-destination closeout tests) carries its own `"collections"` entry
  with the same two flat strings, already consumed everywhere via
  `operator.attrgetter` (never a bare `getattr`) -- exactly mirroring the
  fix this same file's own `"conversations"` entry needed at the
  conversations exemplar's Task 9. Retargeted both strings to
  `"_collections_state.reader_preferences"`/`"_collections_state.
  reader_layout"`; zero consumption-site changes needed since every reader
  of this table already goes through `attrgetter`.
- **The controller-internal dict.get→variable→setattr site task 6's fix
  round found** (`retain_library_collection_quick_capture_input`'s
  DOM-id-keyed `attributes` dict, `.get()`-ed into a local variable, then
  `setattr(self, attribute, event.value)`): confirmed **out of this
  task's scope** -- it lives entirely INSIDE `LibraryCollectionsController`
  (moved there byte-for-byte by task 6), dispatches to 3 of the
  controller's own generated state-shim properties (full `property(get,
  set)` pairs per task 6's report), and was never routed through anything
  this cleanup task touches (the screen-side shim, the 14 pruned
  delegators, or the field-retarget pass). Per the task brief's own
  framing ("Known dynamic-dispatch site INSIDE THE CONTROLLER (safe,
  stays)"), re-verified rather than re-fixed.
- **Applying the new guidance itself** (grep for `\.get\(` results
  assigned to a variable that later flows into `setattr`/`getattr` within
  the same function, not just a literal argument): run across
  `library_screen.py` and every retargeted test file. Zero NEW instances
  found touching any of the 26 Collections state fields or the 14 pruned
  method names -- the one instance this guidance exists to catch
  (`retain_library_collection_quick_capture_input`, above) was already
  known and already out of scope.

### Screen-side field retarget

**14 literal `self._library_collections_<field>` sites**, across the
`__init__` entangled-trio lines and 2 shared-shell dispatcher methods
(`_replace_library_reader_preference`, `_persist_library_reader_
preference`) plus `restore_state` and the Collections reader-shell
`compose` call site -- a single mechanical word-boundary-anchored regex
pass (26-field mapping table, longest-match-first, verified against zero
accidental collisions with any of the 64 moved method names before
running) rewrote all 14 to `self._collections_state.<field>` in one pass;
re-verified afterward with a zero-result grep for every one of the 26
flat field names over the whole file. `_library_collections_capture_
controller` (the ONE field task 5 deliberately kept OFF the state object
as "wiring, not state") was excluded by construction -- it is not one of
the 26 mapped names, so the regex never touched its 11 occurrences.

Unlike the conversations/export cleanup PRs, the vast majority of
Collections' 26 fields have ZERO remaining screen-side literal references
after task 6's controller move -- only the three entangled fields
(`reader_preferences`, `reader_persistence_locks`, `reader_layout`) and
`requested_page` still had any screen-side literal access at all, because
task 6 moved all 64 cluster METHODS (the only other consumers) onto the
controller in one PR with zero exclusions (§14), leaving no screen-
resident method to reach the other 22 fields directly.

### Test retarget — per file, widened beyond the brief's stated `Tests/UI`/`Tests/Library` scope

The brief named `Tests/UI/` and `Tests/Library/` as the retarget scope
(matching the export series' own widened-root lesson, §12). A repo-wide
grep for `_library_collections_<field>` across the WHOLE `Tests/` tree
(not just those two directories) found a THIRD location the brief didn't
name: **`Tests/Live/test_library_collections_capture_walkthrough.py`** --
a non-network-gated, `@pytest.mark.asyncio` full-harness walkthrough file
that is collected in an ordinary pytest run (no `Tests/Live` ignore rule
in `pyproject.toml`, confirmed by reading `addopts`) and reaches 22 flat
Collections field names directly on a real `screen` instance. Left
unretargeted, these 22 references would have broken the instant the shim
was deleted, undetected by any check scoped to `Tests/UI`/`Tests/Library`
alone. **Any future subsystem's cleanup-PR test census should grep the
whole `Tests/` tree for the flat field names, not just the two directories
the recipe's prose names as the primary scope** -- this is the same
"widen the root" lesson §12 already drew for controller-PR batteries,
now shown to apply to a cleanup PR's test-retarget census too.

| File | Retargets | Notes |
|---|---|---|
| `Tests/UI/test_library_collections_characterization.py` | 13 (`screen`) | 1 docstring paragraph updated from future to past tense (the shim is gone now, not "will be gone") |
| `Tests/UI/test_library_collections_capture_reader.py` | 8 (`screen`) | |
| `Tests/UI/test_library_adaptive_reader_closeout.py` | 5 (`screen` + 2 `DESTINATION_CONTRACT` dict strings) | the dynamic-dispatch fixture fix, above |
| `Tests/UI/test_library_shell.py` | 1 (`screen`) | inside a shared multi-parametrization helper; re-run confirmed the one pre-existing `expected_scope4` failure (task 5's documented list) is unaffected in cause |
| `Tests/Live/test_library_collections_capture_walkthrough.py` | 22 (`screen`) | not named by the brief; found by widening the census root (above) |

**49 retargets total, zero assertion VALUE changes** -- every one is a
receiver-path rewrite only (`screen._library_collections_<field>` →
`screen._collections_state.<field>`), confirmed by running each file
before and after and diffing the pass/fail set (§ battery, below). No
unbound-fake-self construction touches any Collections field (task 6's
own battery already confirmed zero such fakes exist for this cluster), so
no fixture needed the "flat kwargs → nested `_collections_state=
SimpleNamespace(...)`" restructuring the conversations/export exemplars'
own cleanup PRs needed.

### Delegator census (all 64)

Per-name repo-wide grep (`tldw_chatbook/`, `Tests/`, including
`Tests/Live/`) for every one of task 6's 64 moved-cluster names, split by
decorator shape:

- **41 `@on`-decorated handlers: all KEEP, unconditionally** -- per this
  task's own brief ("`@on` always stays"), regardless of whether the name
  appears literally in any test (Pilot-driven `.press()`/`.click()` calls
  trigger these via Textual's CSS-selector message dispatch, not by
  literal method-name reference, so a zero-grep-hit `@on` handler is not
  evidence of deadness).
- **5 non-`@on` methods with a screen-resident caller beyond their own
  delegator body** (`_sync_library_collections_reader_layout_from_shell`,
  `_mirror_library_collections_reader_preference`,
  `_restore_library_collections_page`, `_library_collections_capture_
  presentation`, `_load_library_collections_capture_entry`): KEEP --
  each is called from `request_library_reader_layout_refresh`,
  `_toggle_library_media_reader_pane`, `restore_state`, the Collections
  reader-shell `compose` region, or a worker-group target, respectively.
- **4 non-`@on` methods with a direct test call on a real `screen`
  instance** (`_refresh_library_collections_capture_reader`, `_run_
  library_collections_capture_transition`, `_select_library_collection_
  capture`, `_export_library_collection_legacy_recovery`): KEEP -- each
  confirmed via `await screen.<name>(...)` in `Tests/UI/test_library_
  collections_capture_reader.py` and/or `Tests/Live/test_library_
  collections_capture_walkthrough.py`.
- **14 non-`@on` methods with ZERO consumers beyond their own delegator
  body and this task's own wiring-test shape-check list**
  (`_library_collections_capture_request`, `_ensure_library_collections_
  capture_controller`, `_notify_library_collections_warning`,
  `_capture_library_collection_quick_capture_draft`, `_reset_library_
  collection_quick_capture_draft`, `_submit_library_collection_quick_
  capture`, `_library_collection_capture_filter_request`, `_apply_
  library_collection_capture_request`, `_page_library_collection_
  captures`, `_update_selected_library_collection_capture`, `_library_
  collection_loaded_capture`, `_library_collection_capture_is_current`,
  `_load_library_collection_capture_highlights`, `_run_library_
  collection_capture_content_action`): **PRUNED** -- each confirmed by a
  repo-wide grep restricted to `*.py`/`*.md` outside the controller
  module, the screen's own delegator body, and this task's wiring-test
  list, before deletion.

**Net: 50 KEEP, 14 PRUNED.** This prune fraction (14 of 64, ~22%) is much
larger than the export series' 1-of-22 (~5%) and closer in shape to (but
still smaller than) the conversations exemplar's 18-of-61 (~30%) --
directly explained by task 6's own finding of ZERO method-level test-
bypass exclusions: because the entire 64-method cluster moved onto ONE
controller in a single PR with no screen-resident sibling class left
behind (unlike export's 11 round-2/round-3-excluded siblings, which each
kept calling their own delegator internally and so kept 21 of 22 alive),
many of Collections' internal helper methods lost their only screen-side
caller in one shot. Deleting a screen delegator whose controller-internal
callers already call the sibling directly (`self.<name>()`, `self` =
controller) is exactly the pure-move byproduct this recipe's delegator-
census step exists to find.

One type-annotation follow-on from the prune: `CapturePageRequest` (a
`Library.collections_capture_models` type) appeared in exactly 3
signatures, ALL THREE inside pruned delegators
(`_library_collections_capture_request`, `_library_collection_capture_
filter_request`, `_apply_library_collection_capture_request`) -- pruning
all three made the import newly dead, folded into the dead-import pass
below rather than treated as a separate finding. `CaptureIdentity` (used
by both a KEPT delegator, `_select_library_collection_capture`, and a
PRUNED one, `_library_collection_capture_is_current`) and
`CollectionsCaptureReaderPresentation` (used only by the KEPT `_library_
collections_capture_presentation`) both stay alive -- checked individually
rather than assumed dead-by-association with their sibling prunes.

### Shim block deletion

The task-5-generated `_library_collections_<field>` property-shim loop
(installed at module end, `dataclasses.fields(LibraryCollectionsState)`-
driven) was deleted wholesale once the census above confirmed zero
remaining consumers anywhere in `tldw_chatbook/` or `Tests/` outside
`LibraryCollectionsController`'s own PERMANENT generated shim loop
(installed by task 6, reading `self._collections_state_accessor().
<field>` -- untouched by this task, per the task brief's explicit "controller
shims STAY" instruction).

### Import verification

**10 dead imports removed**, each verified single-occurrence (import line
only) in `library_screen.py` via per-name grep, then checked against
`Tests/Architecture/test_library_support_layer_surface.py`'s `_SURFACE`
dict (the PR-0a re-export contract) before deletion -- none of the 10
belongs to any of `_SURFACE`'s 5 listed modules (`screen_constants`,
`screen_support_types`, `note_session_port`, `canvas_sync`,
`screen_helpers`), all PR-0a support modules unrelated to the two source
modules these 10 actually come from (`Library.collections_capture_
models`, `Widgets.Library`, `Library_Modules.library_collections_capture_
controller`):

- 4 flagged dead by task 5 (never became live again after the state PR):
  `CaptureCapabilities`, `CaptureHighlight`, `SavedCaptureSearch`,
  `CollectionsReaderMode`.
- 4 flagged dead by task 6 (became dead after the controller move; task 6
  deliberately left them for this cleanup PR to remove, per the export
  series' own Task 3/Task 4 split): `CAPTURE_SORTS`, `CaptureSaveRequest`,
  `CollectionsCaptureError`, `ExternalNoteReference`.
- 1 flagged dead by task 5 for a different reason (a state-object-shaped
  type never adopted): `CollectionsCaptureControllerState`.
- 1 newly dead as a DIRECT RESULT of this task's own delegator prune:
  `CapturePageRequest` (see the delegator-census section above).

Two names task 6's report explicitly warned NOT to treat as dead
(`CaptureIdentity`, `CollectionsCaptureReaderPresentation`) were
individually re-checked post-prune and confirmed still alive (2
occurrences each) -- left in place, not removed.

### Wiring test finalization

`Tests/Architecture/test_library_collections_wiring.py`:
`test_state_object_fields_match_the_shim_surface` DELETED (screen shim
gone, mirrors the conversations/export precedent exactly);
`_COLLECTIONS_CLUSTER_SCREEN_DELEGATOR_PRUNED` frozenset (14 names) added,
with `test_screen_delegates_collections_handlers` skipping those names and
instead asserting their genuine ABSENCE from `LibraryScreen`; module
docstring rewritten to describe the finished 3-task series. 4 of the
original 5 tests remain (the shim-surface test's removal is the only
count change) -- all 4 green post-cleanup.

### Size ratchet

Fresh measurement via the ratchet's own `_measure` semantics (`ast`-walked
line count + `LibraryScreen` method count, not `wc -l`): **42411 lines,
1267 methods** -- 1267 = 1281 (task 6's post-move count) − 14 (exactly the
pruned delegator count), confirming the prune was a pure deletion with no
replacement. Lowered in this same commit per recipe §6.

Full pin trajectory for the collections series:
`43410/1281 (pre-task-5) → 42486/1281 (task 6, controller PR) →
42411/1267 (task 7, cleanup PR, final)`.

**A note on recipe §6's rebase instruction**: by the time this task ran,
`origin/dev` had diverged from this branch's merge-base by 337 commits,
dozens touching `library_screen.py` (real, unrelated Library feature work
landed on `dev` during this wave-2 rehearsal's own execution window).
Rebasing a 3-task-deep-per-subsystem, multi-week decomposition rehearsal
branch onto 337 commits of unrelated concurrent work was judged out of
scope for a single cleanup task and not requested by the task brief
(which scopes work to this worktree's own branch, no pushes). Measured
fresh on this branch's own HEAD instead, consistent with tasks 2-6's own
practice in this series. **Flagging for whoever runs the next subsystem's
series**: §6's rebase-before-measuring rule assumes a branch that stays
close to its upstream; this rehearsal branch no longer does, and the rule
may need an explicit "how stale is too stale" amendment before the final
shell-pass task (§8's phase 5) if the gap keeps growing.

### Battery

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`.

- **Wiring suites**: `test_library_collections_wiring.py` (4, post-
  deletion/post-pruning) + `test_library_export_wiring.py` (5) + `test_
  library_conversations_wiring.py` (6) — 15 passed.
- **Characterization files**: `test_library_collections_characterization.py`
  (5) + `test_library_export_characterization.py` (5) + `test_library_
  conversations_characterization.py` (4) — 14 passed.
- **Recompose ratchet + support-layer surface**: `test_library_recompose_
  ratchet.py` + `test_library_support_layer_surface.py` — 14 passed
  (recompose pin unaffected: zero `refresh(recompose=True)` sites touched).
- **Both size-ratchet guards, full suite**: 3 passed, 2 failed (the two
  documented pre-existing `chat_screen.py` rows only).
- **Collections-adjacent live-functional suites**: `test_library_
  collections_capture_reader.py`, `test_library_collections_capture_
  controller.py`, `test_library_collections_reader_geometry.py`, `test_
  product_maturity_phase39_library_collections.py` — 43 passed (matches
  task 6's own count for this same battery).
- **`test_library_adaptive_reader_closeout.py`** (full file, incl. the
  dynamic-dispatch-fixed `DESTINATION_CONTRACT` table and the specific
  `test_closeout_single_app_route_cycle` test task 6's fix round proved
  DOES exercise 2 Collections methods): 14 passed.
- **`Tests/Live/test_library_collections_capture_walkthrough.py`**
  (widened-scope retarget): 2 passed, 1 skipped (network-gated, unrelated).
- **`Tests/UI/test_library_shell.py::test_library_landing_continue_
  receipt_accepts_only_authoritative_source_scopes`** (contains the
  retargeted line inside a shared parametrization helper): 5 passed, 1
  failed -- the SAME `[browse-collections-expected_scope4]` failure task
  5's own report already documented (`state["library_continue_receipt"]`
  `None` vs. expected dict), reconfirmed identical in symptom.
- **`-k "collection and library"` across `Tests/UI` + `Tests/Library`**
  (narrow per-task check): **361 passed, 3 failed** in one single-process
  run -- the SAME 3 names already documented pre-existing by task 5,
  reconfirmed by task 6 (`test_library_starter_deep_link_opens_hidden_
  collection_or_note_route`, `test_library_landing_continue_receipt_
  accepts_only_authoritative_source_scopes[browse-collections-
  expected_scope4]`, `test_get_library_collection_supported_types_round_
  trip_public_ids`). Matched the recipe's own documented list exactly
  (name-for-name and count-for-count), so no separate `git stash -u`
  re-derivation was needed for this narrow check per §7's own "check this
  list before re-deriving" guidance.
- **Full xdist paired-baseline sweep** (`Tests/UI -k "library" -p
  no:randomly -q -n 8 --dist worksteal`), run SEQUENTIALLY (branch, then a
  `git stash -u` pristine baseline of the same `91feba4a7` pre-task tree,
  restored via `git stash pop` afterward and re-verified via `ast.parse` +
  `git status` clean) per task 6's own forward note -- NOT concurrently:
  - Branch: **333 failed, 3906 passed** (1314.45s / 21:54).
  - Baseline: **337 failed, 3902 passed** (1306.25s / 21:46).
  - Diff (`comm` on the two sorted unique-failure-name sets): **4
    branch-unique**, **8 baseline-unique**, the remainder shared.
  - All 4 branch-unique names re-run single-process, combined:
    `test_audio_cpp_model_library_handoff.py::test_rapid_away_back_
    reclaims_request_after_old_operation_drains` and `test_library_media_
    reader_traversal_t22207.py::test_loading_banner_paints_in_place_
    without_body_rebuild` failed in the combined run; `test_library_
    prompts_canvas.py::test_library_prompt_history_no_change_keeps_
    selection_and_retry_available` and `test_library_shell.py::test_
    library_media_page_error_retains_rows_and_gates_unsafe_controls`
    passed. Both of the 2 that failed combined **passed individually in
    true isolation**. The SAME 4-test combined invocation, re-run against
    a pristine `git stash -u` baseline under identical conditions,
    reproduced ONE of the two (`test_rapid_away_back_reclaims_request_
    after_old_operation_drains` failed there too; `test_loading_banner_
    paints_in_place_without_body_rebuild` passed on baseline this time --
    a different subset flaking each time) -- the SAME "shared-state/
    ordering sensitivity to which OTHER tests ran earlier in the process,
    identical on both code versions" shape task 6's own report already
    established for `test_one_megabyte_markdown_document_is_not_reparsed_
    per_keystroke`. **Zero real regressions** -- none of the 4
    branch-unique names touches Collections code, this task's diff, or a
    fixture this task's diff shares (Audio/CPP model handoff, Media
    reader traversal, Prompts canvas, Media page-error), and the one
    combined-run failure that reproduces at all reproduces on BOTH trees.
- **Preflight**: all six checks green (CSS bundle, profile-owned-path
  census, diagnostic inventory, backlog task ids, chachanotes table
  allowlist, index plan pins).

### Lessons

1. **The cleanup-PR test census should widen past the brief's stated
   directories, the same way a controller-PR battery's `-k` search
   should** (§12's own lesson, now shown to generalize to a DIFFERENT
   task type): this task's own brief named `Tests/UI/` and `Tests/
   Library/`; a repo-wide grep found a third, unnamed location (`Tests/
   Live/`) with 22 real consumers of the flat field names that would have
   broken silently at shim deletion if the census had trusted the brief's
   stated scope literally.
2. **A delegator prune's type-annotation fallout is a real, checkable
   side effect, not a hypothetical**: `CapturePageRequest` went from
   3-signatures-alive to fully-dead as a direct, mechanical consequence of
   pruning the 3 delegators that carried its only usages -- checked by
   re-running the occurrence-count census AFTER the prune, not assumed
   from the pre-prune count.
3. **A cluster with zero controller-PR method-level exclusions can still
   produce a LARGE cleanup-PR prune fraction** -- the inverse of what
   might be assumed ("no test-bypass exclusions" sounds like "everything
   stays wired"). The mechanism is the opposite: exclusions are what KEEP
   screen delegators alive (an excluded, screen-resident sibling method
   calls its moved neighbors via `self.<delegator>()`); a cluster that
   moves entirely, in one PR, onto one controller has no such sibling
   left, so more of its purely-internal helper methods lose their only
   caller in the same step. Collections' 14-of-64 (22%) prune fraction,
   next to export's 1-of-22 (5%, eleven round-2/round-3 exclusions kept
   calling their delegators) and conversations' 18-of-61 (30%, a genuinely
   split Reader/Browse controller pair with less internal self-calling),
   is now a third data point for this same inverse relationship.

## 16. Wave-2 close — summary

Wave-2 (`.superpowers/sdd/2026-09-02-library-decomposition-wave2-cold-trio`,
branch `refactor/library-decomp-wave2-cold-trio`) is closed: the census
anti-slack guard (Task 1), the export series (Tasks 2–4, §12), and the
collections series (Tasks 5–7, §13–§15) are complete; the search series
(Tasks 8–9) is BLOCKED at the entanglement gate by design, deferred to a
combined search+RAG wave-3 series (task-31203). This section is the
wave-level pin trajectory, the full verification battery, and the wave's
own lessons — read this before starting wave 3.

### Pin trajectory — full wave-2 chain

Re-derived from `git log` (the `_BUDGETS["tldw_chatbook/UI/Screens/
library_screen.py"]` value at each commit, not carried over from any
report) and cross-checked against the ratchet file's own inline comment
history:

| Task | PR | Commit | `_BUDGETS` after |
|---|---|---|---|
| — | (foundation tip, wave-2 start) | `2b20ebbb9` | 43965 / 1282 |
| 1 | Census anti-slack guard | `477704580` | 43965 / 1282 (unchanged — guard added to the recompose ratchet file, not this one) |
| 2 | Export state | `f4e8acecf` | 43930 / 1282 |
| 3 | Export controller | `4cc9b6109` | 43432 / 1282 |
| 4 | Export cleanup (series complete) | `cdb43ebcc` | 43413 / 1281 |
| 5 | Collections state | `bca923b4c` | 43410 / 1281 |
| 6 | Collections controller | `09d238f50` | 42486 / 1281 |
| 7 | Collections cleanup (series complete) | `39a976321` | **42411 / 1267 (wave-2 final)** |
| 8 | Search census — BLOCKED | (report only) | unchanged, 42411 / 1267 (zero code touched) |
| 9 | Search cleanup | — | MOOT, no move occurred |

Full chain: `43965/1282 → 43930/1282 → 43432/1282 → 43413/1281 →
43410/1281 → 42486/1281 → 42411/1267 (final)`. Net wave-2 shrink: 1554
lines, 15 methods — all 15 fewer methods are pruned dead delegators (1
export + 14 collections), not moved bodies (a pure move is always
net-zero methods on the screen: N bodies out, N one-line delegators in).
Task 10's own fresh `_measure()` (ast-walked line count + `LibraryScreen`
method count, matching the ratchet's own semantics exactly, not `wc -l`)
gives **42411 lines / 1267 methods** — an EXACT match to the recorded pin,
zero drift, nothing to lower.

### Subsystem outcomes (§8 table, detailed)

- **Export — complete** (Tasks 2–4, §12): 13 fields moved to
  `LibraryExportState`; 22 of 51 "export"-named method candidates moved to
  `LibraryExportController` (18 other-subsystem, 2 `@work`
  framework-decorator self-type-assertion hazard, 9 unbound-fake-self/
  silent-Mock test bypasses excluded); 1 of 22 screen delegators pruned at
  cleanup.
- **Collections — complete** (Tasks 5–7, §13–§15): 26 fields moved to
  `LibraryCollectionsState` (1 field, `_library_collections_capture_
  controller`, stays screen-side as wiring, not state); 64 of 67
  "collection"-named method candidates moved to
  `LibraryCollectionsController` (3 Prompts-owned excluded, zero
  test-bypass exclusions — the first controller PR in this recipe's
  rehearsal with none); 14 of 64 screen delegators pruned at cleanup.
  The brief's flagged `_library_collections_saved_searches*` boundary
  resolved uncontested (all 5 references collections-internal; the "search
  cluster" the brief warned about is the unrelated top-search-bar feature
  — see §13).
- **Search — BLOCKED at the entanglement gate** (Task 8, no code touched):
  14 candidate methods census'd (23 raw "search"-named matches minus 3
  Prompts-owned and 6 Media-owned). Cross-call census against the 39-strong
  RAG-named method set: **8/14 (57.1%)** entangled under the direct
  reading, **5/11 (45.5%)** under the most conservative possible reading
  (stripping the 3 already-RAG-tagged candidates first) — both far past
  the wave plan's 1/3 (33.3%) gate. The top search bar's submit handler
  (`handle_library_search_submitted`) and its "rerun from history" action
  both call `_start_library_rag_query` directly: the search bar's own
  submit path *is* the RAG query entry point, not a sibling of it — the
  entanglement is structural, not coincidental. Per the wave plan's
  pre-committed contingency, search+RAG becomes ONE combined series in
  wave 3 (task-31203, filed at wave close). Full census:
  `.superpowers/sdd/2026-09-02-library-decomposition-wave2-cold-trio/
  task-8-report.md`.

### Verification battery (Task 10, this close)

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`, `-p no:randomly`.

- **Wiring suites** (3 files exist for this recipe today — `
  test_library_collections_wiring.py`, `test_library_export_wiring.py`,
  `test_library_conversations_wiring.py`; no search wiring suite exists
  since Task 8 never moved anything): **16 passed** (4 + 5 + 7 — the
  conversations file gained a 7th test since §15's own count of 6, ordinary
  suite growth, not a regression).
- **Characterization files** (collections + export + conversations): **14
  passed** (5 + 5 + 4), matching §15's own count exactly.
- **Both size-ratchet guards, full suite**
  (`Tests/Architecture/test_screen_size_ratchet.py`): **3 passed, 2
  failed** — exactly the two documented pre-existing `chat_screen.py` rows
  (`test_screen_does_not_grow_past_its_budget[chat_screen.py]`,
  `test_task_22507_4_does_not_worsen_chat_screen_base`), no others.
- **Recompose census suite** (`Tests/UI/test_library_recompose_ratchet.py`,
  home of Task 1's anti-slack guard): **6 passed**.
- **Support-layer surface**
  (`Tests/Architecture/test_library_support_layer_surface.py`): **8
  passed**.
- **Preflight** (`./scripts/preflight.sh`): all six checks green (CSS
  bundle, profile-owned-path census, diagnostic inventory, backlog task
  ids, chachanotes table allowlist, index plan pins).

### Full xdist paired-baseline sweep — sequential, per §7's own lesson (below)

Branch = this task's own tree (HEAD `1e466ffac` + this close's doc-only
edits, which touch no test or production-logic file). Baseline = a
path-scoped `git checkout 2b20ebbb9 -- tldw_chatbook Tests` overlay of the
foundation tip (wave-2's own start commit), run, then restored via
`git checkout HEAD -- tldw_chatbook Tests` (verified `_measure()` back to
42411/1267 and `git status` clean afterward) — the multi-commit-back
equivalent of the per-task `git stash -u` technique, since this
comparison spans the WHOLE wave rather than one task's uncommitted diff.
Run SEQUENTIALLY, not concurrently, per Task 6/7's own forward note (§15):

| | Failed | Passed | Wall time |
|---|---|---|---|
| Branch (`1e466ffac` + close) | 335 | 3904 | 1261.02s (21:01) |
| Baseline (`2b20ebbb9`) | 343 | 3895 | 1252.31s (20:52) |

Diffing the two failure-name sets: **5 branch-unique**, 13 baseline-unique,
330 shared. All 5 branch-unique names —
`test_library_media_reader_no_change_sync_t22208.py::
test_no_change_traversal_builds_no_preview_and_copies_no_content`,
`test_library_prompts_canvas.py::
test_library_prompt_history_stale_conflict_reload_refreshes_and_can_retry`,
`test_library_prompts_canvas.py::
test_library_prompts_stale_search_cannot_restore_an_old_filter_caret`,
`test_library_shell.py::
test_library_shell_blank_note_autosaved_then_emptied_still_gcs_on_back`,
`test_library_shell.py::test_library_shell_note_id_deeplink_opens_note_editor`
— re-run single-process, combined: **all 5 pass cleanly**. None touches
Export or Collections code, this wave's diff, or a fixture this wave's
diff shares (Media reader, Prompts canvas, Notes shell). **Zero real
regressions** across the whole wave.

### Probe run

```
.venv/bin/python Helper_Scripts/library_click_probe.py
```

| interaction | settle (ms) | max gap (ms) | recompose | full-update | mounts | nodes |
|---|---|---|---|---|---|---|
| media (switch-in) | 485 | 155 | 0 | 2 | 163 | 113 |
| media (re-click same) | 328 | 54 | 0 | 2 | 79 | 113 |
| media (re-click same, 2nd) | 329 | 56 | 0 | 2 | 79 | 113 |
| notes (switch) | 413 | 195 | 0 | 1 | 110 | 110 |
| notes (re-click same) | 264 | 56 | 0 | 1 | 38 | 110 |
| media (switch-back) | 467 | 156 | 0 | 1 | 165 | 113 |
| notes (switch, 2nd) | 356 | 131 | 0 | 1 | 110 | 110 |
| media (switch-back, 2nd) | 411 | 94 | 0 | 1 | 165 | 113 |

**No prior recorded run of this probe exists anywhere in this repo's docs
or SDD ledgers to diff against** — §9 calls for a before/after pair around
each controller-move PR, but neither Task 3 (export controller) nor Task 6
(collections controller) captured one; this is genuinely the first time
this script's output has been written down. Recorded here as the wave-2
close baseline for whoever runs the next controller-move PR. Consistent
with expectations either way: this probe exercises ONLY the Media/Notes
rail-switch path (the foundation-era freeze §8's Phase C note references,
139–380 ms), which neither the export nor the collections series touches
— every row still shows the pre-Phase-C main-thread cost the design doc
already documents, not a new regression from this wave's moves.

### Lessons

1. **The byte-for-byte canon (§1) extends to comments, and "I carried this
   verbatim" is a claim, not a default.** Task 2's export state-PR move
   retyped/paraphrased three `library_export_state.py` field comments
   instead of copy-pasting them from base `477704580` — an 8-line header
   comment explaining `_library_export_counts`/`_library_export_form`
   semantics was dropped entirely (with the `__init__` call-site comment
   then falsely claiming the detail "lives" in the state module),
   `run_id`'s comment silently renamed three field names to their new bare
   forms, and `cancel_event`'s comment dropped its trailing sentence. The
   task's own self-review had asserted byte-for-byte comment carry
   *without diffing against the base commit to check*. Review caught it;
   fixed in `264314c5f` by restoring all three verbatim (plus a fourth,
   self-caught defect on `origin_row_id`) and verifying with an automated
   normalized-substring comparison against `git show <base>:...`, not
   eyeballing. Generalizes: a "verbatim" claim about anything moved — body
   or comment — needs the same evidence discipline as a test-passing
   claim: diff against the base commit, don't trust memory of having typed
   it carefully.
2. **A cleanup-PR's test census should grep the WHOLE `Tests/` tree, not
   just the directories the recipe's own prose names — a lesson that
   recurred even after being drawn once already.** §12 already drew this
   lesson for a controller-PR battery (export's 9 unbound-fake-self
   exclusions, 4 of them outside `Tests/UI/`); Task 7's collections
   cleanup PR drew it AGAIN, one layer over: its own brief named
   `Tests/UI/` and `Tests/Library/` as the retarget scope (already the
   widened set §12 recommended), and a repo-wide grep anyway found a
   THIRD, unnamed location — `Tests/Live/test_library_collections_capture_
   walkthrough.py`, a non-network-gated, ordinarily-collected walkthrough
   file with 22 real consumers of the flat field names on a real `screen`
   instance. Left unretargeted, these would have broken silently the
   instant the shim was deleted, invisible to any check scoped to the two
   named directories. Generalizes: "the recipe says `Tests/UI` and
   `Tests/Library`" is not the same claim as "nothing outside those two
   directories references this name" — grep the whole tree, every time,
   regardless of how authoritative the stated scope looks.
3. **Sequential, not concurrent, paired-baseline sweeps — concurrency
   amplifies flakiness at a worse-than-1:1 investigation cost.** Task 6's
   controller-PR sweep ran the branch and pristine-baseline xdist
   invocations CONCURRENTLY (two 8-worker processes sharing one machine)
   to save wall-clock time. Both runs landed well above this recipe's
   historical ~330–340 backdrop (349 failed/3890 passed branch vs
   344/3895 baseline) with 12 branch-unique names — several times the
   export/collections-state series' own 2-to-9-ish norm. Confirming all 12
   as noise (11 passed cleanly on re-run; the 1 that reproduced also
   reproduced identically on the pristine baseline under the same
   combined-invocation conditions) cost real investigation time a cleaner
   run would not have needed. Task 7's own cleanup-PR sweep, run
   SEQUENTIALLY per this forward note, landed inside the historical range
   (333f/3906p branch vs 337f/3902p baseline, 4 branch-unique, all
   confirmed noise on the first single-process re-run) — and this close's
   own sequential sweep (335f/3904p vs 343f/3895p, 5 branch-unique, all
   confirmed noise) reconfirms the same pattern a third time. Run the two
   full sweeps sequentially whenever machine time allows.
4. **The RED-commit criterion's actual wording is structural (screen
   untouched, tests red at parent), not literal (which files the commit
   touches).** The recipe's controller-PR step (§1) calls for a wiring-test
   RED commit ahead of the controller move; an earlier, stricter reading
   treated this as "the RED commit contains ONLY the failing test, zero
   production code." Task 6 encountered this twice and stated the ruling
   this recipe now carries forward: the RED commit must leave the SCREEN
   untouched and its delegation tests failing at the parent — the
   controller module MAY ship in the same commit, since nothing on the
   screen delegates to it yet. What matters is that a real RED exists in
   git history (not a same-commit red+green), not which files happen to be
   present in that commit. Cost if this reading is wrong: slightly weaker
   RED purity; the criterion that actually matters — screen untouched,
   tests red at the parent commit — is preserved either way.
5. **The wiring cluster constants are not self-defending — this is a
   known, deliberately-unclosed gap, not an oversight.**
   `_EXPORT_CLUSTER_METHOD_NAMES` (`Tests/Architecture/
   test_library_export_wiring.py`, 22 entries) and
   `_COLLECTIONS_CLUSTER_METHOD_NAMES` (`Tests/Architecture/
   test_library_collections_wiring.py`, 64 entries) are hand-written
   Python tuples, frozen at the PR that derived them from a one-time
   `ast` census of every `LibraryScreen` method whose name contained
   "export"/"collection" (Task 3, Task 6) followed by reading each
   candidate's body to decide true ownership. Nothing re-runs that census
   at test time and diffs it against the tuple. Concretely: a future 23rd
   export-named method, or 65th collections-named method, added to
   `LibraryScreen` — whether genuinely subsystem-owned or a same-named
   coincidence from another subsystem, exactly the ambiguity Task 3/6 had
   to resolve by hand — is invisible to every wiring and architecture
   test this recipe has. It is not flagged as needing a cluster-
   membership decision, not required to move, not required to be
   excluded-with-reason; it simply sits on the screen, unaccounted for,
   and every existing test still passes. This is a different axis than
   the recompose census's own anti-slack guard (§16, `Tests/UI/
   test_library_recompose_ratchet.py::test_census_pin_is_not_left_slack`,
   task-27019): that guard catches the PIN drifting stale relative to a
   count that's re-measured on every run; no equivalent re-measurement
   exists for cluster membership itself. First noted as a deferred minor
   during Task 3 (export, "cluster constants not self-defending against a
   23rd export method — canon-consistent"); the wave-2 final review
   extended the observation to collections and named it Important enough
   to record durably rather than leave buried in a git-ignored ledger.
   Deferred, not fixed, by design — closing it needs an active guard (an
   AST re-census compared against the frozen tuple, failing when the two
   diverge) that no task in wave 2 was scoped to build; a candidate for
   wave 3 or a dedicated follow-up task.

## 17. Controller-file size governance (task-31203 AC#4)

The wave-2 final review named a real gap: the screens this program
decomposes FROM (`chat_screen.py`, `library_screen.py`) are governed by
`Tests/Architecture/test_screen_size_ratchet.py`, but the controller files
it decomposes INTO — `UI/Library_Modules/*_controller.py` — had no size
governance at all. By wave-2 close two of them (`library_collections_
controller.py` at 1,689 lines, `library_conversations_controller.py` at
1,738) were already screen-scale, and wave 3 (this plan) plus six more
subsystems after it will add more. Wave-3 Task 1 closes this gap. The
guard lives in `Tests/Architecture/test_library_modules_size_ratchet.py`
(a new sibling file, not a change to the screen ratchet — the two
enforce genuinely different shapes; see below).

### The decision: option (a), exact per-file `_BUDGETS` rows, discovered by glob

Three options were on the table (wave-3 plan, Task 1):

- **(a) `_BUDGETS`-style exact rows per controller**, re-pinned at each
  sanctioned landing, mirroring the screen ratchet's own flow.
- **(b) A single aggregate `Library_Modules` budget** (one number for the
  whole directory's controller-file total).
- **(c) A looser per-file ceiling with slack tolerance** (no exact pin,
  just "don't exceed N", with N chosen generously).

**Chosen: (a), with one addition beyond the screen ratchet's own
design — glob-based discovery of ungoverned files, not just a hand-kept
dict.** Reasoning:

- **(b) rejected**: an aggregate budget cannot localize which controller
  grew, so a review sees "the total went up" with no signal about
  whether that is subsystem X's sanctioned move or subsystem Y's creep —
  exactly the ambiguity per-file governance exists to remove. It also
  means every subsystem's PR touches the same shared number, which
  multiplies merge-conflict surface across ~10 eventual controllers
  landing on overlapping timelines (this wave's own Global Constraints
  already budget for "dev races" on the screen's single row; an
  aggregate would multiply that contention across every concurrent
  controller PR, not just the screen's).
- **(c) rejected**: a generous fixed tolerance either has to be loose
  enough to survive a large sanctioned move (in which case it does
  nothing to catch creep between moves, the actual failure mode this
  task exists to close) or tight enough to catch creep (in which case it
  fails on every sanctioned move exactly like a naive "only ever go
  down" ratchet would, per the wave-3 plan's own stated design tension).
  There is no single tolerance value that serves both purposes across
  controllers ranging from ~280 to ~2,000+ lines.
- **(a) chosen**: an exact per-file pin, re-measured and re-set in the
  same commit as every sanctioned move — identical in spirit to how
  `_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]` has already
  been re-pinned five times across the conversations/export/collections
  exemplar series (§11, §12, §15) — localizes every review to exactly
  the one file that changed, costs one dict entry per new controller (a
  maintenance cost linear in subsystem count, not compounding), and
  reuses a mechanism the program has already exercised repeatedly rather
  than inventing a second one.

**The one deliberate improvement over the screen ratchet's own model**:
the screen ratchet's `_BUDGETS` is a hand-maintained dict with nothing
that notices a new screen file needing a row — which is exactly how
`library_screen.py` went ungoverned for the month it tripled in size
before this program's own foundation task added its row. The new test
instead globs `UI/Library_Modules/*_controller.py` at collection time
(`test_every_controller_file_has_a_budget_row`) and fails, by name, the
instant a file matching that pattern has no `_BUDGETS` row. Wave 3's own
search+RAG controller(s) — not yet created as of this task — are
therefore **born governed**: nothing needs to remember to edit the guard
test when they land; the glob finds them and the failure message names
exactly which row to add, at what expression to measure it with.

### Resolving the byte-for-byte-canon tension: same two-check model as the screen ratchet, not a stricter one

The wave-3 plan states the tension precisely: a sanctioned move commit
inflates its destination controller BY DESIGN (the byte-for-byte canon,
§1, moves method bodies verbatim), so a ratchet that only permits a
number to go down would fail every subsystem's own controller-PR the
moment it lands. Re-reading how the screen ratchet is actually operated
in practice (not just its docstring's "may only ever go DOWN" framing)
resolves this: §16 records the screen's own `_BUDGETS` row being RAISED
twice during the wave-2 final-review fix wave, each time with a dated
justification comment explaining the increase. The screen ratchet's real
enforcement is therefore two checks, not one hard one-way rule:

1. A **ceiling** the file may not silently exceed (`test_controller_
   does_not_grow_past_its_budget` here; `test_screen_does_not_grow_
   past_its_budget` there) — this is what stops silent creep.
2. An **anti-slack** bound (`test_budget_is_not_left_slack_after_a_
   move` here; `test_budget_is_not_left_slack_after_a_wave` there) —
   this is what stops a ceiling raised "for headroom" from just sitting
   there unused, and forces the pin to track reality.

Neither check can tell "sanctioned move" from "creep" by itself — no
test can read intent — but together they make BOTH cases visible in
code review: a sanctioned move's PR diff shows the `_BUDGETS` row moving
up next to the method bodies that justify it (reviewable, exactly the
recipe's own re-pin-in-the-same-commit rule, §6); creep shows up as a
ceiling breach with no corresponding row edit in the diff, or a row
edited with no move to justify it. This is the same model the screen
ratchet already uses successfully — Task 1 did not need a stricter or
different mechanism, only to apply the existing one to a new file set.

### Re-pin-at-move flow (identical to §6, restated for controllers)

1. Land the sanctioned move (state PR, controller PR, or cleanup PR per
   §1's series).
2. Re-measure the affected controller file(s):
   `len(path.read_text(encoding="utf-8").splitlines())` — the exact
   expression `test_library_modules_size_ratchet.py`'s own `_measure`
   uses.
3. Set the `_BUDGETS` row to that exact number, in the SAME commit,
   with a one-line dated comment (mirroring the screen ratchet's comment
   trail immediately above its own `_BUDGETS`) — never deferred to a
   follow-up, per §6's rebase-then-measure rule, which applies here
   unchanged.

### Why line count only — no method-count column, unlike the screen ratchet

The screen ratchet tracks both line count and method count because a
single class (`ChatScreen`/`LibraryScreen`) filling its whole file can be
made shorter by *compressing* bodies without actually reducing
responsibility — line count alone cannot catch that on a one-class file.
Controller files under `Library_Modules/` are not shaped that way: the
byte-for-byte canon's constructor-dependency-binding pattern (§1)
deliberately produces small immutable helper classes alongside the
primary controller/coordinator in the SAME file — Protocol ports,
request "fences," result "receipts," outcome snapshots (e.g.
`CaptureRequestFence`/`CaptureArchiveReceipt` in `library_collections_
capture_controller.py`; the `*Port` protocols in `library_notes_sync_
controller.py`). There is also no reliable filename→class-name
convention the way the screen ratchet has: `library_skill_import_
controller.py`'s primary class is `LibrarySkillImportCoordinator`, not
`...Controller`. Picking "the" dominant class per file would therefore
need either a hand-maintained override table (reintroducing the
non-self-defending problem this design otherwise avoids) or summing
methods across every class in the file (which would count the
helper-class proliferation the canon itself encourages as if it were
controller-responsibility growth — punishing a pattern the recipe
recommends). File line count has neither problem and is the exact axis
the wave's own design tension is stated in, so it is the only metric
this guard tracks. A future controller file that happens to be a single
dominant class with no helper types could add a method-count column for
that row specifically without disturbing this reasoning for the rest —
none of the twelve rows pinned at this task's landing qualify.

### Measured rows at landing (task-31203 AC#4, 2026-09-03)

All twelve current `*_controller.py` files under `UI/Library_Modules/`,
pinned at their exact measured line count (zero slack against the
50-line anti-slack tolerance):

| Controller file | Lines |
|---|---|
| `library_collections_capture_controller.py` | 699 |
| `library_collections_controller.py` | 1,689 |
| `library_conversation_reader_controller.py` | 943 |
| `library_conversations_controller.py` | 1,738 |
| `library_export_controller.py` | 1,307 |
| `library_media_browse_controller.py` | 371 |
| `library_media_trash_browse_controller.py` | 319 |
| `library_note_import_controller.py` | 587 |
| `library_notes_sync_controller.py` | 2,023 |
| `library_prompt_browse_controller.py` | 281 |
| `library_skill_import_controller.py` | 760 |
| `library_skills_browse_controller.py` | 413 |

Scope note: this glob covers `*_controller.py` only, per the wave-3
plan's own framing of the gap (the wave-2 review named controller files
by example). `Library_Modules/`'s state files (`library_*_state.py`) and
other support modules (`canvas_sync.py`, `screen_helpers.py`, etc.) are
out of scope for this task — a candidate for a follow-up if the same
ungoverned-growth pattern shows up there, but not asserted here since
AC#4 scoped the review's own concern to controllers by name.

### Mutation evidence (both directions, plus the self-defending property)

All four fired correctly, verified interactively before the real
`_BUDGETS` values were committed (see task-1-report.md in this wave's
SDD ledger for full command output):

1. **Unlisted existing file** (a row deleted from `_BUDGETS` for a file
   that still exists on disk): `test_every_controller_file_has_a_budget_
   row` failed, naming exactly that one path; the file's own ceiling/
   slack parametrizations disappeared with it (25 → 22 passed, 1
   failed) since pytest parametrizes over `sorted(_BUDGETS)`.
2. **Genuinely new file** (a throwaway `_mutation_test_scratch_
   controller.py` dropped into `Library_Modules/`, matching the glob):
   same test failed, naming the new file; all 24 real rows' tests still
   passed unaffected. This is the property the screen ratchet's own
   hand-kept dict does not have.
3. **Growth trip**: one row's budget lowered 13 lines below its real
   measurement → `test_controller_does_not_grow_past_its_budget` failed
   for that row only, reporting "+13" and the guidance block; all other
   rows unaffected.
4. **Anti-slack trip**: one row's budget raised 51 lines above its real
   measurement (one over the 50-line tolerance) → `test_budget_is_not_
   left_slack_after_a_move` failed for that row only, reporting the
   exact slack and the fix ("Set it to 281"); at exactly 50 lines over
   (the tolerance boundary) the same check passes, confirmed separately.

Every mutation was reverted immediately after capturing its failure
output; the file's final committed state is a clean, zero-diff
round-trip back to the real measured values — `test_library_modules_
size_ratchet.py` itself was never left in a mutated state between
commits.
## 18. The search+RAG series, as landed — the third rehearsal, and the first combined-subsystem series

Search+RAG (wave-3 task-31203) is the third subsystem series to run this
recipe, and the first that combines two subsystems the spec originally
named separately (search, RAG) into ONE series -- forced by wave-2 Task 8's
entanglement finding (§16: 57.1% of the search cluster cross-calls
RAG-named methods; the top search bar's submit path *is* the RAG query
entry point). Its series (wave-3 Tasks 2-4: state PR, controller PR,
cleanup PR) is complete. This section records what actually landed and
what the rehearsal added to or reconfirmed about the recipe above.

### Cluster derivation

`ast`-walked `LibraryScreen` for method names containing `"search"` (24 raw
matches) or `"rag"` (39 raw matches), unioned minus the 3-name overlap
(`_apply_library_rag_search_outcome`, `_execute_library_rag_search`,
`_refresh_search_rag_panel_state_widgets`): **60 candidates**. Reading
every body (not the substring) finds **3 Prompts-owned** (the unrelated
Prompts search-box debounce trio) and **7 Media-owned** (Media's own
content/trash search boxes), leaving **50 genuinely combined-cluster
candidates** -- exactly matching wave-2 Task 8's own search-side count (14)
plus the unchanged 39-strong RAG-named set, re-derived fresh rather than
carried over (recipe §6).

### Single vs. split state/controller -- confirmed independently, twice

Task 2's field-level census found all 20 state fields consumed inside one
lock-serialized call graph rooted at
`_refresh_search_rag_panel_state_widgets`/`_library_rag_panel_state`. Task
3 re-verified the SAME conclusion independently, at the METHOD level, with
an `ast` call-graph walk of all 50 candidates: the "search"- and
"rag"-prefixed naming families call directly into each other throughout
(`handle_library_search_submitted`/`rerun_library_search_from_history`/
`submit_library_rag_query`/`run_library_rag_query` all call
`_start_library_rag_query` directly; that method calls
`_record_library_search_history` as an ordinary step). **Decision: ONE
combined `LibraryRagSearchState`/`LibraryRagSearchController`**, confirmed
by two independent derivations rather than either alone -- exactly the
combined-series contingency's own premise, borne out in practice rather
than merely asserted.

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 2 | State | 20 fields (19 `_library_rag_*` + 1 `_library_search_history`) → `LibraryRagSearchState` (0 methods; a programmatic two-prefix property-shim loop, the SAME shape the conversations exemplar's own plural-prefix split established -- `SEARCH_PREFIXED_STATE_FIELDS`, a frozenset with one name, is the single authoritative home for the one exception, applying the conversations exemplar's own task-8 fix-round lesson from the start instead of re-discovering it) | 43977 → 43923 lines, 1316 methods (unchanged) |
| 3 | Controller | 42 methods → `LibraryRagSearchController` (14 `@on` + 3 `action_*` + 25 plain; of 50 candidates, 8 excluded: 3 `@work` framework-decorator hazard, 1 module-globals-coupling exclusion found by running the battery -- not the static census -- and reverted mid-task after it broke a real `get_cli_setting` monkeypatch fixture, 4 instance-attribute-monkeypatch test-bypass) | 43923 → 43009 lines, 1316 methods (unchanged: pure move, 42 `FunctionDef`s out, 42 one-line delegators in) |
| 4 | Cleanup | Shim block (20 properties across 2 prefixes) deleted; every remaining screen-side field reference retargeted to `self._rag_search_state.<field>` (66 literal occurrences across 11 screen-resident methods via one mechanical regex pass, AST-reverified to zero remaining live consumers -- an initial count of "35 occurrences across 9 methods" undercounted and was corrected in the fix round below); a wider census also flagged 1 cross-module site outside both named scopes (`canvas_sync.py`'s `_sync_library_canvas`, writing `screen._library_rag_answer_render_key` directly) whose ONLY callers forward the CONTROLLER as `screen` -- retargeting it broke a real test (caught by this task's own sweep) and was reverted; `canvas_sync.py` needed no change (see the dedicated finding below); 12 of the 42 screen delegators deleted (repo-wide census, all three test roots plus the whole `tldw_chatbook/` tree: zero references anywhere outside their own one-line body); 5 dead imports removed (1 newly dead from the delegator prune, 3 already dead since Task 3's move but left for this cleanup PR per the export/collections split, 1 whose only screen-side consumer was the deleted shim). **Fix round 1**: 9 more cluster-caused dead imports pruned from the same `Widgets.Library` import block (`library_rag_answer_children`, `library_rag_history_children`, `library_rag_query_quiet_text`, `library_rag_query_shows_full_recovery`, `library_rag_query_status_children`, `library_rag_results_body_children`, `library_rag_scope_recovery_children`, `results_heading_text`, `scope_toggle_label`), each verified single-occurrence before deletion; the neighbour `library_rag_scope_shows_recovery` stayed live; a one-line guard comment added at `canvas_sync.py:467` documenting why the flat write there is deliberate | 43009 → 42949 lines, 1304 methods (12 fewer `FunctionDef`s — exactly the 12 pruned delegators) → **42940 lines, 1304 methods** (fix round 1, comment-only otherwise) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`43977/1316 → 43923/1316 → 43009/1316 → 42949/1304 → 42940/1304` (final,
fix round 1).

**Controller-file governance pin** (task-31203 AC#4, §17):
`library_rag_search_controller.py` was born-governed the moment it existed
(Task 3), pinned at its exact measured line count: `1857 → 1890` (Task 3
fix round 1, two false-caller-count corrections in the module docstring)
`→ 1895` (this cleanup task, the ruled moved-body-docstring correction
below -- comment-only growth both times, zero method bodies touched
either time) `→ 1897` (Task 5, wave close: a stale present-tense claim in
the same module's docstring -- "`LibraryScreen` carries [the shim]" --
corrected to past tense, +2 lines, same-commit re-pin; §18 lesson 8
below).

### Delegator census -- 30 KEEP, 12 PRUNED (~29%)

Of the 42 moved names: **14 `@on` handlers and 3 `action_*` handlers KEEP
unconditionally** per the recipe's own transform whitelist (Textual
dispatches both by CSS-selector message routing and by string-keyed action
lookup, neither of which a literal grep can see). Of the remaining 25
plain methods, **13 have a genuine external caller** beyond their own
delegator body: a screen-resident method calls it (4 of the 8 Task-3
exclusions call back into a handful of these -- `_execute_library_rag_
answer` calls `_apply_library_rag_answer`; `_execute_library_rag_search`
calls `_apply_library_rag_search_outcome`; `_refresh_search_rag_panel_
state_widgets` calls all four `_refresh_library_rag_*_widgets` plus
`_library_rag_scope_summary`; `_mirror_library_rag_scope_recovery` calls
`_apply_library_rag_scope_recovery_block` -- plus `_reconcile_library_
entry_state`, a screen-resident method that was NEVER one of the 50
candidates, calling `_sync_library_rag_scope_toggle_and_run_gate_widgets`),
a test that calls the screen delegator directly (`_apply_library_rag_
answer`, `_apply_library_rag_search_outcome`, `_library_rag_answer_chat_
kwargs`, `_start_library_rag_query`), or an instance-attribute monkeypatch
relying on the delegator's SLOT existing at all (`_focused_library_rag_
result_card_index`, `_sync_library_rag_scope_toggle_and_run_gate_widgets`)
--
and **12 have ZERO references anywhere outside their own one-line body**,
confirmed by a repo-wide census across `tldw_chatbook/`, `Tests/UI`,
`Tests/Library`, and `Tests/Live` for each of the 25 individually (not a
sample): `_focus_library_search_input`, `_open_library_rag_result_by_
index`, `_persist_library_search_history`, `_record_library_search_
history`, `_reset_library_rag_answer_state`, `_reset_library_rag_in_
flight_status`, `_reset_library_rag_retrieval_state`, `_reveal_library_
rag_results`, `_select_library_rag_result_by_index`, `_stage_library_rag_
result_in_console`, `_start_library_rag_answer`, `_use_library_rag_
result_in_console`. Every one of these 12 is still called internally,
controller-to-controller, by its own sibling movers -- the exact "no
screen-resident sibling left behind to call it back" shape the collections
series' own 14-of-64 prune (§15) first identified, at a smaller cluster
scale here (12 of 42, ~29%, between export's 1-of-22 (~5%) and
collections' 14-of-64 (~22%)/conversations' 18-of-61 (~30%)).

### A genuinely new finding: a shared dispatcher's `self`-forwarding shape makes a flat name LOOK stale when it is not — retargeting it is the bug

A repo-wide census of the 20 flat field names across the WHOLE
`tldw_chatbook/` tree (not just `library_screen.py`, per the collections
series' own "widen the root" lesson, §16 lesson 2) found exactly one hit
outside the screen: `canvas_sync.py`'s `_sync_library_canvas` (the
shared, multi-subsystem canvas-sync dispatcher already flagged twice in
this series — Task 3's own module-globals-coupling paragraph, §3b of its
docstring, documents its bare-`self`-forwarding risk), whose `"search"`
branch writes `screen._library_rag_answer_render_key = None` directly.

**The obvious-looking fix is wrong, and this task shipped it once before
catching it with the sweep.** The instinct (this report's own first
draft) is: the screen's shim is being deleted, so retarget this to
`screen._rag_search_state.answer_render_key = None`, exactly like every
other flat-name site in this cleanup. That edit passed every unit-scoped
check and the wiring suite, then failed
`Tests/UI/test_library_canvas_scoped_sync.py::
test_media_choice_and_rag_toggles_are_canvas_scoped` in the narrow
`-k "(search or rag) and library"` sweep — a test neither Task 2 nor
Task 3's own documented failure lists mention, so it demanded
investigation rather than a shrug. Tracing `_sync_library_canvas`'s
ACTUAL callers for `kind == "search"` (`grep -rn
"_sync_library_canvas(" tldw_chatbook/`, not an assumption from the
function's own `screen: "LibraryScreen"` type annotation) finds exactly
two, both `LibraryRagSearchController` methods
(`cycle_library_rag_mode`/`toggle_library_rag_scope_source`), both calling
`_sync_library_canvas(self, "search")` — `self` there is the CONTROLLER,
forwarded AS the `screen` parameter. The controller has no
`_rag_search_state` attribute at all, by design (its own permanent
shim's docstring says so explicitly: "reading/writing through the
injected `rag_search_state_accessor` instead of a direct
`self._rag_search_state` attribute (this class has none)"). The dotted
retarget therefore raised `AttributeError` on every real invocation of
this branch; the FLAT name was already correct, resolving through the
controller's own generated shim (`_library_rag_answer_render_key`,
installed permanently by Task 3, mirroring the screen's now-deleted one)
— exactly the polymorphism that shim exists to preserve. Reverted;
`canvas_sync.py` needed NO change at all for this subsystem's cleanup.

**The lesson is sharper than "grep the whole tree" (§16 lesson 2), which
this finding also reconfirms: for a flat name found OUTSIDE the screen
file, trace its actual callers before retargeting, because the receiving
object at that call site may not be a `LibraryScreen` at all.** A
parameter's static type annotation is not proof of its runtime type when
a shared, multi-subsystem dispatcher is deliberately called with `self`
forwarded from a controller (the conversations controller's own
`_sync_library_conversation_canvas` does the identical forwarding, with
no accommodation needed, precisely because ITS controller's shim ALSO
mirrors the screen's). A future subsystem whose OWN controller does not
yet carry a mirrored flat-name shim (i.e., before its own controller PR
lands) would need a different fix here — this reconfirms why the
byte-for-byte canon has every subsystem's controller carry that
permanent shim from its own Task-2/3 landing, not just as a convenience,
but as the exact mechanism that keeps a shared dispatcher's polymorphic
`self`-forwarding working after the SCREEN's copy is deleted.

### A second finding: name collisions across unrelated subsystems require checking the RECEIVER, not just the string

A repo-wide grep for the flat field name `_library_rag_query` surfaces two
files that have nothing to do with this cluster:
`Tests/UI/test_console_rag_settings_modal.py` and `Tests/UI/test_console_
library_search_modal.py`, both setting `controller._library_rag_query =
lambda: ...` where `controller` is a `ConsoleRetrievalController`
(`tldw_chatbook/UI/Console_Modules/retrieval.py`) -- a completely
unrelated Console feature that happens to use the identical attribute name
as its OWN named-dependency callable for an unrelated "current RAG query"
concept. Neither file was touched; both were confirmed unrelated by
reading the receiver's class, not by the string match alone. **A field-name
census for one subsystem's cleanup must confirm the receiver's TYPE (or at
minimum, the surrounding class/module) before assuming a hit belongs to
the subsystem being cleaned up** -- a bare grep on a common-enough name
(here, "the current query", a concept multiple unrelated subsystems each
have their own field for) will over-match.

### The ruled moved-docstring correction (Task-3-deferred, landed here)

Task 3's own review found `_sync_library_rag_scope_toggle_and_run_gate_
widgets`'s moved-body docstring carrying a false caller claim ("Called
synchronously from `_apply_local_source_snapshot`'s in-place branch") --
but that text was BYTE-FOR-BYTE ORIGINAL (present on the screen before
Task 3's own move), so fixing it inside the controller-PR would have
violated the byte-for-byte canon on a body the move PR is not allowed to
edit. Task 3's own ruling (progress.md) deferred the fix to this cleanup
PR, per the wave-2 `_apply_library_row_toggle` precedent (a moved-body
docstring correction is squarely cleanup-PR-legal, mirroring how a
cleanup PR is already allowed to retarget test attribute paths). Fixed
here: the docstring now names the actual caller,
`_reconcile_library_entry_state` (screen-resident, never a cluster
candidate), and clarifies that the call is not literally synchronous with
`_apply_local_source_snapshot`'s own stack frame -- it is scheduled via
`call_later` off every snapshot-generation bump that method (and its
siblings) triggers, so the "fires off the UI thread on every ingest
done-count growth" framing survives, just attributed to the right
intermediate caller. Matches the module docstring's own already-corrected
paragraph (Task 3 fix round 1) rather than introducing a second, possibly
divergent, correction.

### Sweep evidence

`-k "(search or rag) and library"` across `Tests/UI`+`Tests/Library`+
`Tests/Live` (single-process, matching Task 2/3's own per-task check):
**12 failed, 792 passed, 3 skipped** on the corrected tree -- every one
of the 12 matches an already-documented name (10 from Task 2's own
pre-existing list, 2 from Task 3's own "confirmed pre-existing/flaky"
bucket), zero new failures. This is the RE-RUN after the `canvas_sync.py`
near-regression above (found by the FIRST run of this same command) was
reverted -- the sweep is what caught it, exactly the discipline §7 exists
for.

The full sequential xdist paired-baseline sweep (`Tests/UI -k "library" -p
no:randomly -q -n 8 --dist worksteal`, branch then a `git stash -u`
pristine baseline of the pre-task tree, per recipe §7's own "concurrent
runs amplify flakiness" lesson): **350 failed/3931 passed (branch,
1314.03s) vs 349 failed/3932 passed (baseline, 1340.34s)**, both inside
the documented ~330–355 backdrop. 345 shared, 4 baseline-unique (one of
them itself a search/RAG test, failing only on the baseline -- noise in
the opposite direction), 5 branch-unique -- 3 confirmed xdist noise on a
combined single-process re-run, 2 confirmed genuinely pre-existing via a
SECOND `git stash -u` to the same pristine tree in the same
true-isolation combination (added to this section's own list below).
Full per-test detail in this task's own report
(`.superpowers/sdd/2026-09-03-library-decomposition-wave3-search-rag/
task-4-report.md`).

### Lessons

1. **The combined-series contingency (wave-2's pre-committed fallback for
   an entanglement-gate BLOCK) works cleanly across all three PR types,
   not just the controller PR the entanglement was originally measured
   at.** Every recipe mechanism designed for a SINGLE subsystem -- the
   field-ownership script (§2), the monkeypatch-routing doctrine (§3), the
   delegator census, the pin-lowering flow (§6) -- applied to the combined
   20-field/50-candidate cluster with no adaptation needed beyond widening
   the candidate set upfront (union two name substrings instead of one).
   Nothing about "two subsystems, one series" required a new mechanism;
   it required deciding ONCE, early (Task 2's field census, reconfirmed
   independently by Task 3's method census), that no split seam exists,
   and then running the ordinary three-PR series against the combined
   set.
2. **A flat name found outside the screen file needs its caller traced,
   not just retargeted -- a shared dispatcher's `self`-forwarding shape
   can make an already-correct flat name LOOK stale.** See the dedicated
   finding above: this task's own first-draft retarget of `canvas_sync.
   py`'s `_sync_library_canvas` broke a real test, caught by the sweep,
   because the "screen" parameter at that call site is actually the
   CONTROLLER (forwarded via `self`), which relies on its OWN permanent
   mirrored shim to resolve the flat name -- a dotted retarget assumed a
   receiver type the annotation implied but the actual call graph
   contradicted. Widening the census to the whole `tldw_chatbook/` tree
   (the collections series' own "grep the whole `Tests/` tree" lesson,
   §16 lesson 2, extended to production code) is necessary to FIND a site
   like this, but not sufficient to know what to do with it -- `grep -rn
   "<dispatcher-name>(" tldw_chatbook/` for every hit's actual callers,
   before editing, is the additional step this finding adds.
3. **A flat field name is not a unique key across the whole codebase --
   confirm the receiver before treating a grep hit as this subsystem's
   own.** See the name-collision finding above (`_library_rag_query` on
   an unrelated Console controller). Cost here was small (two files read
   and correctly excluded), but a less careful census could have
   "retargeted" an unrelated module's own field by string-matching alone.
4. **A "this method reads all N fields" claim needs a per-field grep
   against the actual body, not an impression of what the method is
   "basically doing."** Task 2's own state-shape section originally
   claimed `_library_rag_panel_state` reads "all 20 fields in one call"
   via a nonexistent "continuation" -- the method is a single `return
   LibraryRagPanelState.from_values(...)` statement with no continuation
   at all. Review's fix round re-derived the claim from a mechanical
   per-field grep of the method's actual body: it reads exactly 14 of 20
   directly, with the other 6 traced to their real, different consumers
   (two staleness guards, a render-skip cache, two lock primitives, one
   change-gate cache) instead of being asserted read there too. The
   one-object DECISION did not change -- all 20 fields still consume
   inside one lock-serialized call graph -- only its supporting evidence
   did. Generalizes wave-2's own "a 'verbatim' claim needs the same
   evidence discipline as a test-passing claim" lesson (§16 lesson 1) to
   fan-out claims about what a single method reads: state the count from
   a grep, not an impression, and trace every field NOT in that count to
   where it is actually used.
5. **A moved-body docstring's false claim can only be corrected in the
   CLEANUP PR, never the move PR itself.** Task 3's own review found
   `_sync_library_rag_scope_toggle_and_run_gate_widgets`'s moved-body
   docstring carrying a false caller claim, byte-for-byte ORIGINAL text
   already present on the screen before the move -- fixing it inside the
   controller PR would have violated the byte-for-byte canon (§1) on a
   body that PR is not allowed to edit. Ruled (progress.md) to defer the
   correction to the cleanup PR, mirroring an identical wave-2 precedent
   for the same shape; landed in Task 4 (see "The ruled moved-docstring
   correction" above). The byte-for-byte canon's "moved bodies are never
   edited" applies to a body's docstring exactly as it applies to its
   code -- a review finding a stale docstring claim inside a moved body is
   not licence to fix it on the spot; it is a cleanup-PR-scoped finding,
   ruled and tracked until the PR type that IS allowed to touch it lands.
6. **The no-red-ships precedent (§3) held under a second, independent
   live test.** Task 3's own path-census test
   (`test_library_screen_call_sites_never_pass_scope_kwarg`) went red the
   instant the controller PR moved its target call site off the screen --
   a hardcoded-file-path census, not a monkeypatch-routing bypass, so §3's
   exception applies: it cannot wait for the cleanup PR the way an
   ordinary test-bypass shape can, because it is red at the very commit
   boundary that moves the code. Retargeted in the SAME fix round that
   landed the controller PR (assertions preserved, only the census path
   changed), not deferred to cleanup -- confirming §3's rule holds for a
   second, independently-discovered instance of the same shape (its first
   instance is documented in §3 itself).
7. **A brand-new controller file born mid-wave was caught, pinned, and
   re-pinned entirely by the self-defending glob mechanism (§17), with
   zero manual row-adding needed.** `library_rag_search_controller.py` did
   not exist before Task 3; the moment it did,
   `test_every_controller_file_has_a_budget_row`'s glob
   (`UI/Library_Modules/*_controller.py`) found it unlisted and failed
   loudly, exactly as §17 designed -- forcing a `_BUDGETS` row at its
   exact measured line count (1857) in the SAME commit that created the
   file. It then grew twice more (Task 3's own fix round, Task 4's ruled
   docstring fix), each growth re-pinned in the SAME commit as the change
   that caused it (1857 -> 1890 -> 1895), per §17's re-pin-at-move flow
   (identical to the screen ratchet's §6 rule). This is the governance
   mechanism's first live exercise since task-31203 AC#4 landed it, and it
   worked exactly as designed on the first subsystem to need it.
8. **A battery run captured BEFORE a later edit does not verify that
   edit -- re-measure fresh after every edit, not just after the first
   one in a session.** Task 5 (wave close) ran the full ratchet battery
   green, THEN fixed a stale docstring claim in `library_rag_search_
   controller.py` (this wave-3 file's OWN module docstring, not a moved
   body -- unlike lesson 5's deferred-to-cleanup-PR mechanism, no
   byte-for-byte canon deferral applied here) as a separate, later step
   -- the rewrite needed 2 more lines to
   read naturally, growing the file from 1895 to 1897 without re-running
   the ratchet afterward. The drift sat unnoticed until a later,
   unrelated fresh-measurement pass (`_measure()` called directly, not
   through pytest) caught it; `test_controller_does_not_grow_past_its_
   budget` confirmed red on re-run. Re-pinned 1895 -> 1897 same-commit,
   battery re-confirmed green. The general lesson: "the battery was
   green" is a claim about the tree AT THE TIME it ran, not a durable
   property of the tree -- any edit after the last green run, however
   small or comment-only it looks, needs its own fresh verification,
   exactly the discipline lessons 4-5 above ask of evidence claims in
   general, now caught turning inward on this task's own work rather
   than a prior task's.

## 19. The skills series, as landed — the fourth rehearsal, and the first three-way state-field-prefix subsystem

Skills (wave-4, `.superpowers/sdd/2026-09-04-library-decomposition-wave4-skills`)
is the fourth subsystem series to run this recipe (Tasks 1-3: state PR,
controller PR, cleanup PR). It is the largest single-controller move to
date (86 methods, ~2,000 lines) and the first subsystem whose state fields
split across THREE shim prefixes rather than one or two. This section
records what actually landed and what the rehearsal added to or
reconfirmed about the recipe above.

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 1 | State | 36 fields (26 `_library_skill_*` singular default + 9 `_library_skills_*` plural + 1 bare `_selected_skill_name`) → `LibrarySkillsState`, via `skill_state_shim_attr()` -- a single-source three-way prefix resolver, the same shape the conversations/search+RAG exemplars' own plural-prefix split established, extended one prefix further (0 methods) | 43225 → 43179 lines, 1311 methods (unchanged) |
| 2 | Controller | 86 of 127 "skill"-named methods → `LibrarySkillsController` (30 `@on` + 1 staticmethod + 55 plain; 41 exclusions: 6 merely-delegate-to-existing-controller properties, 27 unbound-fake-self, 1 instance-attribute monkeypatch, 1 module-globals coupling, 6 bare-self-as-identity-argument hazard -- 1 found by static analysis (Form A), 5 found by the verification battery after two draft rounds each broke real tests (Form B: 4 names, Form C: 1 name) -- see recipe §3's sixth bypass shape) | 43179 → 41247 lines, 1311 methods (unchanged: pure move, 86 `FunctionDef`s out, 86 one-line delegators in). Controller born-governed at 3181, fix round 1 (Form B revert) → 3113, fix round 2 (Form C revert) → 3099, post-landing-review fix (the SEVENTH bare-self-hazard-adjacent shape: an unbound-attribute escape via `getattr(self, "focused", None)` with no corresponding property) → 3131 |
| 3 | Cleanup | Shim block (36 properties across 3 prefixes) deleted; every remaining screen-side flat reference retargeted to `self._skills_state.<field>` (130 pre-existing occurrences: 121 literal `self.<flat_name>` attribute accesses + 5 dotted-vs-flat dispatch-dict string values across the `__init__` entangled-field lines and the two shared reader-preference dispatcher methods (`_replace_library_reader_preference`/`_persist_library_reader_preference`) + the skills choice-strip helper's own dispatch dict + 2 prose-comment corrections + 1 `getattr(self, "_library_skills_view", "list")` call needing a RECEIVER fix, not just a string swap, since `getattr` does not do dotted traversal); 269 test-side retargets across 9 files spanning THREE roots (`Tests/UI`: 8 files, 221 retargets; `Tests/Skills`: 2 files, 48 retargets -- `Tests/Live` had zero skills-field consumers); 16 of the 86 screen delegators deleted (repo-wide census across `tldw_chatbook/`, `Tests/UI`, `Tests/Library`, `Tests/Live`, `Tests/Skills`: zero references anywhere outside their own one-line body and the controller's own internal calls); 28 dead imports removed (1 newly dead from the shim deletion itself -- `skill_state_shim_attr` -- plus 27 left dead by task 2's own move and deliberately deferred to this cleanup PR, per the export/collections/search+RAG series' own Task 3/Task 4 split: 15 names from `Widgets.Library`, 10 from `Library.library_skills_state`, 2 from `.skills_screen`); 2 module-docstring corrections in the controller (an arithmetic error inherited from task 1's own report -- "three `@property`/`@x.setter` pairs" for a 6-match gap that is actually six pairs -- and a now-false "`LibraryScreen` keeps one-line delegators under every one of these" claim, corrected to name the 70-of-86 remaining count) | 41247 → 41155 lines, 1311 → 1295 methods (16 fewer `FunctionDef`s -- exactly the 16 pruned delegators). Controller: 3131 → 3140 (comment-only growth: the two module-docstring corrections) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`43225/1311 → 43179/1311 → 41247/1311 → 41155/1295` (final).

**Controller-file governance pin** (§17): `library_skills_controller.py` was
born-governed the moment it existed (Task 2): `3181 → 3113 → 3099 → 3131`
(Task 2 and its two fix rounds) `→ 3140` (this cleanup task, comment-only).

### Dynamic-dispatch census — zero hazard shapes found, one dotted-string update needed

Re-derived Task 2's own dynamic-dispatch findings before deleting the shim,
plus the collections/search+RAG series' own `dict.get(...)` → variable →
`setattr`/`getattr` two-step guidance: **zero** new instances of either
hazardous shape found touching any of the 36 Skills state fields. The ONE
screen-side dynamic-dispatch site touching Skills is the SAME shared shell
dispatcher every prior subsystem's cleanup has updated for its own fields --
`_replace_library_reader_preference`/`_persist_library_reader_preference`'s
7-destination `{destination: attribute_name}` dicts, plus the skills-list
choice-strip helper's own `{selector_string: visibility_attr}`/
`{visibility_attr: canvas_kind}` dict pair (mirroring the export series'
own `"export": "_export_state.quality_choices_visible"` entry exactly) --
all already fully generic dotted-vs-flat passthroughs via
`operator.attrgetter`/`_assign_library_reader_preferences_attribute`, so
none needed a logic change, only the string value(s). The SAME fixture-side
shape recurred in `Tests/UI/test_library_adaptive_reader_closeout.py`'s own
`DESTINATION_CONTRACT` dict (the fourth subsystem in a row to need this
exact fixture update -- collections, conversations, and now skills each
added one dotted entry to this same table).

**A genuinely new shape this series adds to the census, found by re-running
the recipe's own "grep the whole moved-body source for `getattr(self,
"<literal-string>"` (not just `self.<attr>` accesses)" check (§3's sixth
bypass shape, added by this wave's own Task 2 post-landing review) against
the SCREEN-RESIDENT code this time, not just the moved controller body**:
`_library_list_canvas_showing_list`'s own
`getattr(self, "_library_skills_view", "list")` call, one of several
sibling destination checks in the same method (`_library_notes_view`,
`_library_prompts_view` use the identical shape and remain flat -- those
two subsystems have not yet had their own state-PR series). Retargeting
the STRING alone (`"_library_skills_view"` → `"_skills_state.view"`) would
have been silently wrong: `getattr` performs a single attribute lookup, not
dotted-path traversal, so `getattr(self, "_skills_state.view", "list")`
would have permanently returned the literal default `"list"` -- caught by
re-reading the transformed line before running any test, not by a test
failure. Fixed by changing the RECEIVER too:
`getattr(self._skills_state, "view", "list")`. **The lesson: a mechanical
string-literal-only find/replace pass over `getattr`/`setattr` calls is not
safe by construction -- every `getattr(self, "<flat_name>", default)` site
found by a field-retarget census needs its receiver changed alongside the
string, not just the string, because `getattr` has no notion of a dotted
path.**

### Screen-side field retarget

**130 pre-existing flat-name occurrences**, across the `__init__`
entangled-field lines (the reader-preferences tuple-unpack, the computed
`reader_layout`/`reader_persistence_locks` lines, and -- a shape new to
this series -- TWO more fields, `editor_mode` and `reader_mode`, whose
original `__init__` lines also had to stay untouched per Task 1's own
"forced-early-construction-point" finding, not just the usual reader
trio), the two shared reader-preference dispatcher methods, the skills
choice-strip helper, and every remaining screen-resident (excluded, still
full-bodied) method's own field reads/writes -- a single per-field regex
pass (36-field mapping, `\bself\.<flat_name>\b` → `self._skills_state.
<field>`, plus a second pass for quoted dict-string values) rewrote 126 of
the 130 mechanically; 2 needed a prose-comment reword (not a code change);
1 needed the receiver fix described above; re-verified afterward with a
zero-result grep for every one of the 36 flat field names over the whole
file (the 1 remaining hit is this task's own explanatory comment, naming
the deleted shim's old field names in past tense, mirroring the collections/
search+RAG series' own retained-history comments at the same site).

### Test retarget — three roots, one genuinely new fixture-restructuring scale

Repo-wide census (`Tests/UI`, `Tests/Library`, `Tests/Live`, `Tests/Skills`
-- all four named test roots, not just the two the export series' own
lesson widened to) found flat-name consumers in 9 files across two roots
(`Tests/Live` had zero): **221 retargets across 8 `Tests/UI` files, 48
across 2 `Tests/Skills` files, 269 total**.

**The scale of unbound-fake-self fixture restructuring is new**: 27 of the
86 movers are unbound-fake-self exclusions (task 2's own census, roughly
triple export's prior 9-of-51 record), and a large fraction of those are
tested via `SimpleNamespace(...)` fakes carrying FLAT skills kwargs
directly (`_library_skills_sort="name"`, `_selected_skill_name=""`, etc.)
that a body now reading `self._skills_state.<field>` can no longer satisfy.
28 separate `SimpleNamespace(...)` call sites across
`Tests/UI/test_library_skills_canvas.py` (25),
`Tests/UI/test_library_canvas_scoped_sync.py` (1), and
`Tests/Skills/test_skills_import.py` (2) needed the SAME "flat kwargs →
nested `_skills_state=SimpleNamespace(...)`" restructuring the
conversations/export exemplars' own cleanup PRs first established (recipe
§11) -- written as a small line-oriented script (collect every
`<flat_name>=<value>,` kwarg line inside a `SimpleNamespace(` call block,
regardless of whether the matched kwargs are contiguous with each other,
and re-emit them as one `_skills_state=SimpleNamespace(<field>=<value>,
...)` kwarg at the position of the first match) rather than done by hand,
appropriate for this cluster's scale per the collections series' own
"write the extraction and verification as scripts" lesson, generalized
here from body-extraction to fixture-restructuring. Every non-state-field
kwarg (wiring accessors, mocked-out sibling methods) was left untouched by
construction, since the script only matches the 36 known field names.
**Zero assertion VALUE changes** -- every one of the 269 test-side edits is
a receiver-path rewrite only (`screen._library_skill_<field>` /
`fake._library_skill_<field>` → `<receiver>._skills_state.<field>`,
`_library_skill_<field>=<value>` kwarg → nested under `_skills_state=
SimpleNamespace(...)`), confirmed by running the full affected-file battery
before and after and diffing the pass/fail set (below).

### Delegator census — 70 KEEP, 16 PRUNED (~19%)

Of the 86 moved names: **30 `@on` handlers KEEP unconditionally** per the
recipe's own transform whitelist. Of the remaining 56 (55 plain + 1
`@staticmethod`), a repo-wide grep for each name across `tldw_chatbook/`
and all four test roots found **40 with a genuine external caller** (an
excluded, still-screen-resident method calling `self.<name>()` -- e.g.
`handle_library_skills_trust_action` calling
`_begin_library_skill_trust_setup`/`_unlock_library_skill_trust`/
`_refresh_library_skills_trust_posture`/`_open_first_blocked_skill`, or
`_reset_library_skill_editor_state` calling
`_invalidate_library_skill_detail_generation` -- or a test that calls/
patches the screen delegator directly) and **16 with none**, confirmed by
a repo-wide grep restricted to `*.py` outside the controller module, the
screen's own delegator body, and this task's wiring-test list, before
deletion: `_apply_library_skill_detail`, `_apply_library_skill_detail_
failure`, `_bootstrap_library_skill_trust`, `_build_library_skill_tool_
catalog`, `_claim_library_skill_detail_generation`, `_do_library_skill_
trust_reset`, `_focus_library_skills_page_control`, `_library_skill_text_
fields_match_state`, `_load_library_skill_script_grant`, `_mark_library_
skill_dirty`, `_read_library_skill_editor_fields`, `_read_library_skill_
live_name`, `_revoke_library_skill_script_grant`, `_setup_library_skill_
trust`, `_sync_library_skill_description_hint`, `_update_library_skill_
toggle_buttons`.

**A methodology trap this task's own first census draft fell into and
corrected before acting on it**: a naive `grep`-based census using a
negative lookbehind to exclude any match preceded by a word character or a
dot (intended to catch bare-word occurrences like kwarg names or string
literals, not `self.<name>(` call sites) silently EXCLUDED the single most
important signal -- `self.<name>(` call sites -- from its own "other
callers" count, because `self.` ends in a dot. This produced a FALSE
"zero external callers" verdict for `_begin_library_skill_trust_setup`
(and would have for others), when in fact `handle_library_skills_trust_
action` -- a screen-resident, still-excluded method -- calls
`self._begin_library_skill_trust_setup()` directly at its own line 27022.
Caught by manually verifying one suspicious case (a test fixture
overriding the name with a lambda, which only makes sense if SOMETHING
calls it) before trusting the census output, not by a test failure --
the flawed census would have pruned a delegator a real screen-resident
caller still needed, breaking `handle_library_skills_trust_action`'s
"setup"/"resetup" trust-action branch at runtime with no test catching it
(no test drives that exact branch through the real screen delegator; the
excluded method's own coverage mocks the target out). **The lesson: a
delegator census's grep pattern must match `receiver.name(` call sites
explicitly, not accidentally exclude them via an over-eager negative
lookbehind aimed at a different noise source (bare kwarg names/string
literals) -- verify the census script's OWN pattern against one hand-
picked, already-known-to-be-called name before trusting its "zero
callers" verdicts for the rest.**

This prune fraction (16 of 86, ~19%) sits below every prior series' own
recorded fraction (export's 1-of-22 ~5% < skills' 16-of-86 ~19% <
search+RAG's 12-of-42 ~29% < collections' 14-of-64 ~22% < conversations'
18-of-61 ~30%), consistent with the recipe's own "exclusions are what KEEP
screen delegators alive" inverse-relationship finding (§15 lesson 3): 41
of 127 candidates were excluded from the move here (a comparatively large
exclusion count), and a large share of those excluded, screen-resident
methods keep calling their moved siblings via `self.<name>()`, which is
exactly what keeps a screen delegator's reference count above zero.

### Shim block deletion

The task-1-generated `_library_skill_<field>`/`_library_skills_<field>`/
`_selected_skill_name` property-shim loop (installed at module end,
`dataclasses.fields(LibrarySkillsState)`-driven) was deleted wholesale once
the census above confirmed zero remaining consumers anywhere in
`tldw_chatbook/` or `Tests/` outside `LibrarySkillsController`'s own
PERMANENT generated shim loop (installed by task 2, reading
`self._skills_state_accessor().<field>` -- untouched by this task, per the
task brief's explicit "controller shims STAY" instruction).

### Import verification

**28 dead imports removed**, each verified single-occurrence (import line
only, via AST `Name`-node usage count, not a bare grep) in
`library_screen.py`, then checked against `Tests/Architecture/
test_library_support_layer_surface.py`'s `_SURFACE` dict (the PR-0a
re-export contract) before deletion -- none of the 28 belongs to any of
`_SURFACE`'s 5 listed modules; the 3 SKILLS constants that ARE `_SURFACE`-
pinned (`LIBRARY_SKILL_TEXT_MAX_CHARS`, `LIBRARY_SKILL_DIRTY_VETO_COPY`,
`LIBRARY_SKILL_SAVE_STATUS_COPY`) were individually re-checked and left in
place:

- 1 newly dead as a DIRECT RESULT of this task's own shim-block deletion:
  `skill_state_shim_attr` (the three-way prefix resolver function, still
  imported and used by `LibrarySkillsController`'s own permanent shim loop
  and by the wiring test, just no longer by the screen).
- 27 left dead by task 2's own controller move (each name's only
  screen-side usage lived inside one of the 86 moved method bodies), 26 of
  which were independently confirmed already re-imported and live inside
  `library_skills_controller.py` before removal from the screen: 15 from
  `Widgets.Library` (`SKILL_DISCARD_TOOLTIP_CLEAN`, `SKILL_DISCARD_
  TOOLTIP_DIRTY`, `next_skill_context`, `skill_context_toggle_label`,
  `skill_disable_model_label`, `skill_script_grant_line`, `skill_trust_
  approve_tooltip`, `skill_trust_panel_remediation_copy`, `skill_trust_
  review_enabled`, `skill_trust_review_preview`, `skill_trust_review_
  tooltip`, `skill_trust_state_line`, `skill_trust_unlock_enabled`,
  `skill_trust_unlock_tooltip`, `skill_user_invocable_label`), 9 of the 10
  from `Library.library_skills_state` (`DEFAULT_SKILL_BROWSE_PAGE_SIZE`,
  `MAX_SKILL_BROWSE_PAGE`, `build_skill_editor_state`, `classify_skill_
  save_error`, `compose_skill_markdown`, `reconcile_skill_allowed_tools`,
  `skill_allowed_tools_sequence`, `skill_invocation_copy`, `skill_review_
  identity_line`), 2 from `.skills_screen` (`SkillTrustBootstrapModal`,
  `SkillTrustPassphraseModal`). **The 1 exception**: `SkillEditorState`
  (the 10th `Library.library_skills_state` name) is NOT used in the
  controller at all (`grep -c` returns 0) -- it is live in
  `library_skills_state.py` (the `UI/Library_Modules` state object, via
  the `editor_state: SkillEditorState | None` field annotation) and in
  `Widgets/Library/library_skills_canvas.py` (three signatures), both
  already-independent imports unrelated to the controller's own move.
  Removal from `library_screen.py` was still correct either way (0
  occurrences there beyond the import line); only the blanket "all 27 are
  live in the controller" claim needed correcting to name the one
  exception and its real, different, home.

One name deliberately left alone despite a zero-`_SURFACE` check: `skill_
editor_warning_lines` (`Widgets.Library`) -- confirmed still live via a
non-`_SURFACE`, non-moved screen-resident consumer, individually re-checked
rather than assumed dead by proximity to its 15 pruned `Widgets.Library`
siblings (mirrors the collections series' own `CaptureIdentity`/
`CollectionsCaptureReaderPresentation` "checked individually, not assumed
dead-by-association" precedent).

### Moved-docstring / module-docstring corrections

Two inaccuracies in `library_skills_controller.py`'s own MODULE docstring
(not a moved method body -- freely editable by any task, no byte-for-byte
canon deferral needed, same distinction the search+RAG series' own Task 5
lesson 8 draws) were found and fixed in this cleanup task, both
comment-only:

1. **An arithmetic error inherited unfixed from task 1's own report into
   the controller's own docstring**: "the 6-match gap is three
   `@property`/`@x.setter` pairs" -- task 2's own post-landing review fix
   round (§12c) caught and corrected the IDENTICAL error in its own report
   text ("SIX pairs", not "three"; 2 raw `FunctionDef`s − 1 unique name =
   1 gap per name, 6 names = 6 gap) but never propagated that correction
   into the controller module's own docstring, which still carried the
   stale "three" claim. Fixed here.
2. **A now-false present-tense architecture claim**: "`LibraryScreen`
   keeps one-line delegators under every one of these original names" --
   true when task 2 wrote it, false for 16 of the 86 as of this task's own
   delegator prune. Fixed to name the current 70-of-86 count and point at
   `_SKILLS_CLUSTER_SCREEN_DELEGATOR_PRUNED` for the list, mirroring the
   collections/search+RAG wiring tests' own skip/absence-assertion
   convention.

**A precedent check worth recording**: the search+RAG controller
(`library_rag_search_controller.py`) carries the IDENTICAL "`LibraryScreen`
keeps one-line delegators under every one of these original names" claim
in its own module docstring, still present and still false today (12 of
its own 42 movers were pruned by that series' own Task 4) -- confirmed by
reading the file, not assumed. That series' own cleanup task did not fix
this claim when it pruned those 12 delegators. This task fixed the
IDENTICAL claim for skills rather than leaving it stale to match
precedent, since the task brief's canon-ruling scope explicitly authorizes
architecture-claim corrections and the fix is free (comment-only, zero
risk). Left AS a forward note, not fixed here (out of this task's own
file scope): a future pass through `library_rag_search_controller.py`
should apply the same correction there.

### Wiring test finalization

`Tests/Architecture/test_library_skills_wiring.py`:
`test_state_object_fields_match_the_shim_surface` DELETED (screen shim
gone, mirrors the conversations/export/collections/search+RAG precedent
exactly); `_SKILLS_CLUSTER_SCREEN_DELEGATOR_PRUNED` frozenset (16 names)
added, with `test_screen_delegates_skills_handlers` skipping those names
and instead asserting their genuine ABSENCE from `LibraryScreen`; module
docstring rewritten to describe the finished 3-task series. 8 of the
original 9 tests remain (the shim-surface test's removal is the only count
change) -- all 8 green post-cleanup.

### Size ratchet

Fresh measurement via the ratchet's own `_measure` semantics (`ast`-walked
line count + `LibraryScreen` method count, not `wc -l`): **41155 lines,
1295 methods** -- 1295 = 1311 (task 2's post-move count) − 16 (exactly the
pruned delegator count), confirming the prune was a pure deletion with no
replacement. Lowered in this same commit per recipe §6. Controller
re-measured at **3140 lines** (comment-only growth from the two
module-docstring corrections above), re-pinned same-commit per §17's
re-pin-at-move flow.

### Battery

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`.

- **Wiring suites, all five**: `test_library_skills_wiring.py` (8, post-
  deletion/post-pruning) + `test_library_collections_wiring.py` (4) +
  `test_library_conversations_wiring.py` (6) + `test_library_export_
  wiring.py` (5) + `test_library_search_rag_wiring.py` (8, controller-PR
  count unaffected by this task) — all passed alongside the 3 existing
  characterization files (collections/conversations/export) and the
  support-layer surface suite (8 passed): 51 passed total in that combined
  run.
- **Both size guards, full suite**: 32 passed, 2 failed -- both the
  documented pre-existing `chat_screen.py` ratchet rows (recipe §7's own
  standing list), unrelated to this diff.
- **`-k "skill and library"` sweep** (`Tests/UI`+`Tests/Library`, single
  process, final tree): **10 failed, 272 passed, 22073 deselected** -- all
  10 match Task 1/2's own already-documented pre-existing bucket name-for-
  name (CSS-block/geometry-parity ×5, the command-palette test, `test_
  action_library_skill_back_honors_dirty_guard`, `test_shadow_name_set_
  stays_in_sync_with_real_sources`, `test_skills_route_lands_on_library_
  with_skills_row_selected`); zero new failures; 1 more passed than Task
  2's own 271 (`test_library_skills_manual_items_priority_survives_
  compact_layout_sync` flipped to pass -- Task 1 already characterized
  this exact name as order-dependent xdist-adjacent noise).
- **`Tests/Skills/` full run** (fourth root): **537 passed, 2 failed** --
  EXACT match to Task 1/2's own documented baseline (`test_import_real_
  superpowers_skills_lands_trust_pending`, environment-dependent; `test_
  uninitialized_trust_shows_setup_state_and_bootstrap_enables_approve_
  flow`). Zero new failures.
- **Full sequential xdist paired-baseline sweep** (`Tests/UI -k "library"
  -p no:randomly -q -n 8 --dist worksteal`, branch then a `git stash -u`
  pristine baseline, run SEQUENTIALLY under sustained heavy CONCURRENT
  machine load from several unrelated long-running pytest processes
  already active on this machine for hours -- confirmed via `ps aux`, not
  assumed): **branch 367 failed/3937 passed (1930.5s) vs. baseline 370
  failed/3934 passed (1949.1s)**, both inside the documented ~330-371
  historical backdrop despite the elevated absolute counts this run's
  heavier-than-usual load produced. 361 shared, 9 baseline-unique
  (opposite-direction noise), 6 branch-unique -- 3 passed cleanly on a
  combined single-process re-run (ordinary xdist noise); the other 3 (all
  sharing the SAME "app never finished pushing its initial screen" generic
  Textual-startup-timeout signature, nothing skills-specific) were
  individually investigated: a fresh `git stash -u` to the identical
  pristine tree reproduced 2 of the 3 immediately, and the third settled
  by running it 3x in ISOLATION on each tree (3/3 failures on branch, 3/3
  on the SAME pristine baseline, identical signature both times). **Zero
  unexplained branch-unique failures** -- every one that reproduced at all
  reproduces identically on the pristine pre-task tree under the same
  (heavily loaded) conditions, and none touches Skills code or this task's
  diff.
- **preflight**: `./scripts/preflight.sh` -- all six checks green (no
  diagnostic-inventory drift; this task's diff touches zero
  `logger.warning`/persistent-diagnostic call sites).

### Lessons

1. **A dynamic-dispatch census's `getattr`/`setattr` fix must change the
   RECEIVER, not just the string, whenever the call uses a bare `self`
   receiver with a flat literal name.** See the dedicated finding above:
   `getattr(self, "_library_skills_view", "list")` needed BOTH
   `self` → `self._skills_state` AND the string shortened from the flat
   name to the bare field name -- retargeting only the string produces
   `getattr(self, "_skills_state.view", "list")`, which silently always
   returns the default forever (no exception, no red test by construction,
   the exact shape recipe §3's "unbound-attribute escape" bypass class
   already names for the identical reason). Caught by reading the
   transformed line, not by running anything -- this shape does not
   reliably produce a failing test (per §3's own documented false-negative
   risk for this class), so a mechanical find/replace pass over
   `getattr`/`setattr` calls needs a human (or a second, receiver-aware
   automated pass) to check every hit, not just the census that finds
   them.
2. **A delegator census's own grep pattern is itself a hazard surface --
   verify it against one known-true case before trusting its "zero
   callers" output for the rest.** See the dedicated finding above: an
   over-eager negative lookbehind, added to suppress noise from bare kwarg
   names and string literals, silently also suppressed every `self.
   <name>(` and `<receiver>.<name>(` call-site match -- exactly the
   signal a delegator-prune census exists to find. The fix was cheap once
   noticed (drop the lookbehind, classify hits by which file/context they
   land in instead of filtering them out of the pattern itself), but the
   FIRST version of this census would have silently authorized pruning a
   delegator a real screen-resident caller (`handle_library_skills_trust_
   action`) still needed. Any future subsystem's delegator census should
   sanity-check its own regex against a name already KNOWN to have a
   `self.<name>(` caller (e.g. by grepping the target file by hand first)
   before trusting a "zero other references" verdict for anything.
3. **The "flat kwargs → nested `_skills_state=SimpleNamespace(...)`"
   fixture restructuring scales cleanly to script-driven automation once a
   cluster's unbound-fake-self exclusion count crosses roughly two dozen.**
   Skills' 27 unbound-fake-self exclusions (task 2's own census) produced
   28 separate `SimpleNamespace(...)` call sites needing this exact
   restructuring in this cleanup task -- large enough that doing it by
   hand, one call site at a time, would have been both slow and
   error-prone (kwargs are not always contiguous within a call). A small,
   generically-written line-oriented script (collect matching kwarg lines
   anywhere inside a `SimpleNamespace(` block regardless of contiguity,
   re-emit them as one nested kwarg) handled all 28 correctly on the first
   pass, verified by `ast.parse` before and a full pytest run after --
   generalizes the collections series' own "write the extraction and
   verification as scripts" lesson (§15) from body-extraction to
   fixture-restructuring, and gives a rough scale threshold (a cluster
   with fewer than ~10 such fixtures is probably still faster by hand; one
   with ~28, as here, clearly was not).
4. **A stale architecture claim found in one subsystem's controller
   docstring is worth checking for in EVERY prior subsystem's own
   controller, not just fixing locally and moving on.** The search+RAG
   controller carries the identical "`LibraryScreen` keeps one-line
   delegators under every one of these original names" claim, equally
   false today (12 of its own 42 movers were pruned by that series' own
   cleanup task), and it was never corrected there. This task fixed its
   OWN copy of the claim rather than leaving it to match that precedent,
   and records the search+RAG copy as an open forward note rather than
   silently accepting "a prior series left it stale, so this one can too"
   as license.
5. **The full sequential xdist paired-baseline sweep's absolute failure
   counts move with the MACHINE's concurrent load at run time, not just
   with the code under test -- the paired-baseline methodology is what
   keeps the comparison valid regardless.** This task's own sweep ran
   under sustained heavy concurrent load from several unrelated
   long-running pytest processes already active on the machine for hours
   (confirmed via `ps aux`, not assumed) and posted 367/370 failed
   (branch/baseline) -- noticeably higher than every prior series' own
   recorded run (~330-355) but still inside the documented historical
   backdrop's outer edge. Three of the six branch-unique names needed a
   THIRD round of investigation beyond the usual "combined re-run, then
   isolated re-run": all three shared one generic "app never finished
   pushing its initial screen" Textual-startup-timeout signature (nothing
   skills-specific), and one of them passed once on an early baseline
   check before a repeat 3x-isolated run on each tree settled it as
   equally flaky on both. The lesson generalizes to a specific, quotable
   number: absolute failure counts drift with ambient machine load, but
   the PAIRED comparison (same command, same machine conditions, branch
   vs. a `git stash -u` of the identical pristine tree, sequentially) is
   what makes "zero unexplained branch-unique failures" a claim that
   survives a noisier-than-usual run rather than a claim that only holds
   on a quiet machine.

### Wave-4 close

Wave-4 (`.superpowers/sdd/2026-09-04-library-decomposition-wave4-skills`,
branch `refactor/library-decomp-wave4-skills-ingest`) scoped itself to
skills alone at Task 1 despite the branch name (the plan's own 2026-09-04
measure found skills at 133/38 raw and ingest at 78/20; ingest was deferred
to a future wave rather than rushed alongside skills in the same series).
The skills series (Tasks 1-3, above) is complete. This section is Task 4's
own wave-level pin-trajectory re-derivation, verification battery, and
lessons.

#### Pin trajectory — full wave-4 chain

Re-derived from `git log` (the `_BUDGETS` value in
`Tests/Architecture/test_screen_size_ratchet.py` and
`Tests/Architecture/test_library_modules_size_ratchet.py` at each commit,
not carried over from any report):

| Task | PR | Commit | Screen `_BUDGETS` after | Controller pin after |
|---|---|---|---|---|
| — | (wave-4 start) | `2372ea764` | 43225 / 1311 | — (file does not exist yet) |
| 1 | Skills state (RED — wiring test + state module + characterization pins; screen untouched) | `ef289548a` | 43225 / 1311 (unchanged) | — |
| 1 | Skills state (GREEN, series complete) | `87c318d57` | 43179 / 1311 | — |
| 2 | Skills controller (RED — wiring-test additions only) | `5ecf223d4` | 43179 / 1311 (unchanged) | — |
| 2 | Skills controller (GREEN, born-governed) | `60857a2be` | 41247 / 1311 | 3099 |
| 2 | (blame-ignore, no functional change) | `679a90d1b` | 41247 / 1311 (unchanged) | 3099 (unchanged) |
| 2 | Fix round 1/5 — CRITICAL `focused` fix + recipe §3's sixth bypass shape (series complete) | `bf13b133b` + `f472f7512` | 41247 / 1311 (unchanged) | 3131 |
| 3 | Skills cleanup (GREEN, series complete) | `ed4c29d45` | 41155 / 1295 | 3140 |
| 3 | (blame-ignore, no functional change) | `2a744c434` | 41155 / 1295 (unchanged) | 3140 (unchanged) |
| 3 | Fix round 1/5 — doc-only count corrections | `f42f75d98` | 41155 / 1295 (unchanged) | 3140 (unchanged) |

Full chain, screen: `43225/1311 → 43179/1311 → 41247/1311 → 41155/1295`
(final). Full chain, controller: born `3099` at its very first commit (Task
2's own report documents a `3181 → 3113 → 3099` sequence, but all three
numbers belong to uncommitted working-tree drafts from the SAME session —
neither of the two earlier numbers was ever a landed commit, so `git log`
shows only the final, already-corrected value at the controller's birth
commit) `→ 3131` (Task 2's post-landing review fix round: the CRITICAL
`focused` property) `→ 3140` (Task 3, comment-only: two module-docstring
corrections).

Net wave-4 shrink: 2070 screen lines, 16 methods (the 16 pruned skills
delegators — a pure move is always net-zero methods on the screen; only a
delegator prune changes the method count). Task 4's own fresh `_measure()`
call (both ratchet files' own semantics, not `wc -l`) gives **41155 lines /
1295 methods** for the screen and **3140 lines** for the controller — EXACT
matches to both recorded pins, zero drift, nothing to lower.

#### Verification battery (Task 4, this close)

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`, `-p no:randomly` where applicable.

- **Fresh `_measure()` on both ratchet files**: 41155/1295 (screen), 3140
  (controller) — exact match to both recorded pins, zero drift.
- **All five wiring suites + 3 characterization files + support-layer
  surface + both size guards, combined single run**: **83 passed, 2
  failed** — both the documented pre-existing `chat_screen.py` ratchet rows
  (recipe §7's own standing list), unrelated to this diff.
- **Full `Tests/Architecture/` run**: **543 passed, 1 skipped, 16 failed** —
  one FEWER than Task 2's own documented 17 (`test_persistent_diagnostic_
  inventory.py::test_task_15743_exception_types_survive_loguru_forwarding`'s
  sibling assertions now partially SKIP rather than fail, per the file's own
  skip reason: "TASK-15743 pinned commits fdee8a31f/afee9672a are not
  fetchable [...] force-pushed and deleted" — an external git-object
  availability change, unrelated to this diff). All 16 remaining failures
  match the SAME categories Task 1/2 already documented as pre-existing,
  unrelated-file churn (Console realtime/review-selection boundary ×2,
  console wave6 closeout/inventory ×4, default-timeout-session-guard ×1,
  persistent-diagnostic-inventory ×2, chat_screen ratchet ×2, timer-path-
  static-update-inventory ×3, worker-exclusive-group-inventory ×2) — zero
  Library/Skills-scoped failures.
- **`-k "skill and library"` sweep** (`Tests/UI`+`Tests/Library`, single
  process, final tree): **10 failed, 272 passed, 22073 deselected** — EXACT
  match to Task 3's own documented baseline, name-for-name. Zero new
  failures.
- **`Tests/Skills/` full run** (fourth root): **538 passed, 1 failed**
  (`test_uninitialized_trust_shows_setup_state_and_bootstrap_enables_
  approve_flow`) — the OTHER documented pre-existing failure
  (`test_import_real_superpowers_skills_lands_trust_pending`,
  environment-dependent) passed this run, consistent with its own
  "environment-dependent" characterization across all three prior tasks.
  Zero new failures.
- **preflight**: `./scripts/preflight.sh` — all six derived-artifact checks
  pass (CSS bundle, profile-owned-path census, diagnostic inventory,
  backlog task-id sweep — 3188 task files including this close's own 2 new
  follow-up filings, chachanotes table allowlist, index plan pins).

#### Full sequential xdist paired-baseline sweep — whole-wave span

Branch = wave-4 tip (`f42f75d98` + this close task's own doc-only edits,
which touch no test or production-logic file — a comment-only docstring
correction in `library_skills_state.py`, two backlog task filings, and this
recipe's own edits). Baseline = a path-scoped `git checkout 2372ea764 --
tldw_chatbook Tests` overlay of the wave-4 START commit (the multi-commit-
back equivalent of the per-task `git stash -u` technique, per §16's own
precedent for a WAVE-level rather than per-task comparison), run, then
restored via `git checkout HEAD -- tldw_chatbook Tests` (verified
`_measure()` back to 41155/1295 and `git status` clean afterward). Run
SEQUENTIALLY, not concurrently, per §7's own "concurrent runs amplify
flakiness" lesson.

**Machine load, recorded at the start of this sweep**: load average 22.72,
21.91, and 8 concurrent `pytest` processes already running on this machine
(`ps aux`) — sustained heavy CONCURRENT load from several unrelated
long-running test processes throughout wave-4 (Task 3's own report already
recorded load average between ~19 and ~51 over its own run); recorded again
here per §19 lesson 5's own "the paired comparison is what keeps this valid
regardless of load" discipline.

| | Failed | Passed | Wall time |
|---|---|---|---|
| Branch (`f42f75d98` + close) | 372 | 3932 | 1699.84s (28:19) |
| Baseline (`2372ea764`) | 365 | 3934 | 1398.41s (23:18) |

Both counts sit at or just past the documented ~330–371 historical backdrop
(recipe §7) — branch's 372 is 1 over the previous recorded high of 371 —
consistent with this run's own recorded machine load being the heaviest of
any sweep in this wave. Diffing the two failure-name sets: **356 shared, 9
baseline-unique** (noise in the opposite direction, not investigated further
per §7's own precedent — one of the 9,
`test_library_adaptive_reader_closeout.py::
test_closeout_single_app_route_cycle`, is the SAME test TASK-31422 above
files a follow-up for: it failed on the BASELINE and passed on the branch
here, the opposite direction from Task 1's own observation of it, which is
itself further evidence for that filing's own premise — the failure is
direction-independent flakiness, not something either tree's code
introduces), **16 branch-unique**. All 16 resolved without a single
unexplained name: 12 passed cleanly on a combined single-process re-run
(ordinary xdist noise); the remaining 4
(`test_library_media_reader_traversal_t22207.py::
test_focus_traversal_builds_zero_bodies_for_pass_through_rows`,
`test_library_prompts_canvas.py::
test_library_prompt_undo_refreshes_applied_page_and_preserves_basket`,
`test_library_shell.py::
test_library_starter_production_geometry_and_focus_order[size0]`,
`test_library_shell.py::
test_library_starter_production_geometry_and_focus_order[size1]`) each
passed cleanly in TRUE isolation on the branch. None of the 16 touches a
Skills file, Skills-owned code, or this task's own doc-only diff — several
are Media/Notes/Prompts/Collections/Audio tests already named as
pre-existing xdist noise in wave-1/2/3's own sweeps (recipe §7,
`test_library_entry_compose_once.py::
test_source_worker_completion_during_mount_dispatch_reconciles_once` and
`test_library_shell.py::
test_library_shell_blank_note_autosaved_then_emptied_still_gcs_on_back`
among them). **Zero unexplained branch-unique failures across the whole
wave-4 span.**

#### Probe run

```
perl -e 'alarm 150; exec @ARGV' .venv/bin/python Helper_Scripts/library_click_probe.py
```

| interaction | settle (ms) | max gap (ms) | recompose | full-update | mounts | nodes |
|---|---|---|---|---|---|---|
| media (switch-in) | 794 | 328 | 0 | 2 | 173 | 115 |
| media (re-click same) | 442 | 118 | 0 | 2 | 85 | 115 |
| media (re-click same, 2nd) | 460 | 96 | 0 | 2 | 89 | 115 |
| notes (switch) | 539 | 279 | 0 | 1 | 110 | 110 |
| notes (re-click same) | 312 | 76 | 0 | 1 | 38 | 110 |
| media (switch-back) | 747 | 286 | 0 | 1 | 175 | 115 |
| notes (switch, 2nd) | 853 | 587 | 0 | 1 | 110 | 115 |
| media (switch-back, 2nd) | 606 | 171 | 0 | 1 | 175 | 115 |

Every row is HIGHER than the wave-2 close band (§16: settle 264-485 ms, max
gap 54-195 ms) — most sharply `notes (switch, 2nd)`'s 587 ms max gap versus
§16's own highest recorded gap of 195 ms. This is NOT evidence of a
code-level regression, but the "zero code on the probed path" framing this
section originally used (corrected in the wave-4 final review) was FALSE:
the skills cleanup (`ed4c29d45`) does touch this exact path, via mechanical
receiver swaps of skills-field reads/writes INSIDE five of the probed
path's own methods — `compose_content`,
`_select_library_rail_row_after_source_admission`,
`_toggle_library_media_reader_pane`, `restore_state`, and
`_persist_library_reader_preference` (`self._library_skill(s)_<field>` →
`self._skills_state.<field>`, dict/attribute lookups only, confirmed by
diffing each hunk against every prior/subsequent commit's own claim on
those line ranges — zero control-flow or logic changes anywhere in the
five). That is nanosecond-scale work and cannot explain a ~3x max-gap
delta on its own. The stronger evidence for "no structural regression" is
the load-INDEPENDENT probe columns, which match wave-2's row-for-row:
`recompose` is 0→0 on every row and `full-update` is identical row-for-row
(2/2/2/1/1/1/1/1, both waves) — a real per-frame cost regression on this
path would show up there, not only in wall-clock settle/gap numbers that
scale with ambient CPU contention. The load evidence remains the far more
plausible explanation for the timing delta itself — this probe measures
wall-clock settle time and main-thread gap under whatever CPU contention
exists at run time, and this session's own machine was running 8+
concurrent `pytest` processes and sitting at a load average of ~22.7 for
the ENTIRE sweep window this probe ran inside of, versus wave-2 close's own
probe run, which recorded "no prior run exists to diff against" and gives
no load context of its own either way. One further drift IS visible and
worth naming rather than smoothing over: `mounts`/`nodes` counts rose
slightly and unevenly — media mounts 163→173, nodes 113→115 (every media
row gains exactly 2 nodes); `notes (switch, 2nd)` alone gains nodes
110→115, while the other two notes rows stay at 110. This is small, does
not track the settle/gap delta's shape, and is attributable to ordinary
Media/Notes feature drift on this branch between wave-2 close (`09a5cadff`)
and wave-4 close (`ed4c29d45`), not to this wave's own skills diff: 70
non-doc commits touched `library_screen.py`/`Widgets/Library`/
`Library_Modules` in that span, including several `origin/dev` merges and
Media/Notes rail feature work with no connection to skills (e.g. `e34b11b23`
"the media items pane gets a legible multi-row action grammar", `9c128c7ee`
"the Reader carries a review-set banner", `35e9228df`/`c63e55cc0` review-set
auto-resume/build-from-read-later) — any of which plausibly adds a handful
of extra widgets/nodes to the Media pane and, specifically on a second
notes switch, the notes canvas. Recorded here as this wave's own close-time
baseline (like wave-2's), with both the load caveat and the corrected
probed-path claim attached, rather than either silently matched to the old
band or wrongly flagged as a regression.

#### Lessons

1. **A battery-found hazard's own count correction needs the SAME evidence
   discipline as any other claim — re-derive the full tuple, not just the
   one number that changed.** Wave-4 saw this pattern three separate times
   in one series: Task 1's own "three `@property`/`@x.setter` pairs"
   arithmetic error (should have been six; 2 raw `FunctionDef`s − 1 unique
   name = 1 gap per name, 6 names = 6 gap) propagated unfixed through Task
   2's own report text AND its controller's module docstring — caught in
   the report by Task 2's own post-landing review fix round but missed in
   the docstring copy until Task 3 caught it independently; Task 3's own
   delegator-census restructure count needed a review fix round to correct
   an "18 vs. 28" discrepancy; and Task 2's own mover-count tuple (91 → 87
   → 86, across two in-session battery-caught regressions, Forms B and C of
   §3's sixth bypass shape) required re-deriving every DEPENDENT count
   (exclusion tallies, constructor parameter counts) after each correction,
   not just patching the number that changed — recorded as its own standing
   rule in §3's closing paragraph ("a battery-found hazard shrinking the
   mover set legitimately amends the RED tuple"). Three independent
   incidents in one wave converging on the same failure shape (a stale
   count surviving past the point where better evidence existed) makes this
   worth stating as its own numbered lesson, not three unrelated minor-
   review findings: **any time a mechanical census's own output changes
   after the fact — a battery-found hazard, a review correction, a
   re-run — every number derived FROM that census, not just the one that
   visibly changed, needs re-deriving before the next report or docstring
   copies it forward.**
2. **A CRITICAL production bug can be invisible to the FULL verification
   battery a task brief mandates, and only surface under independent
   review — which is exactly why review is a separate, mandatory gate, not
   a redundant check on a battery that already passed.** Task 2's own
   wiring/ratchet suites, its full `Tests/Skills/` run, its `-k "skill and
   library"` sweep, and its own full sequential xdist paired-baseline sweep
   all went green with the unbound `focused` bug present (§3's own
   "unbound-attribute escape" paragraph) — no test anywhere in the standard
   battery exercises a code path where `getattr(self, "focused", None)`'s
   silent `None` default changes an assertion's outcome, because Textual's
   own generic default-focus fallback happens to land on the same widget
   the bug's own correct behavior would have. Only a coordinator review's
   own targeted bare-self/`getattr` re-sweep (§3's own closing
   recommendation: grep the whole moved-body source for `getattr(self,
   "<literal>"` calls, not just `self.<attr>` accesses) found it, after the
   commit had already landed. This generalizes past skills specifically: a
   battery that is green is evidence the KNOWN hazard shapes did not fire,
   not evidence no hazard exists — the review gate exists precisely to
   catch the shapes the battery's own design cannot see yet.
3. **A headless click-probe's absolute numbers move with ambient machine
   load exactly the way the xdist sweep's absolute failure counts do (§19
   lesson 5) — record the load alongside the numbers, or the probe's own
   "must not move outside noise" contract (§9) becomes unfalsifiable.**
   This close's own probe run posted every interaction slower than the
   wave-2 close's recorded band, under a machine sitting at a ~22.7 load
   average with 8+ concurrent `pytest` processes running throughout — a
   condition wave-2's own probe run recorded no comparable load context
   for. This task's diff only makes mechanical receiver swaps of
   skills-field reads/writes on the probe's own Media/Notes rail-switch
   path (nanosecond-scale — see the correction above, this same section),
   so the honest read is ambient load, not regression — corroborated by
   the load-independent probe columns (recompose, full-update) matching
   wave-2's row-for-row — but that conclusion is only defensible because
   the load was actually measured and recorded at run time, not asserted
   after the fact.
   A future controller-move PR's own before/after probe pair (§9) should
   capture the SAME `ps aux`/load-average snapshot each time, or a real
   regression and a noisy machine become indistinguishable from the numbers
   alone.

## 20. The ingest series, as landed — the fifth rehearsal, and the second series to trip the PR-0a re-export contract

Ingest (wave-5, `.superpowers/sdd/2026-09-05-library-decomposition-wave5-ingest`)
is the fifth subsystem series to run this recipe (Tasks 1-3: state PR,
controller PR, cleanup PR). It is a single-prefix, single-controller
subsystem — closest in shape to export and collections, not to skills'
three-way prefix split or search+RAG's combined-subsystem merge — but it
is the series that found TWO of the recipe's own numbered bypass shapes
(§3's seventh and eighth), one in each of its first two tasks, and its
cleanup task's dead-import prune collided with the PR-0a re-export
contract (`Tests/Architecture/test_library_support_layer_surface.py`'s
`_SURFACE`) — the SAME shape the conversations exemplar's own Task 7
first hit (§11), not a new one; see the census section below for the
correction to an earlier, overstated "first time" draft of this claim.
This section records what actually landed.

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 1 | State | 20 fields (single `_library_ingest_` prefix, no plural variant, no wiring-field exclusion, no computed/entangled defaults) → `LibraryIngestState` (0 methods). Found the recipe's seventh bypass shape: an `object.__new__`-bypassed test fixture hand-setting a flat `_library_ingest_<field>` name breaks the INSTANT the shim installs, not deferrable to cleanup like every prior bypass shape — 27 sites across 6 files fixed in the same GREEN commit (one file, `test_parakeet_v2_install_ui.py`, missed by the first sweep because its own filename/test names/`-k` keywords contain neither "ingest" nor "library" — caught by a coordinator review's content-grep, not this task's own `-k`-filtered sweep; fixed in fix round 1) | 41574 → 41520 lines, 1302 methods (unchanged) |
| 2 | Controller | 56 of 78 "ingest"-named method candidates → `LibraryIngestController` (25 `@on` + 2 `action_*` + 1 staticmethod + 28 plain; 22 exclusions: 4 `@work` framework-decorator hazard, 3 module-globals-coupling — one, `_resolve_ingest_source`, found only by fix round 1's coordinator-mandated mechanical module-globals census (§3's eighth bypass shape, named here for the first time), not the original battery — 9 unbound-fake-self/`object.__new__`-bypass (the seventh shape recurring at the CONTROLLER level: an excluded method's OWN caller needs `_ingest_controller` seeded too, not just `_ingest_state` — 25 more call sites across 5 files), 6 instance-attribute-monkeypatch) | 41520 → 40096 lines (round 0) → 40131 lines (fix round 1, `_resolve_ingest_source` reverted), 1302 methods (unchanged: pure move, 56 `FunctionDef`s out, 56 one-line delegators in, one of them a staticmethod). Controller born-governed at 2510, fix round 1 (the eighth-bypass-shape fix + module-globals census) → 2536 |
| 3 | Cleanup | Shim block (20 properties, single prefix) deleted; every remaining screen-side flat reference retargeted to `self._ingest_state.<field>` (37 pre-existing occurrences — 31 literal `self.<flat_name>` attribute accesses + 6 `getattr(self, "_library_ingest_<field>", default)` calls needing a RECEIVER fix, not just a string swap, mirroring the skills series' own `getattr` lesson — across 12 excluded/shell-plumbing methods still full-bodied on the screen); 297 test-side attribute-path retargets + 3 `SimpleNamespace` fixture restructurings (flat kwarg → nested `_ingest_state=SimpleNamespace(...)`) across 17 files spanning `Tests/UI`, `Tests/App`, `Tests/Library`, `Tests/integration`, `Tests/Utils`, and `Tests/ProductionApp` (a repo-wide content census examined 19 files total; 2 -- `test_library_url_ingest_submit.py` and `test_library_ingest_wiring.py` -- had only false-positive moved-method-name mentions, zero real field retargets; the widest real test-root spread of any series to date); 6 of the 56 screen delegators deleted (repo-wide zero-external-reference census across `tldw_chatbook/` + every `Tests/` root, excluding the controller module and each name's own delegator body); 8 dead imports removed (all left dead by task 2's own move, each independently confirmed already re-imported and live inside the controller) — a 9th candidate, `_ingestible_file_filters`, stayed despite zero screen-side uses because it is `_SURFACE`-pinned (PR-0a's own re-export contract, the same shape the conversations exemplar's own Task 7 first hit); corrected the module-globals census evidence for `_apply_library_ingest_backend_save`/`_sync_library_canvas` from 7 files/~20 sites to the true 10 files/38 sites (3 files missed by task 2's own grep because their patch sites used a variable name other than `library_screen`/`library_screen_module` — `screen_module`, and a `monkeypatch.context()`'s own `patcher.setattr(...)`); 4 module/constructor-docstring corrections in the controller (two stray "63" counts, the now-false "LibraryScreen keeps one-line delegators under every one of these 56 original names" claim, and the census-listing correction above) | 40131 → 40094 lines, 1302 → 1296 methods (6 fewer `FunctionDef`s — exactly the 6 pruned delegators). Controller: 2536 → 2558 (comment-only growth: the 4 docstring corrections) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`41574/1302 → 41520/1302 → 40096/1302 → 40131/1302 → 40094/1296` (final).

**Controller-file governance pin** (§17): `library_ingest_controller.py`
was born-governed the moment it existed (Task 2): `2510 → 2536` (Task 2's
own fix round 1) `→ 2558` (this cleanup task, comment-only) `→ 2569`
(this cleanup task's own fix round 1, post-review: the `_sync_library_
canvas` census's "site" definition and reproducible breakdown, comment-only).

### Dynamic-dispatch census — zero hazard shapes found

Re-derived Task 2's own findings before deleting the shim: a repo-wide
content grep for every one of the 20 state fields as a `getattr`/`setattr`
string-literal second argument, and for any dict-literal dispatch table
keying off a field name, found no dynamic-dispatch hazard touching Ingest.
Unlike the skills/search+RAG/collections precedent, Ingest fields never
intersect the shared reader-preference dispatcher
(`_replace_library_reader_preference`/`_persist_library_reader_
preference`) or any choice-strip visibility dict — Ingest has no "reader"
mode and no per-type choice-strip visibility field. The only screen-side
dynamic call touching Ingest at all is `canvas_sync.py`'s own `kind ==
"ingest"` branch, which calls `screen._build_library_ingest_state()` (a
METHOD, not a flat field name) — no field-name string to retarget.

The census DID find 6 `getattr(self, "_library_ingest_<field>", default)`
call sites needing the skills series' own "receiver, not just string"
fix — 3 in the still-screen-resident `_build_library_ingest_state`, 1 in
`check_action`, and 2 in the still-screen-resident `handle_library_
ingest_backend_switch` (which ALSO has 1 direct, non-`getattr`
`self._library_ingest_backend_generation = generation` assignment
alongside them, already counted among the 31 plain-attribute retargets
below, not this 6). All 6 confirmed retargeted with the correct receiver
(`getattr(self._ingest_state, "<field>", default)`), verified by a
zero-result repo-wide grep for `getattr(self, "_library_ingest_` after
the change.

### Screen-side field retarget

**37 pre-existing flat-name occurrences**, none inside a moved method body
(the controller move already deleted those in Task 2) — all 37 live inside
12 excluded, still screen-resident methods and shell/plumbing methods:
`_build_library_ingest_state` (7: the state-snapshot builder itself, one
of the 6 instance-attribute-monkeypatch exclusions), `check_action` (1),
`handle_library_ingest_backend_switch` (4, one of the 9 unbound-fake-self
exclusions), `_save_library_ingest_backend` (2, a `@work`-hazard
exclusion), `_library_ingest_browse_location` (1, an unbound-fake-self
exclusion), `handle_library_ingest_option_value_changed` (2, an unbound-
fake-self exclusion), `handle_library_ingest_directory_browse` (1, an
unbound-fake-self exclusion), `_apply_parakeet_v2_install_result` (1, an
UNRELATED model-install completion handler that happens to read the
Ingest form field), `_run_debounced_library_ingest_preflight` (2, an
unbound-fake-self exclusion), `_on_preflight_retry` (1, shell/plumbing),
`_do_submit_ingest` (2, an unbound-fake-self exclusion),
`_apply_library_external_preparation` (2, the separate "external source"
onboarding feature that shares two fields with Ingest per task 1's own
state-module docstring), `_enqueue_library_ingest_snapshot` (4, an
unbound-fake-self exclusion), `_load_library_ingest_options_from_config`
(1, a module-globals-coupling exclusion), `_build_ingest_options_snapshot`
(2, an unbound-fake-self exclusion), and 4 more single-field-touching
`__init__`/`on_mount`/rail-collapse shell sites
(`_library_emergency_return_eligibility`, `_library_resize_layout_
signature`, `on_mount`, `_set_library_rail_collapsed`). A single per-field
regex pass (20-field mapping, `\bself\.<flat_name>\b` → `self._ingest_
state.<field>`, plus a second pass for the `getattr(self, "_library_
ingest_<field>"` receiver-fix shape above) rewrote all 37 mechanically;
re-verified with a zero-result grep for every one of the 20 flat field
names over the whole file afterward.

### Test retarget — the widest root spread to date

Content-census (never `-k`) across ALL of `Tests/` found flat-name
mentions in 19 files; 2 (`test_library_url_ingest_submit.py`,
`test_library_ingest_wiring.py`) turned out to be false-positive moved-
method-name mentions only (`_submit_library_ingest_form()` and similar --
methods, not fields), zero real retargets. The remaining 17 needed real
changes: `test_library_ingest_inline_consent.py` (95),
`test_library_shell.py` (52), `test_library_ingest_canvas.py` (40),
`test_library_ingest_retry_last.py` (29), `test_library_screen.py` (26),
`test_library_ingest_flow.py` (21, `Tests/integration`),
`test_library_ingest_characterization.py` (11), `test_submit_library_
ingest_job.py` (6, `Tests/App`), `test_library_ingest_clear_focus.py` (5),
`test_parakeet_v2_install_ui.py` (4 — the same file the state PR's own
seventh-bypass-shape fix round 1 had to add after the first sweep missed
it entirely, confirming the filter-blindness lesson generalizes to the
CLEANUP task's own census too, not just the state PR's), `test_library_
resize_focus_gates_t23025.py` (2), `test_library_ingest_structural.py`
(2), `test_retired_tldw_api_worker_pipeline.py` (2, `Tests/ProductionApp`
— a root no prior series' own cleanup task needed), `test_library_ingest_
keyboard.py` (1), `test_library_canvas_scoped_sync.py` (1 attribute-path
retarget here, PLUS its own `SimpleNamespace` fixture restructuring
below) — 297 attribute-path retargets total across 15 of the 17 files
(the other 2, `test_ingest_preflight_egress.py`/`test_config_nested_
settings.py`, needed ONLY the fixture restructuring below, zero plain
attribute-path retargets), one mechanical regex pass, zero assertion
VALUE changes (every edit is a receiver-path rewrite: `screen._library_
ingest_<field>` / `loader._library_ingest_<field>` / `library._library_
ingest_<field>` → `<receiver>._ingest_state.<field>`, confirmed safe
because every receiver in every hit is either a real, `__init__`-
constructed `LibraryScreen` or an `object.__new__`-bypass
instance task 1's own fix round already seeded with a real `_ingest_state`
— never a bare `SimpleNamespace` needing restructuring).

**3 more needed the flat-kwarg-to-nested-`SimpleNamespace` restructuring**
the conversations/skills exemplars' own cleanup PRs established, because
their receiver is a bare, ad-hoc `SimpleNamespace` fake standing in for an
unbound `self`, not an `_ingest_state`-seeded screen: `test_library_
canvas_scoped_sync.py::test_ingest_checkbox_routes_to_ingest_canvas_sync`
(`_library_ingest_form=form` → `_ingest_state=SimpleNamespace(form=form)`,
the fake `self` for the excluded `handle_library_ingest_option_value_
changed`), `test_ingest_preflight_egress.py::test_the_typing_debounce_
forbids_probing_even_when_it_is_enabled` (`_library_ingest_path_debounce_
timer=object(), _library_ingest_form=SimpleNamespace(...)` → both nested
under one `_ingest_state=SimpleNamespace(...)`, the fake `self` for the
excluded `_run_debounced_library_ingest_preflight`), and `test_config_
nested_settings.py::test_library_ingest_browse_location_audit_fix`
(`_library_ingest_form=SimpleNamespace(path="")` → nested, the fake
`self` for the excluded `_library_ingest_browse_location` — found OUTSIDE
every canonical ingest test root, the same file task 1's own seventh-
bypass-shape census had already flagged as evidence for "widen beyond the
obvious roots").

A repo-wide false-positive check (every `_library_ingest_<name>` mention
that is NOT one of the 20 field names) found only method-name substring
collisions (`_submit_library_ingest_form`, `_current_library_ingest_
start_consent`, `_restage_library_ingest_last_submission`, and similar —
call sites for MOVED method names that legitimately keep their flat
spelling since methods are not fields) and prose-comment mentions of
field names in docstrings — none required a code change; the docstring
mentions were left as historical prose except where corrected below.

### Delegator census — 50 KEEP, 6 PRUNED (~11%)

Of the 56 moved names: **25 `@on` handlers + 2 `action_*` methods KEEP
unconditionally** per the recipe's own transform whitelist. Of the
remaining 29 (28 plain + 1 staticmethod), a repo-wide grep for each name
across `tldw_chatbook/` and every `Tests/` root (excluding the controller
module's own internal calls and each name's own one-line screen-delegator
body) found **23 with a genuine external caller** and **6 with none**,
each independently re-verified with a second, broader "name appears
anywhere in the line" pass (not just call-shaped) before deletion:
`_adopt_library_ingest_path`, `_ingest_job_id_from_button` (the cluster's
one staticmethod — its only callers are internal, `self._ingest_job_id_
from_button(...)`, on the controller instance itself, which needs no
screen delegator at all), `_library_ingest_restage_discards_work`,
`_restage_library_ingest_last_submission`, `_set_library_ingest_panels_
collapsed`, `_update_library_ingest_retry_label`.

This prune fraction (6 of 56, ~11%) sits at the LOW end of every prior
series' own recorded fraction (export's 1-of-22 ~5% < ingest's 6-of-56
~11% < skills' 16-of-86 ~19% < collections' 14-of-64 ~22% < search+RAG's
12-of-42 ~29% < conversations' 18-of-61 ~30%), consistent with the
recipe's own inverse-relationship finding (§15 lesson 3): only 22 of 78
candidates were excluded here (a comparatively SMALL exclusion count next
to skills' 41-of-127), so fewer excluded, screen-resident methods exist to
keep calling their moved siblings via `self.<name>()` — the mechanism that
would otherwise keep a screen delegator's reference count above zero.

Pruning the staticmethod required its OWN wiring-test treatment, not
covered by the plain-delegator skip/absence pair alone:
`test_ingest_cluster_staticmethods_forward_to_the_controller_class`
iterated `_INGEST_CLUSTER_STATICMETHOD_NAMES` (a 1-name frozenset) and
asserted a class-forwarding shape via `inspect.getsource` — once the
delegator is gone, `getattr(LibraryScreen, name)` returns `None` and
`inspect.getsource(None)` raises `TypeError` rather than failing the
assertion cleanly. Fixed the same way `test_screen_delegates_ingest_
handlers` was: skip names in `_INGEST_CLUSTER_SCREEN_DELEGATOR_PRUNED` and
assert genuine absence instead.

### Shim block deletion

The task-1-generated `_library_ingest_<field>` property-shim loop
(installed at module end, `dataclasses.fields(LibraryIngestState)`-driven)
was deleted wholesale once the census above confirmed zero remaining
consumers anywhere in `tldw_chatbook/` or `Tests/` outside `LibraryIngest
Controller`'s own PERMANENT generated shim loop (installed by task 2,
reading `self._ingest_state_accessor().<field>` — untouched by this task,
per the task brief's explicit "controller shims STAY" instruction).

### Import verification

**8 dead imports removed**, each verified single-occurrence (import line
only, via AST `Name`-node usage count) in `library_screen.py`, then
checked against `Tests/Architecture/test_library_support_layer_surface.
py`'s `_SURFACE` dict (the PR-0a re-export contract) before deletion: all
8 left dead by task 2's own controller move (each name's only screen-side
usage lived inside one of the 56 moved method bodies), each independently
confirmed already re-imported and live inside `library_ingest_
controller.py`: `ACTIVE_INGEST_STATES`, `normalize_active_ingest_source`
(`Library.library_ingest_jobs`); `LibraryIngestFormState`, `build_ingest_
forecast`, `format_ingest_progress_line`, `ingest_progress_action_
signature` (`Library.library_ingest_state`); `build_type_group_title`
(`Widgets.Library.library_ingest_canvas`); `capabilities_for_backend`
(`Library.ingest_capabilities`).

**One candidate deliberately kept despite zero screen-side uses**:
`_ingestible_file_filters` (`Library_Modules.screen_helpers`) IS
`_SURFACE`-pinned — `test_screen_still_re_exports_every_moved_name`
asserts `hasattr(library_screen_module, "_ingestible_file_filters")`
regardless of whether the screen class itself still calls it, because the
PR-0a foundation task's re-export contract is about the MODULE surface,
not about live usage. **This reconfirms, rather than newly discovers, the
conversations exemplar's own lesson** (§11: "'Dead within this file' is
not the same question as 'dead'" — Task 7's own report first hit this
EXACT shape with `LIBRARY_CONVERSATION_READER_MAX_CHARS`, had to restore
it after deletion broke the same contract test) — export/collections/
search+RAG/skills' own zero-collision results are the check WORKING as
designed post-lesson, not evidence the shape stopped recurring. Caught
here only because the check was still run per-candidate on this task's
own 9, not skipped on the strength of four intervening "never collides"
results. **The lesson, restated for a fifth time now: check every
dead-import candidate against `_SURFACE` individually, every task — a
clean run of intervening series is not evidence the NEXT series' own
candidate set is also clean.**

**How to run that check, added at the wave-6 close because the prompts
series nearly failed it a second way.** "Individually" means an
**exact-name lookup of each candidate against `_SURFACE`'s own contents**
— never a subsystem-word grep. The prompts cleanup's first `_SURFACE`
check was a case-sensitive `grep prompt` over that file, which returned
**zero matches** and would have cleared all 30 of its candidates for
deletion — five of them wrongly, sending
`test_screen_still_re_exports_every_moved_name` red (loudly, not silently:
this shape costs a debugging round, not a shipped regression). The five
that are actually pinned all spell it `PROMPT`
(`LIBRARY_PROMPT_DIRTY_VETO_COPY`,
`LIBRARY_PROMPT_SAVE_STATUS_COPY`,
`_LIBRARY_PROMPTS_IMPORT_WORKER_GROUP`,
`_LIBRARY_PROMPTS_SEARCH_DEBOUNCE_SECONDS`,
`_LIBRARY_PROMPT_WRITE_WORKER_GROUPS`). Screaming-snake constants are
exactly what a re-export contract is most likely to pin, so the
lowercase-word grep is wrong precisely where it matters most. That run
also produced **the largest save yet — 5 of 30**, against ingest's 1 of 9,
so the shape is not decaying with repetition.

### Moved-docstring / module-docstring corrections

Four inaccuracies in `library_ingest_controller.py`'s own MODULE and
CONSTRUCTOR docstrings, plus two more of the same "63" shape in the
wiring test's own docstrings (none are moved method bodies — all freely
editable, no byte-for-byte deferral needed):

1. **A now-false present-tense architecture claim, module docstring**:
   "`LibraryScreen` keeps one-line delegators under every one of these 56
   original names" — true when task 2 wrote it, false for 6 of the 56 as
   of this task's own delegator prune. Fixed to name the current 50-of-56
   count and point at `_INGEST_CLUSTER_SCREEN_DELEGATOR_PRUNED` for the
   list, mirroring the skills series' own precedent (which found and
   fixed the IDENTICAL shape of claim, and left a forward note that
   `library_rag_search_controller.py` still carries it uncorrected — not
   fixed here either, out of this task's own file scope).
2. **The SAME claim, second location**: the `LibraryIngestController`
   class's own docstring repeats it verbatim ("keeps one-line delegators
   for every original name this cluster moved (56 ...)"). Same fix,
   second site.
3. **A stray "63" count, constructor docstring**: `"Every one of the 63
   method bodies..."` where every other count in the file correctly says
   56 — an arithmetic slip that never corresponded to any real derivation
   (not 78-22, not 78-15, not any other combination task 2's own report
   used). Fixed to 56.
4. **The carried census-listing correction** (task 2's own re-review
   minor): see the "IMPORTANT" entry in §3's eighth-bypass-shape section
   above — 3 files missed, true count 10 files/38 sites, not 7/~20.

Plus, in `Tests/Architecture/test_library_ingest_wiring.py` (a different
file, its own two docstrings): the SAME "63" slip, twice more
(`test_ingest_controller_owns_its_cluster`'s and `test_screen_delegates_
ingest_handlers`'s own docstrings) — fixed to 56 in both, alongside that
file's own wiring-test finalization below.

### Wiring test finalization

`Tests/Architecture/test_library_ingest_wiring.py`:
`test_state_object_fields_match_the_shim_surface` DELETED (screen shim
gone, mirrors the conversations/export/collections/search+RAG/skills
precedent exactly); `_INGEST_CLUSTER_SCREEN_DELEGATOR_PRUNED` frozenset (6
names, including the cluster's one staticmethod) added, with
`test_screen_delegates_ingest_handlers` skipping those names and instead
asserting their genuine ABSENCE from `LibraryScreen`; `test_ingest_
cluster_staticmethods_forward_to_the_controller_class` given the same
skip/absence treatment for its own 1-name set. 5 of the original 6 tests
remain (the shim-surface test's removal is the only count change) — all 5
green post-cleanup.

### Size ratchet

Fresh measurement via the ratchet's own `_measure` semantics (`ast`-walked
line count + `LibraryScreen` method count, not `wc -l`): **40094 lines,
1296 methods** — 1296 = 1302 (task 2's post-move count) − 6 (exactly the
pruned delegator count), confirming the prune was a pure deletion with no
replacement. Lowered in this same commit per recipe §6. Controller
re-measured at **2558 lines** (comment-only growth from the four
docstring corrections above), re-pinned same-commit per §17's re-pin-at-
move flow.

### Battery

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`.

- **Wiring suite + ratchets**: `test_library_ingest_wiring.py` (5, post-
  deletion/post-pruning) and `test_library_support_layer_surface.py` (8)
  passed together (13 passed); both size ratchets (34 passed, 2 failed —
  the documented pre-existing `chat_screen.py` rows, recipe §7's own
  standing list).
- **Directly affected ingest test files** (16 of the 17 files this task
  edited -- the content-grep-derived set): 488 passed, 9 failed
  in the first combined run — 8 of the 9 confirmed pre-existing via a
  `git stash -u` pristine-baseline rerun of the SAME 8 node-ids (all 8
  fail identically on both trees: 2 CSS-color-parity rows in `test_
  library_ingest_canvas.py`, a footer-shortcut-count assertion in `test_
  library_ingest_retry_last.py`, a DOM-query-volume budget in `test_
  library_resize_focus_gates_t23025.py`, 3 CSS-geometry/focus-styling rows
  in `test_library_ingest_structural.py`, and an environment-dependent
  network-egress-probe outcome in `test_ingest_preflight_egress.py`); the
  9th, `test_library_canvas_scoped_sync.py::test_notes_per_click_updates_
  keep_screen_and_canvas_identity`, is the SAME name already documented
  above (wave-3 task 4) as a Notes-only characterization test unrelated to
  this diff. **Zero real regressions.**
- **The 2 largest-diff files not in that 16-file set** (`test_library_
  screen.py`, 26 retargets; `test_library_shell.py`, 52 retargets) --
  `test_library_screen.py` run directly: **32 passed, 0 failed**.
  `test_library_shell.py` is too large for a standalone timed run to
  complete cleanly (a `-n 4` attempt was killed mid-run by its own time
  budget before printing a summary, itself consistent with the fd-leak-
  sentinel warning below); its coverage instead comes from the full
  sequential xdist sweep just below, which already includes every test
  in the file as part of `Tests/UI -k "library"` and found no branch-
  unique failure inside it.
- **preflight**: `./scripts/preflight.sh` — all checks green (no
  diagnostic-inventory drift; this task's diff touches zero
  `logger.warning`/persistent-diagnostic call sites).
- **Full sequential xdist paired-baseline sweep** (branch 356 failed/
  3994 passed vs. an isolated-worktree baseline at `e3d85ad21`, 358
  failed/3992 passed; 351 shared, 7 baseline-unique, 5 branch-unique, all
  5 resolved on a combined single-process rerun): see the new §7
  sweep-evidence entry this task adds.

### Lessons

1. **A `getattr(self, "<flat_name>", default)` receiver fix generalizes
   beyond skills.** The skills series' own lesson ("a mechanical
   string-literal-only find/replace pass over `getattr`/`setattr` calls is
   not safe by construction") recurred here verbatim — 6 of this task's 37
   screen-side retargets were `getattr` calls needing the SAME
   receiver-plus-string fix, not just a string swap. Any future
   subsystem's field-retarget census should grep for `getattr(self,
   "<flat_name>"` as a DISTINCT shape from `self.<flat_name>`, not assume
   the plain-attribute regex catches both.
2. **The seventh bypass shape's filter-blindness lesson applies to the
   CLEANUP task's own census too, not just the state PR's.** Task 1's own
   fix round found `test_parakeet_v2_install_ui.py` only via a
   coordinator's content-grep, after every `-k`-filtered sweep this
   series ran (including this cleanup task's own initial pass) collected
   zero tests from it. This task's own content-census (never `-k`) caught
   it again independently by construction, but the near-miss underscores
   that a `-k` sweep is a discovery AID, never the completeness proof,
   for a file whose name/test-names/keywords never mention the
   subsystem — a standing rule this series proves twice now, not once.
3. **The conversations exemplar's own `_SURFACE`-collision lesson (§11:
   "'dead within this file' is not the same question as 'dead'")
   reconfirms, not just once.** This task's initial draft of this very
   section claimed ingest was the FIRST cleanup task to hit a `_SURFACE`
   collision — wrong, and caught only by re-reading §11 before finalizing
   rather than trusting the draft's own "first" framing. The conversations
   exemplar's own Task 7 hit the IDENTICAL shape first
   (`LIBRARY_CONVERSATION_READER_MAX_CHARS`, restored after deletion broke
   the same re-export test); the four INTERVENING cleanup tasks (export,
   collections, search+RAG, skills) each recorded zero collisions BECAUSE
   they ran the check that lesson mandated, not because the shape stopped
   recurring. This task's 9-candidate set had exactly one
   (`_ingestible_file_filters`) that WAS `_SURFACE`-pinned. **The lesson,
   restated: check every dead-import candidate against `_SURFACE`
   individually, every task — and when writing up a finding as a "first,"
   grep the recipe's own prior sections for the identical shape before
   committing that framing to the record.**
4. **A module-globals census's own patch-target grep must resolve the
   test's actual import alias, not assume the two conventional
   spellings.** The carried census-listing correction (§3's eighth bypass
   shape entry above) found 3 files whose patch sites this series' own
   task 2 grep missed because they imported `library_screen` under an
   alias other than `library_screen`/`library_screen_module`
   (`screen_module`), or reached the patch through a call shape other than
   a bare `monkeypatch.setattr(...)` (`monkeypatch.context()`'s own
   `patcher.setattr(...)`, and a multi-line `patch.object(...)` a
   single-line-oriented grep did not span). **The lesson: find every
   import alias for the target module FIRST, then search for that alias
   specifically — a fixed-string search for the two spellings a prior
   series happened to see is not a completeness proof for the next one.**

### Wave-5 close

Wave-5 (`.superpowers/sdd/2026-09-05-library-decomposition-wave5-ingest`,
branch `refactor/library-decomp-wave5-ingest`) scoped itself to ingest alone
(the deferred-from-wave-4 subsystem, §19's own "Wave-4 close" note). The
ingest series (Tasks 1-3, above) is complete. This section is Task 4's own
wave-level pin-trajectory re-derivation, verification battery, and lessons.

#### Pin trajectory — full wave-5 chain

Re-derived from `git show <commit>:<path>` reads of the `_BUDGETS` row in
`Tests/Architecture/test_screen_size_ratchet.py` and the controller row in
`Tests/Architecture/test_library_modules_size_ratchet.py` at each commit
(not carried over from any report), in true chronological order (`git log`
lists newest-first; the table below is oldest-first):

| Task | PR | Commit | Screen `_BUDGETS` after | Controller pin after |
|---|---|---|---|---|
| — | (wave-5 start) | `9e62dd8f7` | 41574 / 1302 | — (file does not exist yet) |
| 1 | Ingest state (RED — wiring test + state module + characterization pins; screen untouched) | `a11220648` | 41574 / 1302 (unchanged) | — |
| 1 | Ingest state (GREEN, series continues) | `12ba4fb13` | 41520 / 1302 | — |
| 1 | Fix round 1/5 — seeded the missed `object.__new__` fixtures; recipe gains the seventh bypass shape (series complete) | `74a6f5774` | 41520 / 1302 (unchanged) | — |
| 2 | Ingest controller (RED — wiring-test + 5 new handler pins only) | `44ab7383b` | 41520 / 1302 (unchanged) | — |
| 2 | Ingest controller (GREEN, born-governed) | `68a896993` | 40096 / 1302 | 2510 |
| 2 | (blame-ignore, no functional change) | `18e9c60f7` | 40096 / 1302 (unchanged) | 2510 (unchanged) |
| 2 | Fix round 1/5 — CRITICAL `_resolve_ingest_source` exclusion; recipe gains the eighth bypass shape (series complete) | `e3d85ad21` | 40131 / 1302 | 2536 |
| 3 | Ingest cleanup (GREEN, series complete) | `e6148e29a` | 40094 / 1296 | 2558 |
| 3 | (blame-ignore, no functional change) | `3ebbab805` | 40094 / 1296 (unchanged) | 2558 (unchanged) |
| 3 | Fix round 1/5 — doc-only count corrections (dead-import count, delegator-caller relabel) | `5b9c7bdf4` | 40094 / 1296 (unchanged) | **2569 (wave-5 final)** |

Full chain, screen: `41574/1302 → 41520/1302 → 40096/1302 → 40131/1302 →
40094/1296` (final). Full chain, controller: born `2510` at its very first
commit (Task 2's own GREEN) `→ 2536` (Task 2's own post-review fix round:
the CRITICAL `_resolve_ingest_source` exclusion, comment growth from the
census documentation added alongside it) `→ 2558` (Task 3, comment-only:
four module/constructor-docstring corrections) `→ 2569` (Task 3's own fix
round 1, comment-only: the `_sync_library_canvas` census's "site"
definition and reproducible 10-file breakdown).

Net wave-5 shrink: 1480 screen lines, 6 methods (the 6 pruned ingest
delegators — a pure move is always net-zero methods on the screen; only a
delegator prune changes the method count). Task 4's own fresh `_measure()`
call (both ratchet files' own semantics, not `wc -l`) gives **40094 lines /
1296 methods** for the screen and **2569 lines** for the controller — EXACT
matches to both recorded pins, zero drift, nothing to lower.

#### Verification battery (Task 4, this close)

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`, `-p no:randomly` where applicable.

- **Fresh `_measure()` on both ratchet files**: 40094/1296 (screen), 2569
  (controller) — exact match to both recorded pins, zero drift.
- **All six wiring suites** (`test_library_collections_wiring.py`,
  `test_library_conversations_wiring.py`, `test_library_export_wiring.py`,
  `test_library_ingest_wiring.py`, `test_library_search_rag_wiring.py`,
  `test_library_skills_wiring.py`) **+ 4 characterization files**
  (`test_library_ingest_characterization.py`, `test_library_collections_
  characterization.py`, `test_library_conversations_characterization.py`,
  `test_library_export_characterization.py`) **+ both size guards + the
  recompose-census guard (`test_library_recompose_ratchet.py`) + the
  support-layer surface suite (`test_library_support_layer_surface.py`),
  combined single run**: **105 passed, 2 failed** — both the documented
  pre-existing `chat_screen.py` ratchet rows (recipe §7's own standing
  list), unrelated to this diff.
- **Full `Tests/Architecture/` run**: **550 passed, 1 skipped, 16 failed** —
  identical categories to wave-4 close's own documented 16 (Console
  realtime/review-selection boundary ×2, console wave6 closeout/inventory
  ×4, default-timeout-session-guard ×1, persistent-diagnostic-inventory ×2,
  chat_screen ratchet ×2, timer-path-static-update-inventory ×3,
  worker-exclusive-group-inventory ×2 — same 1-skip reason, TASK-15743's
  unfetchable pinned commits), 7 more PASSING than wave-4 close's own 543
  (ordinary suite growth from unrelated work landed on `dev` in the
  interim). Zero Library/Ingest-scoped failures.
- **preflight**: `./scripts/preflight.sh` — all six derived-artifact checks
  pass (CSS bundle, profile-owned-path census, diagnostic inventory,
  backlog task-id sweep — 3,241 task files including this close's own new
  follow-up filing (TASK-31650), chachanotes table allowlist, index plan
  pins).

#### Full sequential xdist paired-baseline sweep — whole-wave span

Branch = wave-5 tip (`5b9c7bdf4` + this close task's own doc-only edits,
which touch no test or production-logic file — this recipe's own edits, a
`.git-blame-ignore-revs` addition, a backlog task filing, and the close
report). Baseline = an ISOLATED `git worktree add` + its own `uv venv`/
`uv pip install -e ".[dev]"` at the wave-5 START commit (`9e62dd8f7`) —
never a same-tree checkout overlay, per this wave's OWN task-1 lesson
(§3/§7): a same-tree overlay is interruption-unsafe for a long-running
background sweep, and this close applied that lesson from the start rather
than re-learning it. Run SEQUENTIALLY, not concurrently, per §7's own
"concurrent runs amplify flakiness" lesson.

**Machine load, recorded at the start of this sweep**: load average 3.03,
3.15, 3.18 (`uptime`) with 2 `pytest` processes already on the machine (one
unrelated, from a different repo checkout) — a substantially QUIETER
machine than wave-4 close's own recorded ~22.7 load average, worth naming
alongside the numbers per that close's own lesson 3.

| | Failed | Passed | Wall time |
|---|---|---|---|
| Branch (`5b9c7bdf4` + close) | 356 | 3994 | 1457.61s (24:17) |
| Baseline (`9e62dd8f7`) | 356 | 3985 | 1495.87s (24:55) |

**351 shared failures, 5 branch-unique, 5 baseline-unique** (baseline-unique
not investigated, per §7's own established precedent). All 5 branch-unique
names resolved, zero real regressions: `test_library_shell.py::
test_library_note_compact_deep_link_intent_opens_notes_stage[context2-
#library-note-body-editor-False]` is a genuinely NEW name, confirmed
pre-existing by reproducing identically (the same 30s DOM-mount-timeout
signature) in TRUE isolation on BOTH the branch and the isolated pristine
baseline worktree — added to §7's documented list below; the other 4 are
ALL names already documented in §7: `test_library_media_reader_
traversal_t22207.py::test_loading_banner_paints_in_place_without_body_
rebuild` (wave-5 task 2's own entry, reconfirmed reproducing here again),
`test_library_notes_reader.py::test_wide_editor_deep_link_keeps_reader_
navigation_and_local_back` (wave-3 task 5), `test_library_prompts_
canvas.py::test_library_prompt_undo_refreshes_applied_page_and_preserves_
basket` (wave-4 close, passed cleanly here too) and `test_library_shell.py::
test_library_media_initial_error_is_unknown_and_retry_is_unique` (wave-5
task 1, characterized there as load-adjacent flaky, passed cleanly here).
None of the 5 touches Ingest code or this task's own doc-only diff. **Zero
real regressions.**

#### Probe run

Run separately, after both sweeps completed, to avoid CPU contention.
Machine load at run time: `uptime` reported load average 2.31, 3.84, 5.37
— substantially quieter than wave-4 close's own ~22.7, and close to
wave-2 close's own unrecorded-but-implicitly-quiet baseline.

```
perl -e 'alarm 150; exec @ARGV' .venv/bin/python Helper_Scripts/library_click_probe.py
```

| interaction | settle (ms) | max gap (ms) | recompose | full-update | mounts | nodes |
|---|---|---|---|---|---|---|
| media (switch-in) | 476 | 119 | 0 | 2 | 173 | 115 |
| media (re-click same) | 318 | 54 | 0 | 2 | 85 | 115 |
| media (re-click same, 2nd) | 325 | 52 | 0 | 2 | 85 | 115 |
| notes (switch) | 365 | 130 | 0 | 1 | 110 | 110 |
| notes (re-click same) | 273 | 47 | 0 | 1 | 38 | 110 |
| media (switch-back) | 399 | 85 | 0 | 1 | 175 | 115 |
| notes (switch, 2nd) | 362 | 155 | 0 | 1 | 110 | 110 |
| media (switch-back, 2nd) | 379 | 81 | 0 | 1 | 175 | 115 |

Every row sits INSIDE wave-2 close's own recorded band (§16: settle
264-485 ms, max gap 54-195 ms) — the closest match of any close-time probe
run to that original baseline, and far below wave-4 close's own elevated
band (settle 312-853 ms, max gap 76-587 ms under ~22.7 load). The
load-independent columns match both prior closes row-for-row: `recompose`
is 0 on every row (three closes running); `full-update` follows the exact
same `2/2/2/1/1/1/1/1` pattern wave-2 close recorded. `mounts`/`nodes`
match wave-4 close's own numbers exactly (media 173-175/115, notes
110/110) with NO further drift on the notes-switch-2nd row this time (that
row stayed at 110/110 here, versus wave-4's own 110→115 node growth) —
consistent with wave-4 close's own explanation that the growth there was
ordinary Media/Notes feature churn between wave-2 and wave-4 close, not a
one-way ratchet; this run simply landed on the lower end of that same
window. This wave's own diff (ingest state/controller extraction, plus
this close's doc-only edits) touches none of the probed Media/Notes
rail-switch path at all — the cleanest "must not move outside noise" case
of any close to date, and the numbers bear that out: settle/gap sit
comfortably inside the ORIGINAL wave-2 band despite three more waves of
unrelated feature work landing on `dev` in between.

#### Lessons

1. **The wave's own headline structural finding is two NEW numbered bypass
   shapes — §3's seventh and eighth — cross-referenced here, not
   relitigated.** The seventh (an `object.__new__`-bypassed test fixture's
   flat-name seed breaking the INSTANT a state PR's shim installs, not
   deferrable to cleanup like every prior shape) and the eighth (a moved
   body's bare module global patched at the OLD module path by a
   green-but-vacuous test) were found one per task, both by REVIEW rather
   than by either task's own full battery, both CRITICAL. That is two-for-
   two in one series — reinforcing wave-4's own lesson 2 ("review is a
   separate, mandatory gate, not a redundant check on a battery that
   already passed") a second time, with a second wave's worth of
   independent evidence for the same claim rather than a coincidence
   specific to skills' `focused` property.
2. **Count-accuracy discipline (wave-4's own lesson 1) had to be re-earned
   three separate times in this series too — the existence of a stated
   rule does not, by itself, prevent the failure the rule describes.**
   Task 1's own fixture-seeding count went through two corrections before
   landing (24 sites/4 files → 25/5 → the true 27/6). Task 2's own mover
   count churned across FIVE correction rounds as battery-found hazards
   shrank the cluster (78 → 63 → 62 → 59 → 58 → 57), and its own
   module-globals census undercounted twice in different ways within the
   SAME task — once by missing the two-argument `monkeypatch.setattr`
   shape entirely (3 real sites read as 0 before the pattern was widened)
   and again by stopping at "~20 hits/7 files" for `_sync_library_canvas`,
   a count task 3 corrected to the true 38 sites/10 files. Task 3's own
   delegator-census table had EVERY "mover caller" label wrong in its
   first draft (re-verified via `ast`-derived containing-method lookup
   across all 23 KEEP rows, not just the one review flagged), and that
   re-verification pass itself caught two further miscounts (`_apply_
   library_ingest_preflight_result` 11→10; `_library_ingest_registry`
   33→11, the latter a literal substring-contamination bug). Three tasks,
   three independent count-instability incidents, all in the ONE series
   that already had wave-4's own numbered lesson to guard against exactly
   this. **The generalization: re-stating the rule is not the fix — the
   fix that actually worked every time here was an INDEPENDENT
   re-derivation method (a repo-wide grep re-run, an `ast`-derived
   cross-check, a byte-for-byte diff) catching what a careful-sounding
   first draft missed, not a reviewer simply asking "are you sure."**
3. **A durable-artifact hygiene gap can hide behind its own stated rule for
   four consecutive waves before an audit catches it.** §10 states
   plainly: "every pure-move commit's hash is appended to
   `.git-blame-ignore-revs`, in the same PR that makes the move." This
   wave's own close-time audit of that file found ingest task 1's own
   pure-move commit (`12ba4fb13`, the state-PR extraction) was never
   added — and, widening the check, that EVERY state-PR commit since the
   conversations exemplar's own backfilled entry (export, collections,
   search+RAG, and skills alike) has the identical gap; only controller-
   move and cleanup commits were ever appended for those four series. Not
   one review across four waves caught it, because nothing in the
   recipe's own battery checks this file's completeness — it is pure
   documentation hygiene with no test surface. Fixed here for ingest
   task 1's own commit (this wave's own responsibility); the other four
   are named, not retroactively fixed (outside this task's scope), as a
   lead for whoever next touches this file. **The generalization: a
   "same-PR" rule with no automated check behind it survives only as long
   as everyone remembers it independently every time — worth a
   self-defending guard (a CI check comparing `git log` pure-move commits
   against this file's contents) the way the recompose census and the
   controller-file size ratchet already are, not asserted here as
   in-scope for this task, but recorded as the same category of gap §16
   lesson 5 already named for the wiring cluster constants.**
4. **This wave applied its OWN interruption-unsafe-baseline lesson
   preemptively, and it worked.** Task 1 found the hard way (§3, §7) that
   an in-place `git checkout <base> -- tldw_chatbook Tests` overlay is
   fragile against a session interruption mid-sweep. Every sweep in this
   series after that incident — task 2's, task 3's, and this close's own
   whole-wave sweep above — used an isolated `git worktree add` plus its
   own venv from the start, and none of them needed a redo. A lesson
   recorded from a real incident, then actually applied by every
   subsequent task in the SAME series without having to be reminded, is
   the recipe doing its job — recorded here as confirmation, not a new
   finding.

## 21. The prompts series, as landed — the sixth rehearsal, and the largest single move of this program

Wave-6 Tasks 1–3 (`.superpowers/sdd/2026-09-05-library-decomposition-wave6-prompts`)
extracted the Prompts subsystem. At 161 method candidates and 46 prompt-named
`__init__` attributes it is the biggest cluster the recipe has processed —
skills' 127/36 was the prior high — and the first to need a delegator-prune
census that a plain reference count gets WRONG (see the `on_<Message>`
finding below).

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 1 | State | 43 of 46 prompt-named `__init__` attributes → `LibraryPromptsState`; a THREE-way prefix split (31 `_library_prompt_*` singular + 11 `_library_prompts_*` plural + 1 bare `_selected_prompt_id`), resolved by one `prompt_state_shim_attr()` rather than two independent frozensets (the skills precedent). The other 3 are WIRING — live `LibraryPromptHistoryController`/`LibraryPromptBrowseController`/`LibraryPromptCollectionsController` instances — and stayed plain screen attributes. 4 fields keep their ORIGINAL `__init__` line (`reader_preferences`, `reader_layout`, `reader_persistence_locks`, `editor_mode`) because `self._prompts_state` must be constructed before the shared reader-preference tuple-unpack | 41393 → 41359 lines, 1321 methods (unchanged) |
| 2 | Controller | 139 of 161 "prompt"-named method candidates → `LibraryPromptsController` (44 `@on` + 6 `on_<message>` naming-convention + 1 `action_*` + 1 `@staticmethod` + 87 plain; 22 exclusions: 14 unbound-fake-self, 3 instance-attribute-monkeypatch, 2 screen-identity, 2 module-globals-coupling, 1 merely-delegate-to-existing-controller `@property`). Single controller, not split — an import-graph component analysis over all 161 candidates found one connected component of 145 names, so no clean seam existed | 41359 → 37722 lines, 1321 methods (unchanged: 139 `FunctionDef`s out, 139 delegators in). Controller born-governed at 4956, review fix round → 4991 |
| 3 | Cleanup | Shim block (43 properties, three prefixes) deleted; 128 screen-side literal `self.<flat>` retargets to `self._prompts_state.<field>` plus 4 dynamic-dispatch string retargets and 1 `getattr` RECEIVER fix; 465 test-side attribute-path retargets across 11 files spanning `Tests/UI` and `Tests/ProductionApp`, plus 13 `SimpleNamespace` fixture restructurings (27 flat kwargs → nested `_prompts_state=SimpleNamespace(...)`) and one fake-harness CLASS-ATTRIBUTE restructuring covering 5 more construction sites; 39 of 139 screen delegators pruned; 25 dead imports removed (5 further candidates SAVED by the `_SURFACE` check); the 4 stale `test_library_modal_dismissal.py` inventory rows repointed at the controller behind a new `_OwnerScope`; 10 stale docstring/comment corrections across the screen (3), the controller (2) and the state module (5) | 37722 → 37574 lines, 1321 → 1282 methods (39 fewer `FunctionDef`s — exactly the 39 pruned delegators). Controller: 4991 → 4998 (comment-only) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`):
`41393/1321 → 41359/1321 → 37722/1321 → 37574/1282` (final).

**Controller-file governance pin** (§17): `library_prompts_controller.py`
born-governed the moment it existed (Task 2): `4956 → 4991` (Task 2's own
review fix round) `→ 4998` (this cleanup task, comment-only).

### Delegator census — 100 KEEP, 39 PRUNED (~28%), and a genuinely new hazard

Of the 139 moved names, **51 KEEP unconditionally** per the transform
whitelist (§4) — but the whitelist needed a THIRD member this series, not
the two prior series used:

- **44 `@on` handlers** and **1 `action_*`** — the established two.
- **6 `on_<Message>` NAME-dispatched handlers** (`on_prompt_block_editor_
  back_requested` and its five siblings). **This is the new one.** Textual
  dispatches these purely by name: `Message.handler_name` is
  `f"on_{name}"` (`textual/message.py`), and `MessagePump._get_dispatch_
  methods` walks `self.__class__.__mro__` looking that name up
  (`textual/message_pump.py`). They carry no decorator, so a
  decorator-driven whitelist misses them; and no code anywhere spells
  `screen.on_prompt_block_editor_back_requested`, so a **reference-count
  census reports them as zero-referenced and marks all six PRUNE**. Deleting
  them would have silently unhooked `LibraryScreen` from six messages.
  **The rule this generalises to: before pruning any moved name matching
  `on_[a-z]`, check it against Textual's name-based dispatch, not just
  against the reference census.** (The 6 do appear to have "code
  references" in a naive census — but every hit is a `def` of the SAME name
  in a DIFFERENT class, which is the opposite of a caller: **8 such `def`s
  in all** — 2 in `Widgets/Library/library_prompts_canvas.py` (only
  `block_field_changed` and `block_action_requested`) and one for EACH of
  the six in a `Tests/UI/test_prompt_block_editor.py` harness. *(Corrected
  at the wave-6 close, re-derived by `grep -rn "def on_prompt_block_
  editor_"` over `tldw_chatbook/` + `Tests/` + `Docs/` + `Helper_Scripts/`
  + `scripts/`: this section's first draft said "4 more in a … harness",
  undercounting the harness by 2 — the harness carries 7, of which 6 match
  the moved names and the 7th, `apply_requested`, matches the one
  `on_prompt_block_editor_*` handler that is an EXCLUSION and never
  moved.)* That coincidence is also why the deletion would have stayed
  green — the canvas keeps handling its own two one level down.)

Of the remaining 88 candidates (1 staticmethod + 87 plain), **49 have a
genuine external caller** and **39 have none**. Every verdict was derived
from a tokenize-based census (NAME tokens only, so a docstring mention
cannot masquerade as a call) over `tldw_chatbook/` + all of `Tests/`,
excluding only the controller module and each name's own delegator body,
then re-checked against a broader "name appears anywhere on the line" pass.
The broad pass is what earns its keep: it caught three names
(`_arm_library_prompt_editor`, `_restore_library_prompts_focus`,
`_sync_library_prompt_memberships`) whose only callers pass them as **bare
callables** — `self.call_after_refresh(self._arm_library_prompt_editor)`,
`sync_memberships=lambda: self._sync_library_prompt_memberships`, and one
passed as a positional argument on its own line — which a `<name>\s*\(`
call-shaped regex scores as zero, marking all three PRUNE. That is the
skills series' own lesson-2 sanity check (§19) firing for real rather than
passing vacuously.

**A second novel census finding: an uncollected-but-executable script under
`Docs/`.** `_library_prompt_can_update_original` has zero references in
`tldw_chatbook/` and `Tests/` — but
`Docs/superpowers/reviews/evidence/task-22033/task22033_live_matrix_runner.py:262`
calls `screen._library_prompt_can_update_original()` on a real screen.
`pyproject.toml` sets `testpaths = ["Tests"]`, so that file is never
collected, and prior series established that frozen `Docs/` evidence
scripts are NOT retargeted (`task23019_scenarios.py` still spells
`screen._library_skill_editor_state` two waves after the skills cleanup).
Nonetheless the prune rule is "zero references **anywhere in the repo**",
and this is a reference in executable form, so the delegator was KEPT — the
first time a `Docs/` hit has changed a prune verdict. Prune fraction: 39 of
139 = **28.06%**, at the high end of the recorded range. Sorted by the
computed fraction, not by eye — an earlier draft of this line put prompts
AFTER search+RAG on a `~28%` vs `~29%` rounding, which reverses the true
order: export 1/22 = 4.55% < ingest 6/56 = 10.71% < skills 16/86 = 18.60%
< collections 14/64 = 21.88% < **prompts 39/139 = 28.06%** < search+RAG
12/42 = 28.57% < conversations 18/61 = 29.51%.

### Dynamic-dispatch census — four spellings, six real screen-side sites

Run over the 43 state fields AND the 139 mover names, in all four spellings
(attribute, quoted-string, bare-assignment/kwarg, patch-target table). The
**mover** names came back clean in every non-attribute spelling: the only
string-literal occurrences anywhere are the wiring test's own pin tuple and
the four `test_library_modal_dismissal.py` inventory rows (below). The
patch-target-table shape (`(target, "<name>", key)` rows consumed by a
distant `monkeypatch.setattr`, whose exemplar is
`Tests/UI/test_library_shell.py:5146`) DOES name a prompt method there —
but `_request_library_prompts_browse`, which is one of the 22 EXCLUSIONS,
so it never moved and needed nothing.

The **field** names produced six screen-side sites, each matching a shape a
prior series already solved:

- **The shared reader-preference dispatcher, twice**
  (`_replace_library_reader_preference` / `_persist_library_reader_
  preference`): the `"prompts"` entry's value string became
  `"_prompts_state.reader_preferences"`. Zero consumption-site changes —
  both dicts are already read through `operator.attrgetter` and written
  through `_assign_library_reader_preferences_attribute`, the dotted-path
  helper the conversations exemplar added and every series since has
  reused rather than re-derived.
- **The choice-strip visibility/canvas-kind pair**: same treatment,
  `"_prompts_state.sort_choices_visible"`, sitting directly beside the
  skills entry that already reads that way.
- **One `getattr(self, "_library_prompts_view", "list")`** needing the
  skills series' RECEIVER fix, not a string swap:
  `getattr(self._prompts_state, "view", "list")`. Task 1's census recorded
  four such sites; task 2's move took three of them into the controller,
  where they resolve through the controller's own permanent shim loop and
  correctly stay untouched.
- **`on_screen_suspend`'s flat-name timer loop**: the prompts
  search-debounce timer left the string tuple for its own explicit
  `_prompts_state` block — the ingest path-debounce timer's precedent,
  three lines above it in the same method, complete with the same
  "a `getattr` for the old flat name silently returns None" warning. Both
  of that loop's test pins (`test_library_screen_reuse.py`) got the
  matching treatment.

Test-side: `test_library_adaptive_reader_closeout.py`'s
`DESTINATION_CONTRACT` needed its two `"prompts"` strings dotted (the sixth
consecutive subsystem to need that one entry), and
`test_screen_navigation.py:3253`'s `setattr(screen, "_library_prompts_
view", "list")` needed the receiver fix.

### Import verification — the `_SURFACE` check saved 5 of 30

30 imports were left dead in `library_screen.py` by this wave, derived as a
DIFFERENCE (AST-unused set at the wave-6 start commit vs. at this commit)
rather than as an absolute unused-name list — 38 further names are unused at
BOTH ends and belong to prior series or to `__future__`/`_SURFACE`
bookkeeping, and deleting those would have been out of scope.

Each of the 30 was then checked individually against
`Tests/Architecture/test_library_support_layer_surface.py`'s `_SURFACE`
re-export contract, and **5 came back pinned**:
`LIBRARY_PROMPT_DIRTY_VETO_COPY`, `LIBRARY_PROMPT_SAVE_STATUS_COPY`,
`_LIBRARY_PROMPTS_IMPORT_WORKER_GROUP`,
`_LIBRARY_PROMPTS_SEARCH_DEBOUNCE_SECONDS`,
`_LIBRARY_PROMPT_WRITE_WORKER_GROUPS`. All five stayed;
`test_screen_still_re_exports_every_moved_name` asserts the MODULE surface,
not live usage. **This is the shape's third series in a row and the largest
hit yet** (ingest saved 1 of 9; this saved 5 of 30) — and it was nearly
missed a second way: the first `_SURFACE` check was a case-sensitive grep
for `prompt`, which returned zero because all five names spell it `PROMPT`.
**Do the `_SURFACE` check by exact-name lookup, not by a lowercase
subsystem-word grep.** The remaining 25 were deleted, each independently
confirmed already re-imported and live inside the controller (23 of them)
or genuinely unnecessary anywhere (`PromptSourceCapabilities`,
`local_prompt_capabilities` — both now live only in
`library_prompts_state.py`, which owns the field whose default calls them).

### The deferred modal inventory — repointed, proven by construction

`Tests/UI/test_library_modal_dismissal.py` maintains a hand-declared
`(file, class, presenter, modal-type)` inventory and rediscovers it by
AST-parsing only the files named in `_SUPPORTED_OWNER_SCOPES`. Task 2's move
made four rows stale. Repointing them required adding an
`_OwnerScope("tldw_chatbook/UI/Library_Modules/library_prompts_controller.
py", "LibraryPromptsController")` FIRST — without it a repointed edge is
never discovered and the bidirectional assertion fails the other way.

That test **cannot be proven green end-to-end**: it is pre-RED at this
task's parent for an unrelated skills-era failure
(`unresolved modal constructor … LibraryScreen._present_library_skills_
import_choice_if_needed`), which aborts discovery before the comparison.
Measured identically on both trees: **1 failed / 169 passed**. The retarget
was therefore proven by CONSTRUCTION instead — running the file's own
`_discover_library_modal_edges` against the new scope alone and comparing
to the four declared rows: 4 discovered, 4 declared, zero undeclared, zero
missing, exact match including each modal's concrete type. The fifth prompt
row, `_stage_library_prompt_for_console`, is one of the 22 exclusions, is
still screen-resident, and was correctly left alone. The cross-wave repair
(the skills blocker, plus `handle_library_ingest_browse` and the two skill-
trust passphrase presenters, all equally stale delegators) is filed
separately at wave close — it is not prompts-only work.

### Wiring test finalization

`Tests/Architecture/test_library_prompts_wiring.py`:
`test_state_object_fields_match_the_shim_surface` narrowed to
`test_state_object_declares_the_censused_field_count` (the half that never
depended on the screen);
`test_every_shim_reads_and_writes_its_own_state_field` **re-aimed at the
controller** rather than deleted, since `LibraryPromptsController`'s own
permanent shim loop is generated by the identical `dataclasses.fields` loop
and carries the identical closure-binding trap, and the surviving
`test_prompts_controller_exposes_every_state_field` is exactly the weaker
`isinstance(..., property)` check it exists to strengthen (a
deviation from the prior series' delete-it precedent, taken deliberately —
prior series had no equivalent second test to lose);
`test_the_screen_no_longer_carries_a_prompt_state_shim` added, asserting
ABSENCE; `_PROMPTS_CLUSTER_SCREEN_DELEGATOR_PRUNED` filled with the 39
names, with both `test_screen_delegates_prompt_handlers` and
`test_prompts_cluster_staticmethods_forward_to_the_controller_class`
already wired (by task 2) to skip them and assert genuine absence instead.
13 tests, all green.

### Wave-6 close

Wave-6 (`.superpowers/sdd/2026-09-05-library-decomposition-wave6-prompts`,
branch `refactor/library-decomp-wave6-prompts`) scoped itself to prompts
alone — at 161 method candidates and 46 prompt-named `__init__` attributes,
the largest single cluster of the program, and the plan's own judgement that
"one subsystem in flight at a time" beats rushing media and notes alongside
it. The prompts series (Tasks 1-3, above) is complete. This section is Task
4's own wave-level pin-trajectory re-derivation, verification battery, sweep
evidence and lessons. Media and notes remain, in that order (§8).

#### Pin trajectory — full wave-6 chain

Re-derived by `git show <commit>:<path>` reads of the `_BUDGETS` row in
`Tests/Architecture/test_screen_size_ratchet.py` and the
`library_prompts_controller.py` row in
`Tests/Architecture/test_library_modules_size_ratchet.py` at every commit in
the wave — not carried over from any report — in true chronological order
(`git log` lists newest-first; this table is oldest-first):

| Task | PR | Commit | Screen `_BUDGETS` after | Controller pin after |
|---|---|---|---|---|
| — | (wave-6 start) | `e5e03846a` | 41393 / 1321 | — (file does not exist yet) |
| 1 | Prompts state (RED — wiring + characterization pins; screen untouched) | `a41cbe8c6` | 41393 / 1321 (unchanged) | — |
| 1 | Prompts state (GREEN — 43 of 46 fields → `LibraryPromptsState`) | `f59db7c94` | 41359 / 1321 | — |
| 1 | (blame-ignore, no functional change) | `1e3e0b6ef` | 41359 / 1321 (unchanged) | — |
| 1 | Fix round 1 — coverage-classification correction, wiring pin hardened (series complete) | `4ada1c55d` | 41359 / 1321 (unchanged) | — |
| 2 | Prompts controller (RED — full-cluster wiring pins only) | `8ae30f490` | 41359 / 1321 (unchanged) | — |
| 2 | Prompts controller (GREEN, born-governed — 139 of 161 movers) | `d0ec95b16` | 37722 / 1321 | **4956 (born)** |
| 2 | (blame-ignore, no functional change) | `926b0431c` | 37722 / 1321 (unchanged) | 4956 (unchanged) |
| 2 | Fix round 1 — one stale line reference, comment-only | `52268ea42` | 37722 / 1321 (unchanged) | 4956 (unchanged) |
| 2 | Fix round 2 — census-count corrections incl. the stale ratchet-comment narrative line (series complete) | `31b7d4754` | 37722 / 1321 (unchanged) | 4991 |
| 3 | Prompts cleanup (GREEN — shim deleted, 39 delegators pruned) | `6fd2b753a` | 37574 / 1282 | 4998 |
| 3 | (blame-ignore, no functional change) | `d838b7d63` | 37574 / 1282 (unchanged) | 4998 (unchanged) |
| 3 | Fix round 1 — doc accuracy only (series complete) | `d010b65a1` | 37574 / 1282 (unchanged) | 4998 (unchanged) |
| 4 | Stale-prose sweep (comment-only, line-neutral) | `33cffc4a4` | **37574 / 1282 (wave-6 final)** | **4998 (wave-6 final)** |

*(Six further commits in the wave are SDD ledger/report writes only —
`471813f21`, `9a9fa02a2`, `bcf0631f7`, `770a47736`, `3eba0592f` and this
close's own `3cf89dbe9` backlog filing — and are omitted from the table
because they move neither pin. Each was read anyway to confirm that: the
`git show` sweep above covers all 19 commits in `e5e03846a..HEAD` plus the
base itself (20 refs), not just the 14 rows listed.)*

Full chain, screen: `41393/1321 → 41359/1321 → 37722/1321 → 37574/1282`
(final). Full chain, controller: born `4956` at its very first commit (Task
2's own GREEN) `→ 4991` (Task 2's own fix round 2 — comment growth from the
census documentation added alongside the count corrections) `→ 4998` (Task
3, comment-only: two controller docstring corrections).

**Net wave-6 shrink: 3,819 screen lines and 39 methods** — the largest
single-wave reduction this recipe has recorded, by a wide margin and from a
single subsystem: wave-2 (export + collections, two subsystems) took 1,554,
wave-3 (search+RAG) 1,037, wave-4 (skills) 2,070, wave-5 (ingest) 1,480.
Prompts alone is **1.85× the prior best**. The 39 methods are exactly the 39
pruned delegators; a pure move is always net-zero on the screen's method
count, and only a delegator prune moves it.

Task 4's own fresh `_measure()` call (each ratchet file's own semantics — an
`ast`-walked line count plus a `LibraryScreen` method count, not `wc -l`)
gives **37574 lines / 1282 methods** for the screen and **4998 lines** for
the controller: EXACT matches to both recorded pins, zero drift, nothing to
lower. This close's own commits touch neither governed file (the
stale-prose sweep's six edits are all line-neutral and land in
`Tests/`, `tldw_chatbook/Library/`, `tldw_chatbook/Widgets/Library/` and
`tldw_chatbook/UI/Console_Modules/`), so no same-commit re-pin was needed.

#### Verification battery (Task 4, this close)

All commands run from `.worktrees/library-decomp-foundation`,
`.venv/bin/python`, `-p no:randomly`; `timeout` is unavailable in this
environment, so long runs are bounded with `perl -e 'alarm N; exec @ARGV'`.
Machine load at battery time: **16.90, 17.43, 15.99** (`uptime`) — a
substantially BUSIER machine than wave-5 close's own ~3.0, worth naming
alongside the numbers per wave-4 close's own lesson 3.

- **Fresh `_measure()` on both ratchet files**: 37574/1282 (screen), 4998
  (controller) — exact match to both recorded pins, zero drift.
- **All SEVEN wiring suites** (`test_library_collections_wiring.py`,
  `test_library_conversations_wiring.py`, `test_library_export_wiring.py`,
  `test_library_ingest_wiring.py`, `test_library_prompts_wiring.py`,
  `test_library_search_rag_wiring.py`, `test_library_skills_wiring.py`)
  **+ the support-layer surface suite + both size ratchets + the recompose
  census + the pre-import closure + the `_ui_ready` module census + all
  FIVE characterization files + the modal-dismissal file + the screen-reuse
  file, one combined invocation**: **301 passed, 4 failed** in 253.50s.
  Every red is on §7's documented list as updated by this close: the two
  `chat_screen.py` ratchet rows, the `library_media_browse_controller.py`
  controller-ratchet row (added to §7 by this close — see below), and the
  modal-dismissal discovery blocker. **Zero `library_screen.py`- or
  `library_prompts_controller.py`-scoped failures.** The `_ui_ready` census
  passed on this run; it is a flapping guard and §7 now says so.
- **preflight**: `./scripts/preflight.sh` — all six derived-artifact checks
  pass (CSS bundle + 9 per-screen stylesheets, profile-owned-path census
  48/18/46, production diagnostic inventory 581 owners, backlog task-id
  sweep across 3,317 task files including this close's own two new filings,
  chachanotes table allowlist 105/105, index plan pins 270/270/57).

#### Full sequential xdist paired-baseline sweep — whole-wave span

Branch = wave-6 tip plus this close's own commits (a comment-only
line-neutral prose sweep, two backlog filings, this recipe's own edits and
the close report). Baseline = an ISOLATED `git worktree add` at the wave-6
START commit (`e5e03846a`) with its own `uv venv`/`uv pip install -e
".[dev]"`, verified to resolve its OWN tree
(`tldw_chatbook.__file__` prints under `.worktrees/wave6-close-baseline/`).
No stash overlay was used anywhere in this task — per the ruling this close
itself wrote into §3. Run SEQUENTIALLY, never concurrently, per §7's own
"concurrent runs amplify flakiness" lesson.

**Scope, and a deliberate deviation from this task's own brief, recorded
with the measurement that forced it.** The brief called for "the full
`Tests/UI` + `Tests/Library` + `Tests/Architecture` roots (the established
sweep scope)". That is not this recipe's established scope, and the two
differ by more than 5×: measured at this close, those three roots collect
**23,898** tests where §7's actual established net,
`Tests/UI -k "library"`, collects **4,477**. At the ~25 min/side the
established net costs on this machine, the literal reading is ~4.5 hours of
paired sweeping, 15,742 of whose tests are non-Library `Tests/UI` cases with
no relationship to a wave whose entire remaining diff is eight comment
lines — and §7 already rules the exhaustive net "CI's job, not this
recipe's per-task evidence requirement". Resolved as **two paired sweeps**
that together cover the brief's intent at a defensible cost: **Sweep A** =
`Tests/UI -k "library"` (4,477 — the established, directly wave-comparable
net) and **Sweep B** = the full `Tests/Library` + `Tests/Architecture` roots
with no filter (3,679 — the widening the brief was actually after, and the
roots §7's own list has historically under-covered).

**Machine load, recorded at the start of each half** (per wave-4 close's own
lesson 3 — a probe or sweep number without its load average is not
comparable to any other run):

| sweep half | started | load average (1 / 5 / 15 min) | wall |
|---|---|---|---|
| A — branch | 21:52 | 12.44 / 14.72 / 15.28 | 30:35 |
| A — baseline | 22:22 | 6.92 / 9.03 / 13.65 | 24:13 |
| B — branch | 22:47 | 5.61 / 7.40 / 9.37 | 3:27 |
| B — baseline | 22:57 | 3.41 / 6.15 / 8.30 | 3:21 |

**Sweep A's two halves were NOT run under comparable load**, and this is
stated up front rather than buried: the branch half ran at roughly twice the
baseline half's load average and took 26% longer in wall clock (30:35 vs
24:13). That biases the raw counts toward MORE branch failures and therefore
toward MORE spurious branch-unique names — the conservative direction for a
regression hunt, but it means the count comparison is worth nothing on its
own here and every branch-unique name had to be resolved individually. It
was.

| | Failed | Passed | Skipped | Wall |
|---|---|---|---|---|
| A — branch (`3cf89dbe9` + this close's doc edits) | 373 (+1 error) | 4104 | — | 1835.90s |
| A — baseline (`e5e03846a`) | 370 | 4103 | — | 1453.35s |
| B — branch | 22 | 3652 | 5 | 207.75s |
| B — baseline | 22 | 3637 | 5 | 201.10s |

**Both collection-count asymmetries reconcile exactly**, which is the first
thing to check before reading any failure diff:

* Sweep A: branch collects 4 more than baseline — exactly the 4 tests in
  `Tests/UI/test_library_prompts_characterization.py`, added by task 1.
* Sweep B: branch collects 15 more — exactly the 13 tests in
  `Tests/Architecture/test_library_prompts_wiring.py` plus the 2
  parametrizations the controller ratchet's own `sorted(_BUDGETS)` gains
  from the new `library_prompts_controller.py` row.

**Sweep B: 22 failed on BOTH trees, name-set IDENTICAL — zero branch-unique,
zero baseline-unique.** All 22 are documented: the 18 `Tests/Architecture/`
rows task 1 proved name-for-name at the wave-6 base (the 15 inventory reds
plus the 3 ratchet rows), and 4 in `Tests/Library/` — two already on the list
above (`test_library_export_roundtrip.py::test_library_export_success_
records_a_durable_receipt_with_the_real_path`, wave-2 task 3;
`test_ingest_preflight_egress.py::test_the_probe_reports_a_redirect_as_an_
answered_status_not_an_error`, wave-5 task 3) and two NEW names, added to the
documented list above by this close on the strength of failing byte-
identically on a tree that does not contain the change:
`Tests/Library/test_agent_chunk_student_story.py::test_student_story_chapter_
notes_from_stored_chunks_only` and `Tests/Library/test_library_skills_state.py::
test_shadow_name_set_stays_in_sync_with_real_sources`.

**Sweep A: 363 shared, 10 branch-unique, 7 baseline-unique** (baseline-unique
not investigated, per this section's own established precedent — though it is
worth noting that three of the seven are Prompts-named
(`test_library_prompt_undo_refreshes_applied_page_and_preserves_basket`,
`test_boot_with_prompts_default_tab_lands_on_library_with_prompts_row_
selected`, `test_prompts_route_lands_on_library_with_prompts_row_selected`),
i.e. the subsystem this wave moved failed MORE often on the tree that does
not contain the move).

**Not one of the 10 branch-unique names is a Prompts test.** All 10 were
resolved, none dismissed by name:

1. **Combined single-process re-run of all 10 together: 10 passed** (14.45s).
2. **True isolation, one process per node, on the BRANCH: 9 of 10 passed.**
3. **True isolation, same 10, on the isolated BASELINE worktree: 10 of 10
   passed.**

Five of the ten are already documented above (`test_focus_traversal_builds_
zero_bodies_for_pass_through_rows`, wave-5 task 3; `test_library_media_
durable_mutation_gates_and_refreshes_applied_scope[True]`, wave-5 task 2;
`test_library_media_initial_error_is_unknown_and_retry_is_unique`, wave-5
task 1; both `test_library_starter_production_geometry_and_focus_order`
parametrizations, wave-4 close). The other five passed on every re-run in
both modes and are ordinary xdist noise, not added to the list, per this
section's own precedent for a name that passes on rerun.

**The one that reproduced, and the process lesson it produced.**
`Tests/UI/test_library_media_reader_traversal_t22207.py::test_focus_
traversal_builds_zero_bodies_for_pass_through_rows` failed its isolated
branch run while passing its isolated baseline run — a one-sample asymmetry
pointing the wrong way, and the only result in this whole close that could
have been a regression. It was NOT dismissed on the citation that it is
already a documented flaky name. Instead: **matched batches of 10 isolated
single-node runs on each tree, back to back on a quiet machine (load ~4-6)
— branch 5 failed / 10, baseline 4 failed / 10.** Indistinguishable. The
failure itself is a wait-loop `TimeoutError` from
`test_library_media_reader_flow.py:141` ("Detail call for backing id 23 did
not start"), not a behavioural assertion, in a Media-reader test this wave's
diff does not touch.

**The lesson worth carrying forward is about the BASELINE half of that
check, not the branch half:** the baseline passed this name 6 times out of 6
across the first-pass isolated runs, which reads exactly like "green on the
baseline, red on the branch" — and it took a deliberate 10-run batch to show
it fails 4 times in 10 there too. **For a timing-sensitive test, a single
clean isolated run on the baseline is not a disposition; it is one sample of
a coin flip.** Wave-5 close made the converse observation (a combined-run
pass overturned by a true-isolation rerun); this is the same failure one
level further in, and the fix is the same — batch it.

**Zero real regressions across the whole wave-6 span.**

#### Probe run

Run after both sweeps completed, on a quiet machine (load average 6.61,
5.86, 7.17 at the first run; 5.26, 5.67, 6.99 at the last).

```
perl -e 'alarm 300; exec @ARGV' .venv/bin/python Helper_Scripts/library_click_probe.py
```

**This close ran the probe as a genuine same-machine BEFORE/AFTER pair — the
first close in this program to do so.** §9 has asked for a before/after pair
around a controller move since the recipe was written; every close to date
(§16, §19, §20) instead compared a single branch run against wave-2 close's
*recorded band*, which cannot separate a code effect from a machine effect.
The isolated baseline worktree built for the sweep made the honest version
free: the identical script, from the identical commit
(`Helper_Scripts/library_click_probe.py` is byte-identical across the wave —
`git diff e5e03846a HEAD --` on it is empty), on the same machine, minutes
apart.

**Round 1 — branch first, then baseline:**

| interaction | settle (ms) br / base | max gap (ms) br / base | recompose | full-update | mounts br / base | nodes br / base |
|---|---|---|---|---|---|---|
| media (switch-in) | 564 / 503 | 183 / 158 | 0 / 0 | 2 / 2 | 177 / 177 | 119 / 119 |
| media (re-click same) | 386 / 312 | 75 / 51 | 0 / 0 | 2 / 2 | 89 / 85 | 119 / 119 |
| media (re-click same, 2nd) | 388 / 317 | 79 / 51 | 0 / 0 | 2 / 2 | 89 / 89 | 119 / 119 |
| notes (switch) | 425 / 354 | 183 / 147 | 0 / 0 | 1 / 1 | 114 / 114 | 114 / 114 |
| notes (re-click same) | 284 / 245 | 63 / 47 | 0 / 0 | 1 / 1 | 38 / 38 | 114 / 114 |
| media (switch-back) | 439 / 404 | 113 / 100 | 0 / 0 | 1 / 1 | 179 / 175 | 119 / 119 |
| notes (switch, 2nd) | 418 / 367 | 189 / 163 | 0 / 0 | 1 / 1 | 114 / 114 | 114 / 114 |
| media (switch-back, 2nd) | 455 / 401 | 111 / 91 | 0 / 0 | 1 / 1 | 179 / 179 | 119 / 119 |

Round 1 shows the branch slower on **all sixteen** wall-clock measurements
(settle +35 to +74 ms, max gap +13 to +36 ms). A uniform one-directional
shift across every row is not something to wave away as noise, so it was
tested rather than argued.

**Round 2 — the SAME two probes with the tree order REVERSED (baseline
first, branch second):**

| interaction | settle (ms) base / br | max gap (ms) base / br |
|---|---|---|
| media (switch-in) | 508 / **493** | 173 / **130** |
| media (re-click same) | 315 / **310** | 50 / **48** |
| media (re-click same, 2nd) | 311 / **310** | 50 / 51 |
| notes (switch) | 355 / **354** | 148 / **147** |
| notes (re-click same) | 246 / **245** | 46 / **42** |
| media (switch-back) | 403 / 427 | 101 / 113 |
| notes (switch, 2nd) | 390 / 396 | 175 / 179 |
| media (switch-back, 2nd) | 401 / 403 | 90 / 95 |

**The penalty followed the RUN ORDER, not the tree.** Whichever tree probed
FIRST paid it; in round 2 that was the baseline, and the branch came back at
or below it on five of eight rows and within a few ms on the rest. The round-1
gap was a first-run warm-up artifact (its own `waitms` column says so: the
delta sat almost entirely in IDLE-WAIT, +25 to +50 ms per row, while
`busyms` — actual main-thread work — was unchanged). **A single before/after
probe pair cannot distinguish a code effect from an order effect; swapping
the order is a two-minute experiment that can.**

The load-independent columns are the real verdict and they are exact:
`recompose` is **0 on every row of all four runs**; `full-update` follows the
identical `2/2/2/1/1/1/1/1` pattern on both trees and matches every close
back to wave-2; and **`nodes` is identical row-for-row between the two trees**
(119 media / 114 notes). That last one also retires a loose end from prior
closes: the mount/node counts have drifted upward across waves (wave-4 and
wave-5 both recorded media 173-175 / 115 and notes 110 / 110), and each close
attributed the drift to ordinary Media/Notes feature churn on `dev` without
being able to prove it. Here the wave-6 BASE tree already reads 177-179 / 119
and 114 / 114 — **the drift is demonstrably present before this wave's first
commit**, so the attribution is now measured rather than assumed. `mounts`
wobbles by 4 run-to-run *within* each tree (the baseline's own two identical
re-click rows read 85 then 89), which is why the 85-vs-89 cells above are not
a difference.

Round-2 branch figures sit inside wave-2 close's recorded band on every row
(settle 245-493 against 264-485, with the low end FASTER than anything wave-2
recorded; max gap 42-179 against 54-195). This wave's diff does touch the
probed path — five of the six probed-path methods changed — but every change
was proven mechanical: `ast.unparse`-ing `compose_content`,
`_select_library_rail_row_after_source_admission`,
`_toggle_library_media_reader_pane`, `restore_state` and
`_persist_library_reader_preference` at both ends and applying the 43-name
flat→`_prompts_state.<field>` rewrite to the old text makes all five
**byte-identical**. The sixth, `on_screen_suspend`, carries the one real
structural change (the prompts debounce timer lifted out of the flat-name
string loop into its own explicit block, because a plain `getattr` cannot
follow a dotted path) and is not on the probe's click path at all — the probe
clicks rail modes and never suspends the screen. That is a stronger version
of the honesty wave-4 close had to add in review, derived mechanically
instead of by reading diffs.

#### Lessons

1. **The wave's headline structural finding is a THIRD member of a
   whitelist that had been stable for five series — and the census that
   should have caught it reported the exact OPPOSITE of the truth, in both
   of its obvious forms.** The mechanism is in §4 and is not relitigated
   here; what generalises is the epistemics. The six
   `on_prompt_block_editor_*` handlers were marked PRUNE on a *genuine*
   zero-reference count — no source line anywhere spells
   `screen.on_prompt_block_editor_back_requested`, so the census was not
   buggy, it was answering the wrong question. And the obvious widening
   ("does this name appear anywhere in the repo?") would have marked them
   KEEP for entirely the wrong reason: all 8 hits are `def`s of the same
   name in a DIFFERENT class (the canvas widget's own two, plus one per
   moved name in a test harness), which is the opposite of a caller. A
   narrow census and
   its natural widening produced a wrong answer and a right-for-the-wrong-
   reason answer respectively. **The generalization: when a name is
   resolved by a FRAMEWORK rather than by a call site, no refinement of a
   reference census fixes it — you have to model the framework's own
   dispatch. Read `textual/message_pump.py`, not more of `Tests/`.**
2. **Number-verification discipline failed for a third consecutive wave —
   but the failures MIGRATED, from the counts themselves to the satellite
   copies of a number that nothing automated ever reads.** Wave-4's lesson
   1 and wave-5's lesson 2 both already state the rule, and this wave's
   reviewers plainly HAD internalised it: task 2's own errata table
   re-derived ten separate disputed figures from scratch (E1-E10), and
   task 3's report opens with a self-corrected count. What still got
   through were three copies with no reader: a ratchet comment's
   *narrative* line (`test_screen_size_ratchet.py:503`, "37718", shipped
   eighteen lines above a row pinned at 37722, caught by review); a
   *commit message* (`6fd2b753a`: "37576 … -146" for a commit whose row,
   comment, report and live `_measure()` all say 37574/−148 — shipped, and
   deliberately unamendable because `.git-blame-ignore-revs` holds that
   literal hash); and a *line range* inside a claim that explicitly said
   "re-verified" (`:518-524` overriding a correct `:520-526`). **The
   generalization, now written into §6: "verify every number" is understood
   — what is not is that a number has COPIES, and the copies with no
   automated reader are precisely the ones that survive review. Enumerate
   them (row, arithmetic, prose, commit message) and grep the old value
   before committing.** A corollary the third incident earns on its own: a
   claim carrying the word "re-verified" that overrides a correct value is
   worse than no claim, because it costs two independent readers a trip to
   the live file to undo.
3. **An unwritten process exception survived two more tasks, and was
   killed by a MEASUREMENT rather than by an argument.** §3's
   isolated-baseline rule said "expected to run unattended for more than a
   couple of minutes", and two tasks read the gap as a licence for short
   foreground stash overlays, three times between them; all three
   completed intact, and task 2 then hit the exact session-limit
   interruption the rule exists to prevent (losing nothing only because
   its long sweeps were already isolated). Two waves of "it's only two minutes" was never going to
   settle itself. What settled it in one step was pricing the alternative
   instead of debating it: uv's own share of provisioning an isolated
   baseline is **2.2s**, the tree costs 535 MB, and — decisively — a task
   creates ONE and reuses it, so the marginal cost after the first check is
   zero. The carve-out was buying nothing. **The generalization: when a
   process rule has an unwritten exception that keeps getting used, measure
   the cost the exception exists to avoid before writing a bound for it.
   Here the measurement did not justify a bound; it removed the need for
   one.**
4. **A guard that raises during DISCOVERY proves nothing about anything —
   and in a battery it is indistinguishable from a guard that failed one
   assertion.** `Tests/UI/test_library_modal_dismissal.py` reports "1
   failed / 169 passed", which reads like one bad row out of 170 checks.
   It is not: the single failure IS the bidirectional inventory
   comparison, aborted by an unresolved modal constructor before it
   compares anything, so the file's actual coverage of every subsystem's
   modal rows has been ZERO since the skills series. Five consecutive
   waves read that line, correctly concluded "pre-existing, not mine", and
   moved on. Nobody asked what the failure was BLOCKING — which is why
   wave-6 task 3 had to prove its own four repointed rows by construction
   instead. **The generalization: when triaging a pre-existing red,
   separate "an assertion that fails" from "a discovery or collection step
   that raises". The second silently voids every assertion downstream of
   it, and the passing count printed beside it is meaningless.** Filed as
   TASK-31815.
5. **A shared documented-reds list only works if WRITING to it is part of
   dismissing a red.** Three consecutive wave-6 tasks dismissed
   `test_library_modules_size_ratchet.py`'s `library_media_browse_
   controller.py` row as "the documented pre-existing row" — while §7
   documented only the two `chat_screen.py` rows and had never mentioned
   that one. The habit of CHECKING the list had been learned across five
   waves; the habit of ADDING to it had not, for a row uncontroversial
   enough that nobody looked it up. Fixed at this close, along with the
   wave's own 17 prompt-file reds and its 15 `(file, line)`-keyed
   Architecture inventory reds (both proven name-for-name at the wave-6
   base). **The generalization: the phrase "the documented X" in a report
   is worth grepping the document for. The cost of it being false is that
   the next series re-derives the same red from scratch — exactly what §7
   exists to prevent.**
6. **Two of six stale-prose defects lived outside every file scope any
   task in the series had reason to open — and the census that found them
   first returned a confident, wrong ZERO.** The four in-scope defects were
   disclosed by task 3's own review; the other two sat in
   `tldw_chatbook/Library/library_shell_state.py` and its own test, files
   no prompts task ever needed to touch. That asymmetry is the argument for
   §3's new deleted-FIELD-name prose census being a standing wave-close
   step rather than a per-task file-scoped sweep. **And the instrument
   itself nearly hid them:** the census's first run reported 0 hits repo-
   wide, because its skip-list (`.worktrees`, `.venv`, …) was matched
   against absolute `path.parts` and this worktree's own path CONTAINS
   `.worktrees` — so it skipped every file in the repository and reported a
   clean sweep over nothing, which looks identical to a clean sweep over
   3,000 files. It was caught by asserting a known-positive (a file that
   demonstrably contains one of the names) rather than by reading the
   output. **The generalization: a census that returns zero must be proven
   capable of returning non-zero before the zero is believed — the same
   "prove the instrument fires" discipline this recipe already demands of
   mutation evidence, applied to a grep.**

7. **The probe has been run as a single-tree measurement for four closes,
   and running it as a real PAIR — same machine, minutes apart — changed
   what it could conclude.** §9 has specified a before/after pair since the
   recipe was written; §16, §19 and §20 each ran ONE probe and compared it
   to wave-2 close's *recorded band*, a comparison that cannot separate a
   code effect from a machine effect, which is exactly why wave-4 close had
   to spend a paragraph arguing that its elevated numbers were ambient
   load. The isolated baseline worktree that the sweep already requires
   makes the honest version free: two runs, two minutes. **And the pair
   immediately produced a result no single run could have**: round 1 showed
   the branch slower on all sixteen wall-clock measurements — a uniform,
   one-directional shift that looks like a regression — and reversing the
   tree ORDER in round 2 moved the penalty onto the baseline. It was a
   first-run warm-up artifact, and its own `waitms` column said so (the
   delta sat in IDLE-WAIT, not in `busyms`). **The generalization: when a
   paired measurement shows a consistent directional difference, re-run it
   with the order swapped before believing the direction.** The pairing
   also retired a loose end three closes carried on assumption — the
   mount/node growth each of them attributed to "ordinary Media/Notes churn
   on dev" is now MEASURED, because the wave-6 base tree already reads the
   higher counts.

## 22. The media series, as landed — the seventh rehearsal, and the largest cleanup of this program

Wave-7 Tasks 1–3 (`.superpowers/sdd/2026-09-06-library-decomposition-wave7-media`)
extracted the Media subsystem. At **251** media-named `FunctionDef`s and **85**
media-named `__init__`/class-body attributes it is the biggest cluster the
recipe has processed — prompts' 161/46 was the prior high — and its cleanup
task changed **36 `Tests/` files across four roots** (UI 32, Architecture 2,
Live 1, Media 1), driven by a boundary-matched census of the 82 moved field
names over `Tests/` at the wave-start tree. Prompts, the prior record,
changed 11 files off 465 occurrences.

**Two DIFFERENT 36s, whose roots do not coincide — the wave close had to
separate them and the separation is the useful part.** The CENSUS (what the
cleanup had to read) and the CHANGED set (what it edited) are different file
sets that happen to have the same cardinality: the census's roots are
UI 31 / Library 1 / Architecture 1 / Live 1 — **zero in `Tests/Media`** —
while the changed set's are UI 32 / Architecture 2 / Live 1 / Media 1 —
**zero in `Tests/Library`**, whose only hit is prose that needed no change.
The "five roots" figure this program has quoted is their UNION, not either
set. On the occurrence count itself: task 1 measured **1,214**; a
re-derivation at this close — same wave-start tree, the final 82-name set,
an `(?<![A-Za-z0-9_])…(?![A-Za-z0-9_])` boundary — measures **1,204 across
34 files**, and the ~10-occurrence gap is an instrument difference neither
run can now reconstruct. Both figures are recorded rather than one
overwriting the other; either is ~2.6× the prior record.

### Fields/methods moved, per task

| Task | PR | What moved | Screen delta |
|---|---|---|---|
| 1 | State | 82 of 85 media-named attributes → `LibraryMediaState`; TWO prefix families, not three (`_library_media_*` for 81 + the bare `_selected_media_id`), because "media" is already both singular and plural, so no plural constant exists. The other 3: 2 WIRING (live `LibraryMediaBrowseController`/`LibraryMediaTrashBrowseController` instances) and 1 BLOCKED (`_library_pending_list_entry_media_return`, one of four members of a shell family whose writers span Media/Notes/Prompts/Skills). 4 fields keep their ORIGINAL `__init__` line (the forced-early-construction group); 3 more become CONSTRUCTOR ARGUMENTS | 37537 → 37333 lines, 1282 methods |
| 2 | Controller | 140 of 251 candidates → `LibraryMediaController` (48 `@on` + 5 `action_*` + 3 `@staticmethod` + 84 plain; **111 exclusions** — 73 unbound-fake-self, 16 instance-attribute-monkeypatch, 8 `inspect.getsource` source-census, 4 module-globals-coupling, 3 screen-identity in a MEMBERSHIP form, 2 class-monkeypatch, 2 bypassed-construction lifecycle, 1 callback-identity, 1 shared shell helper, 1 generic dispatcher). Single controller; a connected-components analysis over all 251 found no clean seam. **ZERO `on_<message>` name-dispatched handlers**, so §4's third whitelist member is inert for media (it will still matter for notes) | 37333 → **34717** (GREEN) → 34754 (fix round 1 reverted one mover to the screen) lines, 1282 methods (unchanged). Controller born-governed at **4474** → 4461 (fix round 1) → 4496 (review fix round 2) |
| 3 | Cleanup | Shim block (82 properties, two prefix families) deleted; **456** screen-side literal `self.<flat>` retargets to `self._media_state.<field>`, plus **9** `getattr(self, "<flat>", ...)` RECEIVER fixes and **6** dynamic-dispatch string values dotted; **1,182** test-side code retargets across 32 files (1,214 counting prose, across 36 files, per the boundary-matched census), including **37 `SimpleNamespace` fixture restructurings (136 flat kwargs → nested `_media_state=SimpleNamespace(...)`) plus one added empty `_media_state` seed**; **22 of 140** screen delegators pruned (15.71%); **10** dead imports removed (3 further candidates SAVED); the shared `_apply_library_row_toggle` dispatcher's computed name given a media DOTTED branch | 34754 → 34669 lines, 1282 → 1260 methods (exactly the 22 pruned delegators) |

**Pin trajectory** (`_BUDGETS["tldw_chatbook/UI/Screens/library_screen.py"]`
in `Tests/Architecture/test_screen_size_ratchet.py`), by task:
`37537/1282 → 37333/1282 → 34754/1282 → 34669/1260` (final). The full
per-COMMIT chain is in the wave-7 close below and is not the same shape —
task 2's own GREEN commit pinned **34717/1282** and its fix round put 37
lines BACK on the screen (34754), the only fix round in this program to
move the screen pin UPWARD.

**Controller-file governance pin** (§17): `library_media_controller.py`
born-governed the moment it existed, at **4474** (task 2's GREEN,
`9187bd281`), then `4474 → 4461` (task 2's fix round 1, which reverted a
mover to the screen) `→ 4496` (task 2's review fix round 2, comment growth).
*(Task 2's own report says "born 4461"; 4461 is the post-fix-round-1 value,
and the birth value re-derived by `git show` at every commit in the wave is
4474. Corrected here rather than in that report's hash-load-bearing
neighbourhood — see the close's own trajectory table.)* **Untouched by the
cleanup** — unlike the prompts series, whose cleanup added comment lines to
its controller, media's cleanup edits no controller body at all, so no
re-pin was involved.

### The dynamic-dispatch census found a shape no prior series' census could see: a COMPUTED attribute name in a SHARED dispatcher

Every prior series ran §3's four census spellings (attribute, quoted-string,
bare-assignment/kwarg, patch-target table) and that was enough. Media needed a
FIFTH: an `ast.JoinedStr` whose literal fragments compose a flat attribute
name at runtime.

`canvas_sync.py:219` (as landed, `5dd2e71cf`) builds
`f"_library_{kind}_row_selection"` and resolves it
with `operator.attrgetter`. **No spelling in §3's catalogue can see that
string** — the name `_library_media_row_selection` appears nowhere in the
file, as an attribute, a constant, a kwarg or a quoted literal. The
conversations series had already added the dotted special case beside it
(`"_conversations_state.row_selection" if kind == "conversations" else ...`)
and left a comment saying "future subsystem extractions hit this exact same
shape" — which is exactly what happened: media is the second kind to need the
dotted form, and the *only* reason the cleanup found it was a deliberate
JoinedStr sweep run because that comment existed.

**The rule this adds to §3's census list:** walk `ast.JoinedStr` nodes whose
literal fragments could compose one of the subsystem's flat names, over
`tldw_chatbook/` and all of `Tests/`. Media's sweep returned exactly two hits
— this one (a real production defect if missed: the selection object would
silently stop resolving, and `_apply_library_row_toggle`'s own `try/except`
would swallow it into a full recompose, degrading a performance fix into
silence with no red test) and one in a test
(`test_library_media_return_settlement.py:1745` builds
`f"_library_media_{signature_kind}_signature"`, a METHOD name, and both
methods it can name are among the 16 instance-monkeypatch exclusions, so it
needed nothing).

### Delegator census — 118 KEEP, 22 PRUNED (15.71%)

Of the 140 moved names, **53 KEEP unconditionally** per §4's whitelist (48
`@on` + 5 `action_*`; media owns zero `on_<message>` handlers). Of the
remaining 87, **65 have a genuine external caller** and **22 have none**.

Every verdict came from an `ast`-based census — never a call-shaped regex —
over `tldw_chatbook/` + every `Tests/` root + `Docs/` + `scripts/` +
`Helper_Scripts/`, excluding only the controller module, each name's own
delegator body, and the wiring test's own literal pin tuple. **The AST census
subsumes the "broad pass" prior series had to run as a second, separate
sweep**: a bare callable passed as an argument
(`self.call_after_refresh(self._name)`) is an `ast.Attribute` like any other,
which is precisely the shape a `<name>\s*\(` regex scores as zero — the blind
spot that would have mis-pruned three prompts names.

Three verdicts turned on a spelling other than a plain attribute access, and
each would have been a wrong PRUNE without the full spelling set:

- `request_library_media_layout_refresh` — its ONLY reference anywhere is
  `getattr(screen, "request_library_media_layout_refresh", None)` in
  `settings_screen.py`, a quoted string in a DIFFERENT screen's module.
- `_cancel_library_media_selection_settlement` and
  `_select_library_media_reader_row` — each referenced only as
  `getattr(self, "<name>", None)` inside `library_screen.py` itself, both
  inside methods that never moved.

One near-miss in the other direction: `_open_library_external_media_detail`
has a same-named `@property` in `library_ingest_controller.py` that calls
itself. That is a `def` in a DIFFERENT class — §4's own "a same-named `def` is
evidence of NOTHING" rule — and the screen delegator is genuinely
externally-referenced for an unrelated reason, so nothing turned on it; but it
is the exact coincidence the `on_<Message>` incident was built from.

Prune fraction 22/140 = **15.71%**, between ingest (10.71%) and skills
(18.60%): export 4.55% < ingest 10.71% < **media 15.71%** < skills 18.60% <
collections 21.88% < prompts 28.06% < search+RAG 28.57% < conversations
29.51%.

### Import verification — 13 dead, 3 saved, and a save the `_SURFACE` check alone would have missed

13 imports were left dead in `library_screen.py` by this wave, derived as a
DIFFERENCE (AST-unused at the wave-start commit `83e17323e` vs. at this
commit): 43 names are unused at BOTH ends and belong to prior series or to
`__future__`/`_SURFACE` bookkeeping.

**2 came back `_SURFACE`-pinned** by exact-name lookup:
`LIBRARY_MEDIA_HANDOFF_EXCERPT_CHARS` and `LIBRARY_MEDIA_PREVIEW_CACHE_LIMIT`.
Both spell the subsystem word UPPERCASE — the exact case-sensitivity trap the
prompts series recorded after a lowercase `prompt` grep returned zero against
five `PROMPT`-spelling names.

**A third was saved by a check the `_SURFACE` contract does not perform.**
`set_mode` is not in `_SURFACE`, is unused inside `library_screen.py`, and
would have been deleted on the `_SURFACE` check alone — but
`Tests/UI/test_library_entry_compose_once.py:1835` calls
`library_screen_module.set_mode(...)`, consuming it as a live RE-EXPORT.
**The rule: after the `_SURFACE` check, grep each remaining candidate for
every alias a test imports `library_screen` AS (`library_screen`,
`library_screen_module`, `library_module`, `screen_module`, …) followed by the
name.** `_SURFACE` pins the names a test asserts ABOUT; this catches the ones
a test actually CALLS. The remaining 10 were each independently confirmed live
inside the controller.

### The ADR-055 interlock guard, and why a cleanup PR must read its own guards' source-text assertions

`test_every_media_mutation_claims_the_interlock_at_one_audited_seam`
(`test_library_multiselect_media.py`) asserts, over
`inspect.getsource(library_screen_module)`, that the string
`_library_media_bulk_delete_in_flight = True` occurs EXACTLY ONCE — ADR-055's
one-flag rule made structural. A receiver retarget rewrites that assignment to
`self._media_state.bulk_delete_in_flight = True`, so the guard's own regex
matches ZERO and the test fails LOUDLY (unlike a monkeypatch bypass, which
would have stayed green). Both the regex and the companion exact-substring
assertion were retargeted in the same commit, preserving the invariant — the
count is still exactly one, still inside `_claim_library_media_mutation`,
which is one of the 8 source-census EXCLUSIONS and never moved.

**The general point:** a cleanup PR's receiver retarget changes SOURCE TEXT,
and any guard that asserts on source text (`inspect.getsource`, an AST census
over a named file, a `re.findall` over a module) is a first-class retarget
target, not collateral. It is also the friendliest class of guard to have,
because it fails at the exact commit that breaks it.

### Test retarget — 38 fixture restructurings, and the one that must be added rather than rewritten

136 flat kwargs across 37 `SimpleNamespace` fixtures became nested
`_media_state=SimpleNamespace(...)` blocks. 33 were mechanical (the media
kwargs sat contiguously) and one more was a single-line fixture expanded by
hand; 4 in `test_library_media_trash.py` interleaved a
WIRING attribute (`_library_media_trash_browse_controller`, which stays flat —
it is not a state field) or a shell attribute
(`_library_notes_focus_intent_generation`) inside the media run, and were
hand-reordered so the media block became contiguous before nesting.

**A fixture class the kwarg census cannot find at all:** a fake built with NO
media kwargs that later receives `fake._library_media_<field> = ...` as a
post-construction assignment. Retargeting that assignment to
`fake._media_state.<field> = ...` requires `fake._media_state` to EXIST, and
nothing in the construction creates it. `test_review_set_walker.py`'s
`_entry_fake` (and the three factories built on it) is the worked example: 19
of its 59 tests failed with `AttributeError: 'types.SimpleNamespace' object
has no attribute '_media_state'` until one `_media_state=SimpleNamespace(),`
line was added to the factory. **Census for it directly: every receiver with a
Store-context flat-name attribute assignment, resolved back to its binding
site.**

**And a THIRD variant that census cannot see either, found by the wave close's
own paired sweep — a fake in ANOTHER subsystem's test file that names no field
of yours at all.** `Tests/UI/test_library_skills_canvas.py::test_action_
library_skill_back_honors_dirty_guard` hands an unbound `SimpleNamespace` to
`LibraryScreen._arm_library_list_entry_focus`, a SHARED shell seam whose first
statement the cleanup retargeted to
`self._media_state.successful_focus_ownership = None`. The fixture contains
zero media kwargs (so the kwarg census misses it) AND zero flat-name
assignments (so the Store-context census above misses it) — the flat name never
appears in the test. **The PRODUCTION method does the write; the fake is merely
handed to it.** Nothing static reaches that shape.

Two things follow. First, the accommodation is the same one line, and it is
worth adding even when the test is red for an unrelated reason: here the same
fixture was ALREADY failing on `self.focused` two statements later at the wave
start, so the test is a shared pre-existing red either way — but without the
seed the branch and the baseline fail with DIFFERENT messages, and a future
series diffing failure text pays for that. Second, and more useful: **when a
subsystem's fields are read by a shared shell seam, enumerate the seam's
unbound-fake callers across ALL of `Tests/`, not just the subsystem's own
files.** The tractable version is a grep for `LibraryScreen.<seam>(` /
`types.MethodType(LibraryScreen.<seam>` over every root, run once per shared
seam that touches a moved field — or, failing that, accept that only running
the sweep finds it, and read the tracebacks rather than only the failure names.

**Zero assertion VALUES changed, proven mechanically rather than asserted.**
The same transform (attribute rewrite + contiguous-kwarg nesting) was applied
to each file's HEAD AST in memory and `ast.dump`-compared against the current
file: **24 of 40 changed files match EXACTLY**, including
`test_library_shell.py` (146 retargets) and
`test_library_media_return_settlement.py` (204). The 16 that differ each carry
one reviewed hand edit, and for those a second guard compared the multiset of
non-docstring `ast.Constant` values before and after: every delta is a
name-string retarget or new assertion-message text.

### Wiring test finalization

`Tests/Architecture/test_library_media_wiring.py`:
`test_state_object_fields_match_the_shim_surface` narrowed to
`test_state_object_declares_the_censused_field_count`;
`test_every_shim_reads_and_writes_its_own_state_field` **re-aimed at the
controller** (the prompts precedent — it is the only test that catches the
generated-loop closure-binding trap, and the controller's loop carries the
identical trap);
`test_the_screen_no_longer_carries_a_media_state_shim` added, asserting
ABSENCE; `_MEDIA_CLUSTER_SCREEN_DELEGATOR_PRUNED` filled with the 22 names.
12 tests, all green.

### The 7 deferred move candidates, re-evaluated and DECLINED

Task 2 recorded that 7 of its 16 instance-attribute-monkeypatch exclusions
(`_analyze_one_library_media_item`, `_exit_library_media_select_mode`,
`_focus_library_media_grip_if_current`, `_library_media_unanalyzed_ids`,
`_notify_library_media_analysis_warning`, `_request_library_media_type`,
`_start_library_media_analyze`) have zero MOVER callers today, so they are
held by §3's conservative opening rule rather than by a demonstrated bypass —
i.e. they become movable the moment their fixtures retarget.

**They were re-checked at this cleanup and all 7 STAY EXCLUDED.** A cleanup
PR's retargets are FIELD retargets; none of them touches a method
monkeypatch, so every one of the 7 still carries live
`screen.<name> = <stub>` / `monkeypatch.setattr(screen, "<name>", ...)` /
`fake.<name> = types.MethodType(...)` sites (re-derived at this tree:
`test_library_ingest_analyze_skipped.py`, `test_library_media_render_fixes.py`,
`test_library_media_side_by_side.py`, `test_library_shell.py`,
`test_library_media_trash.py`, `test_library_multiselect_media.py`). **The
generalizable point: "movable once the fixtures retarget" is not a prediction
that a cleanup PR will make it so.** Retargeting method-patch fixtures is a
different transform from retargeting field paths, it is not on §4's
whitelist, and doing it would make the cleanup PR's own diff no longer purely
mechanical. A later, separately-motivated PR is the right home; recording the
verdict (rather than silently leaving the observation open) is the cleanup
PR's actual obligation.

### Wave-7 close

Wave-7 (`.superpowers/sdd/2026-09-06-library-decomposition-wave7-media`,
branch `refactor/library-decomp-wave7-media`) scoped itself to media alone —
the largest cluster of the program at 251 media-named `FunctionDef`s and 85
media-named attributes. The media series (Tasks 1–3, above) is complete.
This section is Task 4's own wave-level pin-trajectory re-derivation,
verification battery, sweep evidence, probe and lessons. Notes remains, then
the final shell pass (§8).

#### Pin trajectory — full wave-7 chain, re-derived per COMMIT

Read by `git show <commit>:<path>` at **every one of the 21 commits in
`83e17323e..HEAD` plus the base itself (22 refs)** — the `_BUDGETS` row in
`Tests/Architecture/test_screen_size_ratchet.py` and the
`library_media_controller.py` row in
`Tests/Architecture/test_library_modules_size_ratchet.py` — never carried
over from a report. Oldest-first:

| Task | PR | Commit | Screen `_BUDGETS` after | Controller pin after |
|---|---|---|---|---|
| — | (wave-7 start) | `83e17323e` | 37537 / 1282 | — (file does not exist yet) |
| 1 | Media state (RED — characterization + wiring pins; screen untouched) | `600192d6e` | 37537 / 1282 (unchanged) | — |
| 1 | Media state (GREEN — 82 of 85 attributes → `LibraryMediaState`) | `76b248c05` | 37333 / 1282 | — |
| 1 | (blame-ignore, no functional change) | `23e442ad9` | 37333 / 1282 (unchanged) | — |
| 1 | Fold-accounting correction (doc-only) | `999bd269d` | 37333 / 1282 (unchanged) | — |
| 1 | Characterization census correction (doc-only) | `27d3efdea` | 37333 / 1282 (unchanged) | — |
| 1 | Close — review erratum + two one-word count fixes (series complete) | `37a0934b2` | 37333 / 1282 (unchanged) | — |
| 2 | Media controller (RED — full-cluster wiring pins only) | `3dd7a745a` | 37333 / 1282 (unchanged) | — |
| 2 | Media controller (GREEN, born-governed — 141 movers) | `9187bd281` | **34717 / 1282** | **4474 (born)** |
| 2 | (blame-ignore, no functional change) | `e97ac3a32` | 34717 / 1282 (unchanged) | 4474 (unchanged) |
| 2 | Fix round 1 — the viewer-exit mover REVERTED to the screen (140 movers) | `40fe1f5bc` | **34754 / 1282** | **4461** |
| 2 | (blame-ignore, no functional change) | `7fee56dd4` | 34754 / 1282 (unchanged) | 4461 (unchanged) |
| 2 | Mover-line-count correction (doc-only) | `1cf379d6c` | 34754 / 1282 (unchanged) | 4461 (unchanged) |
| 2 | Report (doc-only) | `9cc6a7ad4` | 34754 / 1282 (unchanged) | 4461 (unchanged) |
| 2 | Report erratum (doc-only) | `e1f893b7c` | 34754 / 1282 (unchanged) | 4461 (unchanged) |
| 2 | Fix round 2 — review corrections, comment growth (series complete) | `2325577f2` | 34754 / 1282 (unchanged) | 4496 |
| 2 | Close — ledger + durable evidence | `78186d159` | 34754 / 1282 (unchanged) | 4496 (unchanged) |
| 3 | Media cleanup (GREEN — shim deleted, 22 delegators pruned) | `5dd2e71cf` | 34669 / 1260 | 4496 (unchanged) |
| 3 | (blame-ignore, no functional change) | `946ea1b0a` | 34669 / 1260 (unchanged) | 4496 (unchanged) |
| 3 | Report (doc-only) | `1e8f49183` | 34669 / 1260 (unchanged) | 4496 (unchanged) |
| 3 | Fix round — the canvas-sync dotted-path guard + doc fixes (series complete) | `9275ee792` | 34669 / 1260 (unchanged) | 4496 (unchanged) |
| 3 | Close — ledger + durable evidence | `014f695fc` | **34669 / 1260 (wave-7 final)** | **4496 (wave-7 final)** |

Full chain, screen: `37537/1282 → 37333/1282 → 34717/1282 → 34754/1282 →
34669/1260` (final). Full chain, controller: born **4474** → `4461` →
`4496`.

**Two corrections the per-commit re-derivation produced, neither of which any
report carried** — recorded here because §6's own "a number has COPIES" rule
says the copy with no automated reader is the one that survives review:

1. **The controller was born at 4474, not 4461.** Task 2's report §8 says
   "born **4461**"; 4461 is the value AFTER its fix round 1. The commit that
   first created the row (`9187bd281`) reads 4474. Neither commit is
   amendable — `9187bd281` and `40fe1f5bc` are both recorded in
   `.git-blame-ignore-revs` by hash — so the correction of record is here
   and in §22's own table.
2. **The screen pin went DOWN and then back UP inside one task — the only
   time in this program.** Task 2's GREEN pinned 34717; its fix round 1
   excluded `_exit_library_media_viewer` (§3's new Form E, callback
   identity) and put 37 lines BACK on the screen, re-pinning to 34754. A
   task-level summary reporting only the endpoints (`37333 → 34754`) is not
   wrong, but it hides the shape — and the shape is exactly what a
   battery-found exclusion looks like in the ratchet. **A wave close should
   re-derive per COMMIT, not per task**; neither of these two findings is
   visible any other way.

**Net wave-7 shrink: 2,868 screen lines and 22 methods** — the second-largest
single-wave reduction this recipe has recorded, behind prompts' 3,819 and
ahead of skills' 2,070, wave-2's 1,554 (two subsystems), ingest's 1,480 and
search+RAG's 1,037. The 22 methods are exactly the 22 pruned delegators; a
pure move is always net-zero on the screen's method count, and only a
delegator prune moves it.

Task 4's own fresh `_measure()` call (each ratchet file's own semantics — an
`ast`-walked line count plus a `LibraryScreen` method count, not `wc -l`)
gives **34669 lines / 1260 methods** for the screen and **4496 lines** for
the controller: EXACT matches to both recorded pins, zero drift, nothing to
lower. This close's own tracked edits are comment/docstring-only plus one
test-fixture seed; the two inside the governed controller file were written
LINE-NEUTRAL for that reason, and `_measure()` re-reads 4496 afterwards, so
no same-commit re-pin was needed.

#### Verification battery (Task 4, this close)

All commands from `.worktrees/library-decomp-foundation`, `.venv/bin/python`
(3.14.2), `-p no:randomly`; `timeout` is unavailable here, so long runs are
bounded with `perl -e 'alarm N; exec @ARGV'`. Load at battery time:
**2.70 / 2.57 / 2.49** — a genuinely quiet machine, named alongside the
numbers per wave-4 close's lesson 3.

- **Fresh `_measure()` on both ratchet files**: 34669/1260 (screen), 4496
  (controller) — exact match to both pins, zero drift.
- **All EIGHT wiring suites** (`collections`, `conversations`, `export`,
  `ingest`, **`media`**, `prompts`, `search_rag`, `skills`) **+ the
  support-layer surface suite + both size ratchets + the recompose ratchet +
  the pre-import closure + the `_ui_ready` module census + the media
  characterization file + the screen-reuse file + the selection-updates file
  (home of the new canvas-sync dotted-path guard) + the modal-dismissal
  file, ONE combined invocation**: **301 passed, 5 failed** in 127.65s.
  Every red is on §7's documented list as updated by this close: the two
  `chat_screen.py` ratchet rows, the `library_media_browse_controller.py`
  controller-ratchet row, `test_tier1_toggle_falls_back_to_recompose_on_
  query_one_failure`, and the modal-dismissal discovery blocker. **Zero
  `library_screen.py`- or `library_media_controller.py`-scoped failures**;
  `library_screen.py`'s own row is GREEN at 34669/1260. The `_ui_ready`
  census passed on this run — it is a flapping guard and §7 says so.
- **ADR-055 interlock + the canvas-sync dotted-path guard + the media
  characterization file + `test_library_media_render_fixes.py` + the media
  wiring suite**, one invocation: **75 passed**, 67.24s.
- **preflight**: `./scripts/preflight.sh` — all derived-artifact checks pass
  (CSS bundle + 10 generated stylesheets, profile-owned-path census, the
  production diagnostic inventory at 585 owners, the backlog task-id sweep
  across 3,367 task files INCLUDING this close's own two new filings, the
  chachanotes allowlist at 113, index plan pins 281/281/66).

#### Full sequential xdist paired-baseline sweep — whole-wave span

Branch = wave-7 tip plus this close's own edits. Baseline = an ISOLATED
`git worktree add` at the wave-7 START commit (`83e17323e`) with its own
`uv venv`/`uv pip install -e ".[dev]"`, verified to resolve its OWN tree.
Run SEQUENTIALLY, never concurrently. Two paired sweeps, the wave-6
precedent: **Sweep A** = `Tests/UI -k "library"` (§7's established net),
**Sweep B** = the full `Tests/Library` + `Tests/Architecture` roots
unfiltered.

**Environment parity was PROVEN before any count was read** — the step this
close had to add to §3 after getting it wrong:

```
python -V                    branch 3.14.2   baseline 3.14.2
uv pip list | names | sort   IDENTICAL PACKAGE SETS (106 each)
```

| sweep half | started | load average (1 / 5 / 15) | wall | failed | passed |
|---|---|---|---|---|---|
| A — branch | 12:23 | 2.10 / 2.31 / 2.39 | 23:04 | 370 | 4129 |
| A — baseline | 12:47 | 2.91 / 3.85 / 4.36 | 24:05 | 369 | 4126 (+1 teardown error) |
| B — branch | 13:11 | 3.61 / 3.98 / 4.82 | 3:10 | 23 | 3669 (5 skipped) |
| B — baseline | 13:14 | 6.19 / 5.79 / 5.46 | 3:14 | 23 | 3655 (5 skipped) |

Unlike wave-6's close, each sweep's two halves ran under comparable load and
within 4% of each other in wall clock, so the count comparison is worth
something on its own here.

**Both collection-count asymmetries reconcile EXACTLY** — the first thing to
check before reading any failure diff:

* Sweep A: branch collects **4,499** vs baseline **4,495** — exactly the 4
  tests the wave added under this filter (3 in
  `test_library_media_characterization.py`, task 1; plus
  `test_media_row_toggle_resolves_the_dotted_state_path` in
  `test_library_selection_updates.py`, task 3's fix round).
* Sweep B: branch collects **3,697** vs baseline **3,683** — exactly the 12
  tests in `Tests/Architecture/test_library_media_wiring.py` plus the 2
  parametrizations the controller ratchet's two
  `@pytest.mark.parametrize("rel_path", sorted(_BUDGETS))` decorators gain
  from the new `library_media_controller.py` row.

**Sweep B: 23 failed on BOTH trees, name-set IDENTICAL — zero branch-unique,
zero baseline-unique.** All 23 are documented above: 15 `Tests/Architecture/`
rows wave-6 proved name-for-name, the 3 ratchet rows,
`test_persona_visual_runtime_boundary` (added by this close) and the 4
`Tests/Library/` names.

**Sweep A: 365 shared, 5 branch-unique, 4 baseline-unique.** Every
branch-unique name was dispositioned under the rule this close itself wrote
into §7 — ALONE, n>1, PAIRED against the parent — never on a single run and
never on a name-recognition argument:

| branch-unique name | branch | isolated baseline `83e17323e` |
|---|---|---|
| `test_library_media_reader_match_nav_t22209.py::test_a_new_document_rescans_for_the_same_query` (documented, wave-5 task 2) | 1/3 failed | **2/3 failed** |
| `test_library_media_reader_traversal_t22207.py::test_loading_banner_paints_in_place_without_body_rebuild` (documented, wave-5 task 2) | 1/3 failed | **2/3 failed** |
| `test_library_shell.py::test_library_media_durable_mutation_gates_and_refreshes_applied_scope[True]` (documented, wave-5 task 2) | 0/3 failed | 0/3 failed |
| `test_study_origin_navigation.py::test_home_origin_does_not_leak_into_later_library_entry` (NEW) | **10/10 failed** | **10/10 failed** |
| `test_library_skills_canvas.py::test_library_skills_manual_items_priority_survives_compact_layout_sync` (NEW) | see below | see below |

`test_home_origin_does_not_leak_into_later_library_entry` is deterministic on
both trees at **10/10 red in isolation** and is added to §7's list. Note the
direction of the surprise: it was branch-UNIQUE in the sweep, meaning it
PASSED in the baseline's xdist run — on a tree where it fails 10 times out of
10 alone. **The xdist verdict and the isolated verdict disagree, and the
isolated one governs**, because it is the one that is identical on both
trees. A name's absence from the baseline's failure list is not evidence the
baseline passes it; it is evidence about that run's worker ordering.

**The fifth name produced this close's most useful finding and is written up
as §7's third disposition level** (interleaving). Sequential matched batches
gave branch **5/10** vs baseline **2/10** — an asymmetry pointing the wrong
way, on a file this close had itself edited. Re-run as 10 rounds ROUND-ROBIN
across THREE trees inside one load window:

| tree | rate |
|---|---|
| branch (wave tip + this close's edits) | **2/10 failed** |
| wave tip `014f695fc` (no close edits) | **1/10 failed** |
| wave start `83e17323e` (no wave at all) | **5/10 failed** |

The direction fully reversed and the *baseline* became the worst tree. The
failure itself is a Skills adaptive-reader-shell geometry assertion
(`AdaptiveReaderEffectiveLayout(… items_open=False …)`) in a pane this
wave's diff does not touch. **Zero real regressions across the whole wave-7
span.**

#### Probe run

Run on a quiet machine (load 1.88–2.10 throughout), as a genuine
same-machine BEFORE/AFTER pair, and the pair run TWICE with the tree order
swapped — §9's standing procedure since the wave-6 close.
`Helper_Scripts/library_click_probe.py` is byte-identical across the wave
(`git diff 83e17323e HEAD --` on it is empty).

**Round 1 — branch first, then baseline:**

| interaction | settle (ms) br / base | max gap (ms) br / base | recompose | full-update | mounts br / base | nodes br / base |
|---|---|---|---|---|---|---|
| media (switch-in) | 463 / 449 | 127 / 128 | 0 / 0 | 2 / 2 | 177 / 177 | 119 / 119 |
| media (re-click same) | 299 / 295 | 51 / 51 | 0 / 0 | 2 / 2 | 89 / 85 | 119 / 119 |
| media (re-click same, 2nd) | 301 / 302 | 50 / 51 | 0 / 0 | 2 / 2 | 85 / 85 | 119 / 119 |
| notes (switch) | 338 / 339 | 120 / 133 | 0 / 0 | 1 / 1 | 114 / 114 | 114 / 114 |
| notes (re-click same) | 244 / 244 | 41 / 40 | 0 / 0 | 1 / 1 | 38 / 38 | 114 / 114 |
| media (switch-back) | 377 / 375 | 85 / 85 | 0 / 0 | 1 / 1 | 179 / 179 | 119 / 119 |
| notes (switch, 2nd) | 313 / 349 | 109 / 145 | 0 / 0 | 1 / 1 | 114 / 114 | 114 / 114 |
| media (switch-back, 2nd) | 404 / 371 | 124 / 83 | 0 / 0 | 1 / 1 | 179 / 179 | 119 / 119 |

**Round 2 — the SAME two probes with the tree order REVERSED:**

| interaction | settle (ms) base / br | max gap (ms) base / br |
|---|---|---|
| media (switch-in) | 458 / 464 | 127 / 129 |
| media (re-click same) | 294 / 293 | 38 / 51 |
| media (re-click same, 2nd) | 296 / 299 | 51 / 41 |
| notes (switch) | 336 / 328 | 118 / 129 |
| notes (re-click same) | 244 / 246 | 42 / 46 |
| media (switch-back) | 369 / 365 | 81 / 81 |
| notes (switch, 2nd) | 354 / 357 | 113 / 147 |
| media (switch-back, 2nd) | 365 / 368 | 81 / 83 |

**No directional shift in either round, and none between them** — unlike
wave-6, whose round 1 showed the branch slower on all sixteen wall-clock
measurements from a first-run warm-up artifact. The difference is
instructive rather than contradictory: this close's probe ran immediately
after ~90 single-node pytest invocations, so BOTH trees were already warm
when the first probe started. **The order swap remains mandatory precisely
because you cannot know in advance which of those two situations you are
in.**

The load-independent columns are the verdict and they are exact: `recompose`
is **0 on every row of all four runs**; `full-update` follows the identical
`2/2/2/1/1/1/1/1` pattern on both trees and matches every close back to
wave-2; and `nodes` is identical row-for-row between the trees (119 media /
114 notes), the same counts the wave-6 close established as already present
before this wave's first commit. `mounts` wobbles by 4 run-to-run *within*
each tree (85 vs 89 on the identical re-click rows, on both trees), which is
why those cells are not a difference.

Branch figures sit INSIDE wave-2 close's recorded band on every row (settle
244–464 against 264–485, with the low end FASTER than anything wave-2
recorded; max gap 41–129 against 54–195, again faster at the low end).

#### Lessons

1. **The wave's headline census finding is a shape that is invisible to
   every spelling the recipe had — and the census that should have caught
   it reported a confident ZERO.** Two of them, in fact: §3's new Form D
   (`self in <widget>.ancestors`, an `In`/`NotIn` comparison where the
   census looked for `Is`/`IsNot`) and §3's fifth census spelling (a name
   composed at runtime by an f-string, so it appears NOWHERE in the source).
   Both were found by running code, not by reading it: Form D by a battery
   that produced 19 failures against a 2-failure baseline, the fifth
   spelling by a deliberate `ast.JoinedStr` sweep run only because a
   four-month-old comment in `canvas_sync.py` predicted the shape. **The
   generalization: a census returning zero over a large candidate set is a
   claim about the CENSUS, not about the code. Before believing it, ask
   what shape of hit it structurally cannot represent** — and prefer the
   exhaustive form (every bare `self` `ast.Name` that is not an attribute
   receiver) over an enumeration of operators, because the enumeration is
   only ever as complete as the last incident.
2. **A wave close that re-derives per TASK sees a different history from
   one that re-derives per COMMIT, and only the second is true.** Both of
   this close's pin-trajectory corrections — the controller born at 4474
   rather than 4461, and the screen pin moving DOWN then back UP inside
   task 2 — are invisible in any task-level summary, because a task-level
   summary reports endpoints and both events are interior. Neither is
   consequential on its own; together they are the argument for the rule.
   **`git show <path>` at every commit in the span costs one script and
   ten seconds, and it is the only thing that can contradict a report.**
3. **The "fixture needs the nested state object to EXIST" hazard is not
   confined to the subsystem's own test files, and the census added for it
   still cannot see the worst case.** Task 3 added a census for fakes that
   ASSIGN a flat name post-construction (`test_review_set_walker.py`'s
   `_entry_fake`). This close's sweep found a fake in
   `test_library_skills_canvas.py` — a SKILLS file — that names no media
   field at all, assigns none, and breaks anyway, because a SHARED shell
   seam (`_arm_library_list_entry_focus`) writes one moved field and the
   test hands it an unbound `SimpleNamespace`. **The production method does
   the write; nothing static reaches that.** Enumerate the unbound-fake
   callers of every shared seam that touches a moved field, across ALL
   roots — or accept that only the sweep finds it, and READ THE TRACEBACKS
   rather than only the failure names.
4. **"Passes in isolation" needed a third level of rigour, and the third
   level REVERSED a conclusion the second level got wrong.** Wave-6 added
   the 10-run matched batch after a 6-of-6 clean baseline turned out to be
   4-of-10 red. Wave-7 task 3 added "run it ALONE and PAIR it" after a
   two-node selection's single pass was overturned by 5/5 red. This close
   added the third: **the two trees' runs must be INTERLEAVED, not
   back-to-back**, because a sequential 10-run batch still puts the trees
   in different load windows — measured, branch 5/10 vs baseline 2/10
   sequentially became branch 2/10 vs baseline 5/10 round-robin, with the
   baseline the worst tree. And a THIRD tree (the wave tip without the
   current task's own edits) is what separates "the wave did it" from "this
   task did it"; at ~5 s per isolated worktree it is not worth omitting.
5. **§3's isolated-baseline rule was under-specified in a way that
   silently voids a whole sweep: it never said which INTERPRETER.** This
   close built its first baseline with `uv venv --python 3.11` — the
   project floor, and the version CLAUDE.md's own setup snippet suggests —
   against a branch venv running 3.14.2, and both sweeps ran to completion
   looking plausible. The tell was legible only by luck (the
   baseline-unique failures were all PEP-701 f-string parametrizations of
   `test_python_floor_syntax.py`); a Library-shaped failure from the same
   cause would have carried no signature at all. A quieter sibling sat
   underneath it: a freshly-provisioned baseline venv is a package
   SUPERSET of a long-lived branch venv (106 vs 103 here), which produced a
   collection error on the BRANCH only. **Both are caught by three commands
   run BEFORE any count is read — `python -V` on each side and a diff of
   `uv pip list | awk '{print $1}' | sort`** — now written into §3. The
   general form is the one this recipe keeps relearning in new costumes:
   *an unexplained baseline-unique failure is worth an hour, and the cheap
   checks that prevent one are worth running first.*
6. **A pre-existing red is not fully triaged until you ask what it is
   BLOCKING.** Wave-6's lesson 4 made this point about a guard that raises
   during discovery. This close met the milder version:
   `test_library_honesty_accessibility.py::test_row_toggle_patcher_
   rebuilds_marker_label_both_directions` fails on its FIRST assertion, a
   label-truncation comparison, before the body under test matters — and
   it is the only real-row Pilot test that drives the media
   `_apply_library_row_toggle` path, i.e. the natural end-to-end coverage
   for the fifth-spelling fix, which consequently had to be guarded by a
   ~15-line screen double. Five waves had read that red as "pre-existing,
   not mine" and moved on, which is correct about ownership and useless
   about consequence. Filed as TASK-31880 — **closed 2026-09-08**: the
   assertion was stale (task-30043 renamed the labels), and behind it the
   test had been silently running on the recompose fallback since
   task-28007 added an in-place Analyze flip the harness could not satisfy.
7. **Two numbers can both be "36" and mean different things, and the
   program quoted them interchangeably for a whole series.** The media
   cleanup's CENSUS (files containing a moved field name at the wave-start
   tree) and its CHANGED set (files it actually edited) both number 36 —
   but their roots do not coincide: the census spans UI 31 / Library 1 /
   Architecture 1 / Live 1 with **zero in `Tests/Media`**, while the
   changed set spans UI 32 / Architecture 2 / Live 1 / Media 1 with **zero
   in `Tests/Library`**. The "five roots" this program quoted is their
   UNION and describes neither. **When two derived counts coincide, say
   which one each downstream fact belongs to before the coincidence hardens
   into a claim.**

## 23. The notes series, as landed — the eighth and FINAL extraction wave

Branch `refactor/library-decomp-wave8-notes`, wave start `889e12b86`. After
this series `LibraryScreen` is a shell plus shell-owned surfaces: **no
generated flat-state shim block remains in `library_screen.py` for any
subsystem**, and phase C (the resident-canvas click-freeze fix, this
program's founding motivation) begins as its own motivated series.

### Fields/methods moved, per task

| Task | What | Screen after |
|---|---|---|
| 1 | 100 of 105 notes-named `__init__` attributes → `LibraryNotesState` (3 WIRING instances and 2 BLOCKED fields stayed). FOUR prefix families — 73 `_library_notes_*`, 21 `_library_note_*`, 5 `_library_file_notes_*`, 1 bare `_selected_note_id` — resolved by one `notes_state_shim_attr()` | 35777 → 35621 lines, 1290 methods |
| 2 | 185 of 285 notes-named methods → `LibraryNotesController` (100 exclusions across 11 disjoint classes) | 35621/1290 → 32325/1284; controller born-governed at 5254 |
| 3 | Cleanup: 571 screen-side attribute retargets + 43 `getattr` receiver fixes + 4 dotted dispatch-dict values; 1,031 test attribute retargets across 26 files; shim block deleted; 26 delegators pruned; 11 dead imports removed | 32325/1284 → **32230/1258**; controller 5254 → 5276 |

### The cleanup's own census — SIX spellings, before and after

Over `tldw_chatbook/` + all of `Tests/` + `Docs/` + `backlog/` + `scripts/`
+ `Helper_Scripts/`, `ast`-based throughout (never substring or
regex-over-source: `_library_notes_filter` is a proper prefix of
`_library_notes_filter_records`, `_library_notes_filter_generation` and five
more, so a substring retarget corrupts names — the wave-7 lesson, and here
it has eight live instances rather than one).

| Spelling | 100 field names | 185 mover names | 100 exclusion names |
|---|---|---|---|
| attribute | 2,061 | 685 | 492 |
| `LibraryScreen.<name>` attribute (the SIXTH spelling) | 0 | **0** | 196 |
| bare quoted string | 73 | 194 | 79 |
| kwarg | 61 | 12 | 17 |
| `def` | 4 | 371 | 149 |
| bare `ast.Name` | 0 | 0 | 8 |
| runtime f-string | 3 | 1 | 1 |
| **total** | **2,202** | **1,263** | **942** |

The sixth spelling's row is the one worth reading: **zero movers are
referenced as an unbound `LibraryScreen.<name>`, and 196 exclusion
references are** — which is exactly the shape task 2's battery found the
hard way (`partial(LibraryScreen._restore_library_notes_browse_return_
receipt, self, …)`), reclassified as an exclusion, and which this census
re-confirms was the last of its kind in the cluster.

After the cleanup the field census is **467** hits, and the residue is fully
accounted for: 410 in `library_notes_controller.py` (its own permanent shim
loop, which is what keeps the 185 moved bodies byte-for-byte), 17 in
`Docs/superpowers/reviews/evidence/task-23019/task23019_scenarios.py` (a
frozen evidence script — the standing precedent that leaves the skills
series' own spelling there two waves on), 13 + 3 in
`library_media_controller.py` / `library_conversation_reader_controller.py`
(their own cross-subsystem accessor PROPERTY names, whose screen-side lambdas
were retargeted), 10 in `Research_Workspace_Modules/quick_notes_section.py`
(a FALSE POSITIVE — a different class's own `self._selected_note_id`; recipe
§18's "check the RECEIVER, not just the string"), 9 + 3 in the notes and
media wiring tests' literal pins, 1 in `canvas_sync.py` (the f-string leg,
now unreachable for notes), and 1 in `test_notes_sync_cutover.py` (the guard
task 4 files). **`library_screen.py` carries ZERO flat notes references in
any spelling.**

### The fifth spelling, in its first DUAL-RECEIVER form

Notes is the third and last kind to need `canvas_sync.py`'s dotted branch —
and the first where the dotted spelling has to resolve on TWO receivers.
`_apply_library_row_toggle` is only ever handed the SCREEN in production
(all four call sites are `library_screen.py` methods that stayed screen-
resident), but its sibling `_sync_library_canvas` is handed a bare
CONTROLLER `self` by 26 of the 185 movers (31 call sites), and its notes leg reads
`_library_notes_focus_intent_generation` off that receiver. So:

- the branch was added as `"_notes_state.row_selection" if kind == "notes"`,
  and `canvas_sync.py:456`'s `partial(getattr, screen, "_library_notes_focus_
  intent_generation")` became `partial(operator.attrgetter("_notes_state.
  focus_intent_generation"), screen)` — attrgetter re-reads BOTH hops per
  call, exactly as the `partial(getattr, …)` it replaces did;
- `LibraryNotesController` gained a `_notes_state` accessor property (the
  file's own existing `_media_state`/`_prompts_state` shape), so both dotted
  spellings resolve on either receiver. No moved body spells
  `self._notes_state`; the accessor exists solely for the shared dispatchers.

**The guard is parametrized over the receiver, and both legs are
mutation-verified** (`Tests/UI/test_library_selection_updates.py::test_notes_
row_toggle_resolves_the_dotted_state_path[screen|controller]`; the controller
leg subclasses the REAL `LibraryNotesController`, overriding only the three
framework-service properties a double cannot assign over, so the accessor
under test is the production one):

| Mutation | `[screen]` | `[controller]` | conversations/media precedents |
|---|---|---|---|
| notes branch reverted in `canvas_sync.py` | **FAILS** (`fallback recompose must not fire`) | passes — the controller's own shim loop still resolves the flat name | both stay GREEN |
| controller's `_notes_state` accessor removed | passes | **FAILS** (same fallback assertion) | both stay GREEN |

The second row is the finding: **a screen-only guard would have passed while
the controller receiver silently took the full-screen recompose fallback.**
Any future subsystem whose movers forward a bare `self` into a shared
dispatcher inherits this — census the RECEIVERS of the dispatcher, not just
the spelling.

### A live defect this census found in the MEDIA branch — FIXED at the wave close

Running the same receiver analysis over the sibling branch showed wave-7's
own dotted retarget was incomplete, and the failure mode was the silent one.
`canvas_sync.py:448` does `screen._media_state.selected_media_id =
media_state.selected_id` inside `_sync_library_canvas`'s media leg, and
`handle_library_media_select_all` / `handle_library_media_select_clear` in
`library_media_controller.py` (both movers, both reached from a real screen
delegator's `@on(Button.Pressed)`) call `_sync_library_canvas(self, "media")`
with a CONTROLLER `self` — the two calls were at `:2692` and `:2701` before
the fix, and are at `:2731`/`:2740` after it. `LibraryMediaController` had no
`_media_state` (only `_media_state_accessor`, assigned at `:691`; verified at
runtime, `hasattr(LibraryMediaController, "_media_state") is False` against
`True` for the notes controller), so that assignment raised `AttributeError`,
the dispatcher's own `except Exception` at `canvas_sync.py:725` swallowed it
into `logger.debug("Library media canvas sync failed.")` plus
`screen.refresh(recompose=True)`, and **every media "Select all"/"Clear"
press silently took the whole-screen recompose the Tier-1 design exists to
avoid** — no exception, no red test, live for two days.

*(All six line numbers above are stated against the tree they were measured
on, which is §24's rule and which this passage originally broke: it shipped
citing `:437` and `:710`, correct at the notes cleanup's PARENT and eleven
and fifteen lines stale on the tree the hand-off pointed the next task at.)*

Out of scope for a notes cleanup — a different subsystem's file, and a
behaviour fix rather than a mechanical retarget — so it was handed to the
wave close, which **FIXED it** rather than filing it, on the coordinator's
ruling that the program closes here and no later series would own it.
Commit `66e572868`, the wave's ONE deliberate behaviour change, in its own
clearly-labelled commit and deliberately given NO `.git-blame-ignore-revs`
entry (it is not a move). The remedy is symmetric with what the notes
controller already carried: one `_media_state` accessor property returning
`self._media_state_accessor()`, no moved body touched, plus a `[controller]`
leg on `test_media_row_toggle_resolves_the_dotted_state_path` parametrized
exactly like the notes guard. It shipped RED (`AttributeError: '_Controller'
object has no attribute '_media_state'` at `canvas_sync.py:240`, swallowed
into the `fallback recompose must not fire` assertion) and was
mutation-verified BOTH ways:

| Mutation | `[screen]` | `[controller]` |
|---|---|---|
| remove the `_media_state` accessor property | passes | **FAILS** |
| revert `canvas_sync.py`'s media branch to the computed flat name | **FAILS** | passes (the controller's shim loop still resolves the flat name) |
| neither | passes | passes |

`library_media_controller.py` re-pinned 4630 → 4669 in the same commit (§6),
the +39 being one property and its docstring. **The natural end-to-end
coverage for this — the one real-row Pilot test that drives
`_apply_library_row_toggle` — was TASK-31880's standing red** (closed
2026-09-08), which is why this fix, like wave 7's before it, had to be
guarded by a screen double.

### Delegator census — 159 KEEP, 26 PRUNED (14.05%)

`ast`-based over the roots above, excluding only the controller module, each
name's own delegator body, and the wiring test's own pin tuple; a `def` is
never counted as a caller. Then re-checked one by one with a broad `git grep`
over EVERY file type.

| Class | N |
|---|---|
| KEEP — §4 whitelist, unconditional (**70 `@on` + 4 `action_*`**) | **74** |
| KEEP — genuine external caller | **85** |
| PRUNE — zero references, not whitelisted | **26** |

`on_<message>` name-dispatched handlers: **0** — §4's third whitelist member
is inert for notes exactly as it was for media, and task 2 proved it in BOTH
directions (35 Message-typed decorators over 35 handler names, not one
`Message.handler_name` equal to its own method's name; and of the 113 distinct
`handler_name`s across `tldw_chatbook/Widgets/Library`, the only ones that ARE
`LibraryScreen` methods are 4 Textual builtins and the 7 prompts-owned ones).
`test_no_notes_handler_is_name_dispatched_by_textual` keeps it proven, so the
member has now been exercised with evidence twice and fired once (prompts).

Prune fraction **26/185 = 14.05%**, the second lowest of the program: export
4.55% < ingest 10.71% < **notes 14.05%** < media 15.71% < skills 18.60% <
collections 21.88% < prompts 28.06% < search+RAG 28.57% < conversations
29.51%. **Idempotence re-derived on the post-cleanup tree**: 159 survivors,
of which 74 are whitelist members and 85 have a genuine caller — zero further
would-prune names.

### Import verification — 11 dead, 1 saved

Derived as a DIFFERENCE (AST-unused at the wave start `889e12b86` vs. now),
never as an absolute unused list. **And derived twice**: a first pass that
treated any name appearing inside ANY string as "used" (a conservatism for
`TYPE_CHECKING` forward refs) returned 10 and MISSED two — `RowSelection`
(which task 1 had already predicted would go dead) and `FileSave`, both of
which survive only in long docstring prose. Re-run counting only
annotation-shaped strings (≤80 chars) it returns both. **The lesson: a
string-tolerant unused-import census is a lower bound; run the strict variant
too and adjudicate the difference by reading.**

The `_SURFACE` check by EXACT NAME against
`Tests/Architecture/test_library_support_layer_surface.py` saved **1 of 12**:
`LIBRARY_NOTE_CONTENT_MAX_CHARS`, which spells the subsystem word UPPERCASE —
the fourth consecutive series in which that check pays, and the third in which
the UPPERCASE spelling is what a lowercase grep would have missed. The
alias-scoped re-export grep (wave-7's added rule: search every alias tests
actually import the module AS — here `library_screen`, `library_screen_module`,
`library_module`, `screen_module`, derived by `ast`) returned **zero** live
consumers for the other 11, each of which was independently confirmed live
inside the controller by a per-name occurrence count.

### Test retarget — 26 files, THREE roots, and 12 fixture nestings

1,031 attribute retargets (`<recv>.<flat>` → `<recv>._notes_state.<field>`),
applied at `ast` attribute spans back-to-front, single-line only, the tool
reporting and refusing rather than guessing (**zero refusals**). 61 flat
kwargs became 12 nested `_notes_state=SimpleNamespace(...)` fixtures — 9
mechanical contiguous runs, 3 hand-reordered first because a non-field entry
sat inside the run (a WIRING attribute, a projection `@property` name, method
stand-ins and test-local counters), each with a one-line comment saying why
the moved kwarg is not a state field.

**SIX `_notes_state` seeds were needed for doubles that are not
`LibraryScreen`s, and only TWO were found by the census media's 19-test
incident taught.** The other two were found by paired baselines, and each
exposes a hole in that census:

1. It enumerates receiver NAMES, so a second class binding the same name in a
   different scope is invisible (`test_library_multiselect_notes.py` has TWO
   `App` stand-ins `_apply_library_row_toggle` is driven against; the second
   seeds at the call site rather than in `__init__`). **The count to trust is
   per binding SITE, not per name.**
2. It matches only the DOTTED shape `<recv>._notes_state.<field>`, so a
   **`getattr(<recv>._notes_state, "<field>", <default>)` RECEIVER is
   invisible** — the `_notes_state` node sits in a `Call`'s argument list, not
   as the value of an enclosing `Attribute`. This cleanup created 43 such
   receivers on the screen, and one of them
   (`_restore_library_media_from_trash`, stamping
   `_media_state.trash_focus_authority_generation` from the NOTES focus
   counter) is driven unbound with a MEDIA fake, which reds 3 tests.

**The census that finds all four, and the one to run:** for every screen
method whose body spells `self._<subsystem>_state` **in any form**, find every
unbound `<Screen>.<name>(<first-arg>, …)` call across `Tests/` and resolve the
first argument. Run over notes' 112 such methods it returns 25 (file,
receiver) pairs across 12 files — **including five files the cleanup never
edited**, each driving a retargeted screen method with a duck-typed fake.
**A cleanup PR's blast radius is not its changed-file set**: retargeting a
screen method's receiver reaches every test that calls that method unbound,
whichever subsystem the test belongs to. The generalized node-level form
(walk EVERY `<recv>._<subsystem>_state` `ast.Attribute`, whatever encloses it)
is the same shape §3's sixth spelling took, for the same reason.

**And fixing the first instance of a shape does not close the shape.** The
first media-trash seed fixed ONE of that file's three branch-unique names; the
other two needed their own fakes seeded, and only a SECOND paired round
established that. Re-pair after a fix round rather than assuming the class is
closed — the same discipline §3's amended-RED-tuple rule already applies to
counts.

Two string-spelling retargets carry the whole invariant of their guard:

- `Tests/UI/test_library_adaptive_reader_closeout.py`'s
  `DESTINATION_CONTRACT["notes"]` → `"_notes_state.reader_preferences"` /
  `"_notes_state.reader_layout"`. Notes is the EIGHTH and last destination to
  take the dotted form, so every entry in that contract is dotted now and the
  `operator.attrgetter` reads that made the passthrough possible are no
  longer load-bearing for any of them.
- `Tests/UI/test_screen_navigation.py::test_files_back_navigation_workspace_
  contract_matches_real_workspace` AST-walks four screen methods for
  attributes accessed on the workspace and matches the receiver by the
  literal string `"_library_file_notes_workspace"`. After the retarget the
  receiver is `self._notes_state.file_notes_workspace`, so the string became
  `"file_notes_workspace"`. Left alone the visitor matches nothing and the
  contract set goes EMPTY — a LOUD red, not a vacuous pass, which is why this
  belongs in the same commit rather than deferred.

### Modal inventory — 2 rows repointed, proven by construction

`Tests/UI/test_library_modal_dismissal.py` gained
`_OwnerScope(_NOTES_CONTROLLER_FILE, "LibraryNotesController")` FIRST (without
it a repointed edge is never discovered and the bidirectional assertion fails
the other way), then `_export_library_note` (`FileSave`) and
`handle_library_notes_lasting_folder_requested` (`FileOpen`) were repointed.
The other SIX notes rows stay on `LibraryScreen`: `_push_library_note_import_
picker`, `handle_library_notes_folder_{new,rename,move,remove}` and
`_choose_library_notes_placement_target` are all task-2 exclusions and are
still screen-resident. The file is still the TASK-31815 blocked guard (pre-RED
at discovery on the unrelated skills-era `_present_library_skills_import_
choice_if_needed` constructor), so the repoint was proven by CONSTRUCTION:
running the file's own `_discover_library_modal_edges` against the notes scope
alone returns **2 discovered, 2 declared, zero undeclared, zero missing,
exact match including each modal's concrete type**.

### Sweep evidence — the heaviest consumer, byte-for-byte identical

`test_library_shell.py -k "note"` (339 attribute retargets, the largest of any
test file) run paired against an isolated worktree at the task parent, `-n 8
--dist worksteal`, sequentially: **branch 171 failed / 83 passed (499.81s) vs.
parent 171 failed / 83 passed (499.26s)**, and the two failure NAME SETS are
identical — zero branch-unique, zero parent-unique. The 171-failure backdrop
is §7's file-descriptor-exhaustion cascade and is the SAME 171/83 the media
and notes controller PRs each measured for this file.

**The sharpest evidence lesson of this series, and it nearly went the other
way.** The 17-file batch measured branch 52 failed / 760 passed vs. parent
47 / 765 — **6 branch-unique and 1 parent-unique**, a bidirectional split
across exactly two files, both of which the cleanup had touched only once or
twice, and all seven names failure-path / stale-state / focus-survival tests.
Every surface feature said "xdist noise". Run through §7's THIRD level (each
node ALONE, n=3, trees INTERLEAVED) the seven split cleanly: four at 0/3 on
both trees (noise, as predicted) and **three at 3/3 on the branch against 0/3
at the parent — a real regression this cleanup introduced.** Had the batch
been dispositioned from its shape rather than from re-measurement, a
three-test regression would have shipped. **A bidirectional unique split is
not a disposition; it is a reason to run the third level.**

The three heaviest notes suites (`test_library_notes_folder_navigator.py`,
`test_library_multiselect_notes.py`, `test_library_notes_reader.py`; 419 of
the 1,031 retargets between them) paired the same way: **branch 15/146 vs.
parent 14/147, 14 shared, ONE branch-unique** — and that one was a REAL miss,
a third `_notes_state` seed for an `App` double the static receiver census had
under-counted, fixed with one line (10 passed afterwards). **The paired
baseline is what turned a silent census miss into a one-line fix**, which is
the argument for running it before believing a census rather than after.

**A batch-composition lesson worth recording, because it cost this task an
hour.** These suites' pre-existing failures are DOM-mount pollers that each
burn a **30-second timeout** before failing, so a batch's wall time is
dominated by its FAILURE count, not its test count: a 21-file single-process
batch reached 22% in 75 minutes. Recipe §7 already prescribes `-n 8 --dist
worksteal`; the lesson is that the prescription is not a nicety for large
batches — for a batch containing timeout-shaped pre-existing failures it is
what makes the batch finish at all.

### Field-name prose sweep

Tokenize-based (COMMENT and STRING tokens only) over the 100 deleted field
names AND the 26 pruned method names, across `tldw_chatbook/`, all of
`Tests/`, `Docs/`, `backlog/`, `scripts/` and `Helper_Scripts/`, plus a plain
line scan of `*.md`/`*.toml`/`*.tsv`/`*.txt`.

**462 raw prose occurrences across 112 files.** Narrowed by the recipe's own
±3-line screen-attribution filter to 87, and then by excluding frozen
historical records (`Docs/superpowers/{plans,specs,reviews}/`,
`backlog/tasks/`, `backlog/docs/test-health-baseline-*`,
`backlog/docs/lessons-*`, `.superpowers/`) to **9 candidates, every one
read**. Verdicts: **6 class-3 defects, all fixed and all line-neutral** — two
`library_conversation_reader_controller.py` docstring sites and one
`library_conversations_controller.py` site naming `_selected_note_id` /
`_library_notes_focus_intent_generation` as live screen fields (a DIFFERENT
subsystem's file, the class the prompts series' review found and the reason
this census is repo-wide), one `library_conversation_reader_controller.py`
accessor docstring, `library_notes_state.py`'s own "the state PR keeps …"
paragraph (past-tensed, and pointed at the controller's surviving copy), and
one `test_library_shell.py` cross-reference. The remaining 3 are class 1/2 and
were left: the successor comment in `library_screen.py`, and
`library_notes_state.py`'s two-line past-tense narrative of the cutover
guard's flipped red, which carries its own commit citation.

**A refinement to the census's own method:** the ±3-line filter alone gave 87
candidates, of which 78 were frozen-record noise — and a third of the raw 462
were FILENAME matches (`test_library_file_notes_workspace.py` contains the
field name `_library_file_notes_workspace`). Excluding frozen roots and
filename-shaped matches is what makes the read tractable at this subsystem's
scale; state both filters when quoting the count, because the raw number is a
property of the filter, not of the tree.

The wave close re-ran the same census over both name sets and fixed **eleven**
class-3 sites, only three of which were the cleanup's own forward-noted
survivors — see §3's prose-sweep subsection for the two shapes the ±3-line
filter cannot see and the one shape (a moved body's own comment, frozen by
the byte-for-byte canon) that must be LEFT.

### Wave-8 close

#### Pin trajectory — full wave-8 chain, re-derived per COMMIT

Read by `git show <commit>:<path>` at every commit in `889e12b86..HEAD` plus
the base itself, never carried over from a report. Both the screen row in
`test_screen_size_ratchet.py` and the `library_notes_controller.py` row in
`test_library_modules_size_ratchet.py`; the screen's method count is an
`ast` walk of the `LibraryScreen` class body, not `wc -l`. Oldest-first:

| Task | PR | Commit | Screen `_BUDGETS` after | Controller pin after |
|---|---|---|---|---|
| — | (wave-8 start) | `889e12b86` | 35777 / 1290 | — (file does not exist yet) |
| 1 | Notes state (GREEN — 100 of 105 attributes → `LibraryNotesState`) | `ec7318181` | 35621 / 1290 | — |
| 1 | (blame-ignore, no functional change) | `2641ff0a0` | 35621 / 1290 (unchanged) | — |
| 1 | Close — ledger + durable evidence | `915e76b71` | 35621 / 1290 (unchanged) | — |
| 2 | Notes controller (RED — full-cluster wiring pins only) | `afaf2320c` | 35621 / 1290 (unchanged) | — |
| 2 | Notes controller (GREEN, born-governed — 186 movers) | `9e13f0207` | **32286 / 1284** | **5232 (born)** |
| 2 | (blame-ignore, no functional change) | `a1bdd25a0` | 32286 / 1284 (unchanged) | 5232 (unchanged) |
| 2 | Fix round 1 — one mover REVERTED to the screen (185 movers); two path censuses retargeted | `a529dbd3e` | **32325 / 1284** | **5214** |
| 2 | (blame-ignore, no functional change) | `56999dbf6` | 32325 / 1284 (unchanged) | 5214 (unchanged) |
| 2 | `LibraryScreen.<x>` census-figure correction (doc-only) | `6f50060f7` | 32325 / 1284 (unchanged) | 5216 |
| 2 | Fix round 2 — review errata, comment growth (series complete) | `991758c1f` | 32325 / 1284 (unchanged) | **5254** |
| 2 | Close — ledger + one-line citation fix | `81bffe809` | 32325 / 1284 (unchanged) | 5254 (unchanged) |
| 3 | Notes cleanup (GREEN — shim deleted, 26 delegators pruned) | `3d670ee38` | **32230 / 1258** | **5276** |
| 3 | (blame-ignore, no functional change) | `d3528342c` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 3 | Fix round 1 — three `_notes_state` seeds (a REAL 3-test regression) | `9d8244c72` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 3 | (blame-ignore, no functional change) | `4aca7171a` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 3 | Review round — count and claim accuracy (series complete) | `652503886` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 3 | Close — ledger + durable evidence | `4ab86c34d` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 4 | **Media receiver defect — BEHAVIOUR FIX** (`library_media_controller.py` 4630 → **4669**) | `66e572868` | 32230 / 1258 (unchanged) | 5276 (unchanged) |
| 4 | Stale-prose sweep (comment-only, line-neutral) | `96409c16e` | **32230 / 1258 (wave-8 final)** | **5276 (wave-8 final)** |

Full chain, screen: `35777/1290 → 35621/1290 → 32286/1284 → 32325/1284 →
32230/1258` (final). Full chain, controller: born **5232** → `5214` →
`5216` → `5254` → `5276`.

**Two things only the per-COMMIT derivation shows, and neither is in any
report:**

1. **The controller was born at 5232, not 5216 and not 5254.** 5214 is the
   value after fix round 1 reverted a mover; 5216 after a two-line docstring
   correction; 5254 after fix round 2's comment growth. The birth commit
   `9e13f0207` reads 5232. This is the same correction the wave-7 close had
   to make for its own controller (born 4474, reported 4461) — the second
   consecutive wave in which a report's "born at" figure was a
   post-fix-round value.
2. **The screen pin went DOWN and back UP inside task 2**, exactly as it did
   in wave 7: the GREEN pinned 32286 and fix round 1 put 39 lines back by
   reverting `_restore_library_notes_browse_return_receipt` to the screen
   (§3's sixth spelling, found by the BATTERY). A task-level summary
   reporting only `35621 → 32325` is not wrong but hides the shape, and the
   shape is what a battery-found exclusion looks like in the ratchet.

**Net wave-8 shrink: 3,547 screen lines and 32 methods** — the SECOND
largest single-wave line reduction of the program, behind prompts' 3,819 and
ahead of media's 2,868, skills' 2,070, wave-2's 1,554 (two subsystems),
ingest's 1,480, conversations' 1,169 and search+RAG's 1,037. **The 32
methods are NOT 32 pruned delegators**: 26 are, and the other 6 are the
duplicate definitions the move collapsed (§25). This is the one measured
exception to "a pure move is net-zero on the method count" in the program's
history.

Task 4's own fresh `_measure()` calls — each ratchet file's own semantics —
give **32230 lines / 1258 methods** for the screen and **5276** for the
notes controller: exact matches to both recorded pins, zero drift, nothing
to lower. `library_media_controller.py` measured 4669 after this close's own
behaviour fix and was re-pinned in that same commit.

#### Verification battery (Task 4, this close)

All runs `-p no:randomly`, `.venv/bin/python -m pytest`, branch venv Python
**3.14.2**. Isolated baseline worktree at the wave start `889e12b86` with its
own `uv venv --python 3.14`: **interpreter parity proven** (3.14.2 both),
**package parity proven** (`uv pip list` name lists `diff`ed to identical,
106 rows), and the isolated venv verified to resolve its OWN tree.

| Check | Result |
|---|---|
| **10 guard suites** — 9 wiring (collections, conversations, export, ingest, media, notes, prompts, search+RAG, skills) + `test_library_support_layer_surface.py` — plus BOTH size ratchets, the recompose ratchet, `test_library_preimport_closure.py`, `test_ui_ready_module_census.py` and `test_library_selection_updates.py`, in ONE process | **145 passed / 6 failed**, 40.25s |
| the 6 | EXACTLY the documented standing reds: 2 × `chat_screen.py`, `library_media_browse_controller.py`'s 371-pin, `library_conversations_controller.py`'s slack mirror, the 66/63 recompose ratchet, and `test_tier1_toggle_falls_back_to_recompose_on_query_one_failure`. `library_screen.py` GREEN at 32230/1258, `library_notes_controller.py` GREEN at 5276, `library_media_controller.py` GREEN at 4669 |
| `test_library_screen_reuse.py` + `test_library_notes_characterization.py` + `test_library_modal_dismissal.py` + `test_library_inspection_admission.py` | **219 passed / 2 failed**, 146.59s — both TASK-31249's, and both re-confirmed by their exact failure text rather than by name: `AttributeError: 'LibraryScreen' object has no attribute '_unavailable_navigation'` at `library_screen.py:7867`, and `unresolved modal constructor … SkillImportChoiceModal(snapshot.candidates)` at `test_library_modal_dismissal.py:856` |
| **BOTH dual-receiver guards** | notes `[screen]`+`[controller]` and media `[screen]`+`[controller]` all pass; the media pair was mutation-verified both ways at this close (§23) |
| `./scripts/preflight.sh` | **all derived-artifact checks passed** — including "No duplicate task IDs across 3438 task files", which is what certifies this close's own two filings |
| fresh `_measure()` | screen **(32230, 1258)** vs pin `(LibraryScreen, 32230, 1258)`; notes controller **5276** vs 5276; media controller **4669** vs 4669. Exact matches, zero drift, nothing to lower |

**Documented reds only.** Every failure was checked against §7 BY NAME
before being called anything, per the meta-lesson this wave earned twice.

#### Full paired xdist sweep — §7's net, whole-wave span

`Tests/UI -k "library" -p no:randomly -q -n 8 --dist worksteal`, identical
command on both trees, run SEQUENTIALLY (branch first, then the isolated
worktree at `889e12b86`).

| | failed | passed | wall |
|---|---|---|---|
| branch | **397** | 4381 | 1460.60s (24:20) |
| isolated parent `889e12b86` | **397** | 4375 | 1529.22s (25:29) |

**393 shared, 4 branch-unique, 4 parent-unique** — a bidirectional split,
which under this recipe's own new rung is *not* a disposition. All eight
were run through the third level (each node ALONE, trees INTERLEAVED inside
one load window), n=3 first and n=10 for the three timing-shaped ones:

| Node | branch | parent | verdict |
|---|---|---|---|
| `test_screen_navigation.py::test_search_route_round_trips_to_the_library_rag_row` | **3/3** | **3/3** | deterministic on BOTH — a member of §7's documented 32-name `test_screen_navigation.py` regression |
| `test_screen_navigation.py::test_search_all_palette_command_lands_on_library_with_honest_toast` (parent-unique) | **3/3** | **3/3** | same file, same standing regression |
| `test_audio_cpp_model_library_handoff.py::…reveals_slow_load_once_and_keeps_error_retry` | 3/10 | **7/10** | flaky on both; the PARENT is the worse tree |
| `test_library_media_reader_traversal_t22207.py::test_focus_traversal_builds_zero_bodies_for_pass_through_rows` | 4/10 | **6/10** | flaky on both; parent worse |
| `test_library_media_reader_traversal_t22207.py::test_loading_banner_paints_in_place_without_body_rebuild` (parent-unique) | 3/10 | **4/10** | flaky on both; parent worse |
| `test_library_media_reader_flow.py::test_filter_uses_authoritative_search_and_restores_page_three_anchor` | 0/3 | 0/3 | xdist noise |
| `test_library_multiselect_conversations.py::…toggles_it_in_select_mode` (parent-unique) | 0/3 | 0/3 | xdist noise |
| `test_library_prompts_canvas.py::…undo_refreshes_applied_page_and_preserves_basket` (parent-unique) | 0/3 | 0/3 | xdist noise |

**Zero real regressions.** Two things are worth carrying forward. First, the
two 3/3-on-both `test_screen_navigation.py` names are a clean illustration
of the backdrop-absorption warning above: they belong to a documented
32-name standing regression, and xdist happened to scatter one into the
branch's run and one into the parent's, manufacturing a bidirectional split
out of a shared backdrop. Second, **every one of the three timing-shaped
names is worse at the PARENT** — which is the outcome the interleaved
third level exists to make visible and which a back-to-back batch reliably
gets backwards.

229 of the branch's 397 failures are `test_library_shell.py`, the
~226–230-red whole-file backdrop TASK-31249 records as an environment fact
for this machine.

#### Probe run — the LAST pre-phase-C baseline, and a methodology defect it exposed

`Helper_Scripts/library_click_probe.py` is byte-identical across the wave
(`git diff 889e12b86 HEAD --` on it is empty). This close ran **118 probe
invocations across five trees**, and the reason it took five is the finding.

**Round 1/2, §9's standing order-swapped pair, showed the branch slower on
15 of 16 wall-clock measurements.** An interleaved n=6 pair narrowed it to
ONE row — `media (switch-in)`, +21 ms median, branch slower in 6/6 — with
every load-independent column identical. Adding the wave TIP as a third tree
(§7's technique, applied to the probe rather than to a test) put the tip
*below* the parent, i.e. the effect was not monotonic in commit order.
Bisecting onto this close's own two commits localised the entire delta to
the step between the behaviour fix and HEAD — **a step whose whole diff is
twelve comment lines and two backlog files.** Rotating the run order within
each round did not move it either (branch last: still +23).

**The remaining variable was the checkout LOCATION, and it was the whole
effect.** §3 puts the isolated baseline at a scratch path; the branch is the
working worktree under the user's home directory. Every probe pair this
program has ever run therefore compared two different checkout LOCATIONS.
(It does **not** compare two filesystems: `~/Documents/...` and
`/private/tmp/...` are the same APFS volume — `/dev/disk3s5` on
`/System/Volumes/Data`, identical `stat -f %d`. The close first labelled it
"two filesystems"; the label failed its spot-check at the final review and
was corrected here. See the erratum in §9 for the candidate mechanisms and
for the one already eliminated.) Checking
the IDENTICAL HEAD source out into a scratch worktree
(`git worktree add --detach <scratch> HEAD`, `diff -r` against the working
tree empty) and re-running the same interleaved batch:

| same source, two locations | `media (switch-in)` median | vs parent |
|---|---|---|
| HEAD in the working worktree (`~/Documents/...`) | 500 ms [482–702] | **+23** |
| HEAD in a scratch worktree (`/private/tmp/...`) | 470 ms [428–490] | **−6** |
| wave-start parent, scratch worktree | 476 ms [471–505] | — |

Identical bytes, a 30 ms median swing and a visibly dirtier distribution
(max 702 vs 490) purely from where the tree sits. **The order swap protects
against warm-up; nothing protected against location.** Wave-6's "branch
slower on all sixteen measurements", read then as a first-run artifact, is
equally consistent with this.

**The rule §9 now carries: probe the BRANCH from a scratch worktree too, so
both sides sit at the same kind of checkout location.** It costs one `git worktree add
--detach <scratch> HEAD` plus a `uv venv` (~5 s) and it is the only thing
that makes the wall-clock columns comparable at all.

**The valid pair, same checkout location, n=10 interleaved** (branch = HEAD at a
scratch path; base = `889e12b86` at a scratch path), medians:

| interaction | settle br / base | max gap br / base | recompose | full-update | mounts br / base | nodes |
|---|---|---|---|---|---|---|
| media (switch-in) | 470 / 476 | 134 / 124 | 0 / 0 | 2 / 2 | 177–179 / 177 | 119 / 119 |
| media (re-click same) | 303 / 308 | 46 / 46 | 0 / 0 | 2 / 2 | 85–89 / 85–89 | 119 / 119 |
| media (re-click same, 2nd) | 302 / 304 | 46 / 47 | 0 / 0 | 2 / 2 | 85–89 / 85–89 | 119 / 119 |
| notes (switch) | 350 / 355 | 128 / 132 | 0 / 0 | 2 / 2 | 114 / 114 | 114 / 114 |
| notes (re-click same) | 258 / 258 | 42 / 43 | 0 / 0 | 1 / 1 | 38 / 38 | 114 / 114 |
| media (switch-back) | 384 / 388 | 89 / 91 | 0 / 0 | 1 / 1 | 175–179 / 175–179 | 119 / 119 |
| notes (switch, 2nd) | 368 / 374 | 157 / 160 | 0 / 0 | 2 / 2 | 114 / 114 | 114 / 114 |
| media (switch-back, 2nd) | 384 / 390 | 84 / 84 | 0 / 0 | 1 / 1 | 175–179 / 175–179 | 119 / 119 |

**The branch is equal or FASTER on all eight rows.** The load-independent
columns are the verdict and they are exact: `recompose` is **0 on every row
of all 118 runs across all five trees**; `full-update` follows the identical
`2/2/2/2/1/1/2/1` pattern on every tree; `nodes` is identical row-for-row
(119 media / 114 notes); and the `mounts` value SETS are identical, wobbling
by 2–4 within each tree exactly as prior closes recorded.

*(The `full-update` pattern is `2/2/2/2/1/1/2/1`, where waves 2–7 recorded
`2/2/2/1/1/1/1/1`: the two notes-switch rows moved from 1 to 2. That change
is present at `889e12b86` as well as on the branch, i.e. it landed in dev's
churn between the wave-7 close and the wave-8 start, not in this wave.
Recorded rather than smoothed over, because the next close will otherwise
re-derive it as new.)*

Load averages: 3.51–7.41 throughout, recorded per round. Machine quieter at
the end than at the start, which is why absolute medians here sit below
§22's.

#### Lessons

1. **A bidirectional unique split is not a disposition — it is a reason to
   run the third level.** Wave-8 task 3's cleanup measured 6 branch-unique
   and 1 parent-unique across two files it had barely touched, every surface
   feature saying "xdist noise"; three of the seven were a deterministic
   3/3-vs-0/3 regression. The folklore ("a real regression can only point one
   way") is wrong because a real regression normally lands INSIDE a noisy
   batch. Folded into §7 as the ladder's fourth rung.
2. **The probe's wall-clock columns are sensitive to the checkout's
   LOCATION, and this program has been comparing two of them for eight
   waves.** (Written first as "FILESYSTEM"; corrected at the reconciliation
   merge — both paths are the same APFS volume. The phenomenon and the rule
   are unchanged, the mechanism is unidentified, and §9 carries the erratum
   with the candidates. Recorded rather than quietly fixed, because §24 item
   3 is this section's own rule: a wrong reason is worse than a thin one.)
   Identical HEAD source measured +23 ms in the working worktree and
   −6 ms in a scratch worktree against the same baseline. Five trees and 118
   probe runs to establish it, because each cheaper explanation — warm-up,
   run order, the wave's own moves, this close's own commits — had to be
   eliminated by measurement rather than by argument. §9 now requires
   probing the branch from a scratch worktree too.
3. **Census a shared dispatcher's RECEIVERS, not just its spellings.** The
   media defect this close fixed had been live for two days behind an
   `except Exception`, and the census that found it was a question nobody had
   asked of `canvas_sync.py`: *which objects reach this leg?* §3 carries the
   resolution table, and TASK-32089 carries the standing guard (filed as 32041, then 32047 —
   TASK-32041; renumbered at the reconciliation merge — `dev` had minted its
   own 32041 in the interim).
4. **A `file:line` is a number and nothing in the battery reads one.** Four
   citation defects in one wave, one of them inside the review round convened
   to fix citation defects. §24 is the ledger.
5. **"A pure move is net-zero on the method count" is false when a method is
   defined twice.** Wave 8's move took the screen 1290 → 1284 while pruning
   nothing; the DISTINCT-name count (1277) is the invariant that actually
   held. Seven duplicated names still sit on `LibraryScreen`.
6. **The wave-close prose sweep keeps earning its place.** Eleven class-3
   defects, only three of them known — the fourth consecutive wave in which
   the close finds stale prose in files no task's ruled scope covered, and
   the first to find the state module cross-referencing its own sibling
   fields by their pre-move spellings.

## 24. Evidence discipline — the citation-accuracy ledger

§6 already says a NUMBER has copies and every copy must be re-derived. This
section says the thing §6 leaves implicit and which wave 8 paid for four
times in one wave:

> **A `file:line` reference is a number.** A line range is two numbers. They
> decay exactly like a count decays, they are copied forward exactly like a
> count is copied forward, and — unlike a count — **nothing in the battery
> ever reads one**, so a wrong one survives every green run and is
> discovered only when a human opens the file.

Three rules, each earned:

1. **Derive a citation from the tree you are shipping against, and say which
   tree that is.** A citation is a fact about one revision. Wave-8 task 3's
   hand-off to this close cited `canvas_sync.py:437` (the media assignment)
   and `:710` (the swallowing `except`). Both were correct — at the task's
   PARENT. On the tree the hand-off pointed the next task at, its own
   cleanup had added eleven lines above them and they are `:448` and `:725`.
   Nothing was wrong when written; everything was wrong when read. **A
   hand-off citation must be measured on the tree the receiver will open.**
2. **Re-measure a range, do not adjust it.** Task 2's close shipped a
   one-line fix for `test_library_shell.py:17651-17655` → `:17652-17656`, an
   off-by-one at both ends, found by re-reading rather than by any check.
   This close's own brief repeated the shape: it cited the notes
   controller's `_notes_state` accessor at `library_notes_controller.py:
   956-976`; the property spans **957–977** (decorator 957, `def` 958,
   `end_lineno` 977). An `ast` node knows its own `lineno`/`end_lineno` —
   ask it, and quote what it says.
3. **A citation used as a REASON is load-bearing, and a wrong reason is
   worse than a thin one.** Wave-8 task 2 justified a callback-identity
   exclusion on `test_screen_navigation.py:3225` comparing against a
   controller-bound method. Re-read, the callback captured at that site is a
   CLOSURE defined inside the method (`finish_list_projection`), which no
   move can rebind — and the test is red at the parent regardless. The
   exclusion was right and survived on §3's conservative opening rule; the
   Form-E *mechanism* was withdrawn. Had nobody re-read it, the next series
   would have inherited a bypass shape that does not exist.

**The third strike is the one worth remembering, because of where it
happened.** Wave-8 task 3's review round was convened explicitly to fix
count and claim accuracy across the notes cleanup — and inside that round,
the statement that `library_conversation_reader_controller.py` declares
`_library_notes_source` was itself wrong. Measured by an `ast` sweep of both
class bodies against the 100-name set, that controller's only such property
is `_library_notes_focus_intent_generation`, which *duplicates* the media
controller's rather than adding a third name. The aggregate (4 `def` sites)
was right; the attribution was not. **An accuracy round is not
self-verifying: it needs the same instrument as the work it is correcting,
pointed at its own output.**

The cheap discipline that catches all four: before shipping any prose that
contains a colon followed by digits, re-open the file at that line and read
it. It costs seconds, it is the only check there is, and every one of these
four survived a full green battery.

## 25. Program close — eight waves, nine subsystems, and the phase-C handoff

The Library decomposition program is complete. `LibraryScreen` is a shell
plus shell-owned surfaces: **no generated flat-state shim block remains in
`library_screen.py` for any subsystem.** Phase C — region ownership, the
resident-canvas click-freeze fix that motivated the whole program — begins
as its own motivated series, per subsystem, and is out of scope for the
pure-move recipe above.

### The eight-wave trajectory, measured

**Every cell below was re-measured at the close** by `git show
<commit>:tldw_chatbook/UI/Screens/library_screen.py` piped through an `ast`
walk of the `LibraryScreen` class body — the ratchet's own semantics, not
`wc -l`, and not carried over from any report. All sixteen boundary
measurements agree with the `_BUDGETS` row recorded at that commit.

| Wave | Subsystem(s) | Start (commit) | Final (commit) | Screen delta |
|---|---|---|---|---|
| 1 | conversations (exemplar) | 45134 / 1300 (`49733bda7`) | 43965 / 1282 (`847cdde7f`) | **−1,169 / −18** |
| 2 | export + collections | 43965 / 1282 (`2b20ebbb9`) | 42411 / 1267 (`39a976321`) | **−1,554 / −15** |
| 3 | search + RAG | 43977 / 1316 (`315cd4c3c`) | 42940 / 1304 (`5ee7b60b9`) | **−1,037 / −12** |
| 4 | skills | 43225 / 1311 (`2372ea764`) | 41155 / 1295 (`f42f75d98`) | **−2,070 / −16** |
| 5 | ingest | 41574 / 1302 (`9e62dd8f7`) | 40094 / 1296 (`5b9c7bdf4`) | **−1,480 / −6** |
| 6 | prompts | 41393 / 1321 (`e5e03846a`) | 37574 / 1282 (`33cffc4a4`) | **−3,819 / −39** |
| 7 | media | 37537 / 1282 (`83e17323e`) | 34669 / 1260 (`014f695fc`) | **−2,868 / −22** |
| 8 | notes | 35777 / 1290 (`889e12b86`) | **32230 / 1258** (`841261666`) | **−3,547 / −32** |

**The eight waves' own PRs removed 17,544 lines and 160 `FunctionDef`s.**
The screen went 45,134 → 32,230, a net of −12,904 — and the 4,640-line gap
between those two figures is the fact this table exists to make visible:

> **Dev put 4,640 lines and 118 methods back into `library_screen.py`
> BETWEEN the waves.** There are **seven** inter-wave gaps and they are
> **five positive, one ZERO, one negative**: `0` (wave 1 → 2), +1,566,
> +285, +419, +1,299, −37 (wave 6 → 7), +1,108. The
> arithmetic closes exactly: 45,134 − 17,544 + 4,640 = 32,230, and
> 1,300 − 160 + 118 = 1,258.
>
> *Footnote on the zero-width window.* Wave 1 ended at `847cdde7f` and
> wave 2 started at `2b20ebbb9`, both **43965 / 1282** — the only gap in
> which dev landed nothing that touched `LibraryScreen`. It is not a
> measurement artifact and it is not evidence against the give-back; it is
> one narrow window. Called out because this line first read "every gap is
> positive except one" and listed only six values — the zero was silently
> absorbed into the positives. On the METHOD side there are **two** zeros
> (`0, +49, +7, +7, +25, 0, +30`): wave 6 → 7 is flat in methods while
> −37 in lines, i.e. that window was pure body churn inside existing
> methods. Corrected at the reconciliation merge; every one of the sixteen
> boundary cells above re-reproduced to the digit at the same time, so
> only the classification was ever wrong.

That is a **26.4% give-back** (4,640 / 17,544) against the program's own
extraction, landed by ordinary feature work in the windows between waves,
and it is the strongest available argument for the ratchet itself: the
screen was never going to stay smaller merely because it had been made
smaller. The ratchet is what turns each wave's reduction into a floor
instead of a dip. Against the design spec's own
2026-09-01 measurement (**46,109 lines / 1,270 `ast` methods**, taken before
the foundation PRs), the program's net is **−13,879 lines, −30.1%**.

**The 160 methods are 154 pruned dead delegators plus SIX collapsed
duplicate definitions**, and the six are the one measured exception to a
rule this recipe stated eight times. Every prior series wrote "a pure move
is net-zero on the method count: N bodies out, N one-line delegators in."
Wave 8's move commit took the screen 1290 → **1284** without pruning
anything, because six notes methods were defined TWICE, byte-identically, in
the class body, and one delegator replaced both copies of each. Measured by
`ast` at the two commits either side of the move:

| | `FunctionDef`s | distinct names | duplicated names |
|---|---|---|---|
| before (`915e76b71`) | 1290 | **1277** | 13 |
| after (`9e13f0207`) | 1284 | **1277** | 7 |

The distinct count is identical on both sides — which is the real invariant a
pure move preserves, and the one to assert. The six that collapsed are
`_library_notes_work_session_reader_width`,
`_dispatch_library_notes_work_session`, `_library_notes_work_first_
preferences`, `_set_library_notes_source`,
`_dispatch_database_note_identity_cleared` and
`_activate_database_note_work_session`. **Seven duplicated names survive on
the screen today** (six skills-import properties plus
`_seed_local_source_snapshot_from_cache`), so this is not a notes-specific
accident and the next reader of that file should expect it.

**Before writing "the method count is unchanged", run
`Counter(m.name for m in class_body)`** — and prefer the DISTINCT-name count
as the pure-move invariant, since it is the one that survives a duplicated
definition. If any mover is duplicated, state the collapse in the same
breath as the count.

### The landed architecture

| | Count | Lines (measured at this close) |
|---|---|---|
| State dataclasses (`library_*_state.py`) | **9** | 2,698 |
| Controllers created by the program | **10** | 28,329 |

Nine subsystems across eight waves — wave 2 landed export and collections
together, and the conversations exemplar is the only subsystem that split
into TWO controllers (reader + browse), a decision every later wave
re-derived by connected components and every later wave declined.

(Twenty `*_controller.py` files exist under `Library_Modules/`; the other
ten are dev-owned and predate or run alongside this program. Membership was
derived from each file's `git log --diff-filter=A` creation commit, not from
its name — `library_collections_capture_controller.py` and
`library_media_browse_controller.py` read like program output and are not.)

| Subsystem | State | Fields | Controller(s) | Movers | Pruned |
|---|---|---|---|---|---|
| conversations | `LibraryConversationsState` | 28 | `LibraryConversationReaderController` (943) + `LibraryConversationsController` (1,686) | 61 | 18 (29.51%) |
| export | `LibraryExportState` | 13 | `LibraryExportController` (1,307) | 22 | 1 (4.55%) |
| collections | `LibraryCollectionsState` | 26 | `LibraryCollectionsController` (1,689) | 64 | 14 (21.88%) |
| search + RAG | `LibraryRagSearchState` | 20 | `LibraryRagSearchController` (1,898) | 42 | 12 (28.57%) |
| skills | `LibrarySkillsState` | 36 | `LibrarySkillsController` (3,142) | 86 | 16 (18.60%) |
| ingest | `LibraryIngestState` | 20 | `LibraryIngestController` (2,721) | 56 | 6 (10.71%) |
| prompts | `LibraryPromptsState` | 43 | `LibraryPromptsController` (4,998) | 139 | 39 (28.06%) |
| media | `LibraryMediaState` | 82 | `LibraryMediaController` (4,669) | 140 | 22 (15.71%) |
| notes | `LibraryNotesState` | 100 | `LibraryNotesController` (5,276) | 185 | 26 (14.05%) |
| **total** | | **368** | | **795** | **154** |

**368 fields and 795 method bodies moved, byte-for-byte**, every controller
born governed by `test_library_modules_size_ratchet.py`'s glob (§17) and
every move commit recorded in `.git-blame-ignore-revs` (§10).

*(Line counts above are MEASURED at this close, not read off `_BUDGETS` —
and one of the ten disagrees with its pin: `library_conversations_
controller.py` measures 1,686 against a 1,738 row, which is §7's documented
dev-side slack red, dev's shrink to lower rather than this program's. Quoting
the pin would have inflated the total by 52 lines and hidden a known open
item, which is §24's point about a number's copies.)*

### The reusable artifacts

Three catalogues in this document outlived the program that produced them,
and they are what a future decomposition should read first:

1. **§3's six census spellings**, in the order they were earned: the direct
   attribute; the fully-qualified string; the two-argument
   `monkeypatch.setattr`; the bare quoted string anywhere in the file; the
   COMPUTED name (`ast.JoinedStr`) in a shared dispatcher — plus its
   RECEIVER dimension, which is the sixth thing a census must ask and the
   only one that has produced a live production defect twice; and the
   unbound `LibraryScreen.<name>` `ast.Attribute` inside any enclosing
   expression. Plus the two receiver-census HOLES (per-name instead of
   per-binding-SITE; the `getattr` receiver a dotted census scores zero) and
   the ten-spelling thread hand-off set. **Every one of these was earned by
   a defect, and five of the six were invisible to the census that preceded
   them.**
2. **§3's bypass-shape catalogue** — the eight test shapes that make a
   method un-movable (unbound-fake-`self`, instance-attribute monkeypatch,
   class monkeypatch, module-globals coupling, screen identity including its
   `ancestors` MEMBERSHIP form, `inspect.getsource` source-census,
   `object.__new__` bypassed construction, callback identity) plus §4's
   three-member delegator-prune whitelist (`@on`, `action_*`,
   `on_<Message>` name dispatch). Across the program these accounted for
   **the overwhelming majority of every exclusion set**, and media's 111
   exclusions — 44% of its cluster, the program's high-water mark — were 89
   fixture shapes against 9 genuine couplings. **Exclusion rate measures
   TEST DEBT, not entanglement**, which is the single most useful thing this
   program learned about estimating a subsystem.
3. **§7's disposition ladder**, now complete in four rungs: "passes in
   isolation" is not a disposition; n>1 and paired against the parent; the
   two trees INTERLEAVED, not back-to-back; and a bidirectional unique split
   is not a disposition either. Each rung was added because the previous one
   returned a confidently wrong answer, and the fourth caught a real
   three-test regression eight commits before the program closed.

### Phase-C handoff

Phase C moves canvas-origin `@on` handlers and state INTO the already-mounted
canvas widgets. It is explicitly behaviour-changing, it is gated per
subsystem on that subsystem's phase-A series being fully landed (all nine
now are), and its first motivated candidates remain **media and notes**.

**1. The probe baseline, and it is the last pre-phase-C measurement.**
`Helper_Scripts/library_click_probe.py` (§9) is the acceptance instrument
for the click-freeze fix. The numbers phase C will be measured against, from
§23's same-checkout-location n=10 interleaved pair on a quiet machine (load
3.5–4.8), median settle / max gap in ms:

| interaction | settle | max gap | recompose † | full-update | mounts | nodes |
|---|---|---|---|---|---|---|
| media (switch-in) | 470 | 134 | **0 †** | 2 | 177–179 | 119 |
| media (re-click same) | 303 | 46 | **0** | 2 | 85–89 | 119 |
| media (re-click same, 2nd) | 302 | 46 | **0** | 2 | 85–89 | 119 |
| notes (switch) | 350 | 128 | **0 †** | 2 | 114 | 114 |
| notes (re-click same) | 258 | 42 | **0** | 1 | 38 | 114 |
| media (switch-back) | 384 | 89 | **0 †** | 1 | 175–179 | 119 |
| notes (switch, 2nd) | 368 | 157 | **0 †** | 2 | 114 | 114 |
| media (switch-back, 2nd) | 384 | 84 | **0 †** | 1 | 175–179 | 119 |

> **† Instrument correction — the `recompose` column is INSTRUMENT-BLIND on
> the rail-switch rows, landed by phase-C task 1 (`library_click_probe.py`)
> and confirmed three ways by that task's review; do NOT read `recompose 0`
> as a verdict for the four switch rows daggered above.** The freeze rows
> (media switch-in, notes switch, media switch-back, notes switch-2nd) each
> run **exactly one whole-screen `Widget.recompose()`** — this table's `0`
> was a blind spot, not a finding. The three confirmations: (1) the click
> probe's recompose counter hooks `refresh(recompose=True)`, but
> `LibraryScreen` awaits `Widget.recompose()` DIRECTLY on the rail-switch
> path (`_select_library_rail_row_after_source_admission`, the `if not
> replaced:` arm), which bypasses `refresh` entirely, so the hook cannot
> fire there; (2) the sibling column the click probe also prints, `removes`,
> hooks `App._unregister`, which has **zero callers anywhere in Textual
> 8.2.8** (prune finalises in `Widget._message_loop_exit`), so it could
> never fire on ANY path — a counter that has never been non-zero has never
> been tested; (3) the truth-measuring instrument
> (`Helper_Scripts/library_switch_teardown_probe.py`, which counts BOTH
> `Widget.recompose()` and `refresh(recompose=True)` and hooks
> `_message_loop_exit` for unmounts) reads **1 whole-screen recompose** on
> exactly the four switch rows, reproduced base-vs-HEAD by phase-C task 4's
> definitive probe (§26). The `full-update`, `nodes` and `mounts` columns
> are sound; the annotation is scoped to `recompose` on the switch path.
> Not rewritten in place — annotated — so this baseline stays comparable and
> the blind spot stays visible.

Overall band across both trees: **settle 243–494 ms, max gap 37–179 ms.**
Read the load-INDEPENDENT columns as the verdict (`full-update`,
`nodes`, `mounts`; and `recompose` **only off the switch path** — see the
`†` correction above) and the wall-clock columns as context.
Run the pair TWICE with the tree order swapped — and **check out the branch
into a scratch worktree so both sides sit at the same kind of location**, which
§9 now requires and which this close had to discover the hard way: without
it, the wall-clock columns carry a ~30 ms location artifact that looks
exactly like a regression.

**2. The mount storm is the target, and the probe already measures it.**
Every recorded probe run across four waves shows the same shape: a single
rail-mode switch mounts **114 widgets for notes and 177–179 for media**,
against a steady-state node count of 114 / 119. A re-click of the SAME
already-selected row still mounts 38 (notes) or 85–89 (media). Those mounts
are the freeze — the whole-canvas remove/remount phase C exists to replace
with in-place `sync_state`. The counts are load-independent and identical
row-for-row between trees, which is what makes them a usable acceptance
target rather than a timing anecdote: **phase C's success condition is that
the re-click rows go to ~0 mounts with `recompose` still 0.**

> **Correction (phase-C task 1, carried by task 4):** the mount half of that
> success condition held and was the right target; the "`recompose` still 0"
> half was written on the instrument-blind column corrected above (`†`). What
> phase C actually had to eliminate was the **one whole-screen
> `Widget.recompose()` per switch** that this baseline could not see — and it
> did: §26's graduation record shows that recompose driven to a genuine,
> instrument-verified **0** on both switch arms. State the condition as "0
> whole-screen recomposes, measured by an instrument that hooks
> `Widget.recompose()` directly", not "recompose column still 0".

**3. The coverage gate is TASK-31880, and it must be closed FIRST.**
*(Closed 2026-09-08 — phase C's opening move; the paragraph below is the
handoff as written, kept for the reasoning. Verdict: stale assertion, plus a
harness gap that had rerouted the test onto the recompose fallback since
2026-09-04. §7's entry is retired.)*
`Tests/UI/test_library_honesty_accessibility.py::test_row_toggle_patcher_
rebuilds_marker_label_both_directions` is the only real-row Pilot test that
drives the `_apply_library_row_toggle` path end to end, and it has been red
on both trees since wave 6, failing on a label-truncation assertion BEFORE
the body under test matters. Two waves have now had to guard a
targeted-sync fix with a hand-built screen double instead — wave 7 for the
fifth spelling, wave 8 for its receiver dimension — and the receiver defect
the double eventually caught had already been LIVE in production for two
days. Phase C changes exactly this path, in the widgets, for real. **Going
in with the only real-row coverage red is how a silent recompose ships
again.**

**4. `canvas_sync.py` is phase C's first surface, and it is where this
program's last two defects lived.** Both dispatchers (`_apply_library_row_
toggle`, `_sync_library_canvas`) are shared across every kind, both resolve
attribute names their source never spells, both swallow every failure into
`screen.refresh(recompose=True)`, and both are handed a SCREEN by some
callers and a CONTROLLER by others. That combination — computed names, a
blanket `except`, and two receiver types — is why §3 needed a fifth spelling
and then a receiver dimension, and it is exactly the code phase C will
replace with widget-resident handlers. Whoever does that work should start
by reading §3's fifth-and-sixth-spelling entries and this file's
`test_library_selection_updates.py` guards, all three of which are now
parametrized or mutation-verified for a reason.

## 26. Phase C, media graduation — the founding freeze, closed

§25 handed phase C its target: the click-freeze that motivated the whole
decomposition program. **This section is that target's close for the first
subsystem to graduate — media.** It is the payoff the eight-wave program was
the precondition for, and it is stated the way §25 states the wave trajectory:
one authoritative table, every number traceable to a task and a commit — the
base and now rows re-measured at the close by task 4's definitive probe, the
intermediate rows carried from each task's own §9 pair rather than re-run.

Branch `feat/library-phase-c-resident-canvas` off `7e81ed55d` (the wave-8
merge into `dev`). Phase C was FOUR tasks — a mechanism spike (task 1), the
resident canvas (task 2), the sync storm (task 2.5, added by coordinator
ruling after task 2's review), and region ownership (task 3) — plus this
close (task 4). It is a **designed behaviour-change series**, explicitly
outside the pure-move recipe of §1–§24.

### The founding number, before and after

The freeze metric is the teardown probe's `block` — the longest single
main-thread stall on a rail-mode switch (`Helper_Scripts/
library_switch_teardown_probe.py`, the phase-C instrument that hooks
`Widget.recompose()` directly and `_message_loop_exit` for unmounts, i.e. the
two things §25's click-probe baseline could not see; like that baseline it never
opens a media row, which §9's row-open rows do). Measured by task 4's
**definitive probe**: one scratch worktree at a fixed path, `tldw_chatbook/`
reverted between `7e81ed55d` (base) and `b2ccbca09` (HEAD) so both arms sit at
the same checkout location per §9, interleaved and order-swapped
(`b m m b b m m b b m m b`), **n = 6 per arm**. Medians, with the full block
range across the six runs:

| rail-mode switch | block: base → now | cpu | mounts | unmounts | whole-screen recompose |
|---|---|---|---|---|---|
| **media (switch-back)** | **93 ms (86–95) → 51 ms (49–53)** | 382 → 140 ms | 179 → 58 | 176 → 63 | **1 → 0** |
| **notes (switch)** | **140 ms (126–149) → 78 ms (66–79)** | 363 → 162 ms | 114 → 26 | 121 → 2 | **1 → 0** |

**The block ranges do not overlap on either arm** (media gap 33 ms, notes gap
47 ms), so this is a measured effect and not a load anecdote. The
load-independent verdict columns are the durable claim: **the one whole-screen
recompose per switch is gone (1 → 0), and the mount storm §25.2 named is cut
7× on media (179 → 58) and 4× on notes (114 → 26).** Against the program's
founding estimate — the design doc's 139–380 ms freeze — a Library rail-mode
switch now stalls the main thread for **51–78 ms**.

Not a resident-shell switch, and unchanged on purpose: `media (switch-in)` is
the ordinary-route ENTRY into the Library, still 1 recompose / 177 mounts on
both arms. Residency is a within-Library mode switch; the first entry is not.

### The trajectory, task by task

Every row re-measured at the close (block from task 4's definitive probe for
the base and now rows; the intermediate rows from each task's own §9 pair,
cited):

| stage | commit(s) | what it changed | media / notes block | recompose | mounts (media / notes) |
|---|---|---|---|---|---|
| base (pre-phase-C) | `7e81ed55d` | — | 93 / 140 ms | 1 | 179 / 114 |
| task 1 — mechanism | `b81cb98b0..db2b179f5` | decision (mechanism C) + FAILING acceptance test; **zero production** | 93 / 140 | 1 | 179 / 114 |
| task 2 — resident canvas | `7b4a7e289..5fc35f1fa` | structural cause removed: 0 whole-screen recomposes; mounts more than halved | 98 / 147 (unchanged) | **0** | 81 / 26 |
| task 2.5 — sync storm | `497bc5f8e..4645e4c8c` | felt freeze halved; non-overlapping ranges, reviewer-reproduced | **55 (51–65) / 73 (68–78)** | 0 | 60 / 26 |
| task 3 — region ownership | `480eadbba`, `cad52260b` | 16 canvas-origin `@on` rows migrated onto the canvas; routing-only | 50–55 / 67–82 (in band) | 0 | 58 / 26 |
| now | `b2ccbca09` | definitive base-vs-HEAD probe | **51 / 78** | 0 | 58 / 26 |

The two lessons this table teaches. **First, the structural fix was not the
felt fix.** Task 2 removed the whole-screen recompose and the block did not
move (98 → 98 media, 142 → 147 notes) — the record predicted otherwise and was
corrected. It took task 2.5's attribution measurement (`apply` calls by
trigger, not by mounts) to find that the largest cost was task 2's own
marker-class flips restyling the whole shell subtree for classes no stylesheet
references, and to halve the block. **A structural pin going green is not
evidence the user's freeze is gone; measure the block, and attribute before
fixing.** Second, region ownership (task 3) rode AFTER the motivating change
and only as far as residency forced it: of media's 79 `@on` rows, **16
migrated, 20 deferred (blocked on a phase-A body extraction), 43 permanent** —
a three-way census, not the two-way one the doctrine's wording implies. The
screen shrank `32351 / 1259` → **`32178 / 1243`** across the phase. The −173
lines land in three stages — task 2 −109 (32351 → 32242), task 2.5 −1
(→ 32241), task 3 −63 (→ 32178); the −16 methods are all task 3 (the count
held at 1259 through task 2.5, then 1259 → 1243).

### The doctrine correction phase C carried back

§25's phase-C handoff baseline promoted `recompose 0` to a load-independent
verdict column and wrote "recompose still 0" into phase C's success condition
— while every measured rail switch was doing exactly one whole-screen
recompose the column could not see. That column is now annotated in place
(the `†` correction in §25) rather than rewritten, with the three-way
confirmation from task 1's review recorded there. The generalisable rule,
earned here and now in `backlog/docs/lessons-testing-evidence.md`: **a probe
column that reads zero is not evidence of zero — a counter that has never been
non-zero has never been tested; before trusting one, provoke the event it
claims to count and confirm it moves.** The `removes` column (hooked on
`App._unregister`, which has zero callers in Textual 8.2.8) is the pure case:
it could never have fired on any path.

### What graduates to the next subsystem

The full transfer analysis is in the spec's design record (§"Notes-graduation
readiness"). In one line: the **mechanism** transfers (mount-once-then-toggle
lazy residency; one route-neutral shell id plus per-route marker classes
written by a single `apply_route` seam; the dual-receiver, route-ownership,
hidden-canvas and same-node-dispatch guards), and the **evidence must be run
fresh** (notes has no row-geometry message, its own canvas-origin/deferred
census must be taken from source, and its sync-storm shape differed from
media's — notes' storm was a first-entry placeholder-layout collapse, not
media's outgoing-canvas rebuild).

## 27. Phase A2, the media BODY moves (TASK-36952.3), as landed — not §22's wave-7 media series

§22 is the wave-7 extraction of 2026-09: it took 140 of 251 media candidates
off the screen and left 111 exclusions behind. **This section is the later
series that moved the excluded bodies**: TASK-36952.3, part of the
architecture review's Phase A2 ("controllers without the screen",
TASK-36952). Eight stacked slices, TASK-36952.3.1 to .3.8, merged on
2026-11-18 as #3565, #3566, #3567, #3568, #3580, #3612, #3613 and #3614. The
per-slice evidence is in those eight task files. This section holds what the
next series needs.

What differs from §1-§24's series:

- The bodies were already classified as unmovable by §3 (unbound fakes,
  instance patches, source censuses, membership checks), so every move
  retargets tests in the same commit.
- There is no state PR, controller PR and cleanup PR. Each slice moves its
  bodies, removes the callbacks it makes dead, retargets the tests and
  re-pins every ratchet in one commit; the blame-ignore line and the notes
  follow in their own.
- The slices are a stack: 3.N branches from 3.(N-1)'s reviewed head.

### The rulings

All of these are the series coordinator's, written down before 3.1 started
and binding on every slice. They are not owner rulings; the owner's decisions are
at the end. The coordinator's ledger, plan and reports are outside the
repository, so this table is the only tracked copy besides the parent task's.

| ruling | what it decides |
|---|---|
| **R1, asserts** | Inside an `assert`, only the receiver may change: `LibraryScreen.<m>(fake)` becomes `LibraryMediaController.<m>(fake)`, a `getsource` subject moves to the controller, `screen.<m>` becomes `screen._media_controller.<m>`. The proof is mechanical: undo each receiver substitution, and the changed def must be AST-equal to the base. Each slice lists its in-assert sites. |
| **R2, body tokens** | A moved body is byte-for-byte except for an enumerated list of tokens, fixed in the plan: 4 `self in/not in <widget>.ancestors` checks (Form D) that resolve against the screen handle, 4 `LibraryScreen.<static>` calls, and 1 `self._media_controller` hop collapsed to `self`. rb3 added a tenth, another hop (below). Each Form-D site needs a test that goes red when the check is put back to the controller's `self`, because that shape fails silently: the check is simply False. |
| **R3, the two names that differ** | `_sanitize_media_field` moves behind a static screen delegator, so the Prompts, Skills and Notes bindings keep working. `_toggle_library_media_reader_pane` stays on the screen: it is the reader-pane dispatcher for several subsystems. |
| **R4, "no screen reference"** | Met by a typed host Protocol of framework and shell services in place of `LibraryScreen`, with no callback to a media-named screen method. Shell, review-set, Notes and workspace callbacks are out of scope. (What 3.8 landed is framework services only, 19 members; the shell services came with TASK-41757.) Its named cost: the owner may want the controller to hold no screen object at all. |
| **AC #4, timing** | The recipe's own probes (§26) as written, n=6 per arm at load 5 or less, as a paired base and head run in one session, in 3.8. Its named cost: the probes never open a media row, so "a media-row click regression goes unmeasured". That cost is why TASK-41761 gave §9's probe its row-open rows. |
| **Retarget receiver** | `LibraryMediaController.<m>(fake)` counts as "retargeted to the media controller". |
| **Controller size** | Each slice raises the controller's size row and lowers the screen's in the same commit, to the measured values. A pure move conserves lines, so a raised controller row is a re-pin, not a stall. |

### Measured totals

At 3.8's head against dev `45b1949ca3`, the base the stack sat on when it
merged:

| measure | before | after |
|---|---|---|
| media-named bodies on `LibraryScreen` | 143 | 1 (`_toggle_library_media_reader_pane`, R3) |
| media-named callbacks in the controller's constructor | 44 | 0 |
| `LibraryScreen` lines / methods | 38272 / 1379 | 32783 / 1287 |
| `library_media_controller.py` modules row | 5313 | 11085 |
| `_LIBRARY_INIT_LAMBDAS` | 416 | 397 |
| `_LIBRARY_UNBOUND_TEST_CALLS` | 722 | 511 |

| slice | bodies | delegators kept / pruned | callbacks removed | receiver-only test edits (in-assert) |
|---|---|---|---|---|
| 3.1 find, Escape label, viewer-back, Console handoff | 19 | 11 / 8 | 7 | 79 (12) |
| 3.2 mutation interlock, delete, edit | 24 | 17 / 7 | 2 | 97 (1) |
| 3.3 select mode, browse, type, take-note | 23 | 16 / 7 | 7 | 66 (3) |
| 3.4 Trash | 19 | 11 / 8 | 6 | 44 (2) |
| 3.5 analysis, bulk Analyze | 17 | 8 / 9 | 2 | 68 (0) |
| 3.6 detail, reading progress, speaker rename | 16 | 8 / 8 | 8 | 43 (2) |
| 3.7 return settlement, reader layout, review actions | 23 | 17 / 6 | 11 | 43 (0) |
| 3.8 sanitizer, typed host, cleanup | 1 | 1 / 40 more from earlier slices and wave 7 | 1 | 0 (and 1 in a `Docs/` script) |
| **total** | **142** | | **44** | **440 (20)** |

R2 tokens used: 1 in 3.1 (the planned hop), 1 in 3.3 (rb3's tenth), 4 in 3.4
(the static calls, in two workers) and 4 in 3.7 (Form D). No other moved body
differs from its base.

The per-slice table and the token counts are measured from git, each slice's
merge against its first parent: what landed, after every fix round and
rebase. (3.1's and 3.3's first records say 77 and 62 edits. 3.1 gained 2 at rb4,
and 3.3 gained 2 at rb3 and 2 in the review of that rebase, all for dev tests
that arrived after the move.)

**Timing (parent AC #4, 3.8 AC #5): not met, waived by the owner.** Two
records, both in 3.8's notes. The second, whose rule was written down before
it ran (n=12 per arm, base dev `45b1949ca3`), passed 11 of 13 rows. Two rows
failed the modal rule, with both shapes present on both arms: teardown `media
(switch-back)` and click `media (re-click same2)`. Every constant column held
and every teardown median lay inside the base's range, though one moved
against the head (`notes (re-click same)`, 49 to 82.5 ms).

### The traps, and the slice that found each

1. **The patch census covers every name a moved body CALLS that now resolves
   on the controller, not only the moved names.** (3.1.) The plan's census
   looked for patches of the 19 moved names and found one. A second patch,
   `screen._library_media_editor_dirty = lambda: ""`, names nothing that
   moved, but a moved body reads it. Left on the screen it is bypassed and
   the test still passes; only making the stub return "dirty" showed it.
2. **Build the A/B set from Pilot selectors and key presses as well as name
   references.** (3.1.) `test_library_media_use_in_console_links*.py` drives
   the moved handoff and names none of its bodies.
3. **`RecoveryRequired` ids run under the private-profile marker on both
   sides.** (3.1 review.) 419 of 3.1's 2,409 ids stopped at
   `RecoveryRequired` on both arms, so a "same on both sides" A/B had not run
   them. At least 50 drive moved paths.
4. **Path-keyed source guards.** (3.1 review, 3.2.) A guard that reads
   `library_screen.py` by `__file__` or path, or `getsource(<module>)`, or
   attributes by frame file, stays green and checks nothing once its subject
   moves: 3.1 took 11 of 21 anchors out of the screen-pump census in
   `test_library_media_render_fixes.py`. Widen the guard to the controller's
   file, and show it red on a violation planted THERE. 3.2 did the same for
   the ADR-055 one-claim-site guard, whose regex then also counted the
   controller's own docstring. A guard that is already red needs its failure
   LIST compared, not its outcome (`lessons-testing-evidence.md`, 3.2's
   entry).
5. **Log-record name filters.** (3.2 review.)
   `test_library_media_bulk_delete_real_db.py` kept records whose name ends
   in `library_screen`. The moved warning came from the controller, and the
   assert behind it was unreachable locally (trap 3), so only a probe showed
   the break. Widen the filter; that is arrangement, not an assert edit.
6. **Patched module globals.** (Coordinator, after 3.2; active in 3.4 and
   3.5.) A test that patches a name on the `library_screen` MODULE misses a
   moved body, which reads the controller module's global. The ruling put the
   names patched that way at about 44; the slices' censuses count 30.
   `_sync_library_canvas` (2 sites in 3.4) and
   `chat_api_call`, `analysis_unavailable_reason` and
   `resolve_ingest_analysis_provider` (17 sites in 3.5) had to follow the
   bodies. Prove each patch still intercepts on every path that drives the
   body.
7. **Prune census: count the lambdas and attribute reads inside the screen's
   OTHER controller constructors.** (3.3.) The plan marked
   `_sync_library_media_browse_state` for pruning;
   `LibraryMediaBrowseController(sync_view=lambda: self._sync_library_media_browse_state)`
   keeps its delegator alive. 3.8 then found 40 delegators nothing reached,
   so the census has to run again at the end, over `Docs/` as well.
8. **A new binding can switch on a duck-typed seam for code that did NOT
   move.** (3.3 review.) `canvas_sync` asks
   `getattr(host, "_focus_library_list_entry_if_current", None)`. Binding
   that name for a moved body turned the armed focus re-request on for 8
   media syncs that were already on the controller. For every new binding,
   grep the shared helpers for `getattr(..., "<name>"`, report each path it
   switches on, and pin the effect.
9. **A token inside a broad `except` fails as an ordinary failure.** (3.4.)
   With the restore worker's summary token reverted, the `NameError` was
   caught by the worker's own `except Exception` and shown as "Could not
   restore". Only the real-database restore tests went red.
10. **Form D needs its own red-first test per site.** (3.7.) Reverting sites
    1 to 3 reddened existing tests. Reverting site 4 reddened nothing, so 3.7
    added `test_failed_commit_restores_a_pre_focus_inside_the_screen`.
11. **Varying probe rows.** (3.1, then 3.3.) Mounts, unmounts and nodes vary
    within each arm on the development host. Swaps, recomposes and refreshes
    must match on every run; the varying columns are judged by each row's
    modal tuple at n=6, extended to n=12 when a mode splits and every shape
    appears on both arms. A shape seen on one arm only is flagged. 3.8 showed
    the limit of this: a modal rule at n=12 cannot tell a split from a small
    shift, so write the judging rule down before the run
    (`lessons-testing-evidence.md`, 3.8's entry).
12. **Incoming dev tests.** (rb4, the fourth rebase.) Per-slice proofs see
    only the defs a slice changed. Dev's TASK-40327 test called
    `screen._toggle_library_media_find()`, which 3.1 had pruned; it raised
    `AttributeError` on the stack, and rb3's 10-file A/B never ran that file.
    After every rebase, census dev's added test lines since the stack's first
    base for attribute and string reaches of moved names, and A/B the UNION
    of the slices' file sets.
13. **Dev edits a body after you moved it.** (rb3, the third rebase.) Map
    each of dev's screen hunks to the method it sits in at the stack's old
    base (ast), and port those inside a moved body into the controller copy.
    rb3 mapped 27 hunks to 14 methods or blocks and one new method; one,
    TASK-40293's, sat in a body 3.3 had moved, and porting it brought R2's
    tenth token.

Two more from 3.7: editing a tree while its A/B arm runs fakes head-only
`getsource` failures (`lessons-testing-evidence.md`), and a kept delegator
must forward keyword arguments by keyword. The marker probe of trap 3 caught
one that passed `focus_intent` positionally.

### What a future Phase A2 series must repeat

A series that takes Notes or Prompts bodies off the screen repeats these, in
this order:

1. **Before slice 1:** census the bodies left on the screen, and fix R1's and
   R2's lists (every Form-D site, static call and hop) in the plan. A token
   found later needs a ruling, not an edit.
2. **Per slice, before the move:** the prune census (7), the patch census
   (1), the module-globals census (6), the path-keyed guard and log-filter
   sweeps (4, 5), and the duck-typed-seam grep for each new binding (8).
3. **Per slice, with the move:** the byte-for-byte body proof, R1's AST proof
   for every changed test def, a red-first test per Form-D site (10), a
   red-first control per token inside a broad `except` (9), and every pin
   re-measured in the same commit.
4. **Per slice, after:** an A/B over name references AND Pilot drivers (2),
   with the `RecoveryRequired` ids run under the marker on both arms (3); a
   teardown-probe pair judged by 11's rule; and the row-open probe (§9) if
   the slice moves anything on the row-open path.
5. **After every rebase:** 12 and 13.
6. **At the end:** the prune census again, the typed host (R4), and one
   pre-registered timing comparison.

Not worth repeating: the plan's first A/B sets (names only), and a timing
criterion that asks for "identical row for row" on columns the base arm
itself varies.

### The owner's decisions

Quoted as the coordinator's ledger records them; where it holds only a
paraphrase, this says so.

- **3.8's AC #5 after the second timing record (2026-11-18): "Waive, mark
  Done".** The earlier choice of that record's shape, the same day, is
  recorded only as a paraphrase: the owner chose option (a), an amended
  criterion against dev `45b1949ca3` at n=12.
- **Landing slices 3.1 to 3.4 while CI runners were starved (2026-11-15):
  "Chain bypass".** The rest of the stack merged by the same owner-run
  script; the ledger holds no separate quote for it.
- **What replaces the remaining callbacks, after this series (2026-11-22):**
  "**The screen implements protocols.** Extend the existing
  `LibraryMediaHost` pattern: replace the 43 callbacks with a few typed
  `Protocol`s ... that `LibraryScreen` implements, and have the controller
  call them on the host object it already receives. The controller still
  holds the screen object; that is accepted. Do not build separate service
  objects." Quoted from TASK-41757's notes; the ledger holds a paraphrase. It
  settles R4's named cost, and the next series meets it first.
- **Stream TASK-36952's AC #1, after this series (2026-11-23): "Add a direct
  test, then close (Recommended)"**, the wording of the option the owner
  picked. TASK-36952.4 (#3740) is that test: it builds the controller on a
  stand-in host.

**What came after.** TASK-41757 (#3719) replaced the controller's remaining
screen callbacks with typed protocols.
